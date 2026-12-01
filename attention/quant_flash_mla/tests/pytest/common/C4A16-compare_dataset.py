# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import importlib.util as _ilu
import os as _os


def _c4load(_n, _sub=""):
    _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _sub, "C4A16-" + _n + ".py")
    _s = _ilu.spec_from_file_location("c4a16_" + _n, _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


# -*- coding: utf-8 -*-
"""C8A8 vs C4A16 同用例对比：共享数据集 + 双臂 runner。

设计溯源《quant_flash_mla-C4A16前基线量化方案与测试体系分析报告》第 6 章：
  - §6.2 base×per-token 幅度结构（跨 token 100× 动态范围），种子 SEED_Q=54/SEED_K=3/
    SEED_BLOCK_TABLE=1234，Q∈(-1,1)、K∈(-5,5)，D=576/DV=512、BLOCK_SIZE=128；
  - §2.2 C8A8 量化数学：Q per-token-head 448/absmax、K per-tensor、V=K[:512] 复用 scale、
    P 内部 ×448 fp8（kernel 语义，golden 由基线模块承担）；
  - §6.4 双指标门限：BF16 rtol=2^-7/atol=1e-4、达标率≥99.5%、EB<10；LSE fp32 0.005/2.5e-5；
  - 共享源为 BF16（C4A16 Q 契约 dtype）；C8A8 臂从同一源按 §2.2 量化（quant_fp16_to_fp8
    支持 bf16 输入），保证"同一数据集、同一用例"两臂可比。

C8A8 臂忠实复用仓内基线模块（只读加载，不修改）：qfmla_golden（量化/PA 打包/分段 golden/
NPU 调用）与 result_compare_method（门限判定）。C4A16 臂复用 KANG golden。
公共参考：未量化 BF16 源的 fp64 attention（causal，delta=Skv-Sq），仅诊断不放行。
"""
import importlib.util
import math
import os

import numpy as np
import torch

cl = _c4load("combine_layout")
mxfp4 = _c4load("mxfp4_primitives")
g4 = _c4load("qfmla_a16c4_golden")
reference_metrics = _c4load("reference_metrics")
rcm4 = _c4load("result_compare_method")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_PYTEST = os.path.abspath(os.path.join(HERE, ".."))

SEED_Q, SEED_K, SEED_BT = 54, 3, 1234
D, DV, BS = 576, 512, 128


def load_baseline():
    """只读加载基线 golden 与比对模块（独立模块名，避免与 KANG common 包冲突）。"""
    import sys
    common_dir = os.path.join(REPO_PYTEST, "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    mods = {}
    for name, fname in (("rg", "qfmla_golden.py"), ("rrcm", "result_compare_method.py")):
        spec = importlib.util.spec_from_file_location(
            "baseline_" + name, os.path.join(REPO_PYTEST, "common", fname))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[name] = m
    return mods["rg"], mods["rrcm"]


# ---------------- 共享数据集（§6.2） ----------------
def _amp_bf16(gen, shape, amp_shape, lo, hi):
    amp_hi = max(abs(lo), abs(hi))
    amp_lo = max(amp_hi * 0.01, 1e-8)
    log_amps = torch.empty(amp_shape, dtype=torch.float32).uniform_(
        math.log10(amp_lo), math.log10(amp_hi), generator=gen)
    amps = torch.pow(10.0, log_amps)
    base = torch.empty(shape, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)
    normed = (base * amps + amp_hi) / (2.0 * amp_hi)
    return (lo + normed * (hi - lo)).to(torch.bfloat16)


def make_source(p):
    B, N = int(p["B"]), int(p["N_q"])
    seqlens = [int(s) for s in p["cache_seqlens"]]
    valid = [int(s) for s in p["seqused_q"]]
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    msq = max(store)
    mkv = max(seqlens) if max(seqlens) > 0 else 1
    seed = int(p.get("seed", 0))
    gq = torch.Generator().manual_seed(seed + SEED_Q)
    gk = torch.Generator().manual_seed(seed + SEED_K)
    q = _amp_bf16(gq, (B, N, msq, D), (B, N, msq, 1), -1.0, 1.0)
    k = _amp_bf16(gk, (B, 1, mkv, D), (B, 1, mkv, 1), -5.0, 5.0)
    logical = sum(math.ceil(s / BS) for s in seqlens)
    nb = int(p.get("num_blocks", 0)) or (logical + 3)
    bt = cl.create_block_table(seqlens, BS, seed=seed + SEED_BT, num_blocks=nb)
    return {"q_bnsd": q, "k_bnsd": k, "bt": bt, "num_blocks": nb,
            "seqlens": seqlens, "valid": valid, "store": store}


def q_tnd(src):
    return torch.cat([src["q_bnsd"][b, :, :src["store"][b], :].permute(1, 0, 2)
                      for b in range(int(src["q_bnsd"].shape[0]))], dim=0).contiguous()


def bnsd_to_tnd(t, valid):
    """(B,N,S,*) → (T,N,*)；lse (B,N,S,1) → (N,T)。"""
    outs = [t[b, :, :valid[b], ...].permute(1, 0, 2) if t.dim() == 4
            else t[b, :, :valid[b]].permute(1, 0) for b in range(t.shape[0])]
    return torch.cat(outs, dim=0).contiguous()


# ---------------- 公共 fp64 参考（未量化源） ----------------
def fp64_ref(src, p):
    B, N = int(p["B"]), int(p["N_q"])
    scale = float(p.get("softmax_scale") or 1.0 / math.sqrt(D))
    mask_mode = int(p.get("mask_mode", 0))
    q = src["q_bnsd"].double()
    k = src["k_bnsd"].double()
    outs, lses = [], []
    for b in range(B):
        qb = q[b, :, :src["store"][b], :].permute(1, 0, 2)      # (Sq,N,D)
        kb = k[b, 0, :src["seqlens"][b], :]                    # (Skv,D)
        s = qb @ kb.t() * scale                                # (Sq,N,Skv)
        if mask_mode == 3:
            delta = src["seqlens"][b] - src["valid"][b]
            i = torch.arange(src["valid"][b]).view(-1, 1, 1)
            j = torch.arange(src["seqlens"][b]).view(1, 1, -1)
            s = s.masked_fill(j > i + delta, float("-inf"))
        m = s.max(dim=-1, keepdim=True).values
        e = torch.exp(s - m)
        denom = e.sum(dim=-1, keepdim=True)
        o = (e @ kb[:, :DV]) / denom
        lse = (m.squeeze(-1) + torch.log(denom.squeeze(-1)))   # (Sq,N)
        outs.append(o)
        lses.append(lse.permute(1, 0))
    out = torch.cat(outs, dim=0).float()
    lse = torch.cat(lses, dim=1).contiguous()
    return out, lse


# ---------------- 诊断（公共 fp64 参考） ----------------
def _diag(npu_out, npu_lse, ref, want_lse):
    d = {"attention": reference_metrics.tensor_gap(npu_out.float().cpu(), ref[0])}
    if want_lse:
        d["lse"] = reference_metrics.tensor_gap(npu_lse.cpu(), ref[1])
    return d


# ---------------- C8A8 臂 ----------------
def set_baseline_globals(rg, p, src, device_id):
    rg.B = int(p["B"]); rg.N_q = int(p["N_q"]); rg.N_kv = 1
    rg.SEQUSED_Q = src["valid"]; rg.CACHE_SEQLENS = src["seqlens"]
    rg.MAX_SEQLEN_Q = -1; rg.MAX_SEQLEN_KV = -1
    rg.INPUT_LAYOUT = "TND"; rg.OUTPUT_LAYOUT = "TND"
    rg.KV_CACHE_LAYOUT = p.get("kv_layout_c8", "BnNBsD"); rg.ENABLE_PA = True
    rg.ENABLE_LSE = bool(p.get("return_softmax_lse", True))
    rg.GOLDEN_MODE = True; rg.BLOCK_SIZE = BS; rg.MASK_MODE = int(p.get("mask_mode", 0))
    rg.SCALE_VALUE = p.get("softmax_scale"); rg.NUM_BLOCKS = src["num_blocks"]
    rg.DEVICE_ID = int(device_id); rg.IS_CONTIGUOUS = True; rg.QFMLA_QUANT_MODE = 1


def run_c8a8(p, src, rg, rrcm, device_id=0):
    set_baseline_globals(rg, p, src, device_id)
    q_b, k_b = src["q_bnsd"], src["k_bnsd"]
    sq = rg.get_fp8_per_token_head_quant_scale(q_b)
    sk = rg.get_fp8_per_tensor_quant_scale(k_b)
    q8 = rg.quant_fp16_to_fp8(q_b, sq)
    k8 = rg.quant_fp16_to_fp8(k_b, sk)
    v8 = k8[..., :DV].contiguous()
    dq, dk = (1.0 / sq).contiguous(), (1.0 / sk).contiguous()
    p_scale = torch.tensor([1.0], dtype=torch.float32)
    bt_t = torch.from_numpy(src["bt"])
    res = rg.npu_fp8_full_quant_mla(
        q8, k8, v8, dq, dk, dk, p_scale, src["valid"], src["seqlens"],
        block_table_torch=bt_t, qr_bf16=None, kr_bf16=None)
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], tuple):
        (npu_out, npu_lse), _cache_info = res
    else:
        npu_out, npu_lse = res
    npu_out, npu_lse = npu_out.cpu(), npu_lse.cpu()
    cpu_out, cpu_lse = rg.fp8_fullquant_mla_golden(
        q8, k8, v8, dq, dk, dk, p_scale, src["valid"], src["seqlens"],
        golden_device="cpu")
    cpu_out_t = bnsd_to_tnd(cpu_out, src["valid"])
    cpu_lse_t = bnsd_to_tnd(cpu_lse, src["valid"]).squeeze(-1).t().contiguous()
    attn = rrcm.check_result(cpu_out_t, npu_out)
    lse = rrcm.check_result(cpu_lse_t, npu_lse) if bool(p.get("return_softmax_lse", True)) else None
    ref = fp64_ref(src, p)
    diag = _diag(npu_out, npu_lse, ref, bool(p.get("return_softmax_lse", True)))
    return {"attn": dict(zip(("status", "percent", "max_eb"), attn)),
            "lse": dict(zip(("status", "percent", "max_eb"), lse)) if lse else None,
            "diag": diag}


# ---------------- C4A16 臂 ----------------
def build_c4_data(p, src):
    ckv = src["k_bnsd"][:, 0, :, :DV]
    krope = src["k_bnsd"][:, 0, :, DV:]
    fp4, e8 = mxfp4.quantize_pack_row(ckv.float().numpy())
    cache = cl.build_combine_cache_from_payload(
        fp4, krope.float().numpy(), e8, src["seqlens"], src["bt"], BS, src["num_blocks"])
    cu = np.concatenate([[0], np.cumsum(src["store"])]).astype(np.int32)
    has_pad = any(a != b for a, b in zip(src["store"], src["valid"]))
    return {"q": q_tnd(src), "k_cache": torch.from_numpy(np.ascontiguousarray(cache)),
            "block_table": torch.from_numpy(src["bt"]),
            "cache_seqlens": torch.tensor(src["seqlens"], dtype=torch.int32),
            "cu_seqlens_q": torch.from_numpy(cu),
            "seqused_q": torch.tensor(src["valid"], dtype=torch.int32) if has_pad else None,
            "ckv_bf16": ckv, "krope_bf16": krope}


def run_c4a16(p, src, device_id=0):
    p4 = dict(p)
    p4.update(strategy="B", quant_mode=2, kv_cache_layout="PA_COMBINE_C4",
              input_layout="TND", D=D, D_V=DV, block_size=BS,
              num_blocks=src["num_blocks"], device_id=int(device_id))
    data = build_c4_data(p4, src)
    section = g4.get_section_info(p4)
    cpu_out, cpu_lse = g4.a16c4_golden(data, p4, section)
    npu_out, npu_lse = g4.call_npu(data, p4, device_id)
    attn = rcm4.check_result(cpu_out, npu_out)
    lse = rcm4.check_result(cpu_lse, npu_lse) if bool(p.get("return_softmax_lse", True)) else None
    ref = fp64_ref(src, p)
    diag = _diag(npu_out, npu_lse, ref, bool(p.get("return_softmax_lse", True)))
    return {"attn": dict(zip(("status", "percent", "max_eb"), attn)),
            "lse": dict(zip(("status", "percent", "max_eb"), lse)) if lse else None,
            "diag": diag}


# ---------------- 用例矩阵（§6.6 维度裁剪笛卡尔） ----------------
def case_matrix():
    cases = []
    idx = 0
    for b in (1, 4, 16, 32):
        for n in (16, 64, 128):
            for qs in (1, 8):
                for kv in (127, 128, 129, 1024, 4096, 8178):
                    for lse in (False, True):
                        cases.append({
                            "name": f"CMP_B{b}_N{n}_QS{qs}_KV{kv}_LSE{int(lse)}_{idx:04d}",
                            "B": b, "N_q": n, "seqused_q": [qs] * b,
                            "q_store_lens": [qs] * b, "cache_seqlens": [kv] * b,
                            "mask_mode": 3, "return_softmax_lse": lse,
                            "block_size": BS, "seed": 0, "softmax_scale": None,
                        })
                        idx += 1
    # ---- 增补（第 6 章覆盖补齐）：混合长度 batch / NZ 布局 / 全 N_q / 131072 超长 KV ----
    e = 0
    for pat, seqlens, qs in (("MIX4a", [127, 1024, 4096, 8178], [1, 1, 8, 8]),
                             ("MIX4b", [127, 1024, 4096, 8178], [8, 8, 1, 1]),
                             ("MIX2", [129, 8178], [1, 8])):
        for lse in (False, True):
            cases.append({"name": f"EXT_{pat}_LSE{int(lse)}_{e:04d}", "B": len(seqlens), "N_q": 16,
                          "seqused_q": qs, "q_store_lens": qs, "cache_seqlens": seqlens,
                          "mask_mode": 3, "return_softmax_lse": lse, "block_size": BS,
                          "seed": 0, "softmax_scale": None})
            e += 1
    for b in (1, 16):
        for n in (16, 128):
            for qs in (1, 8):
                for kv in (129, 4096):
                    cases.append({"name": f"EXT_NZ_B{b}_N{n}_QS{qs}_KV{kv}_{e:04d}", "B": b, "N_q": n,
                                  "seqused_q": [qs] * b, "q_store_lens": [qs] * b,
                                  "cache_seqlens": [kv] * b, "mask_mode": 3, "return_softmax_lse": True,
                                  "block_size": BS, "seed": 0, "softmax_scale": None,
                                  "kv_layout_c8": "NZ"})
                    e += 1
    for n in (1, 2, 4, 6, 8, 12, 24, 32, 48, 96):
        cases.append({"name": f"EXT_NQ{n}_{e:04d}", "B": 1, "N_q": n, "seqused_q": [1],
                      "q_store_lens": [1], "cache_seqlens": [1024], "mask_mode": 3,
                      "return_softmax_lse": True, "block_size": BS, "seed": 0, "softmax_scale": None})
        e += 1
    for n in (16, 64):
        for lse in (False, True):
            cases.append({"name": f"EXT_DBG_N{n}_LSE{int(lse)}_{e:04d}", "B": 1, "N_q": n,
                          "seqused_q": [1], "q_store_lens": [1], "cache_seqlens": [131072],
                          "mask_mode": 3, "return_softmax_lse": lse, "block_size": BS,
                          "seed": 0, "softmax_scale": None})
            e += 1
    return cases