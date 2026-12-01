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
"""MlaPrologV3 C4 量化 golden（L1 逐 bit 层）。

量化部分逐 bit：quantize_mxfp4_block32(ckv_bf16) 的 nibble/e8m0 与设备 scatter 后
cache 行解码完全相等；krope BF16 逐 bit；COMBINE 偏移 256/384；scatter 位置按
cacheIndex（slot = block_id*block_size + 页内偏移）；未写页保持毒化值。

两档（测试方案 §4.2）：
  (a) 直接注入 ckv（绕过 matmul/RmsNorm）→ 逐 bit 放行门限；
  (b) 全链路（matmul→RmsNormCkv→RoPE→量化）→ 宽松档：e8m0 相等且码字差 ≤1 格
      占比 ≥99.9%（仅参考，RmsNorm bf16 末位差可致码字差 1 格）。

prolog 设备接口：cann_ops_transformer mla_prolog（kv_cache_quant_mode=4,
tile_size=32, ckvkr_repo_mode=1, quant_scale_repo_mode=1, cache_mode="PA_BSND"）。
NPU 依赖延迟导入。
"""
import logging
import math

import numpy as np
import torch

cl = _c4load("combine_layout")
mxfp4 = _c4load("mxfp4_primitives")

logger = logging.getLogger(__name__)

KV_QUANT_MODE_C4 = 4
TILE_SIZE_C4 = 32
SEED_CKV = 3
SEED_KROPE = 54
SEED_INDEX = 1234


# ---------------- 数据生成 ----------------
def make_ckv(kind, shape, gen):
    """按数据类型生成 BF16 ckv（float32 值域 BF16 精确）。"""
    rng = np.random.default_rng(int(gen.initial_seed()) % (2**32))
    if kind == "normal":
        amp = torch.pow(10.0, torch.empty(shape[:-1] + (1,)).uniform_(-2.0, 0.7, generator=gen))
        x = torch.empty(shape).normal_(generator=gen) * amp
    elif kind == "uniform":
        x = torch.empty(shape).uniform_(-1.0, 1.0, generator=gen)
    elif kind == "zero":
        x = torch.zeros(shape)
        x[..., 0::2] = -0.0
    elif kind == "denormal":
        bits = rng.integers(0, 0x80, size=shape, dtype=np.uint16)
        bits |= (rng.integers(0, 2, size=shape, dtype=np.uint16) << 15)
        x = torch.from_numpy(mxfp4.bits_to_bf16_f32(bits).copy())
    elif kind == "clip":
        x = torch.empty(shape).uniform_(-7.9, 7.9, generator=gen)
        x[..., 0] = 7.5  # 保证每块 max 归一化后落 (6,8)
    elif kind == "midpoint":
        ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        x = ties.repeat(math.ceil(shape[-1] / 7))[..., :shape[-1]].expand(shape).clone()
        x[..., 1::2] *= -1
    elif kind == "nan_inf":
        x = torch.empty(shape).uniform_(-1.0, 1.0, generator=gen)
        x[..., 0] = float("nan")
        x[..., 1] = float("inf")
        x[..., 32] = float("-inf")
    else:
        raise ValueError(f"未知 ckv 数据类型: {kind}")
    return x.to(torch.bfloat16)


def generate_prolog_data(p):
    """L1 注入档数据：ckv/krope BF16 + cacheIndex 槽位 + 毒化 cache 池。"""
    T = int(p["T"])
    bs = int(p.get("block_size", 128))
    gen_ckv = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_CKV)
    gen_kr = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_KROPE)
    ckv = make_ckv(p.get("data_kind", "normal"), (T, cl.CKV_DIM), gen_ckv)
    krope = torch.empty((T, cl.KROPE_DIM)).uniform_(-1.0, 1.0, generator=gen_kr).to(torch.bfloat16)
    logical_blocks = math.ceil(T / bs)
    num_blocks = int(p.get("num_blocks", 0)) or (logical_blocks + 3)
    gen_idx = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_INDEX)
    if p.get("index_kind", "seq") == "shuffle":
        slots = torch.randperm(T, generator=gen_idx).to(torch.int32)
    else:
        slots = torch.arange(T, dtype=torch.int32)
    return {
        "ckv_bf16": ckv,
        "krope_bf16": krope,
        "cache_index": slots,          # 每 token 物理槽位（block_id*bs+off）
        "num_blocks": num_blocks,
        "block_size": bs,
        "params": dict(p),
    }


# ---------------- (a) 注入档 golden：量化 + scatter ----------------
def prolog_quant_golden(data):
    """ckv/krope → quantize_mxfp4_block32 → COMBINE 行 → 按 cacheIndex scatter。"""
    p = data["params"]
    ckv = data["ckv_bf16"].float().numpy()
    krope = data["krope_bf16"].float().numpy()
    fp4, e8m0 = mxfp4.quantize_pack_row(ckv)
    rows = cl.assemble_combine_rows(fp4, krope, e8m0)
    cache = cl.poison_cache(int(data["num_blocks"]), int(data["block_size"]))
    cl.scatter_rows(cache, rows, data["cache_index"].numpy())
    return cache, rows


# ---------------- (b) 全链路 CPU 复现（宽松档） ----------------
def prolog_ckv_krope_cpu(token_x, weight_dkv_kr, gamma_ckv, eps=1e-5,
                         rope_sin=None, rope_cos=None):
    """token_x @ W_dkv_kr → split ckv/kr → RmsNormCkv → RoPE(kr)，BF16 容差复现。

    非量化部分允许 bf16 末位差（与 NPU 实现逐点舍入位置可能不同），
    量化比对走 compare_loose 宽松判据。
    """
    x = token_x.float() @ weight_dkv_kr.float()
    dkv = x.to(torch.bfloat16).float()
    ckv_raw, kr = dkv[:, :cl.CKV_DIM], dkv[:, cl.CKV_DIM:cl.CKV_DIM + cl.KROPE_DIM]
    var = ckv_raw.pow(2).mean(dim=-1, keepdim=True)
    ckv = (ckv_raw * torch.rsqrt(var + eps) * gamma_ckv.float()).to(torch.bfloat16)
    if rope_sin is not None and rope_cos is not None:
        half = cl.KROPE_DIM // 2
        rot = torch.cat([-kr[:, half:], kr[:, :half]], dim=-1)
        kr = (kr * rope_cos.float() + rot * rope_sin.float()).to(torch.bfloat16)
    else:
        kr = kr.to(torch.bfloat16)
    return ckv, kr


# ---------------- 逐 bit / 宽松比对 ----------------
def compare_bitexact(dev_cache, golden_cache, written_slots=None):
    """L1 放行判据：整 cache 逐字节相等；失败时按字段给出差异统计。"""
    dev = np.asarray(dev_cache, dtype=np.uint8)
    ref = np.asarray(golden_cache, dtype=np.uint8)
    report = {"pass": False, "nibble_mismatch": 0, "e8m0_mismatch": 0,
              "krope_mismatch": 0, "poison_violation": 0}
    if dev.shape != ref.shape:
        report["error"] = f"shape mismatch {dev.shape} vs {ref.shape}"
        return report
    if np.array_equal(dev, ref):
        report["pass"] = True
        return report
    d_fp4, d_kr, d_e8 = cl.split_combine_rows(dev.reshape(-1, cl.ROW_BYTES))
    r_fp4, r_kr, r_e8 = cl.split_combine_rows(ref.reshape(-1, cl.ROW_BYTES))
    report["nibble_mismatch"] = int((mxfp4.unpack_fp4(d_fp4) != mxfp4.unpack_fp4(r_fp4)).sum())
    report["e8m0_mismatch"] = int((d_e8 != r_e8).sum())
    report["krope_mismatch"] = int((d_kr != r_kr).sum())
    if written_slots is not None:
        # 未写槽位必须保持 0xFF 毒化
        mask = np.ones(dev.reshape(-1, cl.ROW_BYTES).shape[0], dtype=bool)
        mask[np.asarray(written_slots, dtype=np.intp)] = False
        report["poison_violation"] = int((dev.reshape(-1, cl.ROW_BYTES)[mask] != 0xFF).sum())
    return report


def compare_loose(dev_cache, golden_cache, written_slots):
    """全链路宽松档：e8m0 相等且码字差 ≤1 格占比 ≥99.9%（仅参考）。"""
    dev = np.asarray(dev_cache, dtype=np.uint8).reshape(-1, cl.ROW_BYTES)
    ref = np.asarray(golden_cache, dtype=np.uint8).reshape(-1, cl.ROW_BYTES)
    slots = np.asarray(written_slots, dtype=np.intp)
    d_fp4, _, d_e8 = cl.split_combine_rows(dev[slots])
    r_fp4, _, r_e8 = cl.split_combine_rows(ref[slots])
    dn = mxfp4.unpack_fp4(d_fp4).astype(np.int32)
    rn = mxfp4.unpack_fp4(r_fp4).astype(np.int32)
    e8_ok = d_e8 == r_e8
    # 码字格点距离：符号码幅值索引差 ≤1（±0 视为同格）
    d_mag, r_mag = dn & 7, rn & 7
    d_sign, r_sign = (dn & 8) != 0, (rn & 8) != 0
    sign_ok = (d_sign == r_sign) | ((d_mag == 0) & (r_mag == 0))
    grid_ok = (np.abs(d_mag - r_mag) <= 1) & sign_ok
    total = dn.size
    rate = float((e8_ok.repeat(32, axis=-1) & grid_ok).sum()) / max(total, 1)
    return {"pass": rate >= 0.999, "rate": rate,
            "e8m0_equal_rate": float(e8_ok.sum()) / max(e8_ok.size, 1)}


# ---------------- NPU 调用（延迟导入） ----------------
def call_prolog_npu(data, p, device_id=0):
    """kv_cache_quant_mode=4 / tile_size=32 / COMBINE 的 prolog NPU 调用。

    注入档通过构造 token_x/权重使 RmsNorm 输出可控难度较大，设备侧放行门限
    以 UT/tikicpulib 注入为主；此处提供全链路调用入口（宽松档）。
    返回 scatter 后的 kv_cache（CPU numpy uint8）。
    """
    try:
        import torch_npu  # noqa: F401
        from cann_ops_transformer.ops import mla_prolog
    except ImportError as exc:
        raise RuntimeError(f"prolog NPU 依赖不可用: {exc}") from exc
    torch.npu.set_device(int(device_id))
    dev = torch.device("npu", int(device_id))
    T = int(p["T"])
    he = int(p.get("He", 7168))
    hckv = cl.CKV_DIM
    dr = cl.KROPE_DIM
    gen = torch.Generator().manual_seed(int(p.get("seed", 0)) + 1)
    token_x = torch.empty((T, he)).uniform_(-1, 1, generator=gen).to(torch.bfloat16).to(dev)
    w_dq = torch.empty((he, int(p.get("Hcq", 1536)))).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    # weight_uq_qr 契约 (Hcq, N*(qk_nope_rank128+Dr64))；nope 秩由 w_uk 吸收至 512
    w_uq = torch.empty((int(p.get("Hcq", 1536)), int(p["N_q"]) * (128 + dr))).uniform_(
        -0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    # weight_uk 契约 (Nq, qk_nope_rank∈{128,192}, Hckv)；query nope 输出 = size(2)=512
    w_uk = torch.empty((int(p["N_q"]), 128, hckv)).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    w_dkv = torch.empty((he, hckv + dr)).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    gamma_cq = torch.ones(int(p.get("Hcq", 1536)), dtype=torch.bfloat16, device=dev)
    gamma_ckv = torch.ones(hckv, dtype=torch.bfloat16, device=dev)
    cache = torch.from_numpy(cl.poison_cache(int(data["num_blocks"]), int(data["block_size"]))).to(dev)
    kr_cache = torch.empty(0, dtype=torch.bfloat16, device=dev)  # COMBINE: kr_cache 传空
    w_dq_nz = torch_npu.npu_format_cast(w_dq, 29)
    w_uq_nz = torch_npu.npu_format_cast(w_uq, 29)
    w_dkv_nz = torch_npu.npu_format_cast(w_dkv, 29)
    mla_prolog(
        token_x, w_dq_nz, w_uq_nz, w_uk, w_dkv_nz, gamma_cq, gamma_ckv,
        cache, kr_cache,
        cache_index=data["cache_index"].to(torch.int64).to(dev),
        cache_mode=p.get("cache_mode", "PA_BSND"),
        kv_cache_quant_mode=KV_QUANT_MODE_C4,
        ckvkr_repo_mode=1, quant_scale_repo_mode=1, tile_size=TILE_SIZE_C4,
    )
    torch.npu.synchronize()
    # 全链路档：CPU 侧用相同输入复现 ckv/krope 后量化
    ckv_cpu, krope_cpu = prolog_ckv_krope_cpu(
        token_x.cpu(), w_dkv.cpu(), gamma_ckv.cpu(),
        eps=float(p.get("rmsnorm_epsilon_ckv", 1e-5)),
    )
    ref_data = dict(data)
    ref_data["ckv_bf16"] = ckv_cpu
    ref_data["krope_bf16"] = krope_cpu
    golden_cache, _ = prolog_quant_golden(ref_data)
    return cache.cpu().numpy(), golden_cache