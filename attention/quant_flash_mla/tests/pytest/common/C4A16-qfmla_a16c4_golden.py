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
"""MLA A16C4 (quant_mode=2) FIA golden：global 整行 + sectioned 分段两档。

改造自 attention/quant_flash_mla/tests/pytest/common/qfmla_golden.py
（_fp8_fullquant_mla_golden_sectioned / get_qfmla_section_info / generate_data，
复制改造，不就地修改仓内原件）。

与 FP8 版的关键差异（测试方案 §4.3 / 开发说明书 §7.3）：
  - Q BF16 直通，q_descale/k_descale=None，S=Q@K^T 后仅乘 softmax_scale；
  - KV 从 COMBINE 400B 行反量化（E2M1_LUT×2^(e8m0-127)，BF16 精确）；
  - P = bf16(exp(S-max))（RNE，无 448/FP8 量化）；acc/sum fp32；
  - O = bf16(acc/sum)；LSE = m + ln(sum)（fp32）；空行 O=0 / LSE=+inf；
  - 分段由真实 metadata 算子解码（SInner=128, M=64），FD 段间合并保留整数指数差
    （直接 exp(m_old-m_new)，不做 exp2/log2 往返）；
  - NPU/metadata 不可用时降级 global 整行 golden 并告警。

NPU 依赖（torch_npu / cann_ops_transformer）全部延迟导入，CPU 阶段可离线运行。
"""
import logging
import math

import numpy as np
import torch

cl = _c4load("combine_layout")
mxfp4 = _c4load("mxfp4_primitives")

logger = logging.getLogger(__name__)

# ---------------- 契约常量 ----------------
D = 576
D_V = 512
N_KV = 1
QUANT_MODE = 2                 # MLA_A16C4_MXFP4_PERBLOCK32
BLOCK_SIZE = 128
M_BASE_DEFAULT = 64            # kernel Q_BLOCK
S2_BASE_DEFAULT = 128          # kernel SInner
LAYOUT_KV = "PA_COMBINE_C4"
EPSILON = 1e-20
MIN_VALUE = -3.402823466e38

# 独立种子（沿用 QFMLA 约定 + QFA 致敬种子）
SEED_Q = 54
SEED_K = 3
SEED_BLOCK_TABLE = 1234
SEED_FP4 = 421


def get_softmax_scale(p):
    s = p.get("softmax_scale")
    return float(s) if s is not None else 1.0 / math.sqrt(D)


# ---------------- NPU 延迟导入 ----------------
def _import_npu_ops():
    """返回 (quant_flash_mla, quant_flash_mla_metadata)，不可用返回 (None, None)。"""
    try:
        import torch_npu  # noqa: F401  pylint: disable=unused-import
    except ImportError:
        return None, None
    try:
        from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata
        return quant_flash_mla, quant_flash_mla_metadata
    except ImportError:
        try:
            from cann_ops_transformer_qfmla.ops.attention.quant_flash_mla import (
                quant_flash_mla, quant_flash_mla_metadata,
            )
            return quant_flash_mla, quant_flash_mla_metadata
        except ImportError:
            return None, None


def npu_available():
    try:
        import torch_npu  # noqa: F401
        return bool(torch.npu.is_available())
    except Exception:  # pylint: disable=broad-except
        return False


# ---------------- 数据生成（策略 A/B，独立 Generator） ----------------
def _gen_bf16_amp(gen, shape, amp_shape, lo, hi):
    """base×per-token 幅度结构（沿用 QFMLA generate_data 模式），输出 BF16。"""
    amp_hi = max(abs(lo), abs(hi))
    amp_lo = max(amp_hi * 0.01, 1e-8)
    log_amps = torch.empty(amp_shape, dtype=torch.float32).uniform_(
        math.log10(amp_lo), math.log10(amp_hi), generator=gen
    )
    token_amps = torch.pow(10.0, log_amps)
    base = torch.empty(shape, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)
    raw = base * token_amps
    normed = (raw + amp_hi) / (2.0 * amp_hi)
    return (lo + normed * (hi - lo)).to(torch.bfloat16)


def _inject_special(ckv_bf16, kind):
    """L5 特殊数值块注入：改写每 batch 第 0 个 token 的前若干 32 通道块。"""
    x = ckv_bf16.float().numpy().copy()
    rng = np.random.default_rng(7)
    for b in range(x.shape[0]):
        if x.shape[1] == 0:
            continue
        row = x[b, 0]
        if kind == "zero":
            row[:64] = 0.0
            row[32:64] = -0.0
        elif kind == "denormal":
            bits = rng.integers(1, 0x80, size=64, dtype=np.uint16)
            row[:64] = mxfp4.bits_to_bf16_f32(bits)
        elif kind == "clip":
            row[:32] = mxfp4.bf16_round(rng.uniform(6.1, 7.9, size=32).astype(np.float32))
            row[0] = 7.5
        elif kind == "midpoint":
            ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
            row[:32] = np.resize(ties, 32)
            row[32:64] = -np.resize(ties, 32)
        elif kind == "nan_inf":
            row[0] = np.nan
            row[1] = np.inf
            row[32] = -np.inf
        else:
            raise ValueError(f"未知特殊块类型: {kind}")
        x[b, 0] = row
    return torch.from_numpy(x).to(torch.bfloat16)


def generate_data(p):
    """生成 A16C4 输入（CPU torch 张量，NPU 阶段再搬运）。

    策略 A：ckv payload randint(0,256) 全码点覆盖 + e8m0 randint(122,128) +
            krope/Q uniform(-1,1) BF16；
    策略 B：Q/ckv/krope base×幅度真实分布 BF16 → quantize_mxfp4_block32。
    分页：block_table 随机 shuffle + 额外 3 个毒化页 + 页尾 0xFF 毒化。
    """
    seed = int(p.get("seed", 0))
    gen_q = torch.Generator().manual_seed(seed + SEED_Q)
    gen_k = torch.Generator().manual_seed(seed + SEED_K)
    gen_fp4 = torch.Generator().manual_seed(seed + SEED_FP4)
    B, N = int(p["B"]), int(p["N_q"])
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store_lens = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    T = sum(store_lens)
    S_max = max(seqlens) if seqlens and max(seqlens) > 0 else 1
    bs = int(p.get("block_size", BLOCK_SIZE))
    strategy = p.get("strategy", "A")
    special = p.get("special")

    # Q：BF16 (T, N, 576) TND
    if strategy == "A":
        q = torch.empty((T, N, D), dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen_q).to(torch.bfloat16)
    else:
        q = _gen_bf16_amp(gen_q, (T, N, D), (T, N, 1), -1.0, 1.0)

    ckv_bf16 = krope_bf16 = None
    if strategy == "A" and special is None:
        ckv_fp4 = torch.randint(0, 256, (B, S_max, cl.CKV_BYTES), dtype=torch.uint8, generator=gen_fp4).numpy()
        e8m0 = torch.randint(122, 129, (B, S_max, cl.SCALE_BYTES), dtype=torch.uint8, generator=gen_fp4).numpy()
        krope = torch.empty((B, S_max, cl.KROPE_DIM), dtype=torch.float32).uniform_(
            -1.0, 1.0, generator=gen_k).to(torch.bfloat16)
        krope_np = krope.float().numpy()
    else:
        # 策略 B（或特殊块注入）：真实分布 BF16 → 量化
        ckv = _gen_bf16_amp(gen_k, (B, S_max, cl.CKV_DIM), (B, S_max, 1), -5.0, 5.0)
        krope = _gen_bf16_amp(gen_k, (B, S_max, cl.KROPE_DIM), (B, S_max, 1), -1.0, 1.0)
        if special is not None:
            ckv = _inject_special(ckv, special)
        ckv_bf16, krope_bf16 = ckv, krope
        ckv_fp4, e8m0 = mxfp4.quantize_pack_row(ckv.float().numpy())
        krope_np = krope.float().numpy()

    # 分页：默认额外 3 个毒化页
    logical_blocks = sum(math.ceil(s / bs) for s in seqlens)
    num_blocks = int(p.get("num_blocks", 0)) or (logical_blocks + 3)
    bt = cl.create_block_table(seqlens, bs, seed=seed + SEED_BLOCK_TABLE, num_blocks=num_blocks)
    cache = cl.build_combine_cache_from_payload(ckv_fp4, krope_np, e8m0, seqlens, bt, bs, num_blocks)

    cu_q = np.concatenate([[0], np.cumsum(store_lens)]).astype(np.int32)
    valid = [int(s) for s in p["seqused_q"]]
    has_padding = any(a != b for a, b in zip(store_lens, valid))
    data = {
        "q": q.contiguous(),
        "k_cache": torch.from_numpy(np.ascontiguousarray(cache)),
        "block_table": torch.from_numpy(bt),
        "cache_seqlens": torch.tensor(seqlens, dtype=torch.int32),
        "cu_seqlens_q": torch.from_numpy(cu_q),
        "seqused_q": torch.tensor(valid, dtype=torch.int32) if has_padding else None,
        "params": dict(p),
    }
    if ckv_bf16 is not None:
        # 策略 B 保留量化前 BF16 原始数据，供 L4 诊断基线
        data["ckv_bf16"] = ckv_bf16
        data["krope_bf16"] = krope_bf16
    return data


# ---------------- 输入解码 ----------------
def decode_inputs(data, p):
    """COMBINE cache → 每 batch K (len_b, 576) BF16（ckv 反量化精确 + krope 直通）。"""
    cache = data["k_cache"].numpy()
    bt = data["block_table"].numpy()
    seqlens = data["cache_seqlens"].tolist()
    bs = int(p.get("block_size", BLOCK_SIZE))
    kv_list = []
    for ckv_hat, krope in cl.gather_kv(cache, bt, seqlens, bs):
        k = np.concatenate([ckv_hat, krope], axis=-1)
        kv_list.append(torch.from_numpy(np.ascontiguousarray(k)).to(torch.bfloat16))
    return kv_list


# ---------------- metadata 分段解码（移植 QFMLA） ----------------
_SECTION_CACHE = {}


def get_section_info(p):
    """调用真实 metadata 算子解码 (m_base, s2_base, segments)；失败降级 None（global）。"""
    key = (tuple(int(s) for s in p["seqused_q"]), tuple(int(s) for s in p["cache_seqlens"]),
           int(p["N_q"]), int(p.get("mask_mode", 0)), tuple(int(s) for s in p.get("q_store_lens", p["seqused_q"])))
    if key in _SECTION_CACHE:
        return _SECTION_CACHE[key]
    info = _build_section_info(p)
    _SECTION_CACHE[key] = info
    return info


def _build_section_info(p):
    _, meta_op = _import_npu_ops()
    if meta_op is None or not npu_available():
        logger.warning("[Section] metadata 算子/NPU 不可用, golden 降级为 global 整行语义")
        return None
    try:
        device_id = int(p.get("device_id", 0))
        torch.npu.set_device(device_id)
        seqlens = [int(s) for s in p["cache_seqlens"]]
        valid = [int(s) for s in p["seqused_q"]]
        store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
        cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int32)
        meta = meta_op(
            cache_seqlens=torch.tensor(seqlens, dtype=torch.int32, device="npu"),
            num_heads_q=int(p["N_q"]),
            num_heads_kv=N_KV,
            quant_mode=QUANT_MODE,
            cu_seqlens_q=torch.from_numpy(cu).to("npu"),
            seqused_q=torch.tensor(valid, dtype=torch.int32, device="npu"),
            max_seqlen_q=max(store),
            max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            head_dim_qk=D,
            head_dim_v=D_V,
            mask_mode=int(p.get("mask_mode", 0)),
            layout_q="TND",
        )
        torch.npu.synchronize()
        return _decode_sections(meta.contiguous().cpu().view(-1).tolist(), valid, seqlens, int(p["N_q"]))
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("[Section] metadata 调用/解码失败(%s), golden 降级为 global 整行语义", exc)
        return None


def _decode_sections(meta_flat, seqused_q, cache_seqlens, n_q):
    """解码 metadata: header[16] + FA区[section][aicNum][16]（N_kv=1, TND S1G 序）。"""
    META_SIZE = HEAD_SIZE = 16
    section_num = int(meta_flat[0])
    m_base = int(meta_flat[2])
    s2_base = int(meta_flat[3])
    aic_core_num = int(meta_flat[4])
    if section_num <= 0 or m_base <= 0 or s2_base <= 0:
        raise ValueError(f"invalid metadata header: section={section_num}, mBase={m_base}, s2Base={s2_base}")
    batch = len(cache_seqlens)
    group = n_q // N_KV
    m_blocks = [(int(seqused_q[b]) * group + m_base - 1) // m_base for b in range(batch)]
    s2_blocks = [(int(cache_seqlens[b]) + s2_base - 1) // s2_base for b in range(batch)]
    segments = [[[] for _ in range(m_blocks[b])] for b in range(batch)]
    for sec in range(section_num):
        for core in range(aic_core_num):
            base_idx = HEAD_SIZE + (sec * aic_core_num + core) * META_SIZE
            bn_s, m_s, s2_s, bn_e, m_e, s2_e = (int(v) for v in meta_flat[base_idx:base_idx + 6])
            if bn_s == bn_e and m_s == m_e and s2_s == s2_e:
                continue
            bn, mi, s2 = bn_s, m_s, s2_s
            steps = 0
            while (bn, mi, s2) != (bn_e, m_e, s2_e):
                steps += 1
                if steps > 100000000 or bn >= batch:
                    raise ValueError("metadata chunk walk 越界")
                row_end = s2_blocks[bn]
                m_end = m_blocks[bn]
                if mi >= m_end or row_end == 0:
                    mi += 1
                    s2 = 0
                    if mi >= m_end:
                        mi = 0
                        bn += 1
                    continue
                seg_end = min(s2_e, row_end) if (bn == bn_e and mi == m_e) else row_end
                if seg_end > s2:
                    segments[bn][mi].append((s2, seg_end))
                if seg_end >= row_end:
                    mi += 1
                    s2 = 0
                    if mi >= m_end:
                        mi = 0
                        bn += 1
                else:
                    s2 = seg_end
    for bn in range(batch):
        for mi in range(m_blocks[bn]):
            cover = sum(bb - aa for aa, bb in segments[bn][mi])
            if cover != s2_blocks[bn]:
                raise ValueError(f"bn={bn} m={mi} 分段覆盖 {cover} != {s2_blocks[bn]}")
    return m_base, s2_base, segments


def _global_section_info(p):
    """global 档：每 (b, m-block) 单段覆盖全部 KV（单核 online softmax 语义）。"""
    seqlens = [int(s) for s in p["cache_seqlens"]]
    valid = [int(s) for s in p["seqused_q"]]
    group = int(p["N_q"])
    m_base, s2_base = M_BASE_DEFAULT, S2_BASE_DEFAULT
    segments = []
    for b, kv_len in enumerate(seqlens):
        m_blocks = (valid[b] * group + m_base - 1) // m_base
        s2_blocks = (kv_len + s2_base - 1) // s2_base
        seg = [(0, s2_blocks)] if s2_blocks > 0 else []
        segments.append([list(seg) for _ in range(m_blocks)])
    return m_base, s2_base, segments


# ---------------- 分段 golden（门限层） ----------------
def a16c4_golden_sectioned(q, kv_list, p, section_info):
    """按 kernel 分段调度模拟 online softmax（fp32）+ P BF16 cast + FD 合并。

    q: BF16 (T, N, 576) TND；kv_list[b]: BF16 (len_b, 576)。
    返回 (O BF16 (T,N,512), LSE fp32 (N,T))。
    """
    m_base, s2_base, segments = section_info
    B, N = int(p["B"]), int(p["N_q"])
    valid = [int(s) for s in p["seqused_q"]]
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    mask_mode = int(p.get("mask_mode", 0))
    scale = get_softmax_scale(p)
    group = N // N_KV

    T = int(q.shape[0])
    result = torch.zeros((T, N, D_V), dtype=torch.float32)
    lse = torch.full((N, T), float("inf"), dtype=torch.float32)

    for b in range(B):
        q_len, kv_len = valid[b], seqlens[b]
        if q_len == 0:
            continue
        k_bn = kv_list[b].float()
        v_bn = k_bn[:, :D_V]
        for mi, segs in enumerate(segments[b]):
            r0 = mi * m_base
            r1 = min((mi + 1) * m_base, q_len * group)
            if r1 <= r0:
                continue
            rows = torch.arange(r0, r1)
            # TND m 轴 S1G 序: row = s1*group + g（N_kv=1 → head=g）
            s1_idx = rows // group
            head_idx = rows % group
            q_sel = q[cu[b] + s1_idx, head_idx, :].float()

            o_g = torch.zeros((r1 - r0, D_V), dtype=torch.float32)
            s_g = torch.zeros((r1 - r0, 1), dtype=torch.float32)
            m_g = torch.full((r1 - r0, 1), MIN_VALUE, dtype=torch.float32)

            for blk_a, blk_b in segs:
                o = torch.zeros_like(o_g)
                s = torch.zeros_like(s_g)
                mx = torch.full_like(m_g, MIN_VALUE)
                for j in range(blk_a, blk_b):
                    lo = j * s2_base
                    kj = k_bn[lo:lo + s2_base]
                    vj = v_bn[lo:lo + s2_base]
                    n_col = kj.shape[0]
                    if n_col == 0:
                        continue
                    # bmm1: BF16×BF16 → fp32 累加（输入值域 BF16 精确）
                    sij = torch.matmul(q_sel, kj.transpose(0, 1))
                    sij = sij * scale  # 仅此一个因子（无 q/k descale）
                    cols = torch.arange(lo, lo + n_col)
                    col_mask = cols >= kv_len
                    if mask_mode == 3:
                        causal = cols[None, :] > (s1_idx[:, None] + kv_len - q_len)
                        col_mask = col_mask[None, :] | causal
                    sij = sij.masked_fill(col_mask, float("-inf"))

                    m_block, _ = torch.max(sij, dim=-1, keepdims=True)
                    mx_old = mx.clone()
                    mx_new = torch.maximum(m_block, mx)
                    upd = torch.exp(mx_old - mx_new)
                    upd = torch.where(mx_old <= MIN_VALUE, torch.zeros_like(upd), upd)
                    pij = torch.exp(sij - mx_new)
                    pij = torch.where(sij == float("-inf"), torch.zeros_like(pij), pij)
                    # softmax sum 在 fp32 exp 域累加（cast 前，与 kernel 向量域一致）
                    s_blk = torch.sum(pij, dim=-1, keepdims=True)
                    # ★ P cast BF16（RNE），替代 FP8×448；bmm2 fp32 累加
                    pij_bf16 = pij.to(torch.bfloat16).float()
                    o = o * upd + torch.matmul(pij_bf16, vj)
                    s = s * upd + s_blk
                    mx = mx_new
                # FD 段间合并：直接 exp(m_old-m_new) 保留整数指数差，无 exp2/log2 往返
                mg_new = torch.maximum(m_g, mx)
                sc_g = torch.exp(m_g - mg_new)
                sc_g = torch.where(m_g <= MIN_VALUE, torch.zeros_like(sc_g), sc_g)
                sc_s = torch.exp(mx - mg_new)
                sc_s = torch.where(mx <= MIN_VALUE, torch.zeros_like(sc_s), sc_s)
                o_g = o_g * sc_g + o * sc_s
                s_g = s_g * sc_g + s * sc_s
                m_g = mg_new

            all_masked = (m_g <= MIN_VALUE).squeeze(-1)
            denom = s_g + EPSILON
            res_rows = o_g / denom
            res_rows = torch.where(all_masked[:, None], torch.zeros_like(res_rows), res_rows)
            g_rows = cu[b] + s1_idx
            result[g_rows, head_idx, :] = res_rows
            lse_rows = torch.where(
                all_masked,
                torch.full_like(all_masked, float("inf"), dtype=torch.float32),
                (m_g + torch.log(denom)).squeeze(-1),
            )
            lse[head_idx, g_rows] = lse_rows
    return result.to(torch.bfloat16).contiguous(), lse.contiguous()


def a16c4_golden(data, p, section_info=None):
    """门限 golden 入口：section_info=None 时降级 global 整行档。"""
    kv_list = decode_inputs(data, p)
    if section_info is None:
        section_info = _global_section_info(p)
    return a16c4_golden_sectioned(data["q"], kv_list, p, section_info)


# ---------------- L4 诊断参考 ----------------
def fp64_reference(data, p):
    """fp64 普通 attention（不量化 P、不分段），仅诊断，不作放行门限。"""
    kv_list = decode_inputs(data, p)
    q = data["q"]
    B, N = int(p["B"]), int(p["N_q"])
    valid = [int(s) for s in p["seqused_q"]]
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    mask_mode = int(p.get("mask_mode", 0))
    scale = get_softmax_scale(p)
    T = int(q.shape[0])
    out = torch.zeros((T, N, D_V), dtype=torch.float64)
    lse = torch.full((N, T), float("inf"), dtype=torch.float64)
    for b in range(B):
        q_len, kv_len = valid[b], seqlens[b]
        if q_len == 0 or kv_len == 0:
            continue
        k = kv_list[b].double()
        for h in range(N):
            qs = q[cu[b]:cu[b] + q_len, h, :].double()
            sij = qs @ k.transpose(0, 1) * scale
            if mask_mode == 3:
                cols = torch.arange(kv_len)
                rows = torch.arange(q_len)
                sij = sij.masked_fill(cols[None, :] > (rows[:, None] + kv_len - q_len), float("-inf"))
            m = sij.max(dim=-1, keepdims=True).values
            fully = m.squeeze(-1) == float("-inf")
            pmat = torch.exp(sij - m)
            pmat = torch.where(torch.isinf(sij) & (sij < 0), torch.zeros_like(pmat), pmat)
            denom = pmat.sum(dim=-1, keepdims=True)
            o = (pmat @ k[:, :D_V]) / denom.clamp_min(1e-300)
            o = torch.where(fully[:, None], torch.zeros_like(o), o)
            out[cu[b]:cu[b] + q_len, h, :] = o
            lse[h, cu[b]:cu[b] + q_len] = torch.where(
                fully, torch.full_like(fully, float("inf"), dtype=torch.float64),
                (m + torch.log(denom.clamp_min(1e-300))).squeeze(-1))
    return out, lse


def bf16_baseline(data, p):
    """量化前 BF16 原始数据基线（策略 B），走 global 档同一 attention 语义。"""
    if "ckv_bf16" not in data:
        raise ValueError("bf16_baseline 需要策略 B 数据（保留量化前 ckv/krope）")
    seqlens = [int(s) for s in p["cache_seqlens"]]
    kv_list = []
    for b, length in enumerate(seqlens):
        k = torch.cat([data["ckv_bf16"][b, :length], data["krope_bf16"][b, :length]], dim=-1)
        kv_list.append(k.contiguous())
    return a16c4_golden_sectioned(data["q"], kv_list, p, _global_section_info(p))


# ---------------- NPU 调用 ----------------
def call_npu(data, p, device_id=0):
    """quant_mode=2 / layout_kv=PA_COMBINE_C4 / descale=None 的 NPU 调用。"""
    fa_op, meta_op = _import_npu_ops()
    if fa_op is None:
        raise RuntimeError("cann_ops_transformer 不可用，无法执行 NPU 阶段")
    torch.npu.set_device(int(device_id))
    dev = torch.device("npu", int(device_id))
    q = data["q"].to(dev)
    k_cache = data["k_cache"].to(dev)
    bt = data["block_table"].to(dev)
    seqlens_t = data["cache_seqlens"].to(dev)
    cu_t = data["cu_seqlens_q"].to(dev)
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    # pybind 绑定要求 seqused_q 为 Tensor；缺省时传存储长度全有效张量（语义等价于无 padding）
    sq_t = data["seqused_q"].to(dev) if data["seqused_q"] is not None else torch.tensor(
        store, dtype=torch.int32, device=dev)
    seqlens = [int(s) for s in p["cache_seqlens"]]
    metadata = None
    if meta_op is not None:
        metadata = meta_op(
            cache_seqlens=seqlens_t, num_heads_q=int(p["N_q"]), num_heads_kv=N_KV,
            quant_mode=QUANT_MODE, cu_seqlens_q=cu_t, seqused_q=sq_t,
            max_seqlen_q=max(store), max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            head_dim_qk=D, head_dim_v=D_V, mask_mode=int(p.get("mask_mode", 0)), layout_q="TND",
        )
    # mask_mode=3 须传真实 causal mask 张量（约定同原始 QFMLA：triu(ones,1) int8，1=掩码）
    mask_t = None
    if int(p.get("mask_mode", 0)) == 3:
        mask_t = torch.triu(torch.ones(2048, 2048, dtype=torch.bool), diagonal=1).to(torch.int8).to(dev)

    def _invoke():
        return fa_op(
            q, k_cache, None, None, bt, seqlens_t, QUANT_MODE,
            cu_seqlens_q=cu_t, seqused_q=sq_t, attn_mask=mask_t, metadata=metadata,
            head_dim_v=D_V, softmax_scale=get_softmax_scale(p),
            mask_mode=int(p.get("mask_mode", 0)),
            max_seqlen_q=max(store), max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            layout_q="TND", layout_kv=LAYOUT_KV, layout_out="TND",
            return_softmax_lse=bool(p.get("return_softmax_lse", True)),
        )

    if int(p.get("graph_path", 0)) == 7:
        # aclgraph 路径：warmup 后捕获整图，replay 取静态输出（沿用 QFMLA graph_path 语义）
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(2):
                _invoke()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            out, lse = _invoke()
        graph.replay()
    else:
        out, lse = _invoke()
    torch.npu.synchronize()
    return out.cpu(), lse.cpu()