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
"""COMBINE 400B 行布局组装/拆解 + PA 分页工具（numpy 实现，无 torch/NPU 依赖）。

行布局（开发说明书 §3.4，kv_cache UINT8 字节载体 (Bn, Bs, 1, 400)）：
    偏移 [0, 256)   ckv FP4 打包码字   256B（512 元素 × 0.5B）
    偏移 [256, 384) krope BF16        128B（64 元素 × 2B，小端）
    偏移 [384, 400) ckv E8M0 scale    16B（16 组 × 1B）

分页工具改造自 attention/quant_flash_mla/tests/pytest/common/qfmla_golden.py 的
create_block_table / bnsd_to_k_cache（字节载体版），不就地修改仓内原件。
毒化约定：未用页/页尾填 0xFF（FP4 码 0xF=-6、e8m0=0xFF→NaN、krope 0xFFFF=NaN BF16），
越界读取必然触发比对失败。
"""
import math

import numpy as np

mxfp4 = _c4load("mxfp4_primitives")

# ---------------- 布局常量 ----------------
CKV_DIM = 512
KROPE_DIM = 64
CKV_BYTES = 256
KROPE_BYTES = 128
SCALE_BYTES = 16
ROW_BYTES = 400
KROPE_OFFSET = 256
SCALE_OFFSET = 384
DEFAULT_BLOCK_SIZE = 128
SEED_BLOCK_TABLE = 1234


# ---------------- BF16 字节载体 ----------------
def bf16_to_bytes(x):
    """float32（BF16 值域）→ 小端字节 (..., 2*n)。"""
    bits = mxfp4.bf16_bits(x)
    return bits.view(np.uint8).reshape(bits.shape[:-1] + (bits.shape[-1] * 2,))


def bytes_to_bf16(raw):
    """小端字节 (..., 2*n) → float32（BF16 精确值）。"""
    raw = np.asarray(raw, dtype=np.uint8)
    bits = raw.reshape(raw.shape[:-1] + (raw.shape[-1] // 2, 2)).view(np.uint16)[..., 0]
    return mxfp4.bits_to_bf16_f32(bits)


# ---------------- 行组装/拆解 ----------------
def assemble_combine_rows(ckv_fp4, krope_bf16, e8m0):
    """(..., 256) FP4 字节 + (..., 64) BF16 krope + (..., 16) E8M0 → (..., 400) 行。"""
    ckv_fp4 = np.asarray(ckv_fp4, dtype=np.uint8)
    e8m0 = np.asarray(e8m0, dtype=np.uint8)
    krope_bytes = bf16_to_bytes(krope_bf16)
    if ckv_fp4.shape[-1] != CKV_BYTES or krope_bytes.shape[-1] != KROPE_BYTES or e8m0.shape[-1] != SCALE_BYTES:
        raise ValueError("COMBINE 行字段长度必须为 256/128/16 字节")
    return np.concatenate([ckv_fp4, krope_bytes, e8m0], axis=-1).astype(np.uint8)


def split_combine_rows(rows):
    """(..., 400) 行 → (ckv_fp4 (...,256), krope_bits uint16 (...,64), e8m0 (...,16))。"""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.shape[-1] != ROW_BYTES:
        raise ValueError(f"COMBINE 行长度必须为 {ROW_BYTES} 字节, got {rows.shape[-1]}")
    ckv_fp4 = rows[..., :KROPE_OFFSET]
    krope_bits = rows[..., KROPE_OFFSET:SCALE_OFFSET].reshape(
        rows.shape[:-1] + (KROPE_DIM, 2)
    ).view(np.uint16)[..., 0]
    e8m0 = rows[..., SCALE_OFFSET:ROW_BYTES]
    return ckv_fp4, krope_bits, e8m0


def decode_combine_rows(rows):
    """(..., 400) 行 → (ckv_hat float32 (...,512), krope float32 (...,64))，反量化精确。"""
    ckv_fp4, krope_bits, e8m0 = split_combine_rows(rows)
    ckv_hat = mxfp4.dequantize_mxfp4(mxfp4.unpack_fp4(ckv_fp4), e8m0)
    krope = mxfp4.bits_to_bf16_f32(krope_bits)
    return ckv_hat, krope


# ---------------- 分页工具 ----------------
def create_block_table(cache_seqlens, block_size=DEFAULT_BLOCK_SIZE, seed=SEED_BLOCK_TABLE, num_blocks=0):
    """创建 block table（移植 QFMLA create_block_table 语义）。

    num_blocks < 逻辑块数：物理块复用（随机重复）；
    num_blocks > 逻辑块数：随机打乱 + 额外未用页；
    num_blocks == 0：恰好逻辑块数，随机打乱。
    返回 int32 (B, max_blocks)，未用槽位 -1。
    """
    block_num_per_batch = [math.ceil(int(s) / block_size) for s in cache_seqlens]
    total_blocks = sum(block_num_per_batch)
    max_blocks = max(block_num_per_batch) if block_num_per_batch else 0
    rng = np.random.default_rng(seed)
    if num_blocks != 0 and num_blocks < total_blocks:
        block_idx_list = rng.integers(0, num_blocks, size=total_blocks, dtype=np.int32)
    elif num_blocks != 0 and num_blocks > total_blocks:
        block_idx_list = rng.permutation(np.arange(num_blocks, dtype=np.int32))
    else:
        block_idx_list = rng.permutation(np.arange(total_blocks, dtype=np.int32))
    block_table = np.full((len(cache_seqlens), max_blocks), -1, dtype=np.int32)
    idx = 0
    for b, cnt in enumerate(block_num_per_batch):
        block_table[b, :cnt] = block_idx_list[idx:idx + cnt]
        idx += cnt
    return block_table


def poison_cache(num_blocks, block_size=DEFAULT_BLOCK_SIZE):
    """全 0xFF 毒化 cache (Bn, Bs, 1, 400)：未用页/页尾保持毒化值。"""
    return np.full((num_blocks, block_size, 1, ROW_BYTES), 0xFF, dtype=np.uint8)


def token_slots(cache_seqlens, block_table, block_size=DEFAULT_BLOCK_SIZE):
    """每 batch 有效 token 的物理槽位列表：slot = block_id * block_size + 页内偏移。"""
    slots = []
    for b, length in enumerate(cache_seqlens):
        length = int(length)
        cnt = math.ceil(length / block_size)
        ids = [int(block_table[b, j]) for j in range(cnt)]
        slots.append([ids[t // block_size] * block_size + t % block_size for t in range(length)])
    return slots


def scatter_rows(cache, rows, slots):
    """按物理槽位写入行（原地）。rows (T, 400)，slots 长度 T。"""
    flat = cache.reshape(-1, ROW_BYTES)
    flat[np.asarray(slots, dtype=np.intp)] = rows
    return cache


def build_combine_cache_from_payload(
    ckv_fp4, krope_bf16, e8m0, cache_seqlens, block_table,
    block_size=DEFAULT_BLOCK_SIZE, num_blocks=0,
):
    """策略 A 入口：逻辑 token 的 (B, S_max, ...) payload → 毒化 + scatter 的 COMBINE cache。

    ckv_fp4 (B, S_max, 256) uint8；krope_bf16 (B, S_max, 64)；e8m0 (B, S_max, 16)。
    仅写入各 batch 前 cache_seqlens[b] 个 token，其余页/页尾保持 0xFF 毒化。
    """
    logical_blocks = sum(math.ceil(int(s) / block_size) for s in cache_seqlens)
    pool = int(num_blocks) if num_blocks else logical_blocks
    cache = poison_cache(pool, block_size)
    slots_all = token_slots(cache_seqlens, block_table, block_size)
    for b, length in enumerate(cache_seqlens):
        length = int(length)
        if length <= 0:
            continue
        rows = assemble_combine_rows(
            ckv_fp4[b, :length], krope_bf16[b, :length], e8m0[b, :length]
        )
        scatter_rows(cache, rows, slots_all[b])
    return cache


def build_combine_cache_from_bf16(
    ckv_bf16, krope_bf16, cache_seqlens, block_table,
    block_size=DEFAULT_BLOCK_SIZE, num_blocks=0, use_ml_dtypes=None,
):
    """策略 B 入口：BF16 ckv (B, S_max, 512) → quantize_mxfp4_block32 → COMBINE cache。"""
    ckv_bf16 = np.asarray(ckv_bf16, dtype=np.float32)
    payload, e8m0 = mxfp4.quantize_pack_row(ckv_bf16, use_ml_dtypes=use_ml_dtypes)
    return build_combine_cache_from_payload(
        payload, krope_bf16, e8m0, cache_seqlens, block_table, block_size, num_blocks
    )


def gather_kv_rows(cache, block_table, cache_seqlens, block_size=DEFAULT_BLOCK_SIZE):
    """按 block_table 收集各 batch 有效 token 的原始 400B 行，返回 list[(len_b, 400)]。"""
    flat = cache.reshape(-1, ROW_BYTES)
    return [flat[np.asarray(s, dtype=np.intp)].copy() if s else np.zeros((0, ROW_BYTES), np.uint8)
            for s in token_slots(cache_seqlens, block_table, block_size)]


def gather_kv(cache, block_table, cache_seqlens, block_size=DEFAULT_BLOCK_SIZE):
    """收集并反量化：返回 list[(ckv_hat (len_b,512), krope (len_b,64))]。"""
    out = []
    for rows in gather_kv_rows(cache, block_table, cache_seqlens, block_size):
        if rows.shape[0] == 0:
            out.append((np.zeros((0, CKV_DIM), np.float32), np.zeros((0, KROPE_DIM), np.float32)))
        else:
            out.append(decode_combine_rows(rows))
    return out