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
"""MXFP4(E2M1 + E8M0) 量化/反量化/打包原语（numpy 实现，ml_dtypes 可选加速路径）。

移植来源（复制改造，不就地修改仓内原件）：
  - attention/indexer_quant_cache/tests/assets/golden.py:267-306 `_encode_mxfp4_row`
    （BF16 共享指数逐位语义：element-first 指数字段 max → e8m0=max(E-2,0) →
      inv=2^(127-e8m0) → BF16 域乘（2 的幂，精确）→ CAST_RINT E2M1 饱和 ±6）
  - attention/quant_flash_attn/tests/pytest/qfa_mxfp4_test/common/quant_flash_attn_golden.py:23-45
    （unpack_fp4 / E2M1 LUT / E8M0 解码）

特殊块约定（与 indexer_quant_cache_mx_fp4_base.h vfComputeScaleMXFP4 一致）：
  - 块内含 NaN/Inf（BF16 指数字段 0xFF）：e8m0=0xFF，整块码字强制 +0(0x0)；
  - 全零/denormal 块（指数字段全 0）：e8m0=0，inv=0 → 码字 ±0（保留符号位）；
  - 归一化后 |y|>6：饱和到 ±6（E2M1 无 Inf/NaN 编码）。

无 ml_dtypes 时使用纯 numpy LUT 回退实现 RNE+饱和，与 ml_dtypes 路径逐位一致
（由 tests/selftest_primitives.py 对拍保证）。

本模块只依赖 numpy，可在无 torch/NPU 环境运行（gen/cpu/compare 阶段的量化部分）。
"""
import numpy as np

# ---------------- 常量 ----------------
MX_FP4_BLOCK = 32          # 每 32 通道共享一个 E8M0 scale
E8M0_BIAS = 127
F4_EMAX_EXP = 2            # E2M1 f4Emax_exp=2（6.0 = 1.5×2^2）
BF16_EXP_INF_NAN = 0xFF    # BF16 指数字段 0xFF → Inf/NaN
FP8_E8M0_NAN_VAL = 0xFF    # e8m0 NaN 码

# E2M1 码值 0..7 → +{0,.5,1,1.5,2,3,4,6}；8..15 → 负值（bit3 为符号）
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# 相邻格点的中点（RNE 边界）：0.25/0.75/1.25/1.75/2.5/3.5/5.0
_E2M1_BOUNDARIES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

# ml_dtypes 可选：有则用其 bfloat16/float4_e2m1fn cast；无则纯 numpy 位操作回退
try:
    import ml_dtypes as _ml_dtypes
    _BF16_DT = _ml_dtypes.bfloat16
    _FP4_DT = getattr(_ml_dtypes, "float4_e2m1fn", None)
except ImportError:
    _ml_dtypes = None
    _BF16_DT = None
    _FP4_DT = None

HAS_ML_DTYPES = _FP4_DT is not None


# ---------------- BF16 位级工具 ----------------
def bf16_round(x):
    """float32 → BF16(RNE) → float32。返回值域精确落在 BF16 格点上。

    回退路径用经典位操作 RNE：bits + 0x7FFF + lsb 后截断低 16 位；NaN 保持 NaN。
    """
    x = np.asarray(x, dtype=np.float32)
    if _BF16_DT is not None:
        return x.astype(_BF16_DT).astype(np.float32)
    bits = x.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    return np.where(is_nan, np.float32(np.nan), out)


def bf16_bits(x):
    """float32（先 RNE 到 BF16）→ BF16 位模式 uint16。"""
    x = np.asarray(x, dtype=np.float32)
    if _BF16_DT is not None:
        return x.astype(_BF16_DT).view(np.uint16)
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def bits_to_bf16_f32(bits):
    """BF16 位模式 uint16 → float32（精确，无舍入）。"""
    bits = np.asarray(bits, dtype=np.uint16)
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


# ---------------- E2M1 cast（纯 numpy 回退） ----------------
def _cast_e2m1_rne_sat(y):
    """float32 → E2M1 码字（RNE + 饱和 ±6），与 ml_dtypes.float4_e2m1fn cast 逐位一致。

    - 格点中点恰好相等时取偶数码（RNE）：0.25→0, 0.75→2, 1.25→2, 1.75→4,
      2.5→4, 3.5→6, 5.0→6；
    - |y|>6 饱和到码 7（±6）；
    - ±0 保留符号位（-0 → 0x8）；
    - NaN → +0（设备 CAST_RINT 语义；ml_dtypes 原生给 -0，由 NaN 块强制归零覆盖）。
    """
    y = np.asarray(y, dtype=np.float32)
    a = np.abs(y)
    code = np.searchsorted(_E2M1_BOUNDARIES, a, side="left").astype(np.uint8)
    # 恰好落在中点：RNE 取偶数码（边界 j 两侧码为 j / j+1，取其中偶数）
    for j, bnd in enumerate(_E2M1_BOUNDARIES):
        tie = a == bnd
        if tie.any():
            code[tie] = np.uint8(j + (j & 1))
    nibble = code | (np.signbit(y).astype(np.uint8) << np.uint8(3))
    nibble[np.isnan(y)] = 0
    return nibble


# ---------------- 量化 ----------------
def quantize_mxfp4_block32(x, block_size=MX_FP4_BLOCK, use_ml_dtypes=None):
    """BF16 共享指数 MXFP4 量化（逐位对齐 indexer `_encode_mxfp4_row`）。

    参数:
      x: float32 数组 (..., D)，D 为 block_size 整倍数；输入先 RNE 到 BF16。
      use_ml_dtypes: None=自动（有 ml_dtypes 则用）；False=强制纯 numpy 回退。
    返回:
      nibble: uint8 (..., D)，每元素低 4bit 为 E2M1 码字；
      e8m0:   uint8 (..., D//block_size)，共享指数（bias=127）。
    """
    x = np.asarray(x, dtype=np.float32)
    d = x.shape[-1]
    if d % block_size != 0:
        raise ValueError(f"最后一维 {d} 必须是 block_size={block_size} 的整倍数")
    lead = x.shape[:-1]
    n_scale = d // block_size
    use_ml = HAS_ML_DTYPES if use_ml_dtypes is None else bool(use_ml_dtypes)
    if use_ml and not HAS_ML_DTYPES:
        raise RuntimeError("use_ml_dtypes=True 但 ml_dtypes 不可用")

    # 1. BF16 域（与 indexer y_bf16 = x.astype(BF16) 对齐）
    y_bf16 = bf16_round(x)
    bits = bf16_bits(y_bf16)
    # 2. element-first 指数字段 max（不是 log2(max|x|) 浮点近似）
    e_field = ((bits >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    e_block = e_field.reshape(-1, n_scale, block_size).max(axis=-1)
    # 3. e8m0 = max(E_block - 2, 0)
    e8m0 = np.maximum(e_block - F4_EMAX_EXP, 0).astype(np.uint8)
    # 4. inv = 2^(127 - e8m0)，精确 2 的幂
    inv = np.exp2(np.float32(127.0) - e8m0.astype(np.float32))
    # 5. 特殊块修正：NaN/Inf 块 e8m0=0xFF + inv=NaN；全零/denormal 块 inv=0
    is_zero = e_block == 0
    is_inf_nan = e_block == BF16_EXP_INF_NAN
    e8m0 = np.where(is_inf_nan, np.uint8(FP8_E8M0_NAN_VAL), e8m0)
    inv = np.where(is_zero, np.float32(0.0), inv)
    inv = np.where(is_inf_nan, np.float32(np.nan), inv)
    # 6. BF16 域乘（2 的幂 → 精确；NaN 块传播 NaN）
    y = y_bf16.reshape(-1, n_scale, block_size) * inv[..., None]
    y_scaled = bf16_round(y)
    # 7. CAST_RINT E2M1（RNE + 饱和 ±6）
    if use_ml:
        nibble = y_scaled.astype(_BF16_DT).astype(np.float32).astype(_FP4_DT).view(np.uint8)
        nibble = nibble.reshape(-1, n_scale, block_size)
    else:
        nibble = _cast_e2m1_rne_sat(y_scaled)
    # 8. NaN/Inf 块整块码字强制 +0（设备 CAST_RINT NaN→+0 约定）
    nibble[is_inf_nan] = 0
    return nibble.reshape(*lead, d), e8m0.reshape(*lead, n_scale)


# ---------------- 反量化 ----------------
def dequantize_mxfp4(nibble, e8m0, block_size=MX_FP4_BLOCK):
    """E2M1_LUT[nibble&7] × sign × 2^(e8m0-127)，repeat_interleave(block_size)。

    返回值域精确落在 BF16 格点（E2M1 最多 1 位尾数 × 2 的幂 → BF16 精确）。
    e8m0=0xFF（NaN/Inf 块）→ scale 取 0 → 输出 0：量化器已将该块码字强制 +0，
    FIA kernel dequant 对 0xFF 显式置 scale=0（避免 0×Inf=NaN），与 QFA 生态
    反量化结果（0×2^128=0）一致。
    注意：e8m0=0 且码字非 0 的组合仅可能来自随机码点注入（真实量化器不产生），
    kernel 侧为 BF16 subnormal(2^-127) 乘法，设备行为需标定；常规用例不覆盖。
    """
    nibble = np.asarray(nibble, dtype=np.uint8)
    e8m0 = np.asarray(e8m0, dtype=np.uint8)
    if nibble.shape[-1] != e8m0.shape[-1] * block_size:
        raise ValueError("nibble 与 e8m0 形状不匹配")
    mag = E2M1_LEVELS[(nibble & np.uint8(7)).astype(np.intp)]
    val = np.where((nibble & np.uint8(8)) != 0, -mag, mag)
    # 2^(e8m0-127)；0xFF 先钳制避免 exp2 溢出告警，再置 0（kernel dequant 语义）
    e_f = np.minimum(e8m0.astype(np.float32), np.float32(254.0))
    scale = np.exp2(e_f - np.float32(127.0))
    scale = np.where(e8m0 == FP8_E8M0_NAN_VAL, np.float32(0.0), scale)
    out = val.reshape(*e8m0.shape, block_size) * scale[..., None]
    return out.reshape(nibble.shape).astype(np.float32)


# ---------------- 打包/解包 ----------------
def pack_fp4(nibble):
    """低 nibble 为第 0 个元素、高 nibble 为第 1 个元素（与 QFA/indexer 一致）。"""
    nibble = np.asarray(nibble, dtype=np.uint8)
    if nibble.shape[-1] % 2 != 0:
        raise ValueError("nibble 最后一维必须为偶数")
    return (nibble[..., 0::2] | (nibble[..., 1::2] << np.uint8(4))).astype(np.uint8)


def unpack_fp4(payload):
    """uint8 打包字节 → nibble（低 4bit 在前）。"""
    payload = np.asarray(payload, dtype=np.uint8)
    return np.stack((payload & np.uint8(15), payload >> np.uint8(4)), axis=-1).reshape(
        payload.shape[:-1] + (payload.shape[-1] * 2,)
    )


def quantize_pack_row(x, block_size=MX_FP4_BLOCK, use_ml_dtypes=None):
    """便捷入口：(..., D) BF16 值 → (fp4 打包字节 (..., D/2), e8m0 (..., D/block))。"""
    nibble, e8m0 = quantize_mxfp4_block32(x, block_size, use_ml_dtypes)
    return pack_fp4(nibble), e8m0