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
"""双指标比对（移植 QFMLA result_compare_method.py，复制改造不修改原件）。

门限（测试方案 §6.1）：
  attn_out BF16: isclose rtol=2^-7 / atol=1e-4，达标率 ≥99.5%，max EB < 10；
  softmax_lse FP32: rtol=0.005 / atol=2.5e-5，达标率 ≥99.5%，max EB < 2000。
  EB = |a-b| / (max(|a|,|b|, 2^-14/0.005) + 1e-10)

附加硬校验：shape/dtype、有限性（与 golden 有限位置一致）、LSE +inf 位置逐一相等、
TND padding 行 O=0 / LSE=+inf。
"""
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

_EPS = 1e-10
_BF16_RTOL = 0.0078125   # 2^-7
_BF16_ATOL = 1e-4
_FP32_RTOL = 0.005
_FP32_ATOL = 2.5e-5
_PCT_THD = 99.5
_EB_BF16 = 10.0
_EB_FP32 = 2000.0


def check_result(expect, actual):
    """返回 (status, fulfill_percent, max_eb)。dtype 决定容差与 EB 上限。"""
    real = actual.detach().cpu().reshape(-1)
    ref = expect.detach().cpu().reshape(-1)
    if real.numel() != ref.numel():
        logger.error("[Compare] 元素数不一致: npu=%d golden=%d", real.numel(), ref.numel())
        return "Failed", 0.0, float("inf")
    if real.numel() == 0:
        return "Pass", 100.0, 0.0
    if actual.dtype == torch.bfloat16:
        rtol, atol, eb_max = _BF16_RTOL, _BF16_ATOL, _EB_BF16
    else:
        rtol, atol, eb_max = _FP32_RTOL, _FP32_ATOL, _EB_FP32
    real_f, ref_f = real.float(), ref.float()
    close = torch.isclose(real_f, ref_f, rtol=rtol, atol=atol, equal_nan=True)
    err_idx = torch.nonzero(~close, as_tuple=False).flatten()
    diff_abs = (ref_f - real_f).abs()
    denom = torch.maximum(real_f.abs(), ref_f.abs()).clamp_min((1.0 / (1 << 14)) / 0.005) + _EPS
    err_diff = (diff_abs / denom)[err_idx]
    err_diff = torch.where(torch.isnan(err_diff) | torch.isinf(err_diff),
                           torch.tensor(float("inf")), err_diff)
    pct = 100.0 * (real.numel() - err_idx.numel()) / real.numel()
    max_eb = float(err_diff.max()) if err_diff.numel() else 0.0
    status = "Pass" if pct >= _PCT_THD and max_eb < eb_max else "Failed"
    logger.info("[Compare] dtype=%s n=%d bad=%d pass=%.6f%% max_EB=%g (thd<%g) -> %s",
                actual.dtype, real.numel(), err_idx.numel(), pct, max_eb, eb_max, status)
    if status == "Failed":
        for i in err_idx[:10].tolist():
            logger.info("  err[%d]: golden=%.7g npu=%.7g absdiff=%.7g",
                        i, float(ref_f[i]), float(real_f[i]), float(diff_abs[i]))
    return status, pct, max_eb


def hard_check_outputs(npu_out, npu_lse, golden_out, golden_lse, p):
    """附加硬校验，返回失败原因列表（空列表=通过）。"""
    errs = []
    T, N = int(npu_out.shape[0]), int(npu_out.shape[1])
    if tuple(npu_out.shape) != (T, N, 512) or npu_out.dtype != torch.bfloat16:
        errs.append(f"attn_out shape/dtype 违约: {tuple(npu_out.shape)} {npu_out.dtype}")
    if tuple(golden_out.shape) != tuple(npu_out.shape):
        errs.append(f"attn_out shape 与 golden 不一致: {tuple(golden_out.shape)}")
    # 有限性：golden 有限位置 npu 必须有限；NaN 位置必须与 golden 一致（NaN 块注入用例）
    g_fin = torch.isfinite(golden_out.float())
    if not torch.isfinite(npu_out.float())[g_fin].all():
        errs.append("attn_out 在 golden 有限位置出现 NaN/Inf")
    if not torch.equal(torch.isnan(npu_out.float()), torch.isnan(golden_out.float())):
        errs.append("attn_out NaN 位置与 golden 不一致")
    if npu_lse is not None and bool(p.get("return_softmax_lse", True)):
        if tuple(npu_lse.shape) != (N, T) or npu_lse.dtype != torch.float32:
            errs.append(f"lse shape/dtype 违约: {tuple(npu_lse.shape)} {npu_lse.dtype}")
        else:
            if torch.isnan(npu_lse).any():
                errs.append("lse 含 NaN")
            if (npu_lse == float("-inf")).any():
                errs.append("lse 含 -inf")
            # +inf（空行/全掩码行）位置与 golden 逐一相等
            if not torch.equal(torch.isposinf(npu_lse), torch.isposinf(golden_lse)):
                errs.append("lse +inf 位置与 golden 不一致")
    # TND padding 行：O=0 / LSE=+inf
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    valid = [int(s) for s in p["seqused_q"]]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    for b, (st, va) in enumerate(zip(store, valid)):
        if st > va:
            pad = slice(int(cu[b]) + va, int(cu[b]) + st)
            if npu_out[pad].float().abs().sum() != 0:
                errs.append(f"batch{b} padding 行 attn_out 非 0")
            if npu_lse is not None and not torch.isposinf(npu_lse[:, pad]).all():
                errs.append(f"batch{b} padding 行 lse 非 +inf")
    return errs


def bitexact_equal(a, b):
    """L1 逐 bit 比对（numpy uint8）。"""
    return np.array_equal(np.asarray(a), np.asarray(b))