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
"""L4 诊断指标（移植 QFA qfa_mxfp4_test/common/reference_metrics.py，仅报告不放行）。

cosine / relative_L2 / RMSE / max_abs / mean_abs；fp64 参考与 BF16 基线共用。
"""
import json
import os

import torch


def tensor_gap(actual, reference):
    """actual vs reference 的 fp64 差异统计；+inf（空行）位置必须一致。"""
    a, b = actual.double(), reference.double()
    if a.shape != b.shape or not torch.equal(torch.isposinf(a), torch.isposinf(b)):
        raise AssertionError("FP64 输出 shape 或空行(+inf)位置不一致")
    finite = torch.isfinite(b)
    if not torch.isfinite(a[finite]).all():
        raise AssertionError("参考有限位置出现非有限结果")
    a, b = a[finite].reshape(-1), b[finite].reshape(-1)
    if not a.numel():
        return dict(elements=0, max_abs=0.0, mean_abs=0.0, rmse=0.0, relative_l2=0.0, cosine=1.0)
    diff = a - b
    norm_a = torch.linalg.vector_norm(a)
    norm_b = torch.linalg.vector_norm(b)
    cosine = float(torch.dot(a, b) / (norm_a * norm_b)) if norm_a > 0 and norm_b > 0 else float(norm_a == norm_b)
    return dict(
        elements=int(a.numel()),
        max_abs=float(diff.abs().max()),
        mean_abs=float(diff.abs().mean()),
        rmse=float(diff.square().mean().sqrt()),
        relative_l2=float(torch.linalg.vector_norm(diff) / norm_b.clamp_min(1e-30)),
        cosine=cosine,
    )


def reference_gap(actual, reference):
    """actual/reference 均为 (attn_out, lse) 二元组。"""
    return dict(attention=tensor_gap(actual[0], reference[0]), lse=tensor_gap(actual[1], reference[1]))


def write_report(path, report):
    """诊断/比对报告落盘 JSON（tests/reports/，git ignore）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)