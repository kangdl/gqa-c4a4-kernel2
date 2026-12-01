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
"""L1 prolog 用例矩阵（测试方案 §7.2）。

T ∈ {1,7,128,512,2048}；cache_mode=PA_BSND（首期）；block_size=128；
ckv 数据 ∈ {normal,uniform,zero,denormal,clip,nan_inf,midpoint}；
cacheIndex ∈ {seq,shuffle}；stage ∈ {inject（逐bit门限，设备侧走UT）, fullchain（宽松档）}。
既有模式对照（kv_cache_quant_mode=0/1/3）由 L6 仓内原框架回归，此处仅占位标记。
"""
TOKENS = [1, 7, 128, 512, 2048]
DATA_KINDS = ["normal", "uniform", "zero", "denormal", "clip", "nan_inf", "midpoint"]


def build_paramset(scope="small", strategy=None, seed=0):
    cases = []
    for T in TOKENS:
        for kind in DATA_KINDS:
            for idx_kind in ("seq", "shuffle"):
                cases.append({
                    "name": f"Prolog_C4_MXFP4_T{T}_{kind}_{idx_kind}_PA_BSND_bs128_{len(cases):04d}",
                    "T": T, "data_kind": kind, "index_kind": idx_kind,
                    "cache_mode": "PA_BSND", "block_size": 128,
                    "stage": "inject", "seed": seed, "N_q": 16,
                })
    # 全链路宽松档（含 matmul/RmsNorm，允许 bf16 末位差）
    for T in (128, 512):
        for kind in ("normal", "uniform"):
            cases.append({
                "name": f"Prolog_C4_FULLCHAIN_T{T}_{kind}_PA_BSND_bs128_{len(cases):04d}",
                "T": T, "data_kind": kind, "index_kind": "seq",
                "cache_mode": "PA_BSND", "block_size": 128,
                "stage": "fullchain", "seed": seed, "N_q": 16,
            })
    if scope == "full":
        return cases
    # small 子集（≥10 例）：每类数据 × T 边界 + 乱序 + 全链路
    return [c for c in cases
            if (c["T"] in (1, 128, 2048) and c["index_kind"] == "seq")
            or (c["T"] == 7 and c["data_kind"] in ("normal", "midpoint"))
            or c["stage"] == "fullchain"]