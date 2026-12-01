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
"""L3 链路用例（测试方案 §7.3，策略 B：真实分布 → 量化 → 反量化 → 分段 attention）。

CPU 侧量化走 mxfp4_primitives（与 prolog 设备量化逐位对齐，T0 已标定）；
设备侧 prolog(quant_mode=4)→FIA(quant_mode=2) 真实链路在 NPU 环境由
test_qfmla_a16c4 的策略 B 用例覆盖 FIA 段，prolog 段逐 bit 由 L1 保证。
每用例同时输出 L4 诊断指标（vs 量化前 BF16 基线，见 test_runner）。
"""
pc = _c4load("paramset_common")


def build_paramset(scope="small", strategy=None, seed=0):
    st = strategy or "B"
    cases = []
    # decode：B{1,4,16} × N{16,64,128} × KV{1024,4096,32771}
    for B in (1, 4, 16):
        for N in (16, 64, 128):
            for kv in (1024, 4096, 32771):
                if kv == 32771 and B > 4:
                    continue
                cases.append({"B": B, "N_q": N, "max_seqlen_q": 1, "max_seqlen_kv": kv,
                              "return_softmax_lse": True, "strategy": st, "seed": seed})
    # MTP：Q=4/8 × KV{32771,65536} × B{1,4}
    for sq in (4, 8):
        for kv in (32771, 65536):
            for B in (1, 4):
                cases.append({"B": B, "N_q": 64, "max_seqlen_q": sq, "max_seqlen_kv": kv,
                              "return_softmax_lse": True, "strategy": st, "seed": seed})
    # 混合 batch 不等长 + causal + LSE
    cases.append({"B": 4, "N_q": 64, "seqused_q": [1, 4, 8, 2],
                  "q_store_lens": [1, 4, 8, 4], "cache_seqlens": [129, 1024, 4096, 3],
                  "mask_mode": 3, "return_softmax_lse": True, "strategy": st, "seed": seed})
    full = [pc.normalize(p, i) for i, p in enumerate(cases)]
    if scope == "full":
        return full
    return [c for c in full if c["B"] == 1 and c["N_q"] == 64] + full[-1:]