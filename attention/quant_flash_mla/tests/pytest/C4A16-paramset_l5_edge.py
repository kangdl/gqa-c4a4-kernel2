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
"""L5 异常与边界专项（测试方案 §7.4）。"""
pc = _c4load("paramset_common")


def build_paramset(scope="small", strategy=None, seed=0):
    st = strategy  # None → 用例自带策略
    raw = [
        # empty_kv：某 batch cache_seqlens=0 → O=0 / LSE=+inf 位置精确
        {"B": 2, "N_q": 16, "seqused_q": [1, 1], "cache_seqlens": [0, 256],
         "return_softmax_lse": True, "strategy": "A", "tag": "empty_kv"},
        # q_padding：存储 [5,2,3] 有效 [3,0,3]
        {"B": 3, "N_q": 16, "seqused_q": [3, 0, 3], "q_store_lens": [5, 2, 3],
         "cache_seqlens": [256, 256, 256], "return_softmax_lse": True, "strategy": "A", "tag": "q_padding"},
        # page_tail：KV=129/513 页尾毒化不被读取
        {"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [129],
         "return_softmax_lse": True, "strategy": "A", "tag": "page_tail_129"},
        {"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [513],
         "return_softmax_lse": True, "strategy": "A", "tag": "page_tail_513"},
        # full_mask_row：causal 下 Q>KV 的全掩码行
        {"B": 1, "N_q": 16, "seqused_q": [16], "cache_seqlens": [4], "mask_mode": 3,
         "return_softmax_lse": True, "strategy": "A", "tag": "full_mask_row"},
        # kv1：单 token 数值精确
        {"B": 1, "N_q": 128, "seqused_q": [1], "cache_seqlens": [1],
         "return_softmax_lse": True, "strategy": "A", "tag": "kv1"},
        # 毒化页：额外未用页（默认 +3）不影响输出（显式 num_blocks 复用场景）
        {"B": 2, "N_q": 16, "seqused_q": [1, 1], "cache_seqlens": [128, 128],
         "num_blocks": 8, "return_softmax_lse": True, "strategy": "A", "tag": "poison_pages"},
    ]
    # 特殊数值块专项（策略 B：真实 BF16 → 量化，注入首 token）
    for kind in ("zero", "denormal", "clip", "midpoint", "nan_inf"):
        raw.append({"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [128],
                    "return_softmax_lse": True, "strategy": "B", "special": kind,
                    "tag": f"special_{kind}"})
    cases = []
    for i, p in enumerate(raw):
        if st is not None:
            p["strategy"] = st
        q = pc.normalize(p, i)
        q["name"] = f"Edge_A16C4_{p['tag']}_{i:04d}"
        cases.append(q)
    return cases  # L5 全部为边界必测项，small/full 相同