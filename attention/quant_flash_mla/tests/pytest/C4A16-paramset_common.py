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
"""参数集公共件：字段默认值 / 归一化 / 笛卡尔展开 / 命名（沿用 QFMLA PARAM_NAMES 风格）。"""
import itertools
import math

# 用例字段与默认值（A16C4 契约固定项不允许覆盖）
DEFAULTS = {
    "B": 1,
    "N_q": 16,
    "seqused_q": None,          # 有效 Q 长度 list[B]
    "q_store_lens": None,       # 存储 Q 长度 list[B]（默认=seqused_q）
    "cache_seqlens": None,      # KV 长度 list[B]
    "max_seqlen_q": 1,
    "max_seqlen_kv": 1024,
    "mask_mode": 0,
    "return_softmax_lse": True,
    "block_size": 128,
    "num_blocks": 0,            # 0=逻辑块数+3 毒化页
    "strategy": "A",
    "special": None,
    "seed": 0,
    "softmax_scale": None,      # None → 1/sqrt(576)
    "graph_path": 0,            # 0=eager, 7=aclgraph
    "D": 576,
    "D_V": 512,
    "quant_mode": 2,
    "input_layout": "TND",
    "kv_cache_layout": "PA_COMBINE_C4",
}


def normalize(p, idx=0):
    """填充默认值并推导 seqused_q/cache_seqlens/q_store_lens。"""
    q = dict(DEFAULTS)
    q.update({k: v for k, v in p.items() if v is not None or k in ("special", "softmax_scale")})
    B = int(q["B"])
    if q["seqused_q"] is None:
        q["seqused_q"] = [int(q["max_seqlen_q"])] * B
    if q["cache_seqlens"] is None:
        q["cache_seqlens"] = [int(q["max_seqlen_kv"])] * B
    if q["q_store_lens"] is None:
        q["q_store_lens"] = list(q["seqused_q"])
    q["seqused_q"] = [int(s) for s in q["seqused_q"]]
    q["cache_seqlens"] = [int(s) for s in q["cache_seqlens"]]
    q["q_store_lens"] = [int(s) for s in q["q_store_lens"]]
    if "name" not in q:
        q["name"] = make_name(q, idx)
    return q


def make_name(p, idx=0):
    """QFMLA 风格命名：Decode_A16C4_MXFP4_BF16_MLA_L0_<B>_<N>_<Sq>_<Skv>_..._TND_PA_COMBINE_lSE_<id>"""
    mode = "Decode" if max(p["q_store_lens"]) == 1 else "MTP"
    sq = max(p["q_store_lens"])
    skv = max(p["cache_seqlens"])
    mixed = "MIX" if len(set(p["cache_seqlens"])) > 1 else str(skv)
    pad = "_QPAD" if p["q_store_lens"] != p["seqused_q"] else ""
    lse = "lSE" if p.get("return_softmax_lse", True) else "noLSE"
    graph = "_GRAPH" if int(p.get("graph_path", 0)) else ""
    sp = f"_{p['special'].upper()}" if p.get("special") else ""
    return (f"{mode}_A16C4_MXFP4_BF16_MLA_L0_B{p['B']}_N{p['N_q']}_Sq{sq}_Skv{mixed}"
            f"_M{p.get('mask_mode', 0)}_{p.get('strategy', 'A')}{pad}{sp}{graph}_TND_PA_COMBINE_{lse}_{idx:04d}")


def expand(dims):
    """笛卡尔展开：dims 为 {字段: 取值列表}，返回 dict 生成器。"""
    keys = list(dims)
    for combo in itertools.product(*(dims[k] for k in keys)):
        yield dict(zip(keys, combo))


def logical_blocks(cache_seqlens, block_size=128):
    return sum(math.ceil(int(s) / block_size) for s in cache_seqlens)