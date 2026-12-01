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
"""L2 主矩阵参数集（测试方案 §7.1，策略 A，quant_mode=2，D=576/DV=512，block=128）。

维度笛卡尔积后按约束裁剪（~600-900 项）：
  Q_N ∈ {1,8,16,64,128}；max_seqlen_q ∈ {1,4,8,16}；batch ∈ {1,4,16,36}；
  KV ∈ {1,3,127,128,129,256,513,1024,4096,32771,65536}；mask ∈ {0,3}；
  lse ∈ {False,True}；执行路径 eager/aclgraph；变长 + seqused_q + Q padding。
裁剪规则（控制规模同时保留边界覆盖）：
  - 短 KV{1,3,127,128,129}：B∈{1,4} 全 N/Sq；B=16 仅 KV≥127；B=36 仅 KV∈{127,128,129} 且 Sq=1；
  - 中 KV{256,513,1024}：B∈{1,4}，N∈{1,16,128}，Sq∈{1,8}；
  - 长 KV{4096,32771,65536}：B=1，Sq=1，mask=0，N∈{16,64,128}；
  - mask=3 仅 Sq>1（Sq=1 causal 无掩码效果）；mask/lse 组合 (0,F)/(0,T)/(3,T)。
"""
pc = _c4load("paramset_common")

SHORT_KV = [1, 3, 127, 128, 129]
MID_KV = [256, 513, 1024]
LONG_KV = [4096, 32771, 65536]
HEADS = [1, 8, 16, 64, 128]
SQS = [1, 4, 8, 16]


def _combos(sq):
    # (mask_mode, return_softmax_lse)
    return [(0, False), (0, True)] if sq == 1 else [(0, True), (3, True)]


def _mk(B, N, sq, kv, mask, lse, strategy, seed, **kw):
    p = {"B": B, "N_q": N, "max_seqlen_q": sq, "max_seqlen_kv": kv,
         "mask_mode": mask, "return_softmax_lse": lse, "strategy": strategy, "seed": seed}
    p.update(kw)
    return p


def build_paramset(scope="small", strategy=None, seed=0):
    cases = []
    st = strategy or "A"
    # 短 KV
    for kv in SHORT_KV:
        for N in HEADS:
            for sq in SQS:
                for mask, lse in _combos(sq):
                    for B in (1, 4):
                        cases.append(_mk(B, N, sq, kv, mask, lse, st, seed))
                    if kv >= 127:
                        cases.append(_mk(16, N, sq, kv, mask, lse, st, seed))
                    if kv >= 127 and sq == 1:
                        cases.append(_mk(36, N, sq, kv, mask, lse, st, seed))
    # 中 KV
    for kv in MID_KV:
        for N in (1, 16, 128):
            for sq in (1, 8):
                for mask, lse in _combos(sq):
                    for B in (1, 4):
                        cases.append(_mk(B, N, sq, kv, mask, lse, st, seed))
    # 长 KV
    for kv in LONG_KV:
        for N in (16, 64, 128):
            for lse in (False, True):
                cases.append(_mk(1, N, 1, kv, 0, lse, st, seed))
    # 变长混合 batch + Q padding（存储长度 > 有效长度）
    varlen = [
        {"cache_seqlens": [1, 129, 513, 1024], "seqused_q": [1, 3, 0, 4], "q_store_lens": [2, 4, 1, 4]},
        {"cache_seqlens": [127, 128, 129, 0], "seqused_q": [1, 1, 1, 1], "q_store_lens": [1, 1, 1, 1]},
        {"cache_seqlens": [3, 513, 1024, 4096], "seqused_q": [4, 8, 0, 16], "q_store_lens": [4, 8, 2, 16]},
        {"cache_seqlens": [0, 0, 256, 256], "seqused_q": [1, 0, 8, 8], "q_store_lens": [1, 1, 8, 8]},
    ]
    for vl in varlen:
        for N in (16, 64):
            for mask in (0, 3):
                p = _mk(4, N, max(vl["q_store_lens"]), max(vl["cache_seqlens"]), mask, True, st, seed)
                p.update(vl)
                cases.append(p)
    # aclgraph 执行路径子集（decode 典型 shape）
    for N in (16, 64, 128):
        for kv in (1024, 4096):
            cases.append(_mk(4, N, 1, kv, 0, True, st, seed, graph_path=7))

    full = [pc.normalize(p, i) for i, p in enumerate(cases)]
    if scope == "full":
        return full
    # small 子集（≥20 例）：N=16/B=1 边界 KV 全扫 + 变长 + B36 + 长 KV + graph
    small = [c for c in full
             if (c["N_q"] == 16 and c["B"] == 1 and max(c["cache_seqlens"]) in (1, 3, 127, 128, 129, 513, 1024, 4096)
                 and c["q_store_lens"] == c["seqused_q"] and max(c["q_store_lens"]) in (1, 8)
                 and not c.get("graph_path"))
             or (c["B"] == 36 and c["N_q"] == 16)
             or (c["q_store_lens"] != c["seqused_q"] and c["N_q"] == 16)
             or (c.get("graph_path") and c["N_q"] == 64)]
    return small