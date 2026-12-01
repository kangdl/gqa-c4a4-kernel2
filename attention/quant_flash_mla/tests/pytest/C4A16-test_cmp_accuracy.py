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
"""C8A8 vs C4A16 同用例精度对比（共享数据集，双臂各自门限 + 公共 fp64 诊断）。

顺序：C4 先跑、C8 后跑；C8 设备级异常（aicore timeout 等）记 DEVICE_ERROR 不污染判定。
大 workload 下 C8 基线 kernel 可能 aicore timeout 并污染流——缺失用例须逐用例独立进程复跑。
"""
import json
import os

import pytest

cd = _c4load("compare_dataset", "common")

CASES = cd.case_matrix()


def build_paramset(scope="full", strategy=None, seed=0):
    if scope == "small":
        return [c for c in CASES if c["B"] == 1 and c["N_q"] == 16 and c["cache_seqlens"][0] in (1024, 129)]
    return CASES


@pytest.fixture(scope="module")
def baseline():
    return cd.load_baseline()


def test_cmp_accuracy(case, baseline, cache_dir, device_id):
    rg, rrcm = baseline
    src = cd.make_source(case)
    r4 = cd.run_c4a16(case, src, device_id)
    try:
        r8 = cd.run_c8a8(case, src, rg, rrcm, device_id)
    except RuntimeError as exc:
        r8 = {"attn": {"status": "DEVICE_ERROR", "percent": 0.0, "max_eb": -1.0},
              "lse": None, "diag": None, "error": str(exc)[:300]}
    out = {"name": case["name"], "params": case, "c8a8": r8, "c4a16": r4}
    d = os.path.join(cache_dir or os.path.join(os.path.dirname(__file__), "../reports/cmp_acc"),
                     case["name"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "comparison.json"), "w") as f:
        json.dump(out, f, indent=1)
    assert r4["attn"]["status"] == "Pass", f"C4A16 attn 门限失败: {r4['attn']}"
    if case["return_softmax_lse"]:
        assert r4["lse"]["status"] == "Pass", f"C4A16 lse 门限失败: {r4['lse']}"
    if r8["attn"]["status"] != "DEVICE_ERROR":
        assert r8["attn"]["status"] == "Pass", f"C8A8 attn 门限失败: {r8['attn']}"
        if case["return_softmax_lse"]:
            assert r8["lse"]["status"] == "Pass", f"C8A8 lse 门限失败: {r8['lse']}"

# ---- 合入仓库：参数展开与 fixture（复用仓 conftest 的 golden_mode/cache_dir/--device） ----
import os as _os


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        _scope = _os.environ.get("C4A16_SCOPE", "full")
        _seed = int(_os.environ.get("C4A16_SEED", "0"))
        cases = build_paramset(scope=_scope, strategy=None, seed=_seed)
        _flt = _os.environ.get("C4A16_CASE_ID")
        if _flt:
            cases = [c for c in cases if _flt in c["name"]]
        metafunc.parametrize("case", cases, ids=[c["name"] for c in cases])


@pytest.fixture(scope="session")
def device_id(request):
    return int(request.config.getoption("--device"))
