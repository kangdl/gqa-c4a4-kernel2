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
"""L2/L3/L5 入口：quant_flash_mla A16C4 kernel vs golden（marker: func_a16c4）。"""
import pytest

golden = _c4load("qfmla_a16c4_golden", "common")
test_runner = _c4load("test_runner", "common")

paramset_l2_main = _c4load("paramset_l2_main")
paramset_l3_chain = _c4load("paramset_l3_chain")
paramset_l5_edge = _c4load("paramset_l5_edge")

pytestmark = pytest.mark.func_rdv


def build_paramset(scope="small", strategy=None, seed=0):
    return (paramset_l2_main.build_paramset(scope, strategy, seed)
            + paramset_l3_chain.build_paramset(scope, strategy, seed)
            + paramset_l5_edge.build_paramset(scope, strategy, seed))


def test_a16c4(case, golden_mode, cache_dir, device_id):
    if "npu" in golden_mode and not golden.npu_available():
        pytest.skip("NPU/torch_npu 不可用，跳过 NPU 阶段（gen/cpu/compare 可离线运行）")
    atten, lse, hard = test_runner.execute_test(case, golden_mode, cache_dir, device_id)
    test_runner.check_results(atten, lse, hard)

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
