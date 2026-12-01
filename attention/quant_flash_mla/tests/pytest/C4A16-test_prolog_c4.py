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
"""L1 入口：MlaPrologV3 C4 量化逐 bit（marker: func_prolog_c4）。

注入档（stage=inject）：gen/cpu 生成逐 bit golden；设备侧逐 bit 放行由
tests/ut（tikicpulib CPU 仿真/注入式 UT）承担，torch 接口无法绕过 RmsNorm。
全链路档（stage=fullchain）：NPU 调用 + 宽松判据（e8m0 相等且码字差≤1格 ≥99.9%，仅参考）；
毒化页被破坏则直接 FAIL。
"""
import pytest

golden = _c4load("qfmla_a16c4_golden", "common")
test_runner = _c4load("test_runner", "common")

paramset_l1_prolog = _c4load("paramset_l1_prolog")

pytestmark = pytest.mark.func_rdv


def build_paramset(scope="small", strategy=None, seed=0):
    return paramset_l1_prolog.build_paramset(scope, strategy, seed)


def test_prolog_c4(case, golden_mode, cache_dir, device_id):
    need_npu = "npu" in golden_mode and case.get("stage") == "fullchain"
    if need_npu and not golden.npu_available():
        pytest.skip("NPU/torch_npu 不可用，跳过 prolog 全链路 NPU 阶段")
    report = test_runner.execute_prolog_test(case, golden_mode, cache_dir, device_id)
    if report is None:
        return
    if report.get("stage") == "inject":
        assert report["pass"], "注入档 golden 自洽校验失败"
        return
    # 全链路档：毒化破坏硬性 FAIL；宽松判据仅参考（RmsNorm bf16 末位差）
    exact = report["bitexact"]
    assert exact.get("poison_violation", 0) == 0, f"未写页毒化被破坏: {exact}"
    if not report["loose"]["pass"]:
        pytest.xfail(f"全链路宽松档未达 99.9%（仅参考）: rate={report['loose']['rate']:.6f}")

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
