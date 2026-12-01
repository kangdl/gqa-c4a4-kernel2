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
"""四阶段执行器 gen → cpu → npu → compare（移植 QFMLA test_runner.py 结构）。

产物 .pt 缓存 + comparison JSON，支持 --golden-mode 分阶段复跑。
gen/cpu/compare 阶段不依赖 NPU（cpu 阶段 metadata 不可用时自动降级 global 并告警）。
"""
import logging
import os

import pytest
import torch

golden = _c4load("qfmla_a16c4_golden")
prolog = _c4load("prolog_c4_golden")
reference_metrics = _c4load("reference_metrics")
rcm = _c4load("result_compare_method")

logger = logging.getLogger(__name__)

_TESTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CACHE_ROOT = os.path.join(_TESTS_ROOT, "reports", "cache")
REPORT_ROOT = os.path.join(_TESTS_ROOT, "reports")


def _case_dir(case_name, cache_dir):
    d = os.path.join(cache_dir or DEFAULT_CACHE_ROOT, case_name)
    os.makedirs(d, exist_ok=True)
    return d


def _save(obj, path):
    torch.save(obj, path)


def _load(path):
    return torch.load(path, weights_only=False)


def execute_test(p, mode, cache_dir=None, device_id=0):
    """FIA 单用例四阶段。返回 (atten_result, lse_result, hard_errors)。

    mode 为 {"gen","cpu","npu","compare"} 子集；不含 compare 时返回 (None, None, [])。
    """
    p = dict(p)
    p["device_id"] = int(device_id)
    cdir = _case_dir(p["name"], cache_dir)
    f_in, f_cpu, f_npu = (os.path.join(cdir, n) for n in ("input.pt", "cpu.pt", "npu.pt"))

    # ---- gen ----
    if "gen" in mode:
        data = golden.generate_data(p)
        _save(data, f_in)
    else:
        data = _load(f_in)
    if mode == {"gen"}:
        return None, None, []

    # ---- cpu ----
    if "cpu" in mode:
        section_info = golden.get_section_info(p)  # NPU 不可用 → None → global 降级
        cpu_out, cpu_lse = golden.a16c4_golden(data, p, section_info)
        _save({"out": cpu_out, "lse": cpu_lse, "sectioned": section_info is not None}, f_cpu)
    else:
        cpu = _load(f_cpu)
        cpu_out, cpu_lse = cpu["out"], cpu["lse"]
    if not (mode & {"npu", "compare"}):
        return None, None, []

    # ---- npu ----
    if "npu" in mode:
        npu_out, npu_lse = golden.call_npu(data, p, device_id)
        _save({"out": npu_out, "lse": npu_lse}, f_npu)
    else:
        npu = _load(f_npu)
        npu_out, npu_lse = npu["out"], npu["lse"]
    if "compare" not in mode:
        return None, None, []

    # ---- compare ----
    hard_errors = rcm.hard_check_outputs(npu_out, npu_lse, cpu_out, cpu_lse, p)
    for e in hard_errors:
        logger.error("[HardCheck] %s", e)
    atten_result = rcm.check_result(cpu_out, npu_out)
    lse_result = None
    if bool(p.get("return_softmax_lse", True)):
        lse_result = rcm.check_result(cpu_lse, npu_lse)

    report = {
        "name": p["name"], "params": {k: v for k, v in p.items() if k != "name"},
        "hard_errors": hard_errors,
        "attn": dict(zip(("status", "percent", "max_eb"), atten_result)),
        "lse": dict(zip(("status", "percent", "max_eb"), lse_result)) if lse_result else None,
    }
    # L4 诊断（策略 B）：vs fp64 参考 / vs 量化前 BF16 基线，仅报告不放行
    if p.get("strategy") == "B" and "ckv_bf16" in data:
        try:
            fp64 = golden.fp64_reference(data, p)
            report["diag_fp64"] = reference_metrics.reference_gap(
                (npu_out.float(), npu_lse), fp64)
            base = golden.bf16_baseline(data, p)
            report["diag_bf16_baseline"] = reference_metrics.reference_gap(
                (npu_out.float(), npu_lse), (base[0].float(), base[1]))
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[Diag] L4 诊断失败(%s)，不影响门限判定", exc)
    reference_metrics.write_report(os.path.join(cdir, "comparison.json"), report)
    return atten_result, lse_result, hard_errors


def check_results(atten_result, lse_result, hard_errors):
    """pytest 断言入口。"""
    if atten_result is None:
        return
    if hard_errors:
        pytest.fail(f"硬校验失败: {hard_errors}")
    if atten_result[0] != "Pass":
        pytest.fail(f"attn_out 比对失败: pct={atten_result[1]:.6f}% max_EB={atten_result[2]}")
    if lse_result is not None and lse_result[0] != "Pass":
        pytest.fail(f"lse 比对失败: pct={lse_result[1]:.6f}% max_EB={lse_result[2]}")


def execute_prolog_test(p, mode, cache_dir=None, device_id=0):
    """L1 prolog 四阶段。注入档 NPU 逐 bit 由 UT/tikicpulib 承担（torch 接口无法绕过
    RmsNorm），pytest 侧注入档只跑 gen/cpu；全链路档跑 npu+宽松比对。"""
    cdir = _case_dir(p["name"], cache_dir)
    f_in, f_cpu, f_npu = (os.path.join(cdir, n) for n in ("input.pt", "cpu.pt", "npu.pt"))
    if "gen" in mode:
        data = prolog.generate_prolog_data(p)
        _save(data, f_in)
    else:
        data = _load(f_in)
    if mode == {"gen"}:
        return None
    if "cpu" in mode:
        cache, rows = prolog.prolog_quant_golden(data)
        _save({"cache": torch.from_numpy(cache), "rows": torch.from_numpy(rows)}, f_cpu)
    elif os.path.exists(f_cpu):
        cpu = _load(f_cpu)
        cache = cpu["cache"].numpy()
    else:
        cache, rows = prolog.prolog_quant_golden(data)
    if not (mode & {"npu", "compare"}):
        return None
    stage = p.get("stage", "inject")
    if stage == "inject":
        # 注入档：校验 scatter 位置逐字节正确 + 未写槽位保持毒化（设备逐 bit 走 UT）
        import numpy as np
        rows = _load(f_cpu)["rows"].numpy() if "cpu" not in mode else rows
        slots = data["cache_index"].numpy()
        flat = cache.reshape(-1, rows.shape[-1])
        ok_rows = np.array_equal(flat[slots], rows)
        mask = np.ones(flat.shape[0], dtype=bool)
        mask[slots] = False
        ok_poison = bool((flat[mask] == 0xFF).all())
        return {"stage": "inject", "pass": ok_rows and ok_poison,
                "note": "设备逐bit见 tests/ut（tikicpulib）"}
    if "npu" in mode:
        dev_cache, golden_cache = prolog.call_prolog_npu(data, p, device_id)
        _save({"dev": torch.from_numpy(dev_cache), "golden": torch.from_numpy(golden_cache)}, f_npu)
    else:
        npu = _load(f_npu)
        dev_cache, golden_cache = npu["dev"].numpy(), npu["golden"].numpy()
    if "compare" not in mode:
        return None
    slots = data["cache_index"].numpy()
    loose = prolog.compare_loose(dev_cache, golden_cache, slots)
    exact = prolog.compare_bitexact(dev_cache, golden_cache, written_slots=slots)
    report = {"name": p["name"], "stage": "fullchain", "loose": loose, "bitexact": exact}
    reference_metrics.write_report(os.path.join(cdir, "comparison.json"), report)
    return report