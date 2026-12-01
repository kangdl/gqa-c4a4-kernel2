# MLA C4A16 精度测试指导书

| 项 | 内容 |
|---|---|
| 版本 | v1.0（2026-12-01） |
| 适用对象 | quant_flash_mla `quant_mode=2`（A16C4：Q BF16 + KV MXFP4 E2M1/E8M0 per-block32）、mla_prolog `kv_cache_quant_mode=4`（C4 量化写 cache） |
| 测试代码位置 | `attention/quant_flash_mla/tests/pytest/`（`C4A16-` 前缀文件，含 `common/` 支撑模块） |
| 配套文档 | 本目录《MLA-C4A16-计算开发说明书》《C8A8-vs-C4A16-精度对比测试报告》；KANG-MLA-C4A16/《MLA-C4A16-精度测试方案说明书》《quant_flash_mla-C4A16前基线量化方案与测试体系分析报告》 |
| 基线对照 | C8A8 = `quant_mode=1` FP8 E4M3 全量化（仓内既有框架，只读复用） |

> 本指导书以**合入仓库后的测试文件**为准。KANG-MLA-C4A16/tests 为开发暂存归档（gitignore），二者内容同源；合入版仅文件名前缀与导入机制不同。

---

## 1. 被测契约速览

| 项 | C4A16 契约 | 对照 C8A8 |
|---|---|---|
| Q | BF16 直通（TND，D=576） | FP8 E4M3，per-token-head scale（q_descale） |
| KV cache | UINT8 载体，PA_COMBINE_C4 行 400B = ckv FP4 256B + krope BF16 128B + E8M0 16B | FP8 576B（nope+rope 同 per-tensor scale） |
| 量化粒度 | ckv 沿 head_dim per-block32 动态量化（tileSize=32） | K per-tensor |
| P（softmax 概率） | BF16（RNE） | kernel 内 ×448 FP8 |
| 输出 | attn BF16 (T,N,512)、LSE fp32 (N,T) | 同 |
| 分段调度 | metadata mode=2：m_base=64、s2_base=128 | mode=1：s2_base=256 |
| prolog 写 cache | kvq=4：MXFP4 VF 量化 + COMBINE scatter（偏移 256/384），TilingKey 复用 QUANT_MODE=5 + UINT8 门控 | kvq∈{0..3} 既有路径 |

放行哲学：**kernel 输出 vs 本方案分段 golden 过双指标门限**（实现正确性）；**vs 未量化 fp64/BF16 参考仅诊断**（格式固有损失评估，不放行）。

---

## 2. 测试体系与文件清单

### 2.1 合入文件（16 个，全部 `C4A16-` 前缀）

| 文件 | 角色 |
|---|---|
| `C4A16-test_qfmla_a16c4.py` | L2/L3/L5 入口：FIA kernel vs 分段 golden（四阶段） |
| `C4A16-test_prolog_c4.py` | L1 入口：prolog C4 逐 bit（注入档）+ 全链路宽松档 |
| `C4A16-test_cmp_accuracy.py` | C8A8 vs C4A16 同用例对比入口（324 例） |
| `C4A16-paramset_common.py` | 笛卡尔展开/默认值/命名工具 |
| `C4A16-paramset_l2_main.py` | L2 主矩阵（full 662） |
| `C4A16-paramset_l3_chain.py` | L3 prolog→FIA 链路（full 33） |
| `C4A16-paramset_l5_edge.py` | L5 边界（12：空KV/padding/页尾/毒化页/特殊数值块） |
| `C4A16-paramset_l1_prolog.py` | L1 prolog（small 29 = 注入 25 + 全链路 4；full 74） |
| `common/C4A16-combine_layout.py` | COMBINE 400B 行装配/拆解/scatter/毒化/分页工具 |
| `common/C4A16-mxfp4_primitives.py` | MXFP4 量化/反量化 CPU 原语（与 indexer golden 逐位对拍标定） |
| `common/C4A16-qfmla_a16c4_golden.py` | C4 FIA golden：global 整行 + metadata 分段两档、数据生成、NPU 调用、fp64/BF16 诊断参考 |
| `common/C4A16-prolog_c4_golden.py` | prolog C4 golden：逐 bit scatter + 全链路宽松判据 |
| `common/C4A16-test_runner.py` | 四阶段执行器（gen→cpu→npu→compare）+ 缓存 + 诊断落盘 |
| `common/C4A16-result_compare_method.py` | 双指标门限判定（isclose 达标率 + EB） |
| `common/C4A16-reference_metrics.py` | L4 诊断指标（cosine/relL2/RMSE/max_abs/mean_abs） |
| `common/C4A16-compare_dataset.py` | 对比共享数据集 + 双臂 runner + fp64 公共参考 |

### 2.2 与基线框架的关系（隔离约定）

- **只新增、不修改**：仓内既有 `conftest.py`、`pytest.ini`、`common/qfmla_golden.py`、`common/result_compare_method.py`、`test_qfmla_func_rdv.py`、各 `qfmla_paramset_*` 零改动。
- 复用仓 conftest 的 `--golden-mode`、`--cache-dir`、`--device` 选项与 `golden_mode`/`cache_dir` fixture；入口自带 `device_id` fixture（读 `--device`）。
- marker 复用仓已注册的 `func_rdv`（不新增 marker，pytest.ini 无需改）。
- 连字符文件名无法常规 import：每个文件头部内置 importlib bootstrap `_c4load(name, sub="")` 加载兄弟模块（支撑模块在 `common/`，入口以 `sub="common"` 加载）。**新增支撑模块时沿用该机制**。
- 用例展开钩子 `pytest_generate_tests` 在入口模块内；规模/过滤经环境变量（见 §4）。

---

## 3. 环境准备

1. **工具链**：CANN ≥9.2.1（Ascend950PR/A5，arch35）；Python 3.12 venv + torch 2.10 + torch_npu；`protobuf`（torchair 依赖，缺失时经可用镜像安装）。
2. **自定义 OPP 包**：构建产物 `cann-ops-transformer-c4a4_*.run` 安装后，经 `ASCEND_CUSTOM_OPP_PATH=<install>/vendors/c4a4_transformer` 加载（或 source 其 `bin/set_env.bash`）。torch 扩展（`cann_ops_transformer`）ninja 懒编译，首次调用自动构建。
3. **NPU 选卡**：优先空闲且 Health OK 的卡（`npu-smi info`）；禁止抢占/驱逐他人任务；`ASCEND_RT_VISIBLE_DEVICES=<id>` 后 `--device 0`。
4. **写边界**：真机容器内一切写操作限于指定工作目录（如 `/home/k831`）；缓存/日志/安装均落该目录。
5. 环境脚本示例（真机）：`source <work>/mla_env.sh`（含 CANN set_env、venv、OPP、PYTHONPATH）。

---

## 4. 精度测试运行

### 4.1 入口与命令

```bash
cd attention/quant_flash_mla/tests/pytest

# L2/L3/L5 全量（707 例）
python -m pytest C4A16-test_qfmla_a16c4.py -q --device 0 --cache-dir <cache>

# 冒烟子集（64 例）
C4A16_SCOPE=small python -m pytest C4A16-test_qfmla_a16c4.py -q --device 0 --cache-dir <cache>

# L1 prolog（small 29 / full 74）
C4A16_SCOPE=small python -m pytest C4A16-test_prolog_c4.py -q --device 0 --cache-dir <cache>

# C8 vs C4 对比（324 例；子集过滤示例）
C4A16_CASE_ID=CMP_B1_N16_QS1_KV1024 python -m pytest C4A16-test_cmp_accuracy.py -q --device 0 --cache-dir <cache>
```

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `C4A16_SCOPE` | `full` | `small`=冒烟子集，`full`=全量矩阵 |
| `C4A16_CASE_ID` | 无 | 用例名子串过滤（定位复跑） |
| `C4A16_SEED` | `0` | 基础种子（每用例独立 Generator 派生） |

仓 conftest 选项：`--golden-mode all|gen,cpu,npu,compare`（分阶段复跑）、`--cache-dir`、`--device`。

> **注意**：`C4A16_CASE_ID` 复跑大用例时必须显式 `C4A16_SCOPE=full`（默认 full 已满足；若环境残留 small 会过滤为空→skip）。

### 4.2 四阶段与缓存

- `gen`：生成输入落盘 `<cache>/<case>/input.pt`；`cpu`：golden 落盘 `cpu.pt`；`npu`：设备输出 `npu.pt`；`compare`：门限判定 + `comparison.json`。
- 分阶段复跑示例：`--golden-mode npu,compare`（复用已有 input/cpu 缓存，只重跑设备与比对）。
- `comparison.json` 字段：`attn{lse}` = `{status, percent, max_eb}`；`hard_errors`；策略 B 用例附 `diag_fp64`、`diag_bf16_baseline`（仅诊断）。

### 4.3 判定语义

- `Pass` 门限见 §6.3；`hard_errors`（shape/NaN/毒化破坏等）任一非空即 FAIL。
- prolog 全链路档宽松判据未达 99.9% 记 `xfail`（仅参考，RmsNorm bf16 末位差可致码字差 1 格）；**毒化页被破坏直接 FAIL**。
- NPU 不可用时 NPU 阶段 `skip`（gen/cpu/compare 可离线运行）。
- 对比入口中 C8 臂设备级异常（aicore timeout 等）记 `DEVICE_ERROR` 不阻断 C4 判定；此类用例须**逐用例独立进程**复跑确认（见 §10）。

---

## 5. 数据集设计（溯源基线分析报告 §6.2）

### 5.1 幅度结构

```
token_amps = 10 ** Uniform(log10(amp_lo), log10(amp_hi))   # 每 token 一个幅度，跨 100×
base       = Uniform(-1, 1)
data       = lo + ((base*token_amps + amp_hi)/(2*amp_hi)) * (hi-lo)   → BF16
```

Q∈(-1,1)、ckv∈(-5,5)、krope∈(-1,1)；刻意制造跨 token 动态范围差异，考验 per-block 动态量化。

### 5.2 种子与分页

- 独立种子：SEED_Q=54、SEED_K=3、SEED_BLOCK_TABLE=1234（+用例 seed 偏移）；对比测试共享源同种子。
- block_size=128；block_table 随机 permutation；默认额外 3 个**毒化页**（0xFF）；页尾未写槽位保持毒化——验证 scatter 不越界。

### 5.3 策略与特殊块

- **策略 A**：ckv payload randint(0,256) 全码点覆盖 + e8m0 randint(122,128)（考反量化/格点全覆盖）。
- **策略 B**：真实分布 BF16 → `quantize_mxfp4_block32` 动态量化（考链路真实误差；保留量化前源供 L4 诊断）。
- **L5 特殊块**：zero/-0、denormal、clip(±6 削顶)、midpoint（格点中点 RNE）、nan_inf（e8m0=0xFF 语义：scale 置 0 输出 0）。

### 5.4 矩阵规模

| 入口 | small | full | 维度 |
|---|---|---|---|
| L2+L3+L5 | 64 | 707（662+33+12） | B{1,4,16,32,36}×N{16,64}×QS{1,8}×KV{1,3,127,128,129,513,1024,4096,32771…}×mask{0,3}×LSE×策略A/B×graph |
| L1 | 29 | 74 | 注入档数据类型 7 种×T×index{seq,shuffle}；全链路 T{128,512}×{normal,uniform} |
| 对比 | — | 324（288+36 增补） | 基础 B{1,4,16,32}×N{16,64,128}×QS{1,8}×KV{127,128,129,1024,4096,8178}×LSE；增补：混合长度 batch 6、C8 NZ 16、全 N_q 补集 10、131072 超长 4 |

---

## 6. Golden 与门限

### 6.1 C4 FIA 分段 golden（门限层）

- **metadata 实调**：在 NPU 真调 `quant_flash_mla_metadata`(mode=2) 解码分核分段（m_base=64、s2_base=128），覆盖率断言（每 m-block 分段和恰等于 s2_blocks）；不可用时降级 global 整行并告警。
- 段内 online softmax（fp32）+ **P BF16 cast（RNE）**；段间 FD 合并保留整数指数差（`exp(m_old-m_new)`，不做 exp2/log2 往返）。
- 空行 O=0、LSE=+inf；e8m0=0xFF→scale 0；e8m0=0→BF16 subnormal 位模式。

### 6.2 prolog L1 两档

- **注入档**：ckv/krope 直接注入 → `quantize_mxfp4_block32` → COMBINE 行 → 按 cacheIndex scatter；**整 cache 逐字节相等**放行；未写页毒化保持。
- **全链路档**：matmul→RmsNorm→RoPE→量化；宽松判据 **e8m0 相等且码字差≤1 格占比≥99.9%**（仅参考）。

### 6.3 双指标门限（C4A16-result_compare_method）

| 输出 | dtype | rtol | atol | 达标率 | max EB |
|---|---|---|---|---|---|
| attn_out | BF16 | 2^-7=0.0078125 | 1e-4 | ≥99.5% | <10 |
| softmax_lse | FP32 | 0.005 | 2.5e-5 | ≥99.5% | <2000 |

`EB = |a-b| / (max(|a|,|b|, 2^-14/0.005) + 1e-10)`；isclose `equal_nan=True`，EB 中 NaN/Inf 置 inf。

### 6.4 L4 诊断（仅报告）

- vs **fp64 参考**（反量化后 KV 的 fp64 attention）：隔离 kernel 计算误差，实测 relL2≈2e-3、cosine≥0.999998。
- vs **量化前 BF16 基线**：格式固有损失，实测 relL2 中位≈0.138、cosine 中位≈0.991（min≥0.982）。
- 人工分析参考线：fp64 relL2~1e-3..1e-2；BF16 基线 cosine≥0.98、relL2≤0.2；低于触发人工分析，不自动 FAIL。

---

## 7. 分层验收（L0–L6）与零影响门禁

| 层 | 内容 | 承载 | 放行 |
|---|---|---|---|
| L0 | host 契约负例 | checker/tiling 真机拦截 + 可选 UT | 报错含字段名 |
| L1 | prolog 量化逐 bit | C4A16-test_prolog_c4.py 注入档 | 逐字节相等 |
| L2 | FIA 主矩阵 | C4A16-test_qfmla_a16c4.py | §6.3 |
| L3 | prolog→FIA 链路 | paramset_l3_chain + 全链路档 | 门限/宽松档 |
| L4 | 诊断 | comparison.json diag_* | 仅报告 |
| L5 | 边界 | paramset_l5_edge | §6.3 + 毒化硬检 |
| L6 | 存量回归+零影响 | 见下 | 任一失败阻断合并 |

**L6 执行**：

```bash
# FP8 mode=1 全量回归（仓内原版框架，79 例：77 pass + 2 预定义 SKIP）
python -m pytest test_qfmla_func_rdv.py -q --golden-mode all --device 0 --cache-dir <fp8_cache>

# prolog v1-v3 host UT 全集（183 例：v1=4/v2=4/v3=152/Proto=23）
cmake -B <build_ut> -S . -DBUILD_OPEN_PROJECT=ON -DENABLE_TEST=ON -DOP_HOST_UT=ON \
  -DTESTS_UT_OPS_TEST="mla_prolog;mla_prolog_v2;mla_prolog_v3" -DASCEND_COMPUTE_UNIT=ascend950 ...
cmake --build <build_ut> --target transformer_op_host_ut -j4
BUILD_PATH=<build_ut> ./transformer_op_host_ut
```

- **TilingKey 不变性**：结构论证见开发说明书附录 A0.1（QFMLA FP8 SEL 行原样、新行全新枚举；prolog 位宽/既有组合零改动、UINT8 门控互斥）。
- **共享文件 diff 审查**：只新增分支/函数/枚举；旧模式分支体零改写。
- 910b op_kernel UT 为基线基础设施缺陷（UT CMakeLists tiling 源为空→生成头回退发布版结构体），与 C4A16 无关，记已知限制。

---

## 8. C8A8 vs C4A16 同用例对比

- **共享数据集**：单一 BF16 源（§5 结构），C8 臂按基线 §2.2 契约量化（Q per-token-head、K per-tensor、V 复用、P448），C4 臂 MXFP4 COMBINE；C8 臂只读加载仓内 `common/qfmla_golden.py` 与 `result_compare_method.py`（importlib，不修改）。
- **公共参考**：未量化源 fp64 attention（causal，delta=Skv−Sq），两臂同参考诊断。
- 运行：`C4A16-test_cmp_accuracy.py`（§4.1）；顺序 C4 先、C8 后，C8 设备异常容错记 DEVICE_ERROR。
- 聚合/报告工具（KANG tools，开发归档）：`agg_cmp.py`、`final_stats.py`、`verify_cmp.py`（完整性核验）、`gen_cmp_reports.py`（生成本目录对比报告）。
- 结论摘录（324 例）：精度双臂 324/324 全绿；C4 relL2 中位≈C8 的 3.2×（FP4 固有）；性能 C4/C8 时延比中位≈1.5、长 KV 桶≈4-5×（dequant+BF16 cube 计算受限），C4 收益为 KV 存储 −30.6%（容量），时延持平需硬件 MX 演进路线。详见本目录《C8A8-vs-C4A16-精度对比测试报告》。

---

## 9. 放行与版本快照

1. 放行 = L1 逐 bit 全过 + L2/L5 门限全过 + L6 回归/门禁全过；L4 仅诊断。
2. 每个成功轮（构建过+精度达标）留快照：`KANG-MLA-C4A16/versions/round_<N>/`（src_snapshot.tar + manifest.md：时间/改动/指标/包 md5/卡号）。交付轮由用户选取。
3. 当前推荐交付 round_3（包 md5 `c0f12cfa9565060d1d31b488d6be9a22`，含 CheckCacheMode 空指针守卫修复）。
4. 交付前必做：移除两 op_host/CMakeLists 开发期 `--tiling_key` 白名单段；tests 迁移只新增不改既有。

---

## 10. 已知问题与排障

| 现象 | 根因 | 处置 |
|---|---|---|
| 大 workload aicore timeout（EE9999/507014）后连锁失败 | 设备流污染 | 缺失用例**逐用例独立进程**复跑；选健康卡；框架已 C4 先 C8 后+容错 |
| `--case-id`/`C4A16_CASE_ID` 复跑 skip | scope 残留 small 过滤为空 | 显式 `C4A16_SCOPE=full` |
| host UT 首用例段错误 | 未设 `BUILD_PATH`（框架 dlopen libophost_transformer_ut.so） | `BUILD_PATH=<build_dir>` |
| UT configure `op_add_ut_subdirectory` unknown | 缺 `-DTESTS_UT_OPS_TEST=<ops>` | 补开关 |
| 新算子真机 SoC not configured | binary_info_config.json 陈旧 | 删旧重生成再 build |
| torch 扩展契约报错（Dtile/descale 等） | 安装包与源码不同步 | 同步 csrc 副本触发 ninja 重编 |
| 增量构建用旧文件 | build/binary/ascend950/src 副本 stamp 不失效 | 上传后同步副本 |
| 构建 OOM/假挂起 | 并发过高/慢编译误判 | -j4；看 bisheng 子进程 CPU；禁止构建中清理 |

---

## 11. 快速命令清单

```bash
# 冒烟（精度三入口）
C4A16_SCOPE=small python -m pytest C4A16-test_qfmla_a16c4.py C4A16-test_prolog_c4.py -q --device 0 --cache-dir <c>
# 全量
python -m pytest C4A16-test_qfmla_a16c4.py C4A16-test_prolog_c4.py -q --device 0 --cache-dir <c>
# 对比全量
python -m pytest C4A16-test_cmp_accuracy.py -q --device 0 --cache-dir <c>
# 单例定位复跑
C4A16_SCOPE=full C4A16_CASE_ID=<name> python -m pytest C4A16-test_qfmla_a16c4.py -q --device 0 --cache-dir <c>
# 分阶段
python -m pytest C4A16-test_qfmla_a16c4.py -q --golden-mode npu,compare --device 0 --cache-dir <c>
# L6 FP8 回归
python -m pytest test_qfmla_func_rdv.py -q --device 0 --cache-dir <fp8>
```

---

## 附录 A：关键参考索引

| 内容 | 路径 |
|---|---|
| 基线 FP8 golden/门限 | `tests/pytest/common/qfmla_golden.py`、`result_compare_method.py` |
| 基线功能集 | `tests/pytest/test_qfmla_func_rdv.py`、`qfmla_paramset_func_rdv.py` |
| MXFP4 量化 VF 先例 | `attention/indexer_quant_cache/op_kernel/arch35/indexer_quant_cache_mx_fp4_base.h` |
| C4 开发设计 | 本目录《MLA-C4A16-计算开发说明书》 |
| 测试方案设计 | KANG-MLA-C4A16/《MLA-C4A16-精度测试方案说明书》 |
| 基线体系分析 | KANG-MLA-C4A16/《quant_flash_mla-C4A16前基线量化方案与测试体系分析报告》 |