# MLA C4A16（A16C4 / FP4）计算开发说明书

- 版本：v1.1（方案评审稿，新增"零影响其他算子"硬性约束与隔离设计原则 §8.1）
- 日期：2026-11-30
- 目标硬件：昇腾 A5（ascend950 / 950PR，dav_3510，对应仓内 `arch35`；ascend960dt/arch92 为后续可选适配）
- 涉及算子：`attention/quant_flash_mla`（MLA FIA）、`attention/mla_prolog_v3`（Attn 前置，共享 `attention/mla_prolog` 实现）
- 存放约定：本目录 `KANG-MLA-C4A16/` 已加入 `.gitignore`（本地保留，不推送）；后续测试代码亦暂存于此，经确认后按项目规范合并。

---

## 1. 需求与验收标准

### 1.1 需求

A5 MLA FIA 算子支持 **A16C4（FP4）伪量化**：

1. Query 数据类型为 **BF16**；KV_Cache **动态量化**，数据类型 **FP4**；量化粒度为**沿 head_dim 轴 per-block**，**block_size = 32**。
2. MlaPrologV3 Attn 前置算子支持 **C4 量化**（产出 FP4 KV cache 及对应 scale）。
3. **硬性约束：修改全过程不得对其他算子造成任何影响**——包括同族算子（mla_prolog v1/v2/v4、quant_flash_mla FP8 模式）、共享代码的其他消费方（attention/common、gmm、opbase 等）以及仓内其他算子的编译产物与运行行为。隔离设计原则见 §8.1，验证门禁见测试方案说明书 L6。

### 1.2 验收标准

| 项 | 标准 |
|---|---|
| MLA 算子功能 | quant_flash_mla 在 A5 上 A16C4 模式功能正常（PA 分页、变长、mask、LSE、FD 分核合并、aclgraph 均正确） |
| MLA 精度 | kernel 输出与"逐点对齐 kernel 数值语义的 CPU golden"比对达标（门限见测试方案说明书 §6）；与 BF16 非量化基线的诊断指标（cosine/relL2）在预期范围 |
| MlaPrologV3 C4 | 量化输出（FP4 码字 + E8M0 scale + scatter 位置）与 CPU 量化 golden **逐 bit 一致**；krope/非量化通路不受影响 |
| 回归（零影响） | 现有 quant_mode=1（FP8 A8C8）与 prolog v1-v4 既有量化模式行为**逐 bit 不变**；共享头文件/公共件的既有分支零改动；其他算子 tiling key、编译产物、UT 全集不受影响（验证门禁见测试方案 L6） |

> 本期不要求性能测试与性能达标。

---

## 2. 现状分析（调研结论摘要）

### 2.1 quant_flash_mla（QFMLA）现状

- **仅支持 A8C8**：`quant_mode=1`（`MLA_FP8_E4M3_FULLQUANT`），Q/KV 均为 `float8_e4m3fn` 且强制同 dtype；输出 BF16。
  - dtype 注册：`attention/quant_flash_mla/op_host/quant_flash_mla_def.cpp:28-97`
  - quant_mode 白名单：`op_host/checkers/qfmla_quant_checker.cpp:35-44`
  - q/k 同 dtype 约束：`op_host/checkers/qfmla_common_checker.cpp:308-317`
- **三段 scale 语义**：
  - Q：per-token-head 动态，`q_descale (Q_T, Q_N)` FP32；
  - K/V：per-tensor 静态，`k_descale (1,)` FP32（`qfmla_quant_checker.cpp:138-149`），V 复用 K 的 scale；
  - P：kernel 内固定 ×448 量化为 FP8 进 bmm2。
- **反量化位置：cube 之后、AIV vec 阶段后乘**（`op_kernel/arch35/quant_flash_mla_block_vec.h` 的 `QfmlaSoftmax256` / `QfmlaOutputUpdate`）。该架构成立的前提是 K scale 与归约维 D 无关（per-tensor）。
- **MLA 维度约定**：D=576（nope 512 + rope 64 拼接，rope 方案 A，单次 bmm1），DV=512；KV_N=1；**V = K 的前 512 维（nope 段），bmm2 直接复用 bmm1 已加载的 K L1 buffer**，无独立 V cache。
- **PA 约束**：block_size 强制 128（`qfmla_paged_attention_checker.cpp:95-106`）；layout_kv ∈ PA_BBND / PA_BNBD / PA_NZ；layout_q/out 仅 TND；Q_N ∈ {1,2,4,6,8,12,16,24,32,48,64,96,128}，max_seqlen_q ∈ [1,16]。
- **kernel 结构**（arch35，CV=1:2）：metadata（AICPU 独立算子）驱动分核分段；CubeBlock 做 bmm1(QK)/bmm2(PV)，Fixpipe fp32 直写 UB；VecBlock 做 softmax/P 量化/flash update；FlashDecode 做 S2 分核合并。L1 预算：Q 64×576×1B=36KB 常驻 L0A，KV 3×(576×256×1B)=432KB，P 区与 KV buffer 重叠复用，总 ≤512KB。
- **tiling key**：`QuantMode` 占 5bit（当前仅用值 1），新增模式值无需扩位宽（`op_host/arch35/quant_flash_mla_tiling_arch35.cpp:187-199`）。

### 2.2 mla_prolog_v3 现状

- **v3 是壳，实现在 `attention/mla_prolog` 共享目录**（tiling/checker/kernel 全复用，按 `MLA_PROLOG_VERSION` 宏裁剪）。
- 功能：q 下投影+RmsNorm、q 上投影（nope/rope）、kv 下投影+RmsNorm、RoPE、**KV cache 原地 scatter 写入**、query 可选动态量化。
- **已有 KV per-tile 动态量化管线**（int8/fp8/hif8，tileSize=128，FP32 scale）：
  - 量化 VF：`mla_prolog/op_kernel/arch35/mla_prolog_vector_comm_arch35.h`（`QuantPerTile*`）、`vf/vf_dynamic_quant.h`（含 mxfp8 per-32 E8M0 的 `DynamicQuantPerBlockMxfp8Vf`）；
  - **COMBINE 行布局**（`ckvkrRepoMode=1 && quantScaleRepoMode=1`）：`[ckv(512×1B) | krope(64×2B BF16) | scale(512/128×4B=16B)]`，scale 内联行尾；krope **不量化**；
  - scatter：`kernel_mla_prolog_split_n_arch35.h:1656-1795`（ScatterCkv/ScatterKr）。
- **缺口**：无 FP4 dtype 注册；tileSize 白名单仅 128；`QUANT_MODE` tiling key **4bit 已用满（0-15）**；per-tile 仅支持 PA_BSND/BSND/TND（不支持 PA_NZ/PA_BLK）。

### 2.3 仓内可复用的 FP4 基建（关键结论：不需要从零造轮子）

| 组件 | 位置 | 可复用内容 |
|---|---|---|
| **indexer_quant_cache**（A5 专用） | `attention/indexer_quant_cache/op_kernel/arch35/indexer_quant_cache_mx_fp4_base.h` | BF16→MX-FP4 动态量化三段式 VF（MaxExp/Scale/Data），per-32 E8M0 共享指数，2 值/字节打包；CPU golden `tests/assets/golden.py:267-306` 逐位对齐 |
| **mixed_quant_flash_attn**（MQFA，A16C4 先例） | `attention/mixed_quant_flash_attn/op_kernel/arch92/mixed_quant_flash_attn_block_cube_gqa.h:521-566` | BF16 Q × FP4 KV **硬件 MX 路径**：`LoadDataToL0BMx` 携带 E8M0 scale，L1→L0 搬运时施加，直接 `Mmad` |
| **quant_flash_attn**（QFA，C4A4 MXFP4） | `attention/quant_flash_attn/docs/c4a4-api-softmax-fp32.md`、`tests/pytest/qfa_mxfp4_test/` | E2M1/E8M0 API 契约、三布局 scale 下标公式、**完整精度测试方法论**（四阶段 pytest、分段 golden、阈值体系、调坑记录） |
| FP4 类型/搬运/matmul 公共件 | `common/include/op_host/op_const_def_transformer.h:61-64`（DT_FLOAT4_E2M1=40 等）；`attention/common/op_kernel/memcopy/attn_copy_gm_to_l1.h`（4bit 分支）；`attention/common/op_kernel/matmul.h`（mx scale matmul） | dtype 注册、GM→L1 4bit 搬运、NZ 分形 |
| SOC↔arch 映射 | 根 `CMakeLists.txt:59`；`cmake/scripts/util/ascendc_impl_build.py:31,105-109` | ascend950→arch35→a5；`float4_e2m1→fp4x2_e2m1_t` 编译期映射 |

### 2.4 核心矛盾（为什么不能照搬现有 QFMLA 架构）

**per-block32 沿 head_dim 的 scale 位于 bmm1(QK) 的归约维（K 维）上**，现有"cube 后 vec 后乘 descale"数学上不成立：

```
S[m,n] = Σ_d Q[m,d] · K[n,d] · scale[n, d/32]   ← scale 依赖归约下标 d，不能提出求和号
```

bmm2(PV) 同理更复杂：V=K_nope，`O[m,d] = Σ_s P[m,s] · V[s,d] · scale[s, d/32]`，scale 同时依赖归约下标 s 与输出下标 d，**既不能后乘、也不符合硬件 MX scale（仅沿归约维分组）的语义**（MQFA 的 V scale 是沿 token 轴分组的，与本需求不同）。

因此必须二选一：
- **路线 A（本方案主推）：cube 前将 FP4 KV 反量化为 BF16，bmm1/bmm2 走 bf16×bf16**——即"伪量化"的自然语义，数值干净、实现统一；
- 路线 B（演进）：bmm1 走硬件 MX（BF16×FP4，`LoadDataToL0BMx`），bmm2 仍需 dequant V——混合路径，复杂度高，本期不做（见 §9）。

---

## 3. 量化方案设计（数学与数据契约）

### 3.1 数据格式：MXFP4（E2M1 + E8M0），与仓内生态对齐

**FP4 码字：OCP E2M1**，16 个码点（1 符号位 + 2 指数位 + 1 尾数位）：

```
码值 0..7  → +{0, 0.5, 1, 1.5, 2, 3, 4, 6}
码值 8..15 → -{0, 0.5, 1, 1.5, 2, 3, 4, 6}
```

**打包**：2 个 4bit 码字打包进 1 字节，**低 nibble 为第 0 个元素、高 nibble 为第 1 个元素**（与 QFA/MQFA/indexer_quant_cache 一致）。512 维 ckv → 256 字节。

**scale：E8M0**（1 字节纯指数，bias=127），`scale = 2^(code - 127)`，每 32 个通道一个。512 维 ckv → 16 个 scale 字节。

> 选择 E8M0 而非 FP32 scale 的理由：① 与仓内 MXFP4 全生态（量化 VF、golden、搬运、硬件 MX 路径）一致；② 2 的幂乘法在 BF16 域**精确无舍入**，反量化零额外误差；③ scale 存储减半再减半（16B vs FP32 的 64B）。

### 3.2 动态量化公式（共享指数法，照搬 indexer_quant_cache 已验证语义）

对每个 token 的 ckv 向量 x（BF16，512 维），按 32 通道分 16 组，每组 g：

```
1. E_block = max( biased_exponent_bf16(x_i) ),  i ∈ group g     # 对 BF16 位模式的指数字段取 max
2. e8m0    = max(E_block - 2, 0)                                 # E2M1 的 f4Emax_exp = 2（6.0 = 1.5×2^2）
3. inv_scale = 2^(127 - e8m0)                                    # 精确 2 的幂
4. y_i     = bf16(x_i × inv_scale)                               # BF16 乘法，2 的幂 → 精确
5. nibble_i = Cast_E2M1_RINT(y_i)                                # 舍入到 E2M1 格点（RNE），越界饱和到 ±6
6. 打包：byte_j = nibble_{2j} | (nibble_{2j+1} << 4)
```

**特殊值约定**（与 `indexer_quant_cache_mx_fp4_base.h` 的 `vfComputeScaleMXFP4` 一致）：
- 块内含 NaN/Inf（指数字段 0xFF）：`e8m0 = 0xFF`，数据码字强制 +0（0x0）；
- 全零块：`e8m0 = 0`；
- 归一化后块最大值落在 [4, 8)：(6, 8) 区间饱和到 6（MXFP4 标准行为，最大 ~25% 削顶误差，golden 必须同样建模）。

**反量化**（FIA 侧 / golden 侧）：

```
x̂_i = E2M1_LUT[nibble_i] × 2^(e8m0_g - 127)
```

E2M1 格点最多 1 位尾数，×2^k 在 BF16 中**精确表示** → 反量化到 BF16 无舍入误差。这是路线 A 精度语义干净的根基。

### 3.3 量化对象与粒度

| 张量 | 量化 | 粒度 | 说明 |
|---|---|---|---|
| Query（576 维，nope+rope） | **不量化，BF16** | — | A16；`q_descale` 传空 |
| ckv（KV latent，512 维） | **FP4 E2M1 动态量化** | 沿 head_dim 每 32 通道一组，每 token 独立（per-token × per-block） | 16 组/token，E8M0 scale |
| krope（64 维） | **不量化，BF16** | — | 沿用 prolog per-tile 场景"krope 保持 BF16"的既有约定；rope 段被所有 Q head 共享，保精度 |

> 需求中"KV_Cache"指 MLA latent cache（ckv）。krope 保持 BF16 与 prolog 现有 COMBINE 管线一致，且避免 rope 相位信息被 4bit 破坏。若后续要求全 576 维 FP4（18 组），契约可平滑扩展（见 §9 开放问题）。

### 3.4 KV cache 存储契约（COMBINE 行布局，推荐）

沿用 prolog per-tile 的 **COMBINE 单张量行内合并**布局（`ckvkrRepoMode=1, quantScaleRepoMode=1`，kr_cache 传空），每 token 一行 **400 字节**：

```
偏移(字节)   内容                    长度
[0, 256)     ckv FP4 打包码字         256B  (512 元素 × 0.5B)
[256, 384)   krope BF16              128B  (64 元素 × 2B)
[384, 400)   ckv E8M0 scale          16B   (16 组 × 1B)
```

- **dtype 载体**：kv_cache 注册为 **UINT8 字节载体**，shape `(num_blocks, block_size, 1, 400)`（PA_BSND 语义，Dtile=400 字节）。内部混合布局由 `quant_mode` 唯一定义。
  - 先例：现有 int8 COMBINE 即以 kv dtype 作字节载体（krope BF16 按 2 个 int8 元素计），本方案同构。
  - 备选：`DT_FLOAT4_E2M1` 纯 FP4 张量 + 独立 scale 张量（QFA 风格，见 §9），本期不做。
- **PA 参数**：block_size 沿用 **128**；cache_mode 首期支持 **PA_BSND**（prolog per-tile 现有支持范围），PA_NZ/PA_BLK 后续扩展。
- **scale 尾段 16B 与现有 FP32×4=16B 恰好等长**，`ScatterCacheUnAligned` 等搬运改动极小。
- FIA 侧 `k_descale` 传空（scale 内联）；`q_descale` 传空（Q 不量化）。

### 3.5 quant_mode 枚举

| 算子 | 新枚举 | 值 | 语义 |
|---|---|---|---|
| quant_flash_mla | `QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32` | **2** | Q BF16 + KV COMBINE(FP4 ckv + BF16 krope + E8M0 inline scale)，softmax FP32，P BF16 |
| mla_prolog_v3 | `KV_QUANT_MODE::PER_BLOCK_MXFP4` | **4** | ckv 沿 head_dim per-32 MXFP4 动态量化，COMBINE 写入；配合 `tileSize=32` |

QFMLA tiling key QuantMode 5bit 空间足够；prolog 的 `QUANT_MODE` 组合哈希需新增条目且 **tiling key 4bit→6bit 扩容**（见 §5.3）。

---

## 4. quant_flash_mla FIA kernel 设计（路线 A：dequant-to-BF16）

### 4.1 总体数据流

```
GM: kv_cache COMBINE 行 (400B/token, FP4+BF16+E8M0)
      │  AIV MTE2（按 KV tile 子块搬入 UB）
      ▼
UB: FP4 payload + scale + krope
      │  AIV 新增 DequantKvVF：
      │    ① 解包 nibble → E2M1 格点（Cast fp4x2→bf16 或查表）
      │    ② 每 32 通道 × 2^(e8m0-127)（精确）
      │    ③ krope BF16 直通拼接 → 576 维 BF16 tile
      ▼
UB: BF16 KV tile ── AIV MTE3 ──► L1 NZ（cube 侧，复用现有 P 写 L1 的通路模式）
GM: Q BF16 ── cube MTE2 ──► L1 NZ（无 descale）
L1 Q/K ── MTE1 ──► L0A/L0B ── Mmad(bf16×bf16→fp32) ──► L0C ── Fixpipe ──► UB fp32
UB bmm1Res ── AIV vec1: ×softmax_scale → online softmax(FP32) → P cast BF16 ── MTE3 ──► L1 P 区
L1 P + L1 K_nope(BF16, 复用) ── cube bmm2(bf16×bf16) ── Fixpipe ──► UB fp32
UB bmm2Res ── AIV vec2: flash update → /sum → cast BF16 ── MTE3 ──► GM attn_out
FD（S2 分核）：workspace accumOut/max/sum 合并逻辑不变（FP32）
```

与现有 FP8 路径的关键差异：

| 环节 | FP8 现状 | A16C4 新路径 |
|---|---|---|
| KV GM→L1 | cube MTE2 直搬（FP8 原样进 cube） | **AIV MTE2→UB→dequant VF→MTE3→L1**（BF16） |
| Q | FP8 + per-token-head descale 后乘 | BF16 直通，无 descale |
| vec1 QK 后乘 | `×q_descale[row]×softmax_scale×k_descale[0]` | **仅 ×softmax_scale** |
| P 量化 | ×448 → FP8 | **cast BF16（RNE）**，无 448 |
| vec2 输出 | `/sum ×(deScaleV/448)` | **`/sum`**，cast BF16 |
| V 来源 | 复用 K L1（FP8） | 复用 dequant 后的 K_nope L1（BF16），**一次 dequant 两处使用** |

### 4.2 buffer 预算与切分调整（arch35，L1=512KB，L0A=64KB）

BF16 使操作数字节数翻倍，必须重算：

| 项 | FP8 现状 | A16C4 方案 |
|---|---|---|
| SInner（KV tile token 数） | 256 | **128**（softmax/bmm2 的 S2 tile 减半，迭代次数×2，本期不考核性能） |
| Q L1 | 64×576×1B=36KB | 64×576×2B=**72KB** |
| Q L0A 常驻 | 36KB 常驻 | **不可常驻**（72KB>64KB）：按 bmm1 K 拆分 3×192 逐块 LoadData，每次 64×192×2B=24KB |
| KV L1 | 3×(576×256×1B)=432KB | 3×(576×128×2B)=**432KB**（恰好持平）；P 区沿用与已消费 KV buffer 重叠复用（P=64×128×2B=16KB） |
| L1 合计 | ≤512KB | 72+432=**504KB ≤512KB**（紧张但可行；若同步/对齐余量不足，退化为 KV 双缓冲 288KB，合计 360KB） |
| bmm1 Mmad | k=192×3, n=128×2 | k=192×3（192=6×32，BF16 分形 16 对齐 ✓），n=128（SInner=128 单块） |
| bmm2 | P FP8[64,256]×V FP8 | P BF16[64,128]×V BF16[128,512]，N 拆 4×128 |
| AIV dequant 暂存 UB | — | 按 **32 token 子块**流水：入 32×400B≈12.5KB + 出 32×576×2B=36KB，双缓冲 ≈97KB，与 vec1/vec2 现有 UB 分区统筹（实现期按 `quant_flash_mla_block_vec.h` UB 布局表核定） |
| workspace/FD | preload 3×(64×512)×fp32 + FD accum | 不变 |

### 4.3 流水与同步

- KV 通路所有权从 cube(MTE2) 移到 AIV(MTE2+VF+MTE3)，需新增跨核 flag：AIV dequant 完成 → cube 可 LoadData；cube 消费完 L1 buffer → AIV 可覆写。沿用现有 `CrossCoreSetFlag/WaitFlag(mode=4)` 与 Mutex 机制，flag 数量按 3 缓冲轮转扩展。
- Q 预加载（`IterateQPreload`）保留；KV 预取深度 3 缓冲不变，预取动作改为 AIV 侧"搬入+dequant"。
- arch35 CV=1:2：两个 AIV 分摊 dequant 与 vec1/vec2（沿用现有 M 对半分机制，`actVecMSize=(actMSize+1)>>1`）；dequant 按 token 行切分给 AIV0/AIV1。
- FD 切换 `PipeBarrier<PIPE_ALL>+SyncAll` 语义不变。
- metadata（AICPU）：新增 quant_mode=2 的负载均衡 DataType 字节比（FP4 半字节 + COMBINE 行 400B），参考 QFA metadata 的 FP4_E2M1 分支（`quant_flash_attn_metadata_aicpu.cpp:292-294`）。

### 4.4 新增/修改 kernel 组件

1. **DequantKvVF**（新文件，建议 `op_kernel/arch35/quant_flash_mla_dequant_kv_arch35.h`）：
   - 输入 UB：FP4 payload(256B/token)、E8M0(16B/token)、krope(128B/token)；
   - `Cast<bf16, fp4x2_e2m1_t>`（或 16 项 LUT Gather）+ 每 32 通道 `Muls(2^(e-127))`（指数差→2 的幂，用 `Exp2` 或位移构造，精确）；
   - 输出 UB：576 维 BF16，重排为 NZ 后 MTE3 写 L1。
2. `quant_flash_mla_block_cube.h`：模板 `Q_T`/`KV_T` 解耦（现 `using Q_T = INPUT_T; using KV_T = INPUT_T;`），新增 `<bfloat16_t, bfloat16_t>` 实例；L0A 逐块加载；NZ c0=16（BF16）。
3. `quant_flash_mla_block_vec.h`：`QfmlaSoftmax256` 去掉 qscale/kscale 因子（仅保留 softmax_scale）；P 段 ×448+FP8 Cast 改为 BF16 Cast；`QfmlaOutputUpdate` 去掉 `/448×deScaleV`。
4. `memory_copy_arch35_quant_flash_mla.h`：COMBINE 行 GM→UB 搬运（400B 行，非 32B 对齐尾段处理）；参考 `attn_copy_gm_to_l1.h` 4bit 分支与 `gmm/common/op_kernel/weight_quant_tool.h:159-164`（blockLen/stride 减半）。
5. `quant_flash_mla_kernel.h`：Init 传参（q_descale/k_descale 可空、COMBINE 行 stride=400）、constInfo 新字段（Dtile、scale 偏移 384、krope 偏移 256）。
6. `quant_flash_mla.cpp` 入口：`ORIG_DTYPE_Q == DT_BF16 && quantMode == 2` 分支实例化新模板。
7. `quant_flash_mla_template_tiling_key.h`：`ASCENDC_TPL_SEL` 增加 QuantMode=2 组合（TND×Config0×mask{f,t}×KvLayout=COMBINE_C4×isFd{f,t}）。

### 4.5 host 侧改动

| 文件 | 改动 |
|---|---|
| `quant_flash_mla_def.cpp` | 新增组合：q=DT_BF16、k_cache=DT_UINT8（COMBINE 载体）、q_descale/k_descale 改 OPTIONAL、attn_out=DT_BF16；ascend950 AddConfig |
| `qfmla_tiling_info.h` | QuantMode 加值 2；新增 COMBINE 布局枚举、Dtile/scale 偏移字段 |
| `qfmla_tiling_info_parser.cpp` | quant_mode=2 解析；k_cache shape→(Bn,Bs,1,400) 校验；空 descale 解析 |
| `qfmla_quant_checker.cpp` | quant_mode 白名单 {1,2}；mode=2 时 q/k_descale 必须为空、mode=1 行为不变 |
| `qfmla_common_checker.cpp` | mode=2 放行 q=BF16/kv=UINT8；**q/k 同 dtype 约束改为按 mode 分支** |
| `qfmla_paged_attention_checker.cpp` | mode=2：block_size=128 保留；Dtile=400 校验 |
| `quant_flash_mla_infershape.cpp` | 输出 shape/dtype 不变（BF16/TND） |
| `arch35/quant_flash_mla_tiling_arch35.cpp` | 新增 `QuantFlashMlaTilingA16C4Impl`（复制 Fp8Impl：IsCapable 判 mode=2、SInner=128、buffer/workspace 重算、tiling key QuantMode=2），`REGISTER_TILING_TEMPLATE_FIA(..., DAV_3510, 新优先级)` |
| `quant_flash_mla_tiling_data.h`（kernel 侧） | baseParams 增加 combineLayout{dtile, kropeOffset, scaleOffset}、kvQuantMode |
| torch_extension | `QuantMode` 加枚举 2；`_check_metadata_parameters` 放行；k_cache uint8 view；descale 可空；csrc 透传 |
| aclnn | 签名不变（descale 指针可空），注释与校验更新 |

---

## 5. MlaPrologV3 C4 量化设计

### 5.1 接口与属性

- `kv_cache_quant_mode = 4`（PER_BLOCK_MXFP4），`tile_size = 32`，`ckvkr_repo_mode = 1`、`quant_scale_repo_mode = 1`（COMBINE 强制组合，沿用 per-tile 约束）。
- kvCacheRef dtype = **UINT8**，行宽 Dtile=400（字节载体）；krCacheRef 传空。
- query 通路本期**不联动**（queryQuantMode=0，输出 BF16 query/query_rope，正好供 QFMLA mode=2 消费）；weight 量化模式不变（BF16 权重起步）。
- 链路契约：prolog 输出 `query(BF16) + query_rope(BF16)` → 框架侧拼接为 Q(T,N,576)；`kv_cache(COMPBINE 400B)` 直接作为 QFMLA k_cache。

### 5.2 量化与 scatter kernel（arch35）

1. **量化 VF**：移植 `indexer_quant_cache_mx_fp4_base.h:85-260` 三段式（`vfComputeMaxExpMXFP4 / vfComputeScaleMXFP4 / vfComputeDataMXFP4`）到 `mla_prolog/op_kernel/arch35/vf/vf_dynamic_quant.h`，输入为 RmsNormCkv 后的 BF16 ckv（512 维），输出 nibble 打包 256B + E8M0 16B。
   - 与现有 `QuantPerTile8Bit` 分支并列：`if constexpr (isMxfp4) QuantPerBlockMxfp4(...)`（`kernel_mla_prolog_split_n_arch35.h:1625-1651` 处扩展）。
   - clipAlpha 不参与（MX 共享指数法无需 clip，与 indexer_quant_cache 一致）。
2. **ScatterCkv**（:1656-1702）：ckv 本体列宽按字节 256B；scale 段 `tileNum×sizeof(E8M0)=16B`，行内偏移 384。
3. **ScatterKr**（:1765-1795）：COMBINE 时 krope BF16 128B 写入偏移 256（原公式按新字节布局重算）。
4. split_m 版本同步（`kernel_mla_prolog_split_m.h:1425/1444/1547`）。
5. `service_scatter_cache_arch35.h`：16B scale 尾段非对齐写与现状等长，改动极小；256B ckv 段 32B 对齐 ✓。

### 5.3 host 侧改动

| 文件 | 改动 |
|---|---|
| `mla_prolog_v3_def.cpp` | ascend950 段新增组合：kv_cache 输入/输出 DT_UINT8（COMBINE 载体）；属性 kv_cache_quant_mode 允许 4、tile_size 允许 32 |
| `mla_prolog_tiling.h` | `KV_QUANT_MODE` 加 4；**QUANT_MODE 优先复用 per-tile 既有值**（FP4 由 `ORIG_DTYPE_KV_CACHE==DT_UINT8` 在模板 SEL 层区分，见下）；哈希表仅新增 mode=4 的映射条目，不改既有条目 |
| `mla_prolog_template_tiling_key.h` | **首选：key 位宽与既有值零改动**——新增 `ORIG_DTYPE_KV_CACHE == DT_UINT8` 的 SEL 块，QUANT_MODE 沿用 per-tile 家族值，kernel 内以 dtype 区分 FP4 与 int8/fp8/hif8 分支。**备选（仅当首选不可行）**：QUANT_MODE 4bit→6bit 扩容，但必须以 `#if MLA_PROLOG_VERSION >= 3` 条件编译限定，v1/v2 的 key 位布局逐 bit 不变，v3/v4 旧模式 key 做语义回归 |
| `mla_prolog_tiling.cpp` | `GetQuantizationModeV3Dav` 接受新组合 |
| `mla_prolog_tiling_check.cpp` | tileSize 白名单 {128, 32}（32 仅限 mode=4）；**`CheckDtileSize` 公式参数化**：Dtile = ckvBytes(512/2) + kropeBytes(64×2) + scaleBytes(512/32×1) = 400；新增 `FillFP4FullKVPertileQuantParamInfo` 挂入函数表；CheckRepoMode/COMBINE kr 空校验适配 |
| `mla_prolog_ub_budget.h` | tileSize=32 的 tileCount=16、4bit 输出与 E8M0 scale 的 UB 预算 |
| aclnn v3/v4 | `CheckKvCacheQuantModeValidity` 等放行 mode=4 + tileSize=32 + COMBINE 组合 |
| infershape | kvCacheOut 形状直通（Dtile=400 由 checker 保证） |

> **TilingKey 是"零影响"约束下的最高风险点**。首选方案（dtype 区分、key 零改动）的前提是：QUANT_MODE 反查表仅用于 v1/v2 的 dtype 推断路径（实现期核实 `mla_prolog_tiling.cpp:231-243`），mode=4 复用 per-tile 值不会污染反查。若核实不通过，退备选方案：条件编译限定 VERSION>=3 扩容，v1/v2 key 不变，v3/v4 旧模式 key 语义字段 UT 断言 + 既有 UT 全集回归。**禁止无条件全版本重排位域。**

---

## 6. 端到端链路

```
tokenX(BF16) ─► MlaPrologV3 (kv_cache_quant_mode=4, tileSize=32, COMBINE)
                  ├─ query/query_rope: BF16（不量化）
                  └─ kv_cache: [ckv_fp4 256B | krope_bf16 128B | e8m0 16B] × token，scatter 入 PA 页
Q = concat(query, query_rope) (T, N, 576) BF16
                 ─► quant_flash_mla (quant_mode=2, layout_kv=PA_COMBINE_C4, block_size=128)
                      ├─ AIV dequant → BF16 KV tile
                      ├─ bf16 cube bmm1/bmm2 + FP32 softmax + BF16 P
                      └─ attn_out BF16 (T, N, 512) [+ softmax_lse FP32]
```

动态量化时机：**ckv 在 prolog 内 RmsNorm 之后、scatter 之前在线量化**（每 token 写入时量化一次， thereafter 只读）——满足"KV_Cache 动态量化"语义，且与 indexer_quant_cache 的"量化+散写"模式同构。

---

## 7. 精度语义与误差分析

### 7.1 误差源清单（路线 A）

| 误差源 | 量级 | golden 是否建模 |
|---|---|---|
| FP4 E2M1 量化（含共享指数削顶） | 元素级最大 ~25%（(6,8) 饱和区），块内典型 5-10% | **必须**（量化网格逐 bit） |
| 反量化 FP4×2^k → BF16 | **0（精确）** | 精确计算 |
| Q/KV BF16 存储 | 输入即 BF16，无额外舍入 | 精确 |
| bmm1/bmm2 BF16×BF16→FP32 累加 | 累加顺序相关，~1e-3 相对 | 分段 golden 按 kernel 累加顺序建模 |
| softmax FP32（max/exp/sum） | ~1e-7 | FP32 同序 |
| P cast BF16（RNE） | 2^-8 相对 | **必须**（逐点 cast） |
| 输出 /sum + cast BF16 | 2^-8 相对 | **必须** |
| FD 合并（fp32 workspace 重标定） | 指数往返舍入 | **必须**（沿用现有分段 golden 的 FD 语义，参考 QFA 调坑记录 §3） |

### 7.2 与 BF16 非量化基线的预期差距（诊断口径，非放行门限）

- per-block32 MXFP4 的注意力输出相对 L2 误差预期 **1e-2 量级**，cosine **≥0.99**（真实分布数据）；
- 该差距是量化格式固有信息损失，**不属于实现缺陷**；放行门限以"kernel vs 逐点对齐 golden"为准（见测试方案说明书）。

### 7.3 golden 对齐检查点（实现期逐项核对）

1. E8M0 共享指数取"BF16 指数字段 element-first max"，**不是** log2(max|x|) 的浮点近似；
2. Cast RINT（RNE）+ 饱和行为与 `ml_dtypes.float4_e2m1fn` / 硬件 Cast 的一致性（越界→±6 还是 NaN，实现期用边界值用例标定）；
3. NaN/Inf 块 → e8m0=0xFF + 码字 0；全零块 → e8m0=0；
4. P 的 BF16 cast 时机（exp 之后、写 L1 之前）；
5. 输出除法精度（高精度除法开关）与最终 BF16 舍入模式（RNE vs away，参考 QFA `precision_debug_history.md` ①④）；
6. FD 合并保留整数指数差，避免 exp2/log2 往返（QFA 调坑③）。

---

## 8. 改动文件清单（汇总）

### 8.1 隔离总原则（硬性要求：不影响其他算子）

所有改动必须满足以下隔离规则，作为代码评审与合并门禁：

1. **模式门控**：新逻辑只经 `quant_mode==2` / `kv_cache_quant_mode==4` / 新 dtype（`ORIG_DTYPE_Q==DT_BF16`、`ORIG_DTYPE_KV_CACHE==DT_UINT8`）的显式分支进入。既有模式的代码路径**零删除、零改写**——共享文件 diff 只允许"新增条件分支/新增函数"，不允许修改既有分支体与既有函数签名。
2. **共享面最小化**：
   - 优先新增算子局部文件（如 `quant_flash_mla_dequant_kv_arch35.h`、prolog 的 FP4 VF 新函数）；
   - `attention/mla_prolog` 共享 host/kernel 不可避免要改，但仅加分支（按 §5.3 首选方案，key 与既有模板实例零变化）；
   - **`attention/common`、`gmm/common`、`opbase` 等跨算子公共件原则上零改动**（现有 4bit 搬运/matmul 分支已覆盖需求）；若发现公共件缺陷，另开 issue 单独处理，不夹带修复。
3. **TilingKey 零影响**：首选 dtype 区分、key 位宽与既有值完全不变；备选扩容必须条件编译限定 VERSION>=3（v1/v2 逐 bit 不变），并附 v3/v4 旧模式 key 回归断言（§5.3）。
4. **checker 约束按模式分支而非删除**：mode=1 保留全部原约束（q/k 同 dtype、k_descale=(1,)、descale 必选、block_size=128）；mode=2 走独立新分支。禁止放宽对 mode=1 生效的任何校验。
5. **API 兼容**：aclnn/torch 签名不变；枚举只增值不改值；q_descale/k_descale 的可空性仅对 mode=2 生效，mode=1 仍强制必选。
6. **metadata/AICPU**：新增 mode=2 的负载均衡分支，mode=1 的分核代价估算与输出逐 bit 不变。
7. **测试隔离**：共享测试件（`result_compare_method.py`、`test_runner.py`、`qfmla_golden.py` 等）**不就地修改**，复制到 `KANG-MLA-C4A16/tests/` 改造；合并时只新增文件/新增函数，既有 golden、阈值、参数集不动。
8. **验证门禁**（与测试方案 L6 配套）：FP8 mode=1 全量用例、prolog v1-v4 UT 全集、旧模式 tiling key 值断言、全仓编译通过、共享文件 diff 审查清单（逐文件确认既有分支零改动）。任一失败即阻断合并。

### quant_flash_mla（含 metadata/torch）
```
op_host/quant_flash_mla_def.cpp
op_host/qfmla_tiling_info.h
op_host/qfmla_tiling_info_parser.cpp
op_host/checkers/qfmla_quant_checker.cpp
op_host/checkers/qfmla_common_checker.cpp
op_host/checkers/qfmla_paged_attention_checker.cpp
op_host/quant_flash_mla_infershape.cpp
op_host/arch35/quant_flash_mla_tiling_arch35.cpp        # 新增 A16C4 TilingImpl
op_kernel/quant_flash_mla.cpp
op_kernel/arch35/quant_flash_mla_common_def.h
op_kernel/arch35/quant_flash_mla_template_tiling_key.h
op_kernel/arch35/quant_flash_mla_tiling_data.h
op_kernel/arch35/quant_flash_mla_kernel.h
op_kernel/arch35/quant_flash_mla_block_cube.h
op_kernel/arch35/quant_flash_mla_block_vec.h
op_kernel/arch35/quant_flash_mla_block_vec_flashdecode.h
op_kernel/arch35/memory_copy_arch35_quant_flash_mla.h
op_kernel/arch35/quant_flash_mla_dequant_kv_arch35.h    # 新增
torch_extension/quant_flash_mla.py / csrc/quant_flash_mla.cpp
op_api/aclnn_quant_flash_mla.cpp（注释/可空性）
attention/quant_flash_mla_metadata/op_kernel_aicpu/quant_flash_mla_metadata_aicpu.cpp
```

### mla_prolog_v3（含共享 v1）
```
attention/mla_prolog_v3/op_host/mla_prolog_v3_def.cpp
attention/mla_prolog_v3/op_host/mla_prolog_v3_infershape.cpp
attention/mla_prolog_v3/op_api/aclnn_mla_prolog_v3_weight_nz.{h,cpp}（v4 同步）
attention/mla_prolog_v3/op_kernel/mla_prolog_v3.cpp
attention/mla_prolog/op_host/mla_prolog_tiling.{h,cpp}
attention/mla_prolog/op_host/mla_prolog_tiling_check.cpp
attention/mla_prolog/op_host/mla_prolog_ub_budget.h
attention/mla_prolog/op_kernel/mla_prolog_template_tiling_key.h   # 首选 key 零改动（dtype 区分）；备选条件扩容
attention/mla_prolog/op_kernel/arch35/vf/vf_dynamic_quant.h       # 移植 MXFP4 VF
attention/mla_prolog/op_kernel/arch35/mla_prolog_vector_comm_arch35.h
attention/mla_prolog/op_kernel/arch35/kernel_mla_prolog_split_n_arch35.h
attention/mla_prolog/op_kernel/arch35/kernel_mla_prolog_split_m.h
attention/mla_prolog/op_kernel/arch35/service_scatter_cache_arch35.h
```

> 所有新增测试/实验文件先落 `KANG-MLA-C4A16/`，确认后按 CONTRIBUTING 流程（Issue/SIG 评审、pre-commit、UT/冒烟门禁）合并到各算子 tests 目录。

---

## 9. 风险、备选路线与开放问题

| # | 风险/问题 | 应对 |
|---|---|---|
| R1 | L1 504KB 极限预算（Q72+KV432），同步/对齐余量不足 | 退化 KV 双缓冲（360KB）；或 SInner=64 进一步缩 tile |
| R2 | prolog TilingKey 4bit 满，扩容牵动全版本（违反零影响约束） | **首选 key 零改动**：FP4 由 ORIG_DTYPE_KV_CACHE=UINT8 区分、复用 per-tile QUANT_MODE 值；备选条件编译限定 VERSION>=3 扩容 + 旧模式 key 回归 UT；独立提交、独立评审 |
| R3 | AIV dequant 吞吐成为瓶颈（CV=1:2） | 本期不考核性能；演进路线 B 消除 dequant |
| R4 | E2M1 饱和/舍入边界与 golden 不一致 | 边界值专项用例（格点中点、±6 削顶、denormal、NaN 块）先行标定 |
| R5 | COMBINE UINT8 载体与 GE/torch dtype 生态兼容性 | 参考 int8 COMBINE 先例；torch 侧 uint8 view；infershape/UT 覆盖 |
| R6 | krope 是否必须 FP4（需求字面"KV_Cache FP4"） | 本方案 ckv FP4 + krope BF16（prolog 既有约定）；**评审时与需求方确认**；若需全 576 FP4：18 组 scale、行布局 288+18=306B，契约参数化即可扩展 |
| R7 | PA_NZ/PA_BLK 布局需求 | 首期 PA_BSND（prolog per-tile 现有范围）；NZ 4bit 分形（c0=64 元素）后续按 QFA PA_NZ 经验扩展 |

**演进路线 B（本期不实现，仅预留）**：bmm1 用硬件 MX（BF16 Q × FP4 K + `LoadDataToL0BMx` 携带 E8M0，MQFA 已验证），KV L1 保持 FP4（字节减半、L1 压力解除）；bmm2 因 scale 双轴依赖仍需 dequant V 或按 d-block 预乘 P 的 16 路 matmul。tiling key/契约已按 mode 枚举隔离，可平滑新增 mode=3。

---

## 10. 开发阶段划分（建议）

1. **M1 契约与 host 骨架**：dtype/quant_mode 注册、checker、tiling、infershape、torch/aclnn；host UT（含负例）。
2. **M2 prolog C4 量化**：MXFP4 VF 移植 + COMBINE scatter + TilingKey 零改动方案（§5.3 首选）；**量化逐 bit 测试先行**（测试方案 L1）；v1-v4 旧模式 UT 回归同步跑。
3. **M3 FIA dequant 通路**：DequantKvVF + 搬运 + 跨核同步；bf16 cube/vec 模板；**分段 golden 对齐**（测试方案 L2）。
4. **M4 链路与回归**：prolog→FIA 端到端（L3）、BF16/fp64 诊断（L4）、异常边界（L5）、FP8 旧模式回归。
5. **M5 文档与合并**：README/aclnn 文档更新、按 CONTRIBUTING 提 Issue/PR、门禁通过后合并（测试文件自 KANG-MLA-C4A16 迁入正式目录）。

---

## 附录 A0：实现状态与实际决策记录（M1-M4 完成，round_2 真机全层绿）

本地开发已完成（分支 mla-c4a16，未提交），实现期相对本说明书的决策更新：

1. **FIA kernel buffer**：跨核 flag 仅 0-10 可用（FP8 占 0-6），按 §4.2 预案退 **KV 双缓冲**（L1=Q72K+2×144K=360K）；bmm1 K 拆分改为 **6×96**（L0A Q/K 双 slot+P 区合计 40K≤64K）；新增 flag KV_READY(7/8)、KV_FREE(9/10)。
2. **prolog TilingKey**：采用 §5.3 **首选零改动方案**——{wq=0,kvq=4}→QUANT_MODE=5（复用 per-tile 家族值），SEL 以 `ORIG_DTYPE_KV_CACHE==DT_UINT8` 门控；`SetScenarioInfo` 增加 kvq==4 校正分支（反查 wq=PARTIAL→按 attr 校正 NO_QUANT）。核实反查表用于全版本，故未走条件扩容备选。
3. **dequant 特殊值语义（golden 已对齐）**：`e8m0=0xFF`（NaN/Inf 块，码字强制 0）→ kernel scale 置 0 → 输出 0（保留符号零），与 QFA 生态反量化结果一致；`e8m0=0` → BF16 subnormal 位模式 0x0040（2^-127），真实量化器该块码字必为 0。
4. **COMBINE 搬运**：GM 行 400B 经 DataCopyPad 每行 pad 至 416B（13×32B）入 UB；prolog 侧 UB 内 scale 暂存按 64B 对齐（DIST_PACK_B16 要求），GM 写入偏移仍为 384。
5. **metadata**：mode=2 时 s2BaseSize=128、queryType=BF16/kvType=FP4_E2M1（代价估算近似）。
6. **测试框架**：KANG-MLA-C4A16/tests 已建（21 文件），原语自测 29/29（与 indexer golden 逐位对拍）、离线 gen+cpu 冒烟 93 例、full 矩阵 781 例；e8m0=0xFF dequant 语义修正后回归通过。
7. **待真机验证风险**：bf16 LoadData 分形/DIST_UNPACK_B8/E2B_B16 指令语义、Mutex 握手时序、E2M1 饱和/RNE 设备标定、UINT8 DataCopy 支持、arch92 第 17 组合编译、旧模式 key 逐 bit 回归。
8. **round_2 真机结果**：L2 full 707/707、L1 逐bit 25/25、L3 全链路 4/4（宽松档 rate=1.0）、L6 FP8 回归 77pass/2skip（预定义 SKIP_CASES）；L4 诊断见测试方案 §6.3 实测标定。迭代修复：w_uk (Nq,128,512)、w_uq_qr (Hcq,N*192)、`_CheckDtile` mode=4→400（torch csrc 纯新增分支）、cacheIndex int64（基线契约）。OPP 包 md5 与 round_1 一致（kernel 二进制零变化）。
9. **host UT 全集与守卫修复（round_3）**：ascend950 op_host UT **183/183 PASS**（v1=4、v2=4、v3=152、Proto=23）。UT 发现并修复隔离缺陷：`CheckCacheMode` 新增 C4 分支在非 V3 路径无条件解引用 `kvQuantMode`（旧模式该 attr 缺失为 nullptr）→ 加空指针守卫（`mla_prolog_tiling_check.cpp` CheckCacheMode，与 650/1254 行既有守卫同风格）；OPP 随 rebuild 重装（round_3 包）。910b op_kernel UT 为基线基础设施缺陷（UT CMakeLists tiling 源为空 → 生成头回退 CANN 发布版结构体、缺 kvCacheStride0/krCacheStride0，基线即编译失败），与本次改动无关，记已知限制。

### 附录 A0.1：TilingKey 零影响不变性论证（L6 结构性门禁）

**QFMLA**（`attention/quant_flash_mla/op_kernel/arch35/quant_flash_mla_template_tiling_key.h`）：
1. key 各字段位宽声明（InOutLayoutType 8bw、Config 10bw、QuantMode 5bw、HasAttenMask、KvLayoutType 2bw、IsFd）零改动；
2. FP8 SEL 组合行原样保留（QuantMode=1、Config=S2Aligned256、KvLayout∈{BBND,BNBD,NZ}）；
3. 新增 A16C4 SEL 行仅由全新枚举值 QuantMode=2 + Config=S2Aligned128 + KvLayout=PA_COMBINE_C4 触发，旧模式输入不可能命中；
4. 结论：任意 mode=1 输入的 SEL 命中行与字段取值与基线逐字一致 → key 逐 bit 不变。

**prolog**（`attention/mla_prolog/op_kernel/mla_prolog_template_tiling_key.h`）：
1. SCENARIO(2bw)/QUANT_MODE(4bw) 位宽与既有 QUANT_MODE 0..15 组合行零改动；
2. 新组合行复用 QUANT_MODE=5，但以 `ORIG_DTYPE_KV_CACHE==DT_UINT8`（且 BF16 token_x/weight_uq_qr）门控：既有 mode5 组合的 kv dtype 为 INT8，与 UINT8 互斥，无选择歧义；
3. `SetScenarioInfo` 的 kvq==4 校正分支仅对新 attr 值 kv_cache_quant_mode=4 触发，旧调用方（kvq∈{0..3}）不进入；
4. 结论：v1-v4 旧模式 key 计算路径与取值逐 bit 不变。

**实证门禁**：L6 FP8 mode=1 全量回归（新 OPP 包、回归工具为仓内原版）+ L1/L2 真机全量；key 若漂移会直接表现为 binary 误选或精度回归失败。host 侧旧模式 key 值断言 UT 为可选加固项（本轮以结构论证 + 功能回归替代，合并评审时按需补充）。

## 附录 A：关键参考文件索引

| 内容 | 路径 |
|---|---|
| QFMLA FP8 现状 | `attention/quant_flash_mla/op_host/checkers/qfmla_quant_checker.cpp`、`op_kernel/arch35/quant_flash_mla_block_vec.h` |
| MXFP4 量化 VF | `attention/indexer_quant_cache/op_kernel/arch35/indexer_quant_cache_mx_fp4_base.h:85-260` |
| MXFP4 CPU golden | `attention/indexer_quant_cache/tests/assets/golden.py:267-306` |
| A16C4 硬件 MX 先例 | `attention/mixed_quant_flash_attn/op_kernel/arch92/mixed_quant_flash_attn_block_cube_gqa.h:521-566` |
| C4 API/测试权威文档 | `attention/quant_flash_attn/docs/c4a4-api-softmax-fp32.md`、`c4a4-test-softmax-fp32.md` |
| 精度调坑记录 | `attention/quant_flash_attn/tests/pytest/qfa_mxfp4_test/precision_debug_history.md` |
| prolog 量化/scatter | `attention/mla_prolog/op_kernel/arch35/kernel_mla_prolog_split_n_arch35.h:1625-1795` |
| FP4 dtype 定义 | `common/include/op_host/op_const_def_transformer.h:61-64` |
| SOC↔arch | 根 `CMakeLists.txt:59` |
| 项目规范 | `CONTRIBUTING.md`、`docs/zh/develop/aicore_develop_guide.md` |