/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file vf_mxfp4_quant_arch35.h
 * \brief C4 (kv_cache_quant_mode=4, PER_BLOCK_MXFP4) dynamic quantization primitives for MlaPrologV3.
 *
 * BF16-scale 版（替换 E8M0 共享指数）：满量程映射 scale = bf16(amax/6)，对齐框架
 * kv_compress_epilog quant_mode=2 的 nope group32 动态量化语义（amax 归约 + 直接倒数 inv=bf16(6/amax)）。
 * One MX block = 32 elements -> one BF16 scale (2B); two E2M1 values packed per byte
 * (low nibble = element 0, high nibble = element 1).
 *
 * 量化数学（逐位契约，golden 须同序建模）：
 *   amax    = max(|x_g|)（BF16 位模式 abs-max，非负浮点位序等价数值序）
 *   scale   = bf16(amax * f32(1/6))（Muls f32 → CAST_RINT bf16）
 *   inv     = bf16(f32(6) / amax)（Div f32 masked amax!=0 → CAST_RINT bf16，直接倒数）
 *   code    = E2M1(bf16(x * inv)) RNE + 饱和 ±6
 * 特殊块约定：
 *   全零块   -> scale=1.0、inv=0 → 码字 ±0（保留符号）；
 *   NaN/Inf 块 -> scale=0、inv=0，乘积 NaN lane 归零 → 码字 ±0（避免 NaN 传播）。
 *
 * 存储约定（只用已验证原语，dav_3510）：
 *   逐 chunk(64元素=2组) 计算 scale/inv；scale 2 值 StoreAlign(mask16 整 32B 槽) 写 scratch 区 scale 槽
 *   （槽距 32B，与 inv 槽同区——行内区域会被后续阶段覆盖，不可作中转），包装器标量桥接
 *   GetValue/SetValue 紧凑到行尾 compact 32B，scatter 单次 32B 搬 GM；
 *   inv 重复 2 份 StoreAlign(mask16) 写 scratch inv 槽（槽距 32B），pass2 DIST_E2B_B16 对齐加载广播（每值 32 lane）。
 *   注意：LoadAlign/StoreAlign 地址须 32B 对齐且掩码须整槽（小掩码/非对齐存储落垃圾或 trap）；
 *   UpdateMask 为 POST_UPDATE 消耗语义，计数变量须逐 chunk 重新初始化；
 *   VF 向量 store → 标量 GetValue 跨管道可见性须 PipeBarrier<PIPE_ALL> + DataSyncBarrier<UB>。
 */

#ifndef VF_MXFP4_QUANT_ARCH35_H
#define VF_MXFP4_QUANT_ARCH35_H

#include "kernel_tensor.h"

namespace MlaProlog {

// MX量化一个块的元素数量为32个，即1个BF16 scale对应32个x的元素
constexpr int64_t MX_BLOCK_SIZE_MXFP4_PROLOG = 32LL;
// 一个 fp4 对齐块 = 64 元素（= 32B fp4），含 2 个 group32
constexpr uint32_t FP4_CHUNK_ELEMS_PROLOG = 64U;
constexpr uint32_t GROUPS_PER_CHUNK_PROLOG = 2U;
// scale/inv 槽距（bf16 元素数）：16 个 bf16 = 32B，保证 StoreAlign/LoadAlign 对齐
constexpr uint32_t SLOT_B16_PROLOG = 16U;
constexpr uint16_t BF16_ABS_MASK_PROLOG = 0x7FFF;   // 清 bf16 符号位（|x| 位模式）
constexpr uint16_t BF16_EXP_MASK_PROLOG = 0x7F80;   // bf16 指数字段（全 1 = Inf/NaN）
constexpr uint16_t BF16_MANT_MASK_PROLOG = 0x007F;  // bf16 尾数字段
constexpr float FP4_E2M1_MAX_VAL_PROLOG = 6.0f;     // E2M1 最大可表示幅值
constexpr uint32_t UB_BLOCK_BYTES_MXFP4_PROLOG = 32U;

// bf16 -> f32（偶数 lane 展开）
constexpr AscendC::Reg::CastTrait castTraitB162B32EvenProlog = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
// f32 -> bf16（RNE，不饱和）
constexpr AscendC::Reg::CastTrait castTraitB322B16EvenProlog = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};
// bf16 -> E2M1（已 clamp ±6，RNE）
constexpr AscendC::Reg::CastTrait castTraitBf16toFp4Prolog = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline uint32_t RoundUpMxfp4Prolog(uint32_t num)
{
    constexpr uint32_t elemNum = UB_BLOCK_BYTES_MXFP4_PROLOG / static_cast<uint32_t>(sizeof(T));
    return ((num + elemNum - 1U) / elemNum) * elemNum;
}

// COMBINE 行内 scaleTemp 基址偏移：紧跟 ckv FP4 payload（ckvBytes）。
// scaleTemp 每 chunk 一个 32B 槽（前 4B 为 2 个 BF16 scale），scatter 侧按 4B 小块搬到 GM scale 段。
// 量化与 scatter 两侧必须用同一公式（同一行基址）计算，保证读到同一位置。
__aicore__ inline uint32_t Mxfp4PrologScaleOffset(uint64_t rowBaseAddr, uint32_t ckvBytes)
{
    (void)rowBaseAddr;
    return ckvBytes;
}

// 每 chunk(64元素)：abs-max → scale/inv；scale 2 值写 scaleTemp 槽，inv 重复 2 份写 scratch 槽
template <typename TX>
__simd_callee__ inline void Mxfp4PrologScaleToScratch(__ubuf__ TX* scaleSlotAddr, __ubuf__ TX* invSlotAddr,
                                                     AscendC::Reg::RegTensor<uint16_t>& amaxBits,
                                                     AscendC::Reg::RegTensor<float>& six,
                                                     AscendC::Reg::RegTensor<float>& oneF32,
                                                     AscendC::Reg::RegTensor<float>& zeroF32,
                                                     AscendC::Reg::RegTensor<float>& infF32,
                                                     AscendC::Reg::MaskReg maskK)
{
    static constexpr AscendC::Reg::DivSpecificMode divMode = {AscendC::Reg::MaskMergeMode::ZEROING, false};
    // 32B 对齐整槽存储（mask16）：小掩码/非对齐 StoreAlign 不可靠（落垃圾或 trap）
    uint32_t s16 = SLOT_B16_PROLOG;
    AscendC::Reg::MaskReg mask16 = AscendC::Reg::UpdateMask<TX>(s16);
    AscendC::Reg::RegTensor<uint16_t> amaxSpread;
    AscendC::Reg::RegTensor<uint16_t> dummy;
    AscendC::Reg::RegTensor<float> amaxF32;
    AscendC::Reg::RegTensor<float> scaleF32;
    AscendC::Reg::RegTensor<float> invScaleF32;
    AscendC::Reg::RegTensor<TX> scaleBf16;
    AscendC::Reg::RegTensor<TX> invScaleBf16;
    AscendC::Reg::RegTensor<TX> scaleConsec;
    AscendC::Reg::RegTensor<TX> invConsec;
    AscendC::Reg::RegTensor<TX> invDup;
    AscendC::Reg::RegTensor<TX> invDupHi;

    AscendC::Reg::Interleave(amaxSpread, dummy, amaxBits, amaxBits);
    AscendC::Reg::Cast<float, TX, castTraitB162B32EvenProlog>(amaxF32, (AscendC::Reg::RegTensor<TX>&)amaxSpread, maskK);
    AscendC::Reg::Muls(scaleF32, amaxF32, static_cast<float>(1.0f / FP4_E2M1_MAX_VAL_PROLOG), maskK);
    // 有限性：amax < +inf（NaN 无序比较 false，Inf false）→ NaN/Inf 块 scale=0
    AscendC::Reg::MaskReg finiteMask;
    AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteMask, amaxF32, infF32, maskK);
    AscendC::Reg::Select(scaleF32, scaleF32, zeroF32, finiteMask);
    // 全零块 scale=1.0
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::Compares<float, AscendC::CMPMODE::EQ>(zeroMask, amaxF32, 0.0f, maskK);
    AscendC::Reg::Select(scaleF32, oneF32, scaleF32, zeroMask);
    AscendC::Reg::MaskReg cmpNZ;
    AscendC::Reg::Compares<float, AscendC::CMPMODE::NE>(cmpNZ, amaxF32, 0.0f, maskK);
    AscendC::Reg::Div<float, &divMode>(invScaleF32, six, amaxF32, cmpNZ);
    // NaN/Inf 块 inv=0（配合乘积 NaN lane 归零 → 码字 ±0）
    AscendC::Reg::Select(invScaleF32, invScaleF32, zeroF32, finiteMask);

    AscendC::Reg::Cast<TX, float, castTraitB322B16EvenProlog>(scaleBf16, scaleF32, maskK);
    AscendC::Reg::DeInterleave(scaleConsec, (AscendC::Reg::RegTensor<TX>&)dummy, scaleBf16, scaleBf16);
    AscendC::Reg::StoreAlign<TX, AscendC::Reg::StoreDist::DIST_NORM_B16>(scaleSlotAddr, scaleConsec, mask16);

    AscendC::Reg::Cast<TX, float, castTraitB322B16EvenProlog>(invScaleBf16, invScaleF32, maskK);
    AscendC::Reg::DeInterleave(invConsec, (AscendC::Reg::RegTensor<TX>&)dummy, invScaleBf16, invScaleBf16);
    // group32：每个 inv 连续重复 2 次 → E2B 广播后每值覆盖 32 lane
    AscendC::Reg::Interleave(invDup, invDupHi, invConsec, invConsec);
    AscendC::Reg::StoreAlign<TX, AscendC::Reg::StoreDist::DIST_NORM_B16>(invSlotAddr, invDup, mask16);
}

template <typename TX>
__simd_vf__ inline void vfQuantBf16ScaleMxfp4Prolog(__ubuf__ TX* xAddr, __ubuf__ int8_t* cacheAddr,
                                                    __ubuf__ TX* scaleTempAddr, __ubuf__ TX* scratchAddr, uint32_t row,
                                                    uint32_t col, uint32_t xRowAlign, uint32_t cacheRowAlign,
                                                    uint32_t scaleRowB16, uint32_t scratchRowB16)
{
    {
        const uint32_t numChunks = col / FP4_CHUNK_ELEMS_PROLOG;
        const uint32_t invRowB16 = numChunks * SLOT_B16_PROLOG;
        AscendC::Reg::RegTensor<float> six;
        AscendC::Reg::RegTensor<float> oneF32;
        AscendC::Reg::RegTensor<float> zeroF32;
        AscendC::Reg::RegTensor<float> infF32;
        AscendC::Reg::RegTensor<TX> xChunk;
        AscendC::Reg::RegTensor<uint16_t> absBits;
        AscendC::Reg::RegTensor<uint16_t> deEven;
        AscendC::Reg::RegTensor<uint16_t> deOdd;
        AscendC::Reg::RegTensor<uint16_t> pairMax;
        AscendC::Reg::RegTensor<uint16_t> amaxBits;
        AscendC::Reg::RegTensor<uint16_t> absMaskReg;
        AscendC::Reg::RegTensor<uint16_t> expMaskReg;
        AscendC::Reg::RegTensor<uint16_t> mantMaskReg;
        AscendC::Reg::RegTensor<uint16_t> zeroU16;
        AscendC::Reg::RegTensor<uint16_t> expBits;
        AscendC::Reg::RegTensor<uint16_t> mantBits;
        AscendC::Reg::RegTensor<TX> invBroadcast;
        AscendC::Reg::RegTensor<TX> xqChunk;
        AscendC::Reg::RegTensor<TX> fp4MaxBf16;
        AscendC::Reg::RegTensor<TX> fp4MinBf16;
        AscendC::Reg::RegTensor<fp4x2_e2m1_t> fp4Out;
        AscendC::Reg::MaskReg pregFullF32 = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::MaskReg pregFullB16 = AscendC::Reg::CreateMask<TX>();
        AscendC::Reg::MaskReg expOnesMask;
        AscendC::Reg::MaskReg mantNZMask;
        AscendC::Reg::MaskReg nanLaneMask;

        AscendC::Reg::Duplicate(six, FP4_E2M1_MAX_VAL_PROLOG, pregFullF32);
        AscendC::Reg::Duplicate(oneF32, 1.0f, pregFullF32);
        AscendC::Reg::Duplicate(zeroF32, 0.0f, pregFullF32);
        AscendC::Reg::Duplicate(infF32, __builtin_inff(), pregFullF32);
        AscendC::Reg::Duplicate(fp4MaxBf16, static_cast<TX>(FP4_E2M1_MAX_VAL_PROLOG), pregFullB16);
        AscendC::Reg::Duplicate(fp4MinBf16, static_cast<TX>(-FP4_E2M1_MAX_VAL_PROLOG), pregFullB16);
        AscendC::Reg::Duplicate(absMaskReg, BF16_ABS_MASK_PROLOG, pregFullB16);
        AscendC::Reg::Duplicate(expMaskReg, BF16_EXP_MASK_PROLOG, pregFullB16);
        AscendC::Reg::Duplicate(mantMaskReg, BF16_MANT_MASK_PROLOG, pregFullB16);
        AscendC::Reg::Duplicate(zeroU16, static_cast<uint16_t>(0), pregFullB16);

        // UpdateMask 为 POST_UPDATE 消耗语义：计数变量必须逐 chunk 重新初始化
        for (uint32_t r = 0; r < row; r++) {
            __ubuf__ TX* rowXAddr = xAddr + r * xRowAlign;
            __ubuf__ int8_t* rowCacheAddr = cacheAddr + r * cacheRowAlign;
            __ubuf__ TX* rowScaleTempAddr = scaleTempAddr + r * scaleRowB16;
            __ubuf__ TX* rowScratchAddr = scratchAddr + r * scratchRowB16;

            // ---- pass1: 逐 chunk abs-max → scale/inv 写各自 32B 对齐槽 ----
            for (uint32_t c = 0; c < numChunks; c++) {
                uint32_t s64 = FP4_CHUNK_ELEMS_PROLOG;
                uint32_t s32 = FP4_CHUNK_ELEMS_PROLOG / 2U;
                uint32_t s2 = GROUPS_PER_CHUNK_PROLOG;
                AscendC::Reg::MaskReg mask64 = AscendC::Reg::UpdateMask<TX>(s64);
                AscendC::Reg::MaskReg mask32 = AscendC::Reg::UpdateMask<TX>(s32);
                AscendC::Reg::MaskReg maskK = AscendC::Reg::UpdateMask<float>(s2);
                AscendC::Reg::LoadAlign(xChunk, rowXAddr + c * FP4_CHUNK_ELEMS_PROLOG);
                AscendC::Reg::And(absBits, (AscendC::Reg::RegTensor<uint16_t>&)xChunk, absMaskReg, mask64);
                AscendC::Reg::DeInterleave(deEven, deOdd, absBits, absBits);
                AscendC::Reg::Max(pairMax, deEven, deOdd, mask32);
                AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::MAX, uint16_t>(amaxBits, pairMax, mask32);
                Mxfp4PrologScaleToScratch<TX>(rowScaleTempAddr + c * SLOT_B16_PROLOG,
                                              rowScratchAddr + c * SLOT_B16_PROLOG, amaxBits, six, oneF32,
                                              zeroF32, infF32, maskK);
            }
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();

            // ---- pass2: 逐 chunk E2B 广播 inv（对齐槽）→ 乘 x → NaN lane 归零 → clamp → cast fp4 ----
            for (uint32_t c = 0; c < numChunks; c++) {
                uint32_t s64 = FP4_CHUNK_ELEMS_PROLOG;
                AscendC::Reg::MaskReg mask64 = AscendC::Reg::UpdateMask<TX>(s64);
                AscendC::Reg::LoadAlign(xChunk, rowXAddr + c * FP4_CHUNK_ELEMS_PROLOG);
                AscendC::Reg::LoadAlign<TX, AscendC::Reg::LoadDist::DIST_E2B_B16>(
                    invBroadcast, rowScratchAddr + c * SLOT_B16_PROLOG);
                AscendC::Reg::Mul(xqChunk, xChunk, invBroadcast, mask64);
                // 乘积 NaN lane 归零（denormal 块 0×Inf、NaN/Inf 块残余）：指数全 1 且尾数非 0
                AscendC::Reg::And(expBits, (AscendC::Reg::RegTensor<uint16_t>&)xqChunk, expMaskReg, mask64);
                AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::EQ>(expOnesMask, expBits, expMaskReg, mask64);
                AscendC::Reg::And(mantBits, (AscendC::Reg::RegTensor<uint16_t>&)xqChunk, mantMaskReg, mask64);
                AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(mantNZMask, mantBits, zeroU16, mask64);
                AscendC::Reg::And(nanLaneMask, expOnesMask, mantNZMask, mask64);
                AscendC::Reg::Select<uint16_t>((AscendC::Reg::RegTensor<uint16_t>&)xqChunk, zeroU16,
                                               (AscendC::Reg::RegTensor<uint16_t>&)xqChunk, nanLaneMask);
                AscendC::Reg::Min(xqChunk, xqChunk, fp4MaxBf16, mask64);
                AscendC::Reg::Max(xqChunk, xqChunk, fp4MinBf16, mask64);
                AscendC::Reg::Cast<fp4x2_e2m1_t, TX, castTraitBf16toFp4Prolog>(fp4Out, xqChunk, mask64);
                AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    rowCacheAddr + c * (FP4_CHUNK_ELEMS_PROLOG / 2U), (AscendC::Reg::RegTensor<int8_t>&)fp4Out, mask64);
            }
        }
    }
}

/**
 * @brief QuantPerBlockMxfp4Vf 对 row 行 BF16 输入做 per-block32 动态量化（E2M1 + BF16 scale）。
 * @param outLocal   FP4 打包码字输出 [row, col/2] 字节；行内后续布局：
 *                   [scaleTemp 每 chunk 32B 槽 | compact BF16 scale 32B]（scatter 读 compact 段）
 * @param scaleLocal scaleTemp 基址 = outLocal + Mxfp4PrologScaleOffset(...)；
 *                   每 chunk 一个 32B 槽（前 4B = 2 个 BF16 scale）
 * @param xLocal     BF16 输入 [row, col]，行跨步 RoundUp<TX>(col)
 * @param tmpLocal   inv 广播 scratch：每 chunk 一个 32B 槽，行跨步 (col/64)*16 个 bf16
 * @param row        待处理行数（prolog ckv 路径恒为 1）
 * @param col        待处理列数（col 为 64 的整数倍）
 */
template <typename TX>
__aicore__ inline void QuantPerBlockMxfp4Vf(const LocalTensor<uint8_t>& outLocal,
                                            const LocalTensor<uint8_t>& scaleLocal, const LocalTensor<TX>& xLocal,
                                            const LocalTensor<uint8_t>& tmpLocal, uint32_t row, uint32_t col)
{
    const uint32_t xRowAlign = RoundUpMxfp4Prolog<TX>(col);
    const uint32_t cacheRowAlign = RoundUpMxfp4Prolog<int8_t>((col + 1U) / 2U);
    const uint32_t invRowB16 = (col / FP4_CHUNK_ELEMS_PROLOG) * SLOT_B16_PROLOG;
    const uint32_t scratchRowB16 = invRowB16 * 2U; // inv 槽 + scale 槽（各每 chunk 32B）
    const uint32_t scaleRowB16 = scratchRowB16;         // scale 槽区行跨步

    auto xAddr = reinterpret_cast<__ubuf__ TX*>(xLocal.GetPhyAddr());
    auto cacheAddr = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());
    auto scratchAddr = reinterpret_cast<__ubuf__ TX*>(tmpLocal.GetPhyAddr());
    auto scaleTempAddr = scratchAddr + invRowB16; // scale 槽紧随 inv 槽（scratch 区，已验证可写）

    vfQuantBf16ScaleMxfp4Prolog<TX>(xAddr, cacheAddr, scaleTempAddr, scratchAddr, row, col, xRowAlign, cacheRowAlign,
                                   scaleRowB16, scratchRowB16);
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::UB>();
    // 标量桥接：scratch scale 槽（32B 间距）→ 行尾 compact 32B（16 个 BF16 紧密），供单次 32B scatter
    LocalTensor<uint16_t> scaleTempU16 = tmpLocal.ReinterpretCast<uint16_t>();
    const uint32_t compactOff = static_cast<uint32_t>(scaleLocal.GetPhyAddr() - outLocal.GetPhyAddr());
    LocalTensor<uint16_t> compact = outLocal[compactOff].template ReinterpretCast<uint16_t>();
    const uint32_t numChunks = col / FP4_CHUNK_ELEMS_PROLOG;
    for (uint32_t r = 0; r < row; r++) {
        for (uint32_t c = 0; c < numChunks; c++) {
            uint32_t slot = r * scratchRowB16 + invRowB16 + c * SLOT_B16_PROLOG;
            uint32_t dst = r * (col / static_cast<uint32_t>(MX_BLOCK_SIZE_MXFP4_PROLOG)) + c * GROUPS_PER_CHUNK_PROLOG;
            compact.SetValue(dst, scaleTempU16.GetValue(slot));
            compact.SetValue(dst + 1U, scaleTempU16.GetValue(slot + 1U));
        }
    }
    PipeBarrier<PIPE_V>();
    DataSyncBarrier<MemDsbT::UB>();
}

} // namespace MlaProlog

#endif // VF_MXFP4_QUANT_ARCH35_H