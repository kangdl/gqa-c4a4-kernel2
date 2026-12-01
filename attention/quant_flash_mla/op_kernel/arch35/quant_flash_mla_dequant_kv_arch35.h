/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_mla_dequant_kv_arch35.h
 * \brief QuantFlashMla A16C4(quant_mode=2) KV反量化通路（arch35专用, 与FP8路径完全隔离）
 *        COMBINE行(UINT8载体400B): [ckv FP4打包256B | krope BF16 128B | E8M0 scale 16B]
 *        AIV: MTE2 GM->UB -> DequantKvVF(FP4xE2M1 -> BF16, x2^(e8m0-127)精确) -> NZ重排 -> MTE3 UB->L1
 *        反量化语义与golden对齐: E2M1格点x2^k在BF16域精确无舍入; krope BF16直通。
 */

#ifndef QUANT_FLASH_MLA_DEQUANT_KV_ARCH35_H_
#define QUANT_FLASH_MLA_DEQUANT_KV_ARCH35_H_

#include "kernel_operator.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"

namespace BaseApi {
namespace qfmla_a16c4 {

using namespace AscendC;
using namespace AscendC::Reg;

// COMBINE_C4 行布局常量（字节口径, 与host combineC4Params一致）
constexpr uint32_t COMBINE_DTILE = 400U;        // 行字节宽度
constexpr uint32_t COMBINE_KROPE_OFFSET = 256U; // krope段行内偏移
constexpr uint32_t COMBINE_SCALE_OFFSET = 384U; // E8M0段行内偏移
constexpr uint32_t COMBINE_CKV_BYTES = 256U;    // ckv FP4打包字节数(512元素)
constexpr uint32_t COMBINE_KROPE_BYTES = 128U;  // krope BF16字节数(64元素)
constexpr uint32_t COMBINE_SCALE_BYTES = 16U;   // E8M0字节数(16组)
constexpr uint32_t MXFP4_GROUP_SIZE = 32U;      // 沿head_dim量化分组
constexpr uint32_t CKV_DIM = 512U;
constexpr uint32_t KROPE_DIM = 64U;
constexpr uint32_t KV_DIM = 576U;
// UB行stride: 400B非32B对齐, DataCopyPad每行pad到416B(13x32B), 行基址保持32B对齐
constexpr uint32_t COMBINE_ROW_STRIDE = 416U;
// NZ分形c0(BF16=16元素/32B)
constexpr uint32_t NZ_C0 = 16U;

// FP4(E2M1) -> BF16 反量化Cast trait（与attention/common vf_antiquant_w4.h castTraitW4一致, 精确无舍入）
static constexpr CastTrait castTraitFp4ToBf16 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                 RoundMode::UNKNOWN};

// 单token行反量化VF: 输入COMBINE行(UB), 输出NZ分形BF16行(576元素=36个c0块, 连续), scaleScratch为64B临时区
// ckv: 4个128元素chunk, 每chunk Cast FP4->BF16后乘对应32通道组scale(2的幂, 精确); krope: BF16直通
__simd_vf__ inline void DequantKvRowVF(__ubuf__ uint8_t* inRow, __ubuf__ bfloat16_t* outRow,
                                       __ubuf__ bfloat16_t* scaleScratch)
{
    constexpr uint32_t SCALE_NUM = CKV_DIM / MXFP4_GROUP_SIZE;          // 16
    constexpr uint32_t CKV_CHUNK = 128U;                                // 每chunk元素数
    constexpr uint32_t CHUNK_NUM = CKV_DIM / CKV_CHUNK;                 // 4
    constexpr uint32_t SCALE_PER_CHUNK = CKV_CHUNK / MXFP4_GROUP_SIZE * 2U; // 8(每32组拆2个16广播)

    MaskReg maskB16All = CreateMask<bfloat16_t, MaskPattern::ALL>();    // 128 lanes
    // UpdateMask计数须为可修改左值(先例: indexer_quant_cache_mx_fp4_base.h vfComputeScaleMXFP4)
    uint32_t scaleCount16 = SCALE_NUM;
    uint32_t scaleCount32 = SCALE_NUM * 2U;
    MaskReg maskScale16 = UpdateMask<uint16_t>(scaleCount16);          // 16
    MaskReg maskScale32 = UpdateMask<uint16_t>(scaleCount32);          // 32
    MaskReg maskKrope = CreateMask<bfloat16_t, MaskPattern::VL64>();   // 64

    // ---- E8M0(16B) -> BF16 scale(32个, 每组复制2份供16lane广播) ----
    // bf16位模式 = e8m0 << 7 (biased指数, 尾数0) => 2^(e8m0-127), 精确。
    // 特殊值: e8m0=0(全零块) -> 2^-127(BF16 subnormal位模式0x0040); e8m0=0xFF(NaN/Inf块, 码字强制0) -> 0避免0xInf=NaN。
    RegTensor<uint16_t> e8, bits, zero, ff, subn, exp0, exp1;
    LoadAlign<uint8_t, LoadDist::DIST_UNPACK_B8>((RegTensor<uint8_t>&)e8, inRow + COMBINE_SCALE_OFFSET);
    Duplicate(zero, static_cast<uint16_t>(0));
    Duplicate(ff, static_cast<uint16_t>(0xFF));
    Duplicate(subn, static_cast<uint16_t>(0x0040));
    ShiftLefts(bits, e8, static_cast<int16_t>(7), maskScale16);
    MaskReg mZero, mFF;
    Compare<uint16_t, CMPMODE::EQ>(mZero, e8, zero, maskScale16);
    Compare<uint16_t, CMPMODE::EQ>(mFF, e8, ff, maskScale16);
    Select<uint16_t>(bits, subn, bits, mZero);
    Select<uint16_t>(bits, zero, bits, mFF);
    Interleave(exp0, exp1, bits, bits); // exp0低32lane = [s0,s0,s1,s1,...,s15,s15]
    StoreAlign<uint16_t, StoreDist::DIST_NORM_B16>((__ubuf__ uint16_t*)scaleScratch, exp0, maskScale32);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ---- ckv FP4 -> BF16 x scale, NZ store(每chunk 8个c0块连续) ----
    RegTensor<fp4x2_e2m1_t> f4;
    RegTensor<bfloat16_t> bf, scale;
    for (uint32_t c = 0; c < CHUNK_NUM; ++c) {
        LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>((RegTensor<uint8_t>&)f4, inRow + c * (CKV_CHUNK / 2U));
        Cast<bfloat16_t, fp4x2_e2m1_t, castTraitFp4ToBf16>(bf, f4, maskB16All);
        LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(scale, scaleScratch + c * SCALE_PER_CHUNK);
        Mul<bfloat16_t, MaskMergeMode::ZEROING>(bf, bf, scale, maskB16All);
        __ubuf__ bfloat16_t* ckvOut = outRow + c * CKV_CHUNK;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            ckvOut, bf, 1U, 1U, maskB16All);
    }

    // ---- krope BF16直通 -> NZ store(4个c0块) ----
    RegTensor<bfloat16_t> kr;
    LoadAlign<bfloat16_t>(kr, (__ubuf__ bfloat16_t*)(inRow + COMBINE_KROPE_OFFSET));
    __ubuf__ bfloat16_t* krOut = outRow + CKV_DIM;
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
        krOut, kr, 1U, 1U, maskKrope);
}

// COMBINE行 GM(UINT8) -> UB 搬运: dealRowCount行, 每行400B, UB行stride 416B(pad 16B)
// gmBaseAddr已按PA blockTable定位到子块首行; GM行连续(stride=400B)
__aicore__ inline void CopyCombineKvGmToUb(const LocalTensor<uint8_t>& ubTensor, __gm__ uint8_t* gmRowAddr,
                                           uint32_t dealRowCount)
{
    GlobalTensor<uint8_t> gmTensor;
    gmTensor.SetGlobalBuffer((__gm__ uint8_t*)gmRowAddr);
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(dealRowCount);
    copyParams.blockLen = COMBINE_DTILE;                       // 400B
    copyParams.srcStride = 0;                                  // GM行连续
    copyParams.dstStride = (COMBINE_ROW_STRIDE - COMBINE_DTILE) / 32U; // 0(每行pad到416B后连续)
    DataCopyPadExtParams<uint8_t> padParams;
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = (32U - (COMBINE_DTILE % 32U)) % 32U; // 16B
    padParams.paddingValue = 0;
    DataCopyPad(ubTensor, gmTensor, copyParams, padParams);
}

// 单token行 NZ输出(UB, 36个c0块连续) -> L1 NZ第row行: blockCount=36, blockLen=1行(32B), dstStride=s2Align-1
__aicore__ inline void CopyKvRowUbToL1(const LocalTensor<bfloat16_t>& l1Tensor, const LocalTensor<bfloat16_t>& ubRow,
                                       uint32_t row, uint32_t s2Align)
{
    DataCopyParams intriParams;
    intriParams.blockCount = KV_DIM / NZ_C0; // 36
    intriParams.blockLen = 1U;               // 1行 = 16 BF16 = 32B
    intriParams.srcStride = 0;               // UB内36块连续
    intriParams.dstStride = s2Align - 1U;    // L1 NZ行stride
    DataCopy(l1Tensor[row * NZ_C0], ubRow, intriParams);
}

} // namespace qfmla_a16c4
} // namespace BaseApi

#endif // QUANT_FLASH_MLA_DEQUANT_KV_ARCH35_H_