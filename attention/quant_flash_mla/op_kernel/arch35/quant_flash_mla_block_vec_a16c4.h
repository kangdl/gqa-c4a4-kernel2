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
 * \file quant_flash_mla_block_vec_a16c4.h
 * \brief QuantFlashMla A16C4(quant_mode=2) FA阶段vec block（arch35, 与FP8路径完全隔离）
 *        vec1: QK fp32仅乘softmax_scale(无q/k descale) -> online softmax fp32 -> P=exp Cast BF16(RNE)写L1。
 *        vec2: flash update fp32 -> /sum(无/448xdeScaleV) -> Cast BF16(RNE)输出。
 *        新增KV dequant通路: AIV MTE2 COMBINE GM->UB -> DequantKvVF -> NZ MTE3->L1, 经KV_READY/KV_FREE与cube同步。
 */

#ifndef QUANT_FLASH_MLA_BLOCK_VEC_A16C4_H_
#define QUANT_FLASH_MLA_BLOCK_VEC_A16C4_H_

#include "../../../common/op_kernel/offset_calculator.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch35/attenmask_gs1_arch35.h"
#include "adv_api/activation/softmax.h"
#include "../../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz.h"
#include "../../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_dn.h"
#include "../../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#include "../../../common/op_kernel/arch35/vf/vf_div_cast_arch35.h"
#include "../../../common/op_kernel/arch35/vf/vf_flash_decode_arch35.h"
#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/vector_common.h"
#include "memory_copy_arch35_quant_flash_mla.h"
#include "quant_flash_mla_public_def.h"
#include "quant_flash_mla_dequant_kv_arch35.h"

#ifndef OFFSET_OF_MEMBER
#define OFFSET_OF_MEMBER(TYPE, MEMBER) ((uint64_t) & ((TYPE*)0)->MEMBER)
#endif
#ifndef SIZE_OF_MEMBER
#define SIZE_OF_MEMBER(TYPE, MEMBER) sizeof(((TYPE*)0)->MEMBER)
#endif

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace AttentionCommon;

namespace BaseApi {

// vec2 flash update: /sum后直接输出(无outScale乘法), fp32语义与FP8一致
template <bool first, bool last>
__simd_vf__ inline void QfmlaOutputUpdateA16C4(__ubuf__ float* dst, __ubuf__ float* cur, __ubuf__ float* exp,
                                               __ubuf__ float* sum, uint16_t rows)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> e0, s0, x00, x01, x02, x03, o00, o01, o02, o03;
    for (uint16_t i = 0; i < rows; ++i) {
        if constexpr (!first) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(e0, exp + i);
        }
        if constexpr (last) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, sum + i);
        }
        for (uint16_t n = 0; n < 2U; ++n) {
            LoadAlign(x00, cur + i * 512U + n * 256U + 0U);
            LoadAlign(x01, cur + i * 512U + n * 256U + 64U);
            LoadAlign(x02, cur + i * 512U + n * 256U + 128U);
            LoadAlign(x03, cur + i * 512U + n * 256U + 192U);
            if constexpr (!first) {
                LoadAlign(o00, dst + i * 512U + n * 256U + 0U);
                LoadAlign(o01, dst + i * 512U + n * 256U + 64U);
                LoadAlign(o02, dst + i * 512U + n * 256U + 128U);
                LoadAlign(o03, dst + i * 512U + n * 256U + 192U);
                Mul(o00, o00, e0, mask);
                Mul(o01, o01, e0, mask);
                Mul(o02, o02, e0, mask);
                Mul(o03, o03, e0, mask);
                Add(x00, o00, x00, mask);
                Add(x01, o01, x01, mask);
                Add(x02, o02, x02, mask);
                Add(x03, o03, x03, mask);
            }
            if constexpr (last) {
                Div(x00, x00, s0, mask);
                Div(x01, x01, s0, mask);
                Div(x02, x02, s0, mask);
                Div(x03, x03, s0, mask);
            }
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst + i * 512U + n * 256U + 0U, x00, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst + i * 512U + n * 256U + 64U, x01, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst + i * 512U + n * 256U + 128U, x02, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst + i * 512U + n * 256U + 192U, x03, mask);
        }
    }
}

// vec1 softmax: 128列, 仅乘softmax_scale, online max/sum fp32, P=exp(x-max) Cast BF16(RNE)后NZ写UB
// out布局: [8个c0块][33行stride][16 BF16], 与FP8 P区NZ搬运同构(c0=16)
template <bool FIRST, bool MASK>
__simd_vf__ inline void QfmlaSoftmax128Bf16(__ubuf__ bfloat16_t* out, __ubuf__ float* src, __ubuf__ float* oldMax,
                                            __ubuf__ float* newMax, __ubuf__ float* newSum, __ubuf__ uint8_t* maskData,
                                            uint16_t rows, uint32_t cols, float scale)
{
    using namespace AscendC::Reg;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg b16all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<float> x0, x1, maximum, tmp, minusInf;
    RegTensor<float> e0, e1, sum;
    RegTensor<bfloat16_t> c0, c1, packed;
    Duplicate(minusInf, -3.402823466e38f);
    auto maxWrite = newMax;
    UnalignReg maxStore;
    for (uint16_t i = 0; i < rows; ++i) {
        LoadAlign(x0, src + i * 128U + 0U);
        Muls(x0, x0, scale, all);
        uint32_t count0 = cols > 0U ? cols - 0U : 0U;
        MaskReg valid0 = UpdateMask<float>(count0);
        Select(x0, x0, minusInf, valid0);
        if constexpr (MASK) {
            MaskReg masked0;
            LoadAlign<uint32_t, MaskDist::DIST_DS>(masked0, (__ubuf__ uint32_t*)(maskData + i * 128U + 0U));
            Select(x0, minusInf, x0, masked0);
        }
        StoreAlign<float, StoreDist::DIST_NORM_B32>(src + i * 128U + 0U, x0, all);
        LoadAlign(x1, src + i * 128U + 64U);
        Muls(x1, x1, scale, all);
        uint32_t count1 = cols > 64U ? cols - 64U : 0U;
        MaskReg valid1 = UpdateMask<float>(count1);
        Select(x1, x1, minusInf, valid1);
        if constexpr (MASK) {
            MaskReg masked1;
            LoadAlign<uint32_t, MaskDist::DIST_DS>(masked1, (__ubuf__ uint32_t*)(maskData + i * 128U + 64U));
            Select(x1, minusInf, x1, masked1);
        }
        StoreAlign<float, StoreDist::DIST_NORM_B32>(src + i * 128U + 64U, x1, all);
        Max(maximum, x0, x1, all);
        Reduce<ReduceType::MAX, float, float, MaskMergeMode::ZEROING>(maximum, maximum, all);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(maxWrite, maximum, maxStore, 1);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(maxWrite, maxStore, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (!FIRST) {
        LoadAlign(maximum, newMax);
        LoadAlign(tmp, oldMax);
        Max(maximum, maximum, tmp, all);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(newMax, maximum, all);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    auto sumWrite = newSum;
    UnalignReg sumStore;
    for (uint16_t i = 0; i < rows; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(maximum, newMax + i);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(x0, x1, src + i * 128U);
        ExpSub(e0, x0, maximum, all);
        ExpSub(e1, x1, maximum, all);
        Add(sum, e0, e1, all);
        Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(sum, sum, all);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(sumWrite, sum, sumStore, 1);
        // P=exp Cast BF16(RNE), even/odd lane合并回ND序, NZ DATA_BLOCK_COPY写UB
        Cast<bfloat16_t, float, castTraitRintZero>(c0, e0, all);
        Cast<bfloat16_t, float, castTraitRintOne>(c1, e1, all);
        Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)c0, (RegTensor<uint16_t>&)c1, b16all);
        __ubuf__ bfloat16_t* pOut = out + i * 16U;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            pOut, packed, 33U, 1U, b16all);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(sumWrite, sumStore, 0);
}

template <typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          LayOutTypeEnum outLayout = LayOutTypeEnum::LAYOUT_TND, S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128, DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, bool hasAtten = false, uint8_t KvLayoutType = 3,
          bool isFd = false>
class QuantFlashMlaBlockVecA16C4 {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;   // 64
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;  // 128
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr uint32_t vec1HalfS1BaseSize = mBaseSize >> 1;
    static constexpr uint32_t vec1Srcstride = (mBaseSize >> 1) + 1;   // 33
    static constexpr uint32_t dTemplateAlign64 = Align64Func((uint16_t)dVTemplateType);
    static constexpr uint32_t DB = 2;
    static constexpr uint32_t PRELOAD_N = 2;
    static constexpr uint32_t initOutputEventId = 10U;

    using INPUT_T = bfloat16_t;
    using ConstInfoX = QfmlaConstInfo;
    using MM1_OUT_T = T;
    using MM2_OUT_T = T;
    using OUT_T = OUTPUT_T;
    using flashdecodeGmType = typename std::conditional<isFd, GlobalTensor<float>, int8_t>::type;

    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<layout>();
    static constexpr MaskFormat MASK_LAYOUT = MaskFormat::SG;
    static constexpr bool USE_DN = false;
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;
    static constexpr bool BMM2_TOUB = true;
    static constexpr T BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0;
    uint32_t negativeIntScalar = *((uint32_t*)&BOOL_ATTEN_MASK_SCALAR_VALUE);

    using QSeqParserType = ActualSeqLensParser<ActualSeqLensMode::ACCUM, int32_t, true>;
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;

    /* =====================核间同步ID（与cube一致）==================== */
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CC_MM_0 = 0U;
    static constexpr uint32_t CC_MM_1 = 1U;
    static constexpr uint32_t CC_MM_2 = 2U;
    static constexpr uint32_t CC_MM_3 = 3U;
    static constexpr uint32_t CC_L1P_0 = 4U;
    static constexpr uint32_t CC_L1P_1 = 5U;
    static constexpr uint32_t CC_KV_READY_0 = 7U;
    static constexpr uint32_t CC_KV_READY_1 = 8U;
    static constexpr uint32_t CC_KV_FREE_0 = 9U;
    static constexpr uint32_t CC_KV_FREE_1 = 10U;

    // Vec internal Mutex IDs
    static constexpr uint32_t UB_OUT_VEC2_RES_EVENT0 = 0;
    static constexpr uint32_t UB_OUT_VEC1_RES_EVENT0 = 2;
    static constexpr uint32_t UB_OUT_LSE_OUT_EVENT0 = 4;
    static constexpr uint32_t UB_IN_MASK_EVENT0 = 6;
    static constexpr uint32_t UB_IN_MASK_EVENT1 = 7;
    // KV dequant核内互斥
    static constexpr uint32_t KV_DEQUANT_IN_EVENT = 12;  // MTE2<->V (kvIn)
    static constexpr uint32_t KV_DEQUANT_OUT_EVENT = 13; // V<->MTE3 (kvOut)

    /* =====================Buffer尺寸常量==================== */
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 1U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = mBaseSize / CV_RATIO * s2BaseSize * sizeof(T);
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = mBaseSize / CV_RATIO * dVBaseSize * sizeof(T);

    static constexpr uint32_t L1_KV_BUFCNT = 2U;
    static constexpr uint32_t L1_P_BUFCNT = 2U;
    static constexpr uint32_t L1_Q_BUF_BYTES = mBaseSize * dBaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_KV_BUF_BYTES = dBaseSize * s2BaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_P_OFFSET_BYTES = dVBaseSize * s2BaseSize * sizeof(INPUT_T);

    static constexpr uint32_t UB_STAGE2_OUT_BUF_BYTES = (mBaseSize / CV_RATIO) * dTemplateAlign64 * sizeof(T);
    static constexpr uint32_t UB_STAGE1_OUT_BUFCNT = 1U;
    static constexpr uint32_t UB_STAGE1_OUT_BUF_BYTES = (mBaseSize / CV_RATIO + 1U) * s2BaseSize * sizeof(INPUT_T);
    static constexpr uint32_t UB_MASK_BUFCNT = 2U;
    static constexpr uint32_t UB_MASK_BUF_BYTES = (mBaseSize / CV_RATIO) * s2BaseSize;
    static constexpr uint32_t UB_SOFTMAX_BUFCNT = 3U;
    static constexpr uint32_t UB_SOFTMAX_BUF_BYTES = 256U;
    static constexpr uint32_t UB_SOFTMAX_BUF_ELEMS = UB_SOFTMAX_BUF_BYTES / sizeof(T);
    static constexpr uint32_t UB_COMMON_TMP_BUF_BYTES = 512U;
    static constexpr uint32_t UB_VSELR_INDEXES_BUFCNT = 4U;
    static constexpr uint32_t UB_VSELR_INDEXES_BUF_BYTES = 128U;
    static constexpr uint32_t UB_LSE_OUT_BUFCNT = 1U;
    static constexpr uint32_t UB_LSE_OUT_BUF_BYTES = (mBaseSize >> 1U) * sizeof(float) * 8U;
    static constexpr uint32_t UB_BRDCST_BUF_BYTES = (mBaseSize / CV_RATIO) * 8U * sizeof(float);

    // KV dequant UB: 子块8 token, 单buffer顺序流水
    static constexpr uint32_t KV_SUBBLOCK = 8U;
    static constexpr uint32_t UB_KV_IN_BUF_BYTES = KV_SUBBLOCK * qfmla_a16c4::COMBINE_ROW_STRIDE; // 3328
    static constexpr uint32_t UB_KV_OUT_BUF_BYTES = qfmla_a16c4::KV_DIM * sizeof(INPUT_T);         // 1152
    static constexpr uint32_t UB_KV_SCALE_BUF_BYTES = 64U;

    /* =====================GM变量==================== */
    GlobalTensor<OUTPUT_T> attentionOutGm_;
    GlobalTensor<float> softmaxLseGm_;
    QSeqParserType* qSeqParserPtr_ = nullptr;
    GlobalTensor<uint8_t> attenMaskGmInt_;
    flashdecodeGmType accumOutGm_;
    flashdecodeGmType softmaxFDSumGm_;
    flashdecodeGmType softmaxFDMaxGm_;
    // KV dequant GM
    __gm__ uint8_t* keyPtr_ = nullptr;
    GlobalTensor<int32_t> blockTableGm_;

    /* =====================静态LocalTensor变量==================== */
    LocalTensor<uint8_t> ubMmResBuffers_;
    LocalTensor<uint8_t> l1PBuffers_;
    LocalTensor<uint8_t> l1KvBuffers_;
    LocalTensor<T> stage2OutBuf_;
    LocalTensor<uint8_t> stage1OutBufs_;
    LocalTensor<uint8_t> maskInBufs_;
    LocalTensor<T> softmaxSumBuf_;
    LocalTensor<T> softmaxMaxBuf_;
    LocalTensor<T> softmaxExpBuf_;
    LocalTensor<uint8_t> commonTBuf_;
    LocalTensor<float> lseOutBuf_;
    LocalTensor<float> maxBrdcstBuf_;
    LocalTensor<float> sumBrdcstBuf_;
    LocalTensor<uint8_t> kvInBuf_;
    LocalTensor<uint8_t> kvOutBuf_;
    LocalTensor<uint8_t> kvScaleBuf_;

    TBuf<> vselrIndexesBuf_[UB_VSELR_INDEXES_BUFCNT];

    uint32_t mmResUbBufId_ = 0U;
    uint32_t vec1ResUbBufId_ = 0U;
    uint32_t lseOutUbBufId_ = 0U;

    const ConstInfoX& constInfo_;
    T negativeFloatScalar_;
    uint32_t minValue_{NEGATIVE_MIN_VALUE_FP32};

    __aicore__ inline QuantFlashMlaBlockVecA16C4(ConstInfoX& constInfo) : constInfo_(constInfo){};

    __aicore__ inline void InitVecBlock(__gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                        __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* softmaxLse,
                                        __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace,
                                        QSeqParserType& qParser, __gm__ uint8_t* attenMask)
    {
        qSeqParserPtr_ = &qParser;
        uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
        this->negativeFloatScalar_ = *((T*)&tmp1);
        this->attentionOutGm_.SetGlobalBuffer((__gm__ OUTPUT_T*)attentionOut);
        if (constInfo_.isSoftmaxLseEnable) {
            softmaxLseGm_.SetGlobalBuffer((__gm__ float*)softmaxLse);
        }
        if constexpr (HAS_MASK) {
            attenMaskGmInt_.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        }
        if constexpr (FLASH_DECODE) {
            accumOutGm_.SetGlobalBuffer((__gm__ float*)workspace);
            softmaxFDSumGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize);
            softmaxFDMaxGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize + constInfo_.logSumExpSize);
        }
        (void)dequantScaleQuery; (void)dequantScaleKey; (void)dequantScaleValue; // A16C4 descale均为空
    }

    // A16C4 KV dequant初始化: KV COMBINE GM指针 + blockTable（cube不访问KV GM）
    __aicore__ inline void InitKvDequant(__gm__ uint8_t* key, __gm__ uint8_t* blockTable)
    {
        keyPtr_ = key;
        blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
    }

    __aicore__ inline void InitBuffers()
    {
        // L1 P/KV视图（与cube相同偏移）
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, L1_Q_BUF_BYTES, L1_KV_BUFCNT * L1_KV_BUF_BYTES);
        l1KvBuffers_ = LocalTensor<uint8_t>(TPosition::A1, L1_Q_BUF_BYTES, L1_KV_BUFCNT * L1_KV_BUF_BYTES);

        struct UbLayout {
            uint8_t bmm1Res[UB_MM1_RES_BUFCNT][UB_MM1_RES_BUF_BYTES];
            uint8_t bmm2Res[UB_MM2_RES_BUFCNT][UB_MM2_RES_BUF_BYTES];
            uint8_t stage2Out[UB_STAGE2_OUT_BUF_BYTES];
            uint8_t stage1Out[UB_STAGE1_OUT_BUFCNT][UB_STAGE1_OUT_BUF_BYTES];
            uint8_t maskIn[UB_MASK_BUFCNT][UB_MASK_BUF_BYTES];
            uint8_t softmaxSum[UB_SOFTMAX_BUFCNT][UB_SOFTMAX_BUF_BYTES];
            uint8_t softmaxMax[UB_SOFTMAX_BUFCNT][UB_SOFTMAX_BUF_BYTES];
            uint8_t softmaxExp[UB_SOFTMAX_BUFCNT][UB_SOFTMAX_BUF_BYTES];
            uint8_t commonTmp[UB_COMMON_TMP_BUF_BYTES];
            uint8_t lseOut[UB_LSE_OUT_BUFCNT][UB_LSE_OUT_BUF_BYTES];
            uint8_t maxBrdcst[UB_BRDCST_BUF_BYTES];
            uint8_t sumBrdcst[UB_BRDCST_BUF_BYTES];
            uint8_t kvIn[UB_KV_IN_BUF_BYTES];
            uint8_t kvOut[UB_KV_OUT_BUF_BYTES];
            uint8_t kvScale[UB_KV_SCALE_BUF_BYTES];
        };
        static_assert(sizeof(UbLayout) <= 256 * 1024, "A16C4 UB buffer too large");

        ubMmResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0,
                                               SIZE_OF_MEMBER(UbLayout, bmm1Res) + SIZE_OF_MEMBER(UbLayout, bmm2Res));
        stage2OutBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, stage2Out),
                                             SIZE_OF_MEMBER(UbLayout, stage2Out)).template ReinterpretCast<T>();
        stage1OutBufs_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, stage1Out),
                                              SIZE_OF_MEMBER(UbLayout, stage1Out));
        maskInBufs_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, maskIn),
                                           SIZE_OF_MEMBER(UbLayout, maskIn));
        softmaxSumBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxSum),
                                              SIZE_OF_MEMBER(UbLayout, softmaxSum)).template ReinterpretCast<T>();
        softmaxMaxBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxMax),
                                              SIZE_OF_MEMBER(UbLayout, softmaxMax)).template ReinterpretCast<T>();
        softmaxExpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxExp),
                                              SIZE_OF_MEMBER(UbLayout, softmaxExp)).template ReinterpretCast<T>();
        commonTBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, commonTmp),
                                           SIZE_OF_MEMBER(UbLayout, commonTmp));
        lseOutBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, lseOut),
                                          SIZE_OF_MEMBER(UbLayout, lseOut)).template ReinterpretCast<float>();
        maxBrdcstBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, maxBrdcst),
                                             SIZE_OF_MEMBER(UbLayout, maxBrdcst)).template ReinterpretCast<float>();
        sumBrdcstBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, sumBrdcst),
                                             SIZE_OF_MEMBER(UbLayout, sumBrdcst)).template ReinterpretCast<float>();
        kvInBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, kvIn),
                                        SIZE_OF_MEMBER(UbLayout, kvIn));
        kvOutBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, kvOut),
                                         SIZE_OF_MEMBER(UbLayout, kvOut));
        kvScaleBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, kvScale),
                                           SIZE_OF_MEMBER(UbLayout, kvScale));

        TBuf<> ubLayoutPadBuf;
        GetTPipePtr()->InitBuffer(ubLayoutPadBuf, sizeof(UbLayout));
        GetTPipePtr()->InitBuffer(vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_64_AND_LTE_128_INDEX)],
                                  UB_VSELR_INDEXES_BUF_BYTES);
        GetTPipePtr()->InitBuffer(vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_0_AND_LTE_64_INDEX)], 64);
        LocalTensor<uint8_t> vselrIndexesTensor =
            vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_64_AND_LTE_128_INDEX)].template Get<uint8_t>();
        for (int i = 0; i < 128; i++) {
            vselrIndexesTensor.SetValue(i, i << 1);
        }
        vselrIndexesTensor =
            vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::GT_0_AND_LTE_64_INDEX)].template Get<uint8_t>();
        for (int i = 0; i < 64; i++) {
            vselrIndexesTensor.SetValue(i, i << 2);
        }
    }

    __aicore__ inline void AllocEventID() {}
    __aicore__ inline void FreeEventID() {}

    __aicore__ inline void InitCrossCoreSync()
    {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_MM_0);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_MM_1);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_MM_2);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_MM_3);
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        // 排空KV_FREE剩余credit(初始每buffer 1份, 收支平衡后余1), AIV为等待方
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(CC_KV_FREE_0);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(CC_KV_FREE_1);
    }

    /* =====================KV dequant通路==================== */
    __aicore__ inline __gm__ uint8_t* ComputeKvGmAddr(RunInfoX& runInfo)
    {
        uint32_t blockIdxInBatch = runInfo.s2Idx / constInfo_.blockSize;
        int32_t physicalId = blockTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + blockIdxInBatch);
        uint64_t blockStrideBytes = (constInfo_.keyStrides.bnStride != 0) ?
                                        constInfo_.keyStrides.bnStride :
                                        (uint64_t)constInfo_.blockSize * qfmla_a16c4::COMBINE_DTILE;
        uint32_t bsIdx = runInfo.s2Idx % constInfo_.blockSize;
        return keyPtr_ + (uint64_t)physicalId * blockStrideBytes + (uint64_t)bsIdx * qfmla_a16c4::COMBINE_DTILE;
    }

    // AIV dequant一个KV tile的本核行段: MTE2 GM->UB -> DequantKvRowVF -> MTE3 NZ->L1, 完成后set KV_READY
    __aicore__ inline void ProcessKvDequant(RunInfoX& runInfo)
    {
        uint32_t kvBufId = runInfo.loop % L1_KV_BUFCNT;
        runInfo.kvL1BufId = kvBufId;
        // 等cube释放KV buffer(首批由cube InitCrossCoreSync预置credit)
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(CC_KV_FREE_0 + kvBufId);

        uint32_t s2CurSize = runInfo.actSingleLoopS2Size;
        uint32_t s2Align = runInfo.actSingleLoopS2SizeAlign;
        uint32_t half = (s2CurSize + 1U) >> 1;
        uint32_t rowStart = constInfo_.subBlockIdx * half;
        uint32_t rowCount = (constInfo_.subBlockIdx == 0) ? half : (s2CurSize - half);
        LocalTensor<bfloat16_t> l1Kv =
            l1KvBuffers_[kvBufId * L1_KV_BUF_BYTES].template ReinterpretCast<bfloat16_t>();
        __gm__ uint8_t* gmBase = ComputeKvGmAddr(runInfo);

        for (uint32_t localBase = 0; localBase < rowCount; localBase += KV_SUBBLOCK) {
            uint32_t n = (rowCount - localBase) < KV_SUBBLOCK ? (rowCount - localBase) : KV_SUBBLOCK;
            uint32_t globalRow0 = rowStart + localBase;
            Mutex::Lock<PIPE_MTE2>(KV_DEQUANT_IN_EVENT);
            qfmla_a16c4::CopyCombineKvGmToUb(kvInBuf_, gmBase + (uint64_t)globalRow0 * qfmla_a16c4::COMBINE_DTILE, n);
            Mutex::Unlock<PIPE_MTE2>(KV_DEQUANT_IN_EVENT);
            Mutex::Lock<PIPE_V>(KV_DEQUANT_IN_EVENT);
            for (uint32_t r = 0; r < n; ++r) {
                __ubuf__ uint8_t* inRow = (__ubuf__ uint8_t*)kvInBuf_.GetPhyAddr() + r * qfmla_a16c4::COMBINE_ROW_STRIDE;
                __ubuf__ bfloat16_t* outRow = (__ubuf__ bfloat16_t*)kvOutBuf_.GetPhyAddr();
                __ubuf__ bfloat16_t* scaleScratch = (__ubuf__ bfloat16_t*)kvScaleBuf_.GetPhyAddr();
                Mutex::Lock<PIPE_V>(KV_DEQUANT_OUT_EVENT);
                qfmla_a16c4::DequantKvRowVF(inRow, outRow, scaleScratch);
                Mutex::Unlock<PIPE_V>(KV_DEQUANT_OUT_EVENT);
                Mutex::Lock<PIPE_MTE3>(KV_DEQUANT_OUT_EVENT);
                qfmla_a16c4::CopyKvRowUbToL1(l1Kv, kvOutBuf_.template ReinterpretCast<bfloat16_t>(), globalRow0 + r,
                                             s2Align);
                Mutex::Unlock<PIPE_MTE3>(KV_DEQUANT_OUT_EVENT);
            }
            Mutex::Unlock<PIPE_V>(KV_DEQUANT_IN_EVENT);
        }
        // 通知cube本核行段dequant落地
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(CC_KV_READY_0 + kvBufId);
    }

    /* =====================vec1==================== */
    __aicore__ inline void AttenMaskCopyIn(LocalTensor<uint8_t> attenMaskUb, uint32_t vecMIdx, uint32_t mDealSize,
                                           RunInfoX& runInfo)
    {
        uint32_t s2RealSize = runInfo.actSingleLoopS2Size;
        constexpr uint32_t s2BaseSizeCur = s2BaseSize;
        MaskInfo maskInfo;
        maskInfo.gs1StartIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx + vecMIdx;
        maskInfo.gs1dealNum = mDealSize;
        maskInfo.s1Size = runInfo.actS1Size;
        maskInfo.gSize = constInfo_.realGSize;
        maskInfo.s2StartIdx = runInfo.s2Idx;
        maskInfo.s2dealNum = s2RealSize;
        maskInfo.s2Size = runInfo.actS2Size;
        maskInfo.nBaseSize = s2BaseSizeCur;
        maskInfo.preToken = constInfo_.preTokens;
        maskInfo.nextToken = constInfo_.nextTokens;
        maskInfo.sparseMode = static_cast<SparseMode>(constInfo_.sparseMode);
        maskInfo.batchIdx = 0;
        maskInfo.attenMaskBatchStride = constInfo_.attenMaskS1Size * constInfo_.attenMaskS2Size;
        maskInfo.attenMaskS1Stride = constInfo_.attenMaskS2Size;
        maskInfo.attenMaskDstStride = (s2BaseSizeCur - AttentionCommon::Align(maskInfo.s2dealNum, 32U)) / 32;
        maskInfo.maskValue = negativeIntScalar;
        maskInfo.s1LeftPaddingSize = runInfo.qPaddingBeginOffset;
        maskInfo.s2LeftPaddingSize = runInfo.kvPaddingBeginOffset;
        maskInfo.maskFormat = MASK_LAYOUT;
        maskInfo.attenMaskType = MASK_BOOL;
        bool isSkipMask = IsSkipAttentionmask(maskInfo);
        if (unlikely(!isSkipMask)) {
            AttentionmaskCopyIn<uint8_t, MASK_LAYOUT, true, s2BaseSizeCur>(attenMaskUb, attenMaskGmInt_, maskInfo);
        } else {
            Duplicate(attenMaskUb, static_cast<uint8_t>(0U), maskInfo.gs1dealNum * s2BaseSizeCur);
        }
    }

    __aicore__ inline void ProcessVec1(RunInfoX runInfo)
    {
        uint32_t mmResUbBufId = mmResUbBufId_;
        mmResUbBufId_ = (mmResUbBufId + 1) % UB_MM1_RES_BUFCNT;
        uint32_t pL1BufId = runInfo.loop % L1_P_BUFCNT;
        uint32_t mmSyncIdx = CC_MM_0 + mmResUbBufId;
        uint32_t l1CrossCoreSyncIdx = CC_L1P_0 + pL1BufId;
        LocalTensor<INPUT_T> pL1Tensor =
            l1PBuffers_[pL1BufId * L1_KV_BUF_BYTES + L1_P_OFFSET_BYTES].template ReinterpretCast<INPUT_T>();
        auto mm1ResUbTensor = ubMmResBuffers_[mmResUbBufId * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();

        if (unlikely(runInfo.actVecMSize == 0)) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(l1CrossCoreSyncIdx);
            return;
        }
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
        ProcessVec1Nd(pL1Tensor, mm1ResUbTensor, runInfo);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(l1CrossCoreSyncIdx);
        Vec1PostProcess(runInfo);
    }

    __aicore__ inline void ProcessVec1Nd(LocalTensor<INPUT_T>& pL1Tensor, LocalTensor<T>& mm1ResUbTensor,
                                         RunInfoX runInfo)
    {
        LocalTensor<float> sumUb =
            softmaxSumBuf_[(runInfo.mloop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS].template ReinterpretCast<float>();
        LocalTensor<float> maxUb =
            softmaxMaxBuf_[(runInfo.mloop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS].template ReinterpretCast<float>();
        LocalTensor<uint8_t> apiTmpBuffer = commonTBuf_;
        int64_t stage1Offset = runInfo.loop % UB_STAGE1_OUT_BUFCNT;
        LocalTensor<uint8_t> attenMaskUb;

        if constexpr (HAS_MASK) {
            const uint32_t maskBufId = runInfo.loop & (DB - 1);
            attenMaskUb = maskInBufs_[maskBufId * UB_MASK_BUF_BYTES];
            Mutex::Lock<PIPE_MTE2>(UB_IN_MASK_EVENT0 + maskBufId);
            AttenMaskCopyIn(attenMaskUb, 0, runInfo.actVecMSize, runInfo);
            Mutex::Unlock<PIPE_MTE2>(UB_IN_MASK_EVENT0 + maskBufId);
            Mutex::Lock<PIPE_V>(UB_IN_MASK_EVENT0 + maskBufId);
        }

        LocalTensor<T> mmRes = mm1ResUbTensor;
        auto stage1CastTensor =
            stage1OutBufs_[stage1Offset * UB_STAGE1_OUT_BUF_BYTES].template ReinterpretCast<INPUT_T>();
        Mutex::Lock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + stage1Offset);
        uint32_t s2CalcSize = runInfo.actSingleLoopS2Size;
        auto tmp = apiTmpBuffer.template ReinterpretCast<float>();
        if (runInfo.isFirstS2Loop) {
            QfmlaSoftmax128Bf16<true, HAS_MASK>(
                (__ubuf__ bfloat16_t*)stage1CastTensor.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                (__ubuf__ float*)maxUb.GetPhyAddr(), (__ubuf__ float*)maxUb.GetPhyAddr(),
                (__ubuf__ float*)sumUb.GetPhyAddr(), (__ubuf__ uint8_t*)attenMaskUb.GetPhyAddr(),
                runInfo.actVecMSize, s2CalcSize, constInfo_.scaleValue);
        } else {
            QfmlaSoftmax128Bf16<false, HAS_MASK>(
                (__ubuf__ bfloat16_t*)stage1CastTensor.GetPhyAddr(), (__ubuf__ float*)mmRes.GetPhyAddr(),
                (__ubuf__ float*)maxUb.GetPhyAddr(), (__ubuf__ float*)tmp[64].GetPhyAddr(),
                (__ubuf__ float*)tmp.GetPhyAddr(), (__ubuf__ uint8_t*)attenMaskUb.GetPhyAddr(),
                runInfo.actVecMSize, s2CalcSize, constInfo_.scaleValue);
        }
        if constexpr (HAS_MASK) {
            const uint32_t maskBufId = runInfo.loop & (DB - 1);
            Mutex::Unlock<PIPE_V>(UB_IN_MASK_EVENT0 + maskBufId);
        }
        Mutex::Unlock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + stage1Offset);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + stage1Offset);
        if (likely(runInfo.actVecMSize != 0)) {
            // P NZ(c0=16)写L1: AIV1偏移32行x16元素=512
            int64_t dstOffset = constInfo_.subBlockIdx * (vec1HalfS1BaseSize * 16);
            DataCopy(pL1Tensor[dstOffset], stage1CastTensor,
                     {s2BaseSize / 16, (uint16_t)runInfo.actVecMSize, (uint16_t)(vec1Srcstride - runInfo.actVecMSize),
                      (uint16_t)(mBaseSize - runInfo.actVecMSize)});
        }
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + stage1Offset);
        vec1ResUbBufId_ = (vec1ResUbBufId_ + 1) % UB_STAGE1_OUT_BUFCNT;
    }

    __aicore__ inline void Vec1PostProcess(RunInfoX runInfo)
    {
        LocalTensor<float> sumUb =
            softmaxSumBuf_[(runInfo.mloop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS].template ReinterpretCast<float>();
        LocalTensor<float> maxUb =
            softmaxMaxBuf_[(runInfo.mloop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS].template ReinterpretCast<float>();
        LocalTensor<float> expUb =
            softmaxExpBuf_[(runInfo.loop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS].template ReinterpretCast<float>();
        LocalTensor<uint8_t> apiTmpBuffer = commonTBuf_;
        if (!runInfo.isFirstS2Loop) {
            UpdateExpSumAndExpMax<T>(sumUb, maxUb, expUb, sumUb, maxUb, apiTmpBuffer, runInfo.actVecMSize);
        }
        if (unlikely(runInfo.isLastS2Loop)) {
            SoftmaxDataCopyOut(runInfo, sumUb, maxUb);
        }
    }

    __aicore__ inline void SoftmaxDataCopyOut(RunInfoX runInfo, LocalTensor<float>& sumUb, LocalTensor<float>& maxUb)
    {
        if constexpr (FLASH_DECODE) {
            if (runInfo.isS2SplitCore) {
                ComputeLogSumExpAndCopyToGm(runInfo, sumUb, maxUb);
            }
            if (!runInfo.isS2SplitCore && constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
            }
        } else {
            if (constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
            }
        }
    }

    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float>& softmaxSumTmp, LocalTensor<float>& softmaxMaxTmp,
                                             RunInfoX& runInfo)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }
        uint32_t vecMSize = runInfo.actVecMSize;
        uint32_t gmDealRowCount = runInfo.actVecMSize;
        uint32_t vecMIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        LocalTensor<float> lseUb = lseOutBuf_[lseOutUbBufId_ * (UB_LSE_OUT_BUF_BYTES / sizeof(float))];
        ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, vecMSize, minValue_);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        uint32_t prefixBS1 = qSeqParserPtr_->GetTBase(runInfo.bIdx);
        uint64_t bN2Offset = runInfo.realN2Idx * constInfo_.realGSize * constInfo_.t1Size + prefixBS1;
        DataCopySoftmaxLseTNDtoNTArch35NoGS1Merge<T, ConstInfoX>(softmaxLseGm_, lseUb, bN2Offset, vecMIdx,
                                                                 gmDealRowCount, constInfo_);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void BroadCastAndCopyOut(const RunInfoX& runInfo, LocalTensor<float>& sumUb,
                                               LocalTensor<float>& maxUb, int64_t gmOffset, int64_t calculateSize)
    {
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(sumBrdcstBuf_, sumUb, runInfo.actVecMSize);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDSumGm_[gmOffset], sumBrdcstBuf_, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1) % UB_LSE_OUT_BUFCNT;
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(maxBrdcstBuf_, maxUb, runInfo.actVecMSize);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDMaxGm_[gmOffset], maxBrdcstBuf_, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfoX& runInfo, LocalTensor<float>& sumUb,
                                                       LocalTensor<float>& maxUb)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }
        int64_t calculateSize = runInfo.actVecMSize * fp32BaseSize;
        int64_t gmOffset = runInfo.faTmpOutWsPos * mBaseSize * fp32BaseSize + runInfo.vecMbaseIdx * fp32BaseSize;
        BroadCastAndCopyOut(runInfo, sumUb, maxUb, gmOffset, calculateSize);
    }

    /* =====================vec2==================== */
    __aicore__ inline void ProcessVec2(RunInfoX runInfo)
    {
        uint32_t mm2ResUbBufId = runInfo.loop % UB_MM2_RES_BUFCNT;
        uint32_t mmSyncIdx = CC_MM_2 + mm2ResUbBufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
        ProcessVec2OnUb(runInfo, mmSyncIdx, mm2ResUbBufId);
    }

    __aicore__ inline void ProcessVec2OnUb(RunInfoX runInfo, uint32_t mmSyncIdx, uint32_t mm2ResUbBufId)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
            return;
        }
        uint32_t vecMSize = runInfo.actVecMSize;
        LocalTensor<T> vec2ResUb = stage2OutBuf_;
        LocalTensor<T> mmRes =
            ubMmResBuffers_[UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES + mm2ResUbBufId * UB_MM2_RES_BUF_BYTES]
                .template ReinterpretCast<T>();
        auto exp = softmaxExpBuf_[(runInfo.loop % 3U) * UB_SOFTMAX_BUF_ELEMS];
        auto sum = softmaxSumBuf_[(runInfo.mloop % 3U) * UB_SOFTMAX_BUF_ELEMS];
        Mutex::Lock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
        if (runInfo.isFirstS2Loop) {
            if (runInfo.isLastS2Loop) {
                QfmlaOutputUpdateA16C4<true, true>((__ubuf__ float*)vec2ResUb.GetPhyAddr(),
                                                   (__ubuf__ float*)mmRes.GetPhyAddr(), (__ubuf__ float*)exp.GetPhyAddr(),
                                                   (__ubuf__ float*)sum.GetPhyAddr(), vecMSize);
            } else {
                QfmlaOutputUpdateA16C4<true, false>((__ubuf__ float*)vec2ResUb.GetPhyAddr(),
                                                    (__ubuf__ float*)mmRes.GetPhyAddr(), (__ubuf__ float*)exp.GetPhyAddr(),
                                                    (__ubuf__ float*)sum.GetPhyAddr(), vecMSize);
            }
        } else {
            if (runInfo.isLastS2Loop) {
                QfmlaOutputUpdateA16C4<false, true>((__ubuf__ float*)vec2ResUb.GetPhyAddr(),
                                                    (__ubuf__ float*)mmRes.GetPhyAddr(), (__ubuf__ float*)exp.GetPhyAddr(),
                                                    (__ubuf__ float*)sum.GetPhyAddr(), vecMSize);
            } else {
                QfmlaOutputUpdateA16C4<false, false>((__ubuf__ float*)vec2ResUb.GetPhyAddr(),
                                                     (__ubuf__ float*)mmRes.GetPhyAddr(), (__ubuf__ float*)exp.GetPhyAddr(),
                                                     (__ubuf__ float*)sum.GetPhyAddr(), vecMSize);
            }
        }
        Mutex::Unlock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(mmSyncIdx);
        if (runInfo.isLastS2Loop) {
            CopyOutAttentionOut(runInfo, vec2ResUb, 0, vecMSize);
        }
    }

    __aicore__ inline void CopyOutAttentionOut(RunInfoX runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                               uint32_t mDealSize)
    {
        if constexpr (FLASH_DECODE) {
            if (runInfo.isS2SplitCore) {
                Bmm2ResForFDCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize);
            } else {
                Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize);
            }
        } else {
            Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize);
        }
    }

    __aicore__ inline void Bmm2ResCastAndCopyOut(RunInfoX& runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                                 uint32_t mDealSize)
    {
        LocalTensor<OUTPUT_T> attenOut;
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;
        attenOut.SetAddr(vec2ResUb.address_);
        Mutex::Lock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
        RowInvalid(vec2ResUb, mStartVec, mDealSize, runInfo, dSizeAligned64);
        // BF16输出RNE(CAST_RINT), 与golden及FD bf16路径一致
        Cast(attenOut, vec2ResUb, RoundMode::CAST_RINT, mDealSize * dSizeAligned64);
        Mutex::Unlock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
        Bmm2DataCopyOutTrans(runInfo, attenOut, mStartVec, mDealSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
    }

    template <typename VEC2_RES_T>
    __aicore__ inline void RowInvalid(LocalTensor<VEC2_RES_T>& vec2ResUb, int64_t mStartVec, int64_t mDealSize,
                                      RunInfoX& runInfo, int64_t dSizeAligned64)
    {
        if constexpr (HAS_MASK) {
            int64_t s1FirstValidToken =
                AttentionCommon::Min(AttentionCommon::Max(-runInfo.nextTokensLeftUp, 0), runInfo.actS1Size);
            int64_t s1LastValidToken = AttentionCommon::Min(
                AttentionCommon::Max(runInfo.preTokensLeftUp + runInfo.actS2Size, 0), runInfo.actS1Size);
            s1LastValidToken = AttentionCommon::Max(s1LastValidToken - 1, 0);
            bool hasValidRow = (s1FirstValidToken > 0) || (s1LastValidToken < runInfo.actS1Size);
            bool batchNeedRowInvalid = (constInfo_.sparseMode != SparseMode::LEFT_UP_CAUSAL) && hasValidRow;
            if (!batchNeedRowInvalid) {
                return;
            }
            bool blockNeedRowInvalid = CalcBlockNeedRowInvalid(runInfo, s1FirstValidToken, s1LastValidToken);
            if (blockNeedRowInvalid) {
                LocalTensor<float> maxTensor = softmaxMaxBuf_[(runInfo.mloop % (PRELOAD_N + 1)) * UB_SOFTMAX_BUF_ELEMS]
                                                   .template ReinterpretCast<float>()[mStartVec];
                RowInvalidUpdateVF<float>(vec2ResUb, maxTensor, mDealSize, constInfo_.dSizeV,
                                          static_cast<uint32_t>(dSizeAligned64));
            }
        }
    }

    __aicore__ inline bool CalcBlockNeedRowInvalid(RunInfoX& runInfo, int64_t s1FirstValidToken,
                                                   int64_t s1LastValidToken)
    {
        int32_t vecMStartIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        int32_t vecMEndIdx = vecMStartIdx + runInfo.actVecMSize - 1;
        int32_t s1StartTdx = vecMStartIdx / constInfo_.realGSize;
        int32_t s1EndTdx = vecMEndIdx / constInfo_.realGSize;
        return (s1StartTdx < s1FirstValidToken) || (s1EndTdx > s1LastValidToken);
    }

    __aicore__ inline void Bmm2ResForFDCopyOut(const RunInfoX& runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                               uint32_t mDealSize)
    {
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;
        uint64_t gmOffset = runInfo.faTmpOutWsPos * mBaseSize * constInfo_.dSizeV +
                            (runInfo.vecMbaseIdx + mStartVec) * constInfo_.dSizeV;
        Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = mDealSize;
        dataCopyParams.blockLen = constInfo_.dSizeV * sizeof(T);
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo_.dSizeV) / (FA_BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(accumOutGm_[gmOffset], vec2ResUb, dataCopyParams);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfoX& info, LocalTensor<OUTPUT_T>& attenOutUb,
                                                uint32_t vecMIdx, uint32_t dealRowCount)
    {
        FaUbTensor<OUTPUT_T> ubTensor{
            .tensor = attenOutUb, .rowCount = dealRowCount, .colCount = (uint32_t)dTemplateAlign64};
        GmCoordGs1Merge gmCoord{.bIdx = info.bIdx,
                                .n2Idx = info.realN2Idx,
                                .gS1Idx = info.gS1Idx + info.vecMbaseIdx + vecMIdx,
                                .dIdx = 0,
                                .gS1DealSize = dealRowCount,
                                .dDealSize = (uint32_t)constInfo_.dSizeV};
        CopyAttentionOut(ubTensor, gmCoord);
    }

    __aicore__ inline void CopyAttentionOut(FaUbTensor<OUTPUT_T>& ubTensor, GmCoordGs1Merge& gmCoord)
    {
        if constexpr (outLayout == LayOutTypeEnum::LAYOUT_TND) {
            constexpr GmFormat OUT_FORMAT = GmFormat::TNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qSeqParserPtr_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_NTD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::NGTD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qSeqParserPtr_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BSH) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BSNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                              constInfo_.s1Size, constInfo_.dSizeV);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else {
            constexpr GmFormat OUT_FORMAT = GmFormat::BNGSD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                              constInfo_.s1Size, constInfo_.dSizeV);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        }
    }

    /* =====================输出初始化==================== */
    __aicore__ inline void ClearOutput()
    {
        if (IsInitAttentionOutGm()) {
            SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            InitOutputSingleCore();
            if (constInfo_.isSoftmaxLseEnable) {
                InitLseOutputSingleCore();
            }
            WaitFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            SyncAll();
        }
    }

    __aicore__ inline bool IsInitAttentionOutGm()
    {
        return constInfo_.needInitOutput;
    }

    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize = qSeqParserPtr_->GetTSize();
        int64_t totalOutputSize = tSize * constInfo_.realN2Size * constInfo_.realGSize * constInfo_.dSizeV;
        int64_t singleCoreSize = (totalOutputSize + (2 * constInfo_.coreNum) - 1) / (2 * constInfo_.coreNum);
        int64_t tailSize = totalOutputSize - constInfo_.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (singleInitOutputSize > 0) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            matmul::InitOutput<OUTPUT_T>(attentionOutGm_[constInfo_.aivIdx * singleCoreSize], singleInitOutputSize, 0);
            SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
        }
    }

    __aicore__ inline void InitLseOutputSingleCore()
    {
        int64_t tSize = qSeqParserPtr_->GetTSize();
        int64_t totalOutputSize = tSize * constInfo_.realN2Size * constInfo_.realGSize;
        int64_t singleCoreSize = (totalOutputSize + (2 * constInfo_.coreNum) - 1) / (2 * constInfo_.coreNum);
        int64_t tailSize = totalOutputSize - constInfo_.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (singleInitOutputSize > 0) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            matmul::InitOutput<float>(softmaxLseGm_[constInfo_.aivIdx * singleCoreSize], singleInitOutputSize, 3e+99);
            SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
        }
    }
};

// AIC编译单元使用的Vec空壳
template <typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          LayOutTypeEnum outLayout = LayOutTypeEnum::LAYOUT_TND, S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128, DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, bool hasAtten = false, uint8_t KvLayoutType = 3,
          bool isFd = false>
class QuantFlashMlaBlockVecA16C4Dummy {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;
    using OUT_T = OUTPUT_T;
    using ConstInfoX = QfmlaConstInfo;
    __aicore__ inline QuantFlashMlaBlockVecA16C4Dummy(ConstInfoX& constInfo){};
};

} // namespace BaseApi
#endif // QUANT_FLASH_MLA_BLOCK_VEC_A16C4_H_