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
 * \file quant_flash_mla_block_cube_a16c4.h
 * \brief QuantFlashMla A16C4(quant_mode=2) cube block（arch35, 与FP8路径完全隔离）
 *        Q/KV均为BF16(由AIV dequant写入L1), bmm1/bmm2 bf16xbf16->fp32, Fixpipe fp32->UB。
 *        KV L1双缓冲(2x144KB), P区与已消费KV buffer的rope尾段重叠复用; Q L1=72KB。
 *        L0A放不下整Q(72KB>64KB): bmm1按K拆6x96逐块LoadData(Q/K各12KB/24KB双slot)。
 *        KV通路所有权在AIV: cube经KV_READY flag等dequant落地, 消费完经KV_FREE flag释放。
 */

#ifndef QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_H_
#define QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_H_

#include "../../../common/op_kernel/offset_calculator.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/FixpipeOut.h"
#include "memory_copy_arch35_quant_flash_mla.h"
#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "kernel_operator_list_tensor_intf.h"
#include "quant_flash_mla_public_def.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using namespace AttentionCommon;

#ifndef OFFSET_OF_MEMBER
#define OFFSET_OF_MEMBER(TYPE, MEMBER) ((uint64_t) & ((TYPE*)0)->MEMBER)
#endif
#ifndef SIZE_OF_MEMBER
#define SIZE_OF_MEMBER(TYPE, MEMBER) sizeof(((TYPE*)0)->MEMBER)
#endif
#ifndef BUFFER_SIZE_BYTE_64K
#define BUFFER_SIZE_BYTE_64K 65536U
#endif
#ifndef BUFFER_SIZE_BYTE_32K
#define BUFFER_SIZE_BYTE_32K 32768U
#endif

namespace BaseApi {

template <typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 3>
class QuantFlashMlaBlockCubeA16C4 {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;     // 64
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;    // 128
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;      // 576
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;    // 512
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = true;
    static constexpr bool BMM2_TOUB = true;
    static constexpr bool USE_DN = false;
    static constexpr bool SPLITD = false;

    using Q_T = bfloat16_t;
    using KV_T = bfloat16_t;
    using MM_T = T;
    using MLA_FULLQUANT_MM2_T = T;

    using QSeqParserType = ActualSeqLensParser<ActualSeqLensMode::ACCUM, int32_t, true>;
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;

    static constexpr bool Q_NEEDS_WZH = true;
    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<layout>();
    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, int32_t, Q_NEEDS_WZH>;
    using ConstInfoX = QfmlaConstInfo;

    /* =====================核间同步ID（0-10可用, 与vec block一致）==================== */
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CROSSCORE_MM_0 = 0U;  // bmm1 result UB slot0
    static constexpr uint32_t CROSSCORE_MM_1 = 1U;
    static constexpr uint32_t CROSSCORE_MM_2 = 2U;  // bmm2 result UB slot0
    static constexpr uint32_t CROSSCORE_MM_3 = 3U;  // bmm2 result UB slot1
    static constexpr uint32_t CROSSCORE_L1P_0 = 4U; // L1 P slot0 (AIV->AIC)
    static constexpr uint32_t CROSSCORE_L1P_1 = 5U; // L1 P slot1
    static constexpr uint32_t CROSSCORE_KV_READY_0 = 7U; // KV dequant完成 slot0 (AIV->AIC)
    static constexpr uint32_t CROSSCORE_KV_READY_1 = 8U; // slot1
    static constexpr uint32_t CROSSCORE_KV_FREE_0 = 9U;  // KV buffer可覆写 slot0 (AIC->AIV)
    static constexpr uint32_t CROSSCORE_KV_FREE_1 = 10U; // slot1

    // Cube internal Mutex IDs
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 2U;
    static constexpr uint32_t KV_L1_BUFFER_ID1 = 3U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 7U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 8U;
    static constexpr uint32_t L0B_BUFFER_ID1 = 9U;
    static constexpr uint32_t L0C_BUFFER_ID0 = 10U;
    static constexpr uint32_t L0C_BUFFER_ID1 = 11U;

    /* =====================Buffer尺寸常量==================== */
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 1U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = mBaseSize / CV_RATIO * s2BaseSize * sizeof(T); // 16K
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = mBaseSize / CV_RATIO * dVBaseSize * sizeof(T); // 64K

    static constexpr uint32_t L1_KV_BUFCNT = 2U; // 双缓冲(flag ID预算0-10, 见文件头)
    static constexpr uint32_t L1_P_BUFCNT = 2U;
    static constexpr uint32_t L1_Q_BUFCNT = 1U;
    static constexpr uint32_t L1_Q_BUF_BYTES = mBaseSize * dBaseSize * sizeof(Q_T);   // 72K
    static constexpr uint32_t L1_KV_BUF_BYTES = dBaseSize * s2BaseSize * sizeof(KV_T); // 144K
    static constexpr uint32_t L1_P_BUF_BYTES = mBaseSize * s2BaseSize * sizeof(Q_T);   // 16K
    // P区重叠于KV buffer的rope尾段(nope 512维之后), 一次dequant两处使用
    static constexpr uint32_t L1_P_OFFSET_BYTES = dVBaseSize * s2BaseSize * sizeof(KV_T); // 128K

    static constexpr uint32_t L0C_BUFCNT = 2U;
    static constexpr uint32_t L0C_BUF_BYTES = 128U * 1024U;

    // bmm1 K拆分: 6x96 (96=6x16, BF16分形对齐); Q/K L0A/L0B双slot
    static constexpr uint32_t MM1_K_SPLIT = 96U;
    static constexpr uint32_t MM1_K_LOOP = 6U;
    static constexpr uint32_t L0A_Q_SLOT_BYTES = mBaseSize * MM1_K_SPLIT * sizeof(Q_T); // 12K
    static constexpr uint32_t L0A_P_OFFSET_BYTES = 2U * L0A_Q_SLOT_BYTES;              // 24K
    static constexpr uint32_t L0B_SLOT_BYTES = BUFFER_SIZE_BYTE_32K;                   // 32K(bmm2 V^T 128x128x2B)

    static constexpr GmFormat KV_FORMAT = GmFormat::PA_BnBsND; // COMBINE字节载体(PA_BSND语义)

    /* =====================GM变量==================== */
    FaGmTensorQ queryGm_;
    GlobalTensor<int32_t> blockTableGm_;
    QSeqParserType* qSeqParserPtr_ = nullptr;
    KvSeqParserType* kvSeqParserPtr_ = nullptr;
    CopyQueryGmToL1<Q_T, Q_FORMAT> copyQueryGmToL1_;
    const ConstInfoX& constInfo_;

    /* =====================静态LocalTensor变量==================== */
    LocalTensor<uint8_t> ubMmResBuffers_;
    LocalTensor<uint8_t> l1PBuffers_;
    LocalTensor<uint8_t> l1QBuffers_;
    LocalTensor<uint8_t> l1KvBuffers_;
    LocalTensor<uint8_t> l0CBuffers_;
    LocalTensor<uint8_t> l0ABuffers_;
    LocalTensor<uint8_t> l0BBuffers_;

    uint32_t qL1BufId_ = 0U;
    uint32_t l0cBufId_ = 0U;
    uint32_t mmResUbBufId_ = 0U;
    uint32_t l0ABSlot_ = 0U;

    __aicore__ inline QuantFlashMlaBlockCubeA16C4(ConstInfoX& constInfo) : constInfo_(constInfo){};

    __aicore__ inline void InitCubeBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         QSeqParserType& qParser, KvSeqParserType& kvParser)
    {
        qSeqParserPtr_ = &qParser;
        kvSeqParserPtr_ = &kvParser;
        blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        // Q BF16 TND整维(576)拷贝; KV由AIV dequant写L1, cube不直接访问KV GM; descale均为空
        queryGm_.gmTensor.SetGlobalBuffer((__gm__ Q_T*)query);
        queryGm_.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSize, *qSeqParserPtr_);
        (void)key; (void)value; (void)dequantScaleQuery; (void)dequantScaleKey; (void)dequantScaleValue;
    }

    __aicore__ inline void InitBuffers()
    {
        struct UbLayout {
            uint8_t bmm1Res[UB_MM1_RES_BUFCNT][UB_MM1_RES_BUF_BYTES];
            uint8_t bmm2Res[UB_MM2_RES_BUFCNT][UB_MM2_RES_BUF_BYTES];
        };
        ubMmResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0, sizeof(UbLayout));

        struct L1Layout {
            uint8_t qBuffers[L1_Q_BUFCNT][L1_Q_BUF_BYTES];
            uint8_t kvBuffers[L1_KV_BUFCNT][L1_KV_BUF_BYTES];
        };
        static_assert(sizeof(L1Layout) <= 512 * 1024, "A16C4 L1 buffer too large");
        static_assert(L1_P_OFFSET_BYTES + L1_P_BUF_BYTES <= L1_KV_BUF_BYTES, "P region must fit KV rope tail");
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, kvBuffers),
                                           SIZE_OF_MEMBER(L1Layout, kvBuffers));
        l1QBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, qBuffers),
                                           SIZE_OF_MEMBER(L1Layout, qBuffers));
        l1KvBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, kvBuffers),
                                            SIZE_OF_MEMBER(L1Layout, kvBuffers));
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0U, BUFFER_SIZE_BYTE_64K);
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, BUFFER_SIZE_BYTE_64K);
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_BUFCNT * L0C_BUF_BYTES);
        static_assert(L0A_P_OFFSET_BYTES + mBaseSize * s2BaseSize * sizeof(Q_T) <= BUFFER_SIZE_BYTE_64K,
                      "A16C4 L0A Q slots + P overflow");
        static_assert(MM1_K_SPLIT * s2BaseSize * sizeof(KV_T) <= L0B_SLOT_BYTES, "bmm1 K block fits L0B slot");
        static_assert(s2BaseSize * 128U * sizeof(KV_T) <= L0B_SLOT_BYTES, "bmm2 V^T block fits L0B slot");
    }

    __aicore__ inline void InitCrossCoreSync()
    {
        // KV buffer初始空闲: 预置KV_FREE credit(两AIV各一份), AIV首批dequant的Wait可通过
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_0);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_0 + AIV0_AIV1_OFFSET);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_1);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_1 + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + AIV0_AIV1_OFFSET);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_1);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_1 + AIV0_AIV1_OFFSET);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_2);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_2 + AIV0_AIV1_OFFSET);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_3);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_3 + AIV0_AIV1_OFFSET);
        // KV_FREE剩余credit由等待方AIV排空(见vec UnInitCrossCoreSync); KV_READY收支平衡无需排空
    }

    __aicore__ inline void AllocEventID() {}
    __aicore__ inline void FreeEventID() {}

    // BF16 NZ分形16x16: mStep/kStep单位16元素, srcStride/dstStride单位512B(16行x32B)
    __aicore__ inline void LoadOperand(const LocalTensor<Q_T>& dst, const LocalTensor<Q_T>& src, uint32_t rows,
                                       uint32_t cols, bool transpose, uint32_t srcRows = 0U)
    {
        LoadData2DParamsV2 p;
        p.mStartPosition = 0;
        p.kStartPosition = 0;
        p.ifTranspose = transpose;
        p.mStep = (rows + 15U) / 16U;
        p.kStep = (cols + 15U) / 16U;
        p.srcStride = ((srcRows == 0U ? rows : srcRows) + 15U) / 16U;
        p.dstStride = transpose ? (cols + 15U) / 16U : p.mStep;
        LoadData(dst, src, p);
    }

    // QK: K拆6x96, Q/K各双slot逐块LoadData+Mmad(bf16xbf16->fp32), n=128单块
    __aicore__ inline void Mm1MatmulK(const LocalTensor<Q_T>& q, const LocalTensor<KV_T>& kv, const LocalTensor<T>& c,
                                      uint32_t m, uint32_t n, uint32_t qAlign, uint32_t s2Align)
    {
        const uint32_t tileN = n; // n<=128单块
#pragma unroll
        for (uint32_t k = 0; k < MM1_K_LOOP; ++k) {
            const uint32_t id = L0B_BUFFER_ID0 + l0ABSlot_;
            auto a = l0ABuffers_[l0ABSlot_ * L0A_Q_SLOT_BYTES].template ReinterpretCast<Q_T>();
            auto b = l0BBuffers_[l0ABSlot_ * L0B_SLOT_BYTES].template ReinterpretCast<KV_T>();
            Mutex::Lock<PIPE_MTE1>(id);
            LoadOperand(a, q[k * MM1_K_SPLIT * qAlign], m, MM1_K_SPLIT, false, qAlign);
            LoadOperand(b, kv[k * MM1_K_SPLIT * s2Align], tileN, MM1_K_SPLIT, false, s2Align);
            Mutex::Unlock<PIPE_MTE1>(id);
            Mutex::Lock<PIPE_M>(id);
            MmadParams mp;
            mp.m = m == 1U ? 16U : m;
            mp.n = tileN;
            mp.k = MM1_K_SPLIT;
            mp.cmatrixInitVal = k == 0U;
            mp.cmatrixSource = false;
            mp.unitFlag = 0;
            Mmad(c, a, b, mp);
            Mutex::Unlock<PIPE_M>(id);
            l0ABSlot_ ^= 1U;
        }
    }

    // PV: P[64,128]BF16常驻L0A P区, V=K_nope复用KV L1, N拆4x128, k=s2
    __aicore__ inline void Mm2MatmulN(const LocalTensor<Q_T>& p, const LocalTensor<KV_T>& v, const LocalTensor<T>& c,
                                      uint32_t k, uint32_t s2Align)
    {
        auto a = l0ABuffers_[L0A_P_OFFSET_BYTES].template ReinterpretCast<Q_T>();
        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID1);
        LoadOperand(a, p, mBaseSize, k, false);
        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID1);
        Mutex::Lock<PIPE_M>(L0A_BUFFER_ID1);
        const uint32_t kAlign = (k + 15U) / 16U * 16U;
#pragma unroll
        for (uint32_t n = 0; n < 4U; ++n) {
            const uint32_t id = L0B_BUFFER_ID0 + l0ABSlot_;
            auto b = l0BBuffers_[l0ABSlot_ * L0B_SLOT_BYTES].template ReinterpretCast<KV_T>();
            Mutex::Lock<PIPE_MTE1>(id);
            LoadOperand(b, v[n * 128U * s2Align], kAlign, 128U, true, s2Align);
            Mutex::Unlock<PIPE_MTE1>(id);
            Mutex::Lock<PIPE_M>(id);
            MmadParams mp;
            mp.m = mBaseSize;
            mp.n = 128U;
            mp.k = k;
            mp.cmatrixInitVal = true;
            mp.cmatrixSource = false;
            mp.unitFlag = 0;
            Mmad(c[n * mBaseSize * 128U], a, b, mp);
            Mutex::Unlock<PIPE_M>(id);
            l0ABSlot_ ^= 1U;
        }
        Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID1);
    }

    __aicore__ inline void CopyQueryTile(const LocalTensor<Q_T>& dstTensor, RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 15U) >> 4 << 4; // BF16 NZ行对齐16
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = constInfo_.dSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    __aicore__ inline void IterateQPreload(RunInfoX& runInfo)
    {
        LocalTensor<Q_T> qL1Tensor = l1QBuffers_[qL1BufId_ * L1_Q_BUF_BYTES].template ReinterpretCast<Q_T>();
        Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
        CopyQueryTile(qL1Tensor, runInfo);
        Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
        runInfo.qPreloaded = true;
    }

    // A16C4: KV由AIV dequant写L1, cube仅记录buffer id并等KV_READY(替代FP8的IterateBmm1Load GM搬运)
    __aicore__ inline void IterateBmm1Load(RunInfoX& runInfo)
    {
        if (!runInfo.isValid || runInfo.keyPrefetched) {
            return;
        }
        runInfo.kvL1BufId = runInfo.loop % L1_KV_BUFCNT;
        runInfo.keyPrefetched = true;
    }

    __aicore__ inline void IterateBmm1(RunInfoX& runInfo, bool qPreloaded = false)
    {
        uint32_t mmResUbBufId = mmResUbBufId_;
        mmResUbBufId_ = (mmResUbBufId + 1) % UB_MM1_RES_BUFCNT;
        LocalTensor<T> mm1ResUbTensor =
            ubMmResBuffers_[mmResUbBufId * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();
        uint32_t mmSyncIdx = CROSSCORE_MM_0 + mmResUbBufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx + AIV0_AIV1_OFFSET);
        IterateBmm1Internal(mm1ResUbTensor, runInfo, qPreloaded);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void IterateBmm1Internal(LocalTensor<T>& mm1ResUbTensor, RunInfoX& runInfo, bool qPreloaded)
    {
        LocalTensor<Q_T> qL1Tensor = l1QBuffers_[qL1BufId_ * L1_Q_BUF_BYTES].template ReinterpretCast<Q_T>();
        if (unlikely(runInfo.isFirstS2Loop)) {
            if (!qPreloaded) {
                Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
                CopyQueryTile(qL1Tensor, runInfo);
                Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
            }
            Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
        }

        uint32_t kvBufId = runInfo.loop % L1_KV_BUFCNT;
        runInfo.kvL1BufId = kvBufId;
        uint32_t s2CurSize = runInfo.actSingleLoopS2Size;
        uint32_t s2Align = runInfo.actSingleLoopS2SizeAlign;
        uint32_t qAlign = (runInfo.actMSize + 15U) / 16U * 16U;
        LocalTensor<KV_T> kL1Tensor = l1KvBuffers_[kvBufId * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();

        // 等AIV dequant落地(KV_READY, 两AIV各set一次)
        uint32_t kvReadyIdx = CROSSCORE_KV_READY_0 + kvBufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(kvReadyIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(kvReadyIdx + AIV0_AIV1_OFFSET);
        Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvBufId);
        {
            Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
            LocalTensor<T> l0CSubTensor = l0CBuffers_[l0cBufId_ * L0C_BUF_BYTES].template ReinterpretCast<T>();
            Mm1MatmulK(qL1Tensor, kL1Tensor, l0CSubTensor, runInfo.actMSize, s2CurSize, qAlign, s2Align);
            Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
            Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
            FixpipeMm1(mm1ResUbTensor, l0CSubTensor, runInfo, s2CurSize);
            Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
            l0cBufId_ = (l0cBufId_ + 1) % L0C_BUFCNT;
        }
        Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvBufId);

        if (unlikely(runInfo.isLastS2Loop)) {
            Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
            qL1BufId_ = (qL1BufId_ + 1) % L1_Q_BUFCNT;
        }
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                      uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = (s2RealSize + 7U) >> 3 << 3;
        fixpipeParams.mSize = (runInfo.actMSize + 1U) >> 1 << 1;
        fixpipeParams.srcStride = ((runInfo.actMSize + 15U) / 16U) * 16U;
        fixpipeParams.dstStride = s2BaseSize;
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void IterateBmm2(RunInfoX& runInfo)
    {
        uint32_t mm2ResUbBufId = runInfo.loop % UB_MM2_RES_BUFCNT;
        uint32_t mm2SyncIdx = CROSSCORE_MM_2 + mm2ResUbBufId;

        uint32_t pL1BufId = runInfo.loop % L1_P_BUFCNT;
        uint32_t v1c2CrossCoreSyncIdx = CROSSCORE_L1P_0 + pL1BufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(v1c2CrossCoreSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(v1c2CrossCoreSyncIdx + AIV0_AIV1_OFFSET);
        LocalTensor<Q_T> pL1Tensor =
            l1PBuffers_[pL1BufId * L1_KV_BUF_BYTES + L1_P_OFFSET_BYTES].template ReinterpretCast<Q_T>();

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx + AIV0_AIV1_OFFSET);

        uint32_t kvReuseBufId = runInfo.kvL1BufId;
        uint32_t s2Align = runInfo.actSingleLoopS2SizeAlign;
        LocalTensor<KV_T> vL1Tensor = l1KvBuffers_[kvReuseBufId * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvReuseBufId);

        Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
        LocalTensor<T> l0CSubTensor = l0CBuffers_[l0cBufId_ * L0C_BUF_BYTES].template ReinterpretCast<T>();
        Mm2MatmulN(pL1Tensor, vL1Tensor, l0CSubTensor, runInfo.actSingleLoopS2Size, s2Align);
        Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
        Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
        // K_nope与P(rope尾段)均已消费完, 释放KV buffer供两AIV覆写
        Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvReuseBufId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_0 + kvReuseBufId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_KV_FREE_0 + kvReuseBufId + AIV0_AIV1_OFFSET);

        LocalTensor<T> mm2ResUbTensor =
            ubMmResBuffers_[UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES + mm2ResUbBufId * UB_MM2_RES_BUF_BYTES]
                .template ReinterpretCast<T>();
        FixpipeMm2(mm2ResUbTensor, l0CSubTensor, runInfo);
        Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
        l0cBufId_ = (l0cBufId_ + 1) % L0C_BUFCNT;
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void FixpipeMm2(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = ((uint32_t)constInfo_.dSizeV + 7U) >> 3 << 3;
        fixpipeParams.mSize = mBaseSize;
        fixpipeParams.srcStride = ((mBaseSize + 15U) / 16U) * 16U;
        fixpipeParams.dstStride = ((uint32_t)dVBaseSize + 15U) >> 4 << 4;
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }
};

// AIV编译单元使用的Cube空壳
template <typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 3>
class QuantFlashMlaBlockCubeA16C4Dummy {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = true;
    static constexpr bool BMM2_TOUB = true;
    static constexpr bool USE_DN = false;
    static constexpr bool SPLITD = false;
    using Q_T = bfloat16_t;
    using KV_T = bfloat16_t;
    using MM_T = T;
    using MLA_FULLQUANT_MM2_T = T;
    using ConstInfoX = QfmlaConstInfo;
    __aicore__ inline QuantFlashMlaBlockCubeA16C4Dummy(ConstInfoX& constInfo){};
};

} // namespace BaseApi
#endif // QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_H_