/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_mla_tiling_a16c4_arch35.cpp
 * \brief QuantFlashMla arch35 tiling implementation (MLA_A16C4_MXFP4_PERBLOCK32)
 *        与 FP8 路径的差别: S2Inner=128(BF16 KV L1 预算), QuantMode=2, KvLayout=COMBINE_C4,
 *        无 q/k descale, combineC4Params 下发行布局。workspace/FD 预留公式与 FP8 一致。
 */

#include "quant_flash_mla_tiling_a16c4_arch35.h"
#include <vector>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "../../../common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace quant_flash_mla {

// A16C4 固定切分: SOUTER=32(M=64 cube视角), SINNER=128(BF16 KV tile 576*128*2B=144KB, 3缓冲432KB)
constexpr uint32_t MLA_A16C4_SOUTER_32 = 32;
constexpr uint32_t MLA_A16C4_SINNER_128 = 128;
constexpr uint64_t MLA_A16C4_PRE_LOAD_NUM = 3;
constexpr uint32_t MLA_A16C4_WS_WRITE_NUM_PER_CORE = 2;
constexpr uint64_t MLA_A16C4_CACHELINE_ALIGN_SIZE = 64;
constexpr uint64_t MLA_A16C4_RES_LSE_NUM = 2;

void QuantFlashMlaTilingA16C4Impl::InitTilingInfo(TilingInfo* tilingInfo)
{
    qfmlaInfo_ = static_cast<QfmlaTilingInfo*>(tilingInfo);
}

bool QuantFlashMlaTilingA16C4Impl::IsCapable()
{
    if (qfmlaInfo_ == nullptr) {
        return false;
    }
    if (qfmlaInfo_->quantMode != QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32) {
        return false;
    }
    if (qfmlaInfo_->qType != ge::DT_BF16 || qfmlaInfo_->kvType != ge::DT_UINT8) {
        return false;
    }
    return true;
}

void QuantFlashMlaTilingA16C4Impl::CalcScheduleMode()
{
    scheduleMode_ = ScheduleMode::BATCH_MODE;
    OP_LOGI(qfmlaInfo_->opName, "QuantFlashMla(MLA A16C4 MXFP4) schedule mode: %u.",
            static_cast<uint32_t>(scheduleMode_));
}

ge::graphStatus QuantFlashMlaTilingA16C4Impl::DoOpTiling()
{
    OP_CHECK_IF(SetPlatMemoryInfo() != ge::GRAPH_SUCCESS, OP_LOGE(qfmlaInfo_->opName, "Set plat memory info fail."),
                return ge::GRAPH_FAILED);

    InitImplParam();
    FillTiling();
    CalcScheduleMode();
    CalcWorkspaceSize();
    GenTilingKey();

    if ((SetNumBlocks(numBlocks_) != ge::GRAPH_SUCCESS) || (SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS) ||
        (SetWorkspaceSize(workspaceSize_) != ge::GRAPH_SUCCESS) || (SetTilingData(tilingData_) != ge::GRAPH_SUCCESS) ||
        (SetScheduleMode(scheduleMode_) != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantFlashMlaTilingA16C4Impl::SetPlatMemoryInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(qfmlaInfo_->opName, "The platformInfoPtr is null!"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    platformInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    platformInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    platformInfo_.cvRatio = platformInfo_.aivNum / platformInfo_.aicNum;
    platformInfo_.coreNum = platformInfo_.aivNum;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, platformInfo_.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, platformInfo_.l2Size);

    platformInfo_.defaultSysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 AIV:%u AIC:%u L0A:%lu L0B:%lu L0C:%lu UB:%lu L1:%lu L2:%lu",
            platformInfo_.aivNum, platformInfo_.aicNum, platformInfo_.l0aSize, platformInfo_.l0bSize,
            platformInfo_.l0cSize, platformInfo_.ubSize, platformInfo_.l1Size, platformInfo_.l2Size);

    return ge::GRAPH_SUCCESS;
}

void QuantFlashMlaTilingA16C4Impl::InitImplParam()
{
    const auto* cuSeqLenQShape = qfmlaInfo_->opParamInfo.cuSeqlensQ.shape;
    cuSeqLenQFlag_ = cuSeqLenQShape != nullptr && cuSeqLenQShape->GetStorageShape().GetShapeSize() > 0;
    const auto* seqUsedQShape = qfmlaInfo_->opParamInfo.sequsedQ.shape;
    seqUsedQFlag_ = seqUsedQShape != nullptr && seqUsedQShape->GetStorageShape().GetShapeSize() > 0;

    sOuterFactor_ = MLA_A16C4_SOUTER_32;
    sInnerFactor_ = MLA_A16C4_SINNER_128;
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 Souter:%u SInner:%u", sOuterFactor_, sInnerFactor_);

    CalcNumBlocks(platformInfo_.aicNum);
}

void QuantFlashMlaTilingA16C4Impl::CalcNumBlocks(uint32_t aicNum)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto aivNum = aicNum * platformInfo_.cvRatio;

    numBlocks_ = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 block dim: %u aiv Num: %u aic Num: %u.", numBlocks_, aivNum, aicNum);
}

void QuantFlashMlaTilingA16C4Impl::UpdateTilingKeyInfo()
{
    // A16C4 首期仅 TND 输入/TND 输出
    tilingKeyInfo_.inputLayout = InOutLayoutType_TND_TND;
    tilingKeyInfo_.config = Config_S1Aligned64_S2Aligned128_DAligned576_DVAligned512;
    tilingKeyInfo_.quantMode = QFMLA_MLA_A16C4_MXFP4_PERBLOCK32;
    tilingKeyInfo_.hasAttenMask = qfmlaInfo_->attnMaskFlag;
    tilingKeyInfo_.kvLayoutType = KvLayoutType_PA_COMBINE_C4;
    // FD 调度由 kernel 运行时读取 metadata 决定, tiling key 固定 true（与 FP8 路径一致）
    tilingKeyInfo_.isFd = true;
}

void QuantFlashMlaTilingA16C4Impl::GenTilingKey()
{
    UpdateTilingKeyInfo();
    tilingKey_ = GET_TPL_TILING_KEY(tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode,
                                    tilingKeyInfo_.hasAttenMask, tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);

    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 The tilingkey is %llu.", tilingKey_);
    OP_LOGI(qfmlaInfo_->opName,
            "MLA A16C4 tilingkey param inOutLayoutType: %llu, config: %llu, quantMode: %llu, "
            "hasAttenMask: %u, kvLayoutType: %llu, isFd: %u.",
            tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode, tilingKeyInfo_.hasAttenMask,
            tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);
}

void QuantFlashMlaTilingA16C4Impl::CalcWorkspaceSize()
{
    size_t sysWorkspaceSize = platformInfo_.defaultSysWorkspaceSize;
    workspaceSize_ = sysWorkspaceSize;

    // preload workspace: mSize * dVSize * fp32, 每核 PRE_LOAD_NUM 次（与 FP8 一致, M=64/DV=512）
    constexpr uint32_t mSize = MLA_A16C4_SOUTER_32 * 2;
    constexpr uint32_t dVSize = 512;
    workspaceSize_ += platformInfo_.coreNum * MLA_A16C4_PRE_LOAD_NUM * (mSize * dVSize) * sizeof(float);

    workspaceSize_ += static_cast<uint64_t>(platformInfo_.coreNum) * 2 * 2 * MLA_A16C4_CACHELINE_ALIGN_SIZE;

    // FD workspace（按最大情况预留, 与 FP8 一致）
    uint32_t faTmpAttenGmSize = numBlocks_ * MLA_A16C4_WS_WRITE_NUM_PER_CORE * mSize * dVSize;
    uint32_t faTmpResLseGmSize = numBlocks_ * MLA_A16C4_WS_WRITE_NUM_PER_CORE * mSize * 8;
    workspaceSize_ += (faTmpAttenGmSize + MLA_A16C4_RES_LSE_NUM * faTmpResLseGmSize) * sizeof(float);
    tilingData_.workspaceParams.accumOutSize = faTmpAttenGmSize;
    tilingData_.workspaceParams.logSumExpSize = faTmpResLseGmSize;

    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 Workspaces: %lu", workspaceSize_);
}

void QuantFlashMlaTilingA16C4Impl::FillTiling()
{
    ComputeTilingData();
    SetQfmlaTilingData();
    PrintAllTilingData();
}

void QuantFlashMlaTilingA16C4Impl::ComputeTilingData()
{
    tilingData_.attenMaskParams.maskMode = static_cast<uint8_t>(qfmlaInfo_->maskMode);

    if (qfmlaInfo_->attnMaskFlag) {
        tilingData_.attenMaskParams.attenMaskS1Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS1Size);
        tilingData_.attenMaskParams.attenMaskS2Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS2Size);
    } else {
        tilingData_.attenMaskParams.attenMaskS1Size = 0;
        tilingData_.attenMaskParams.attenMaskS2Size = 0;
    }

    // A16C4 固定 PA_COMBINE_C4
    tilingData_.pageAttentionParams.paLayoutType = 3;

    // COMBINE 行布局参数（字节口径）
    tilingData_.combineC4Params.dTile = static_cast<uint32_t>(QFMLA_COMBINE_C4_DTILE);
    tilingData_.combineC4Params.kropeOffset = static_cast<uint32_t>(QFMLA_COMBINE_C4_KROPE_OFFSET);
    tilingData_.combineC4Params.scaleOffset = static_cast<uint32_t>(QFMLA_COMBINE_C4_SCALE_OFFSET);
    tilingData_.combineC4Params.quantGroupSize = static_cast<uint32_t>(QFMLA_MXFP4_BLOCK_SIZE);
}

void QuantFlashMlaTilingA16C4Impl::SetQfmlaTilingData()
{
    tilingData_.baseParams.bSize = static_cast<uint32_t>(qfmlaInfo_->bSize);
    tilingData_.baseParams.t1Size = static_cast<uint32_t>(qfmlaInfo_->qTSize);
    tilingData_.baseParams.t2Size = static_cast<uint32_t>(qfmlaInfo_->t2Size);
    tilingData_.baseParams.n1Size = static_cast<uint32_t>(qfmlaInfo_->n1Size);
    tilingData_.baseParams.n2Size = static_cast<uint32_t>(qfmlaInfo_->n2Size);
    tilingData_.baseParams.gSize = static_cast<uint32_t>(qfmlaInfo_->gSize);
    tilingData_.baseParams.s1Size = static_cast<uint32_t>(qfmlaInfo_->s1Size);
    tilingData_.baseParams.s2Size = static_cast<uint32_t>(qfmlaInfo_->s2Size);
    tilingData_.baseParams.dSize = static_cast<uint32_t>(qfmlaInfo_->headDimQk);
    tilingData_.baseParams.dSizeV = static_cast<uint32_t>(qfmlaInfo_->headDimV);
    tilingData_.baseParams.scaleValue = qfmlaInfo_->softmaxScale;
    tilingData_.baseParams.cuSeqLensQSize = cuSeqLenQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize + 1) : 0;
    tilingData_.baseParams.seqUsedQSize = seqUsedQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize) : 0;
    tilingData_.baseParams.isSoftMaxLseEnable = qfmlaInfo_->returnSoftmaxLse;
    tilingData_.baseParams.isMetadataEnable = qfmlaInfo_->metadataFlag;
    tilingData_.baseParams.coreNum = numBlocks_;
    tilingData_.baseParams.outputLayout = static_cast<uint32_t>(qfmlaInfo_->layoutOut);

    // k_cache非连续stride: COMBINE 行布局仅 0 轴可非连续; V=K_nope复用
    tilingData_.baseParams.keyStrides.bnStride =
        qfmlaInfo_->hasStride ? static_cast<uint64_t>(qfmlaInfo_->keyStrides->GetStride(0)) : 0ULL;
    tilingData_.baseParams.keyStrides.n2Stride =
        qfmlaInfo_->hasStride ? static_cast<uint64_t>(qfmlaInfo_->keyStrides->GetStride(1)) : 0ULL;

    tilingData_.pageAttentionParams.blockSize = static_cast<uint32_t>(qfmlaInfo_->blockSize);
    tilingData_.pageAttentionParams.maxBlockNumPerBatch = static_cast<uint32_t>(qfmlaInfo_->maxBlockNumPerBatch);

    int64_t outSize = qfmlaInfo_->opParamInfo.attnOut.shape->GetStorageShape().GetShapeSize();
    int64_t lseSize =
        qfmlaInfo_->returnSoftmaxLse ? qfmlaInfo_->opParamInfo.softmaxLse.shape->GetStorageShape().GetShapeSize() : 0;
    uint32_t singleCoreSize = (outSize + platformInfo_.aivNum - 1) / (platformInfo_.aivNum);
    tilingData_.emptyTensorParams.singleCoreSize = singleCoreSize;
    tilingData_.emptyTensorParams.totalOutputSize = static_cast<uint64_t>(std::max(outSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.totalSoftMaxLseOutputSize =
        static_cast<uint64_t>(std::max(lseSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.needInit = CheckNeedInitOutput();
}

bool QuantFlashMlaTilingA16C4Impl::CheckNeedInitOutput() const
{
    if (seqUsedQFlag_) {
        return true;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_NO_MASK) {
        return false;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_CAUSAL) {
        return qfmlaInfo_->s1Size > qfmlaInfo_->s2Size;
    }
    return false;
}

ge::graphStatus QuantFlashMlaTilingA16C4Impl::SetTilingData(QuantFlashMlaTilingData& tilingData)
{
    QuantFlashMlaTilingData* tiling = context_->GetTilingData<QuantFlashMlaTilingData>();
    OP_CHECK_IF(tiling == nullptr, OP_LOGE(qfmlaInfo_->opName, "The tiling data is nullptr"), return ge::GRAPH_FAILED);
    *tiling = tilingData;
    return ge::GRAPH_SUCCESS;
}

void QuantFlashMlaTilingA16C4Impl::PrintAllTilingData()
{
    QuantFlashMlaBaseParams& params = tilingData_.baseParams;
    QuantFlashMlaPageAttentionParams& paParams = tilingData_.pageAttentionParams;
    QuantFlashMlaCombineC4Params& c4Params = tilingData_.combineC4Params;

    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 bSize:%d t1Size:%d t2Size:%d n1Size:%d n2Size:%d", params.bSize, params.t1Size,
            params.t2Size, params.n1Size, params.n2Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 s1Size:%d s2Size:%d dSize:%d dSizeV:%d scaleValue:%f", params.s1Size,
            params.s2Size, params.dSize, params.dSizeV, params.scaleValue);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 paLayoutType:%d blockSize:%d maxBlockNumPerBatch:%d", paParams.paLayoutType,
            paParams.blockSize, paParams.maxBlockNumPerBatch);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 combine dTile:%u kropeOffset:%u scaleOffset:%u groupSize:%u", c4Params.dTile,
            c4Params.kropeOffset, c4Params.scaleOffset, c4Params.quantGroupSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 tilingKey:%llu", tilingKey_);
}

} // namespace quant_flash_mla

using quant_flash_mla::QuantFlashMlaTilingA16C4Impl;

REGISTER_TILING_TEMPLATE_FIA(QuantFlashMla, QuantFlashMlaTilingA16C4Impl,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_3510)}), 202);
} // namespace optiling