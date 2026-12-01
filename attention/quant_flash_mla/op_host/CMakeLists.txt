# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

set(QUANT_FLASH_MLA_SKIP_HEADER TRUE CACHE INTERNAL "Skip packaging header for quant_flash_mla")
set(QUANT_FLASH_MLA_INNER_SKIP_HEADER TRUE CACHE INTERNAL "Skip packaging inner header for quant_flash_mla")

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        quant_flash_mla_def.cpp
    )
endif()

set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
if("${CONDITION_UNIT}" STREQUAL "ascend950")
    set(quant_flash_mla_depends attention/common CACHE INTERNAL "Dependencies for quant_flash_mla")
    add_ops_compile_options(
        OP_NAME QuantFlashMla
        COMPUTE_UNIT Ascend950PR_9599
        OPTIONS -DENABLE_CV_COMM_VIA_SSBUF=true
    )
    # MLA C4A16 开发期：仅编译所需 tiling key（FP8 TND 12键 + A16C4 4键），
    # 经 custom_opc_options.ini 生效；不影响其他算子。交付全量构建时移除本段。
    add_ops_compile_options(
        OP_NAME QuantFlashMla
        COMPUTE_UNIT Ascend950PR_9599
        OPTIONS --tiling_key=262144,67371008,17039360,84148224,33816576,100925440,8650752,75759616,25427968,92536832,42205184,109314048,50856192,117965056,59244800,126353664
    )
elseif("${CONDITION_UNIT}" STREQUAL "ascend960dt")
    set(quant_flash_mla_depends attention/common CACHE INTERNAL "Dependencies for quant_flash_mla")
endif()

file(GLOB_RECURSE ARCH35_CHECKER_SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/checkers/*checker*.cpp
)

if (BUILD_OPS_RTY_KERNEL)
    add_ops_compile_options(
            OP_NAME QuantFlashMla
            OPTIONS --cce-auto-sync=off
                    -Wno-deprecated-declarations
                    -Werror
    )
else()
    add_ops_compile_options(
            OP_NAME QuantFlashMla
            OPTIONS --cce-auto-sync=off
                    -Wno-deprecated-declarations
                    -Werror
    )
    add_tiling_modules()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
    ${ARCH35_CHECKER_SRC_FILES}
    qfmla_tiling_info_parser.cpp
    )
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE quant_flash_mla
        ACLNNTYPE aclnn_inner
    )
endif()
