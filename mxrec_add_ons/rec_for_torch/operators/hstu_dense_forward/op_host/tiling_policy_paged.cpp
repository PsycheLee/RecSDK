/* Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#include "register/op_def_registry.h"
#include "tiling_policy_factory.h"
#include "tiling_policy_paged.h"

constexpr uint32_t DIM_2 = 2;

constexpr uint32_t Q_OFFSETS_INDEX = 5;
constexpr uint32_t K_OFFSETS_INDEX = 6;
constexpr uint32_t T_OFFSETS_INDEX = 7;
constexpr uint32_t KV_CACHE_INDEX = 8;
constexpr uint32_t PAGED_OFFSETS_INDEX = 9;
constexpr uint32_t PAGED_IDS_INDEX = 10;
constexpr uint32_t LAST_PAGE_LEN_INDEX = 11;

namespace HstuDenseForward {

REGISTER_POLICY(LAYOUT_TYPE::PAGED, std::make_shared<TilingPolicyPaged>());

bool TilingPolicyPaged::TilingWorkSpace(gert::TilingContext *context, optiling::HstuDenseForwardTilingData &tiling)
{
    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OPS_CHECK_PTR_NULL(currentWorkspace, return false);
    size_t systemWorkspacesSize = ascendPlatform.GetLibApiWorkSpaceSize();
    size_t coreNum = ascendPlatform.GetCoreNumAic();

    int64_t oneBlockMidElem = BLOCK_HEIGHT * BLOCK_HEIGHT * COMPUTE_PIPE_NUM;
    int64_t oneCoreMidElem = coreNum * VCORE_NUM_IN_ONE_AIC * oneBlockMidElem;

    int64_t oneBlockMidTransElem = BLOCK_HEIGHT * tiling_get_dim() * TRANS_PIPE_NUM;
    int64_t oneCoreTransMidElem = coreNum * VCORE_NUM_IN_ONE_AIC * oneBlockMidTransElem;
    int64_t blockNumberSize = tiling.get_batchSize() * tiling.get_headNum();
    // 3: midk midv attnscore
    int64_t workspaceSize = (oneCoreMidElem + oneCoreTransMidElem * 3 + blockNumberSize) * sizeof(float);
    currentWorkspace[0] = workspaceSize + systemWorkspacesSize;
    return true;
}

bool TilingPolicyPaged::TilingShape(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    if (this->tilingPolicy::TilingShape(context, tiling)) {
        return TilingShapePaged(context, tiling);
    }
    return false;
}

bool TilingPolicyPaged::TilingShapePaged(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    // paged_ids、page_offsets、为空
    auto paged_ids = context->GetOptionalInputTensor(PAGED_IDS_INDEX);
    auto paged_offset = context->GetOptionalInputTensor(PAGED_OFFSETS_INDEX);
    auto last_page_len = context->GetOptionalInputTensor(LAST_PAGE_LEN_INDEX);
    OPS_CHECK(paged_ids == nullptr || paged_offset == nullptr || last_page_len == nullptr,
        OPS_LOG_E("Tiling Debug", "paged_ids, paged_offset and last_page_len should not be nullptr."),
        return ge::GRAPH_FAILED);
    
    auto kvCache = context->GetOptionalInputTensor(KV_CACHE_INDEX);
    OPS_CHECK(kvCache == nullptr,
        OPS_LOG_E("Tiling Debug", "kvCache should not be nullptr."),
        return ge::GRAPH_FAILED);
    
    OPS_LOG_E_IF_NULL("kvCache shape", context->GetInputShape(KV_CACHE_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("q_offsets shape", context->GetInputShape(Q_OFFSETS_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("k_offsets shape", context->GetInputShape(K_OFFSETS_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("t_offsets shape", context->GetInputShape(T_OFFSETS_INDEX), return ge::GRAPH_FAILED);
    
    OPS_CHECK(kvCache == nullptr,
        OPS_LOG_E("Tiling Debug", "kvCache should not be nullptr."),
        return ge::GRAPH_FAILED);
    auto page_size = context->GetInputShape(KV_CACHE_INDEX)->GetStorageShape().GetDim(DIM_2); // [page_num, 2, paged_size, num_head, head_dim]

    auto q_offsets_len = context->GetInputShape(Q_OFFSETS_INDEX)->GetStorageShape().GetDim(0);
    auto k_offsets_len = context->GetInputShape(K_OFFSETS_INDEX)->GetStorageShape().GetDim(0);
    auto t_offsets_len = context->GetInputShape(t_OFFSETS_INDEX)->GetStorageShape().GetDim(0);

    OPS_CHECK(q_offsets_len == k_offsets_len && q_offsets_len == t_offsets_len,
        OPS_LOG_E("Tiling Debug", "q_seqlen, k_seqlen and t_seqlen should have the same shape."),
        return ge::GRAPH_FAILED);
    tilingData.set_pagedKV(true);
    tilingData.set_pageSize(page_size);
    return true;
}
bool TilingPolicyPaged::TilingKeySet(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    ge::DataType qType = context->GetInputTensor(0)->GetDataType();
    if (qType == ge::DataType::DT_FLOAT) {
        context->SetTilingKey(PAGED_FLOAT_TILING_KEY);
    } else if (qType == ge::DataType::DT_FLOAT16) {
        context->SetTilingKey(PAGED_FLOAT16_TILING_KEY);
    } else if (qType == ge::DataType::DT_BF16) {
        context->SetTilingKey(PAGED_BF16_TILING_KEY);
    } else {
        OPS_LOG_E("", "invalid datatype, only support fp32, fp16 bf16!");
        return false;
    }
    return true;
}
}