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

    int64_t oneBlockMidTransElem = BLOCK_HEIGHT * tiling.get_dim() * TRANS_PIPE_NUM;
    int64_t oneCoreTransMidElem = coreNum * VCORE_NUM_IN_ONE_AIC * oneBlockMidTransElem;
    int64_t blockNumberSize = tiling.get_batchSize() * tiling.get_headNum();
    // 3: midk midv attnscore
    int64_t workspaceSize = (oneCoreMidElem + oneCoreTransMidElem * 3 + blockNumberSize) * sizeof(float);
    currentWorkspace[0] = workspaceSize + systemWorkspacesSize;
    return true;
}

bool TilingPolicyPaged::TilingShape(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    int64_t batchSize;
    int64_t seqLensQ;
    int64_t headNumQ;
    int64_t headDimQ;
    int64_t maxSeqLensQ;
    int64_t seqLensK;
    int64_t headNumK;
    int64_t headDimK;
    int64_t maxSeqLensK;

    auto seqOffsetQShape = context->GetOptionalInputShape(INPUT_INDEX_T::SEQ_OFFSET_Q_INDEX)->GetStorageShape();
    batchSize = seqOffsetQShape.GetDim(0) - 1;

    OPS_CHECK((batchSize == 0 || batchSize > MAX_BATCH_SIZE),
              OPS_LOG_E("", "batchSize limit (0, %d], but get %lld\n", MAX_BATCH_SIZE, batchSize), return false);

    auto qShape = context->GetInputShape(INPUT_INDEX_T::Q_INDEX)->GetStorageShape();
    auto kShape = context->GetInputShape(INPUT_INDEX_T::K_INDEX)->GetStorageShape();
    auto vShape = context->GetInputShape(INPUT_INDEX_T::V_INDEX)->GetStorageShape();

    OPS_CHECK(qShape.GetDimNum() != JAGGED_DIM_NUM,
              OPS_LOG_E("", "Jagged QKV should have 3 dimensions, but get %d", qShape.GetDimNum()), return false);

    // Q: [bs, n, d]
    seqLensQ = qShape.GetDim(0);
    headNumQ = qShape.GetDim(1);
    headDimQ = qShape.GetDim(2);
    maxSeqLensQ = tiling.get_maxSeqLenq();
    // K: [bs, n, d]
    seqLensK = kShape.GetDim(0);
    headNumK = kShape.GetDim(1);
    headDimK = kShape.GetDim(2);
    maxSeqLensK = tiling.get_maxSeqLenk();

    tiling.set_batchSize(batchSize);
    tiling.set_headNum(headNumQ);
    tiling.set_dim(headDimQ);
    tiling.set_seqLen(maxSeqLensQ);

    OPS_CHECK(kShape != vShape, OPS_LOG_E("", "K, V shape mismatch"), return false);
    OPS_CHECK(seqLensQ > seqLensK, OPS_LOG_E("", "Q, K, V seqlen mismatch"), return false);
    OPS_CHECK(headNumQ != headNumK, OPS_LOG_E("", "Q, K, V headNum Shape Check failed"), return false);
    OPS_CHECK(headDimQ != headDimK, OPS_LOG_E("", "Q, K, V headDIM Shape Check failed"), return false);
    OPS_CHECK(!GeneralShapeCheck(batchSize, maxSeqLensQ, headNumQ, headDimQ),
              OPS_LOG_E("", "Q Jagged Shape Check failed"), return false);
    OPS_CHECK(!GeneralShapeCheck(batchSize, maxSeqLensK, headNumK, headDimK),
              OPS_LOG_E("", "K Jagged Shape Check failed"), return false);

    uint32_t masktype = tiling.get_maskType();
    auto *isDeltaQK = context->GetAttrs()->GetAttrPointer<uint32_t>(ATTR_INDEX_T::IS_DELTA_QK_INDEX);
    if (masktype == 0 && !*isDeltaQK) {
        auto numCtxShape = context->GetOptionalInputShape(INPUT_INDEX_T::NUM_CONTEXT_INDEX)->GetStorageShape();
        auto numTargetShape = context->GetOptionalInputShape(INPUT_INDEX_T::NUM_TARGET_INDEX)->GetStorageShape();
        int64_t batchSizeCtx = numCtxShape.GetDim(0);
        OPS_CHECK(batchSizeCtx != batchSize,
                  OPS_LOG_E("", "The length of num_context expect %lld, but get %lld", batchSize, batchSizeCtx),
                  return false);
        OPS_CHECK(numCtxShape != numTargetShape, OPS_LOG_E("", "num_context, num_target shape mismatch"), return false);
        OPS_CHECK(numCtxShape.GetDimNum() != CONTEXT_DIM_NUM,
                  OPS_LOG_E("", "numCtx and numTarget should have %d dimensions, but get %d", CONTEXT_DIM_NUM,
                  numCtxShape.GetDimNum()), return false);
    }

    return TilingShapePaged(context, tiling);
}

bool TilingPolicyPaged::TilingShapePaged(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    // paged_ids、page_offsets、为空
    auto paged_ids = context->GetOptionalInputTensor(PAGED_IDS_INDEX);
    auto paged_offset = context->GetOptionalInputTensor(PAGED_OFFSETS_INDEX);
    auto last_page_len = context->GetOptionalInputTensor(LAST_PAGE_LEN_INDEX);
    OPS_CHECK(paged_ids == nullptr || paged_offset == nullptr || last_page_len == nullptr,
        OPS_LOG_E("Tiling Debug", "paged_ids, paged_offset and last_page_len should not be nullptr."),
        return false);
    
    auto kvCache = context->GetOptionalInputTensor(KV_CACHE_INDEX);
    OPS_CHECK(kvCache == nullptr,
        OPS_LOG_E("Tiling Debug", "kvCache should not be nullptr."),
        return false);
    
    OPS_LOG_E_IF_NULL("kvCache shape", context->GetInputShape(KV_CACHE_INDEX), return false);
    OPS_LOG_E_IF_NULL("q_offsets shape", context->GetInputShape(Q_OFFSETS_INDEX), return false);
    OPS_LOG_E_IF_NULL("k_offsets shape", context->GetInputShape(K_OFFSETS_INDEX), return false);
    OPS_LOG_E_IF_NULL("t_offsets shape", context->GetInputShape(T_OFFSETS_INDEX), return false);
    
    OPS_CHECK(kvCache == nullptr,
        OPS_LOG_E("Tiling Debug", "kvCache should not be nullptr."),
        return false);
     // [page_num, 2, paged_size, num_head, head_dim]
    auto page_size = context->GetInputShape(KV_CACHE_INDEX)->GetStorageShape().GetDim(DIM_2);

    auto q_offsets_len = context->GetInputShape(Q_OFFSETS_INDEX)->GetStorageShape().GetDim(0);
    auto k_offsets_len = context->GetInputShape(K_OFFSETS_INDEX)->GetStorageShape().GetDim(0);
    auto t_offsets_len = context->GetInputShape(T_OFFSETS_INDEX)->GetStorageShape().GetDim(0);

    OPS_CHECK(q_offsets_len != k_offsets_len || q_offsets_len != t_offsets_len,
        OPS_LOG_E("Tiling Debug", "q_seqlen, k_seqlen and t_seqlen should have the same shape."),
        return false);
    tiling.set_pageSize(page_size);
    return true;
}
bool TilingPolicyPaged::TilingKeySet(gert::TilingContext* context, optiling::HstuDenseForwardTilingData &tiling)
{
    context->SetTilingKey(PAGED_TILING_KEY);
    return true;
}
}