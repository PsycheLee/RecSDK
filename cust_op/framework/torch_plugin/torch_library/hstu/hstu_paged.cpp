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
#include "torch/types.h"
#include <iostream>

#include "hstu_common.h"
#include "../common/common_utils.h"

namespace hstu {
at::Tensor hstu_paged_forward_impl_npu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& kvCache,
    const c10::optional<at::Tensor>& mask,
    const c10::optional<at::Tensor>& attnBias,
    const int64_t maskType,
    const int64_t maxSeqLen,
    const int64_t maxSeqLenK,
    const double siluScale,
    const at::Tensor& seqOffset,
    const at::Tensor& seqOffsetK,
    const at::Tensor& seqOffsetT,
    const at::Tensor& pageIds,        // 2D [Batch, MaxBlocks]
    const at::Tensor& numTarget,
    const int64_t targetGroupSize,
    const c10::optional<double>& alpha)
{
    std::cerr << "[HSTU_PAGED] Version: v3.0-auto-compute-offsets" << std::endl;

    // ========== 输入检查 ==========
    check_tensor_non_empty(kvCache, "kv_cache");
    check_tensor_non_empty(pageIds, "page_ids");

    std::cerr << "[HSTU_PAGED] Input shapes:" << std::endl;
    std::cerr << "  q: " << q.sizes() << " device: " << q.device() << std::endl;
    std::cerr << "  k: " << k.sizes() << " device: " << k.device() << std::endl;
    std::cerr << "  v: " << v.sizes() << " device: " << v.device() << std::endl;
    std::cerr << "  kvCache: " << kvCache.sizes() << " device: " << kvCache.device() << std::endl;
    std::cerr << "  pageIds: " << pageIds.sizes() << " device: " << pageIds.device() << std::endl;
    std::cerr << "  seqOffset: " << seqOffset.sizes() << " device: " << seqOffset.device() << std::endl;
    std::cerr << "  seqOffsetK: " << seqOffsetK.sizes() << " device: " << seqOffsetK.device() << std::endl;
    std::cerr << "  seqOffsetT: " << seqOffsetT.sizes() << " device: " << seqOffsetT.device() << std::endl;
    std::cerr << "  numTarget: " << numTarget.sizes() << " device: " << numTarget.device() << std::endl;

    TORCH_CHECK(q.dim() == CONST_3, "The q should be 3D in jagged layout");
    TORCH_CHECK(pageIds.dim() == 2, "pageIds should be 2D [Batch, MaxBlocks]");

    // ========== 转换为 contiguous 和正确的 dtype ==========
    auto denseQ = q.contiguous();
    auto denseK = k.contiguous();
    auto denseV = v.contiguous();
    auto denseKvCache = kvCache.contiguous();
    auto denseBias = c10::value_or_else(attnBias, [] { return at::Tensor(); });
    auto maskNpu = c10::value_or_else(mask, [] { return at::Tensor(); });

    auto acSeqOffset = seqOffset.to(torch::kInt64);
    auto acSeqOffsetK = seqOffsetK.to(torch::kInt64);
    auto acSeqOffsetT = seqOffsetT.to(torch::kInt64);
    auto acPageIds = pageIds.to(torch::kInt64);
    auto acNumTarget = numTarget.to(torch::kInt64);

    std::cerr << "[HSTU_PAGED] After dtype conversion:" << std::endl;
    std::cerr << "  acSeqOffset: " << acSeqOffset.sizes() << " dtype: " << acSeqOffset.dtype() << " device: " << acSeqOffset.device() << std::endl;
    std::cerr << "  acSeqOffsetK: " << acSeqOffsetK.sizes() << " dtype: " << acSeqOffsetK.dtype() << " device: " << acSeqOffsetK.device() << std::endl;
    std::cerr << "  acNumTarget: " << acNumTarget.sizes() << " dtype: " << acNumTarget.dtype() << " device: " << acNumTarget.device() << std::endl;
    std::cerr << "  acPageIds: " << acPageIds.sizes() << " dtype: " << acPageIds.dtype() << " device: " << acPageIds.device() << std::endl;

    TORCH_CHECK(acSeqOffset.size(0) >= CONST_2, "acSeqOffsetq params error should have at least two element.");
    TORCH_CHECK(acSeqOffsetK.size(0) >= CONST_2, "acSeqOffsetK params error should have at least two element.");
    TORCH_CHECK(acSeqOffsetT.size(0) >= CONST_2, "acSeqOffsetT params error should have at least two element.");

    TORCH_CHECK(MaxSeqLenCheck(maxSeqLen), "maxSeqLen check failed");
    TORCH_CHECK(MaxSeqLenCheck(maxSeqLenK), "maxSeqLenK check failed");
    TORCH_CHECK(MaskCheck(maskType, maskNpu.defined()), "maskType check failed");
    TORCH_CHECK(!numTarget.defined() || targetGroupSize > 0,
                "targetGroupSize must be greater than 0 when numTarget is defined");

    // ========== 计算 pageOffsets 和 lastPageLen ==========
    // kvCache shape: [page_num, 2, page_size, num_head, head_dim]
    int64_t pageSize = denseKvCache.size(2);
    int64_t batchSize = acPageIds.size(0);
    int64_t maxBlocks = acPageIds.size(1);

    std::cerr << "[HSTU_PAGED] Computed params:" << std::endl;
    std::cerr << "  pageSize: " << pageSize << std::endl;
    std::cerr << "  batchSize: " << batchSize << std::endl;
    std::cerr << "  maxBlocks: " << maxBlocks << std::endl;

    // 1. 计算 pageOffsets: [0, maxBlocks, 2*maxBlocks, ...]
    // 使用 arange 在同一 device 上创建
    auto acPageOffsets = at::arange(0, (batchSize + 1) * maxBlocks, maxBlocks,
                                     acPageIds.options().dtype(torch::kInt64));

    std::cerr << "[HSTU_PAGED] pageOffsets:" << std::endl;
    std::cerr << "  shape: " << acPageOffsets.sizes() << " dtype: " << acPageOffsets.dtype() << " device: " << acPageOffsets.device() << std::endl;

    // 2. 计算 seqLenK: seqOffsetK[1:] - seqOffsetK[:-1]
    auto seqLenK = acSeqOffsetK.slice(0, 1, batchSize + 1) - acSeqOffsetK.slice(0, 0, batchSize);

    std::cerr << "[HSTU_PAGED] seqLenK:" << std::endl;
    std::cerr << "  shape: " << seqLenK.sizes() << " dtype: " << seqLenK.dtype() << " device: " << seqLenK.device() << std::endl;

    // 3. 计算 histLen: seqLenK - numTarget
    auto histLen = seqLenK - acNumTarget;

    std::cerr << "[HSTU_PAGED] histLen:" << std::endl;
    std::cerr << "  shape: " << histLen.sizes() << " dtype: " << histLen.dtype() << " device: " << histLen.device() << std::endl;

    // 4. 计算 lastPageLen: ((histLen - 1) % pageSize + 1) * (histLen > 0)
    // 边界处理：histLen = 0 时，lastPageLen = 0
    auto histLenGtZero = (histLen > 0).to(torch::kInt64);
    auto acLastPageLen = ((histLen - 1) % pageSize + 1) * histLenGtZero;

    std::cerr << "[HSTU_PAGED] lastPageLen:" << std::endl;
    std::cerr << "  shape: " << acLastPageLen.sizes() << " dtype: " << acLastPageLen.dtype() << " device: " << acLastPageLen.device() << std::endl;

    // ========== 将 2D pageIds 展平为 1D ==========
    // 算子期望 1D jagged 格式，需要将 2D [Batch, MaxBlocks] 展平
    auto acPageIdsFlat = acPageIds.reshape({-1});

    std::cerr << "[HSTU_PAGED] pageIds flattened:" << std::endl;
    std::cerr << "  shape: " << acPageIdsFlat.sizes() << " dtype: " << acPageIdsFlat.dtype() << " device: " << acPageIdsFlat.device() << std::endl;

    // ========== 准备输出和其他参数 ==========
    auto attnOutput = at::empty_like(denseQ);
    double realSiluScale = (siluScale == 0.0) ? 1.0f / maxSeqLen : siluScale;
    double realAlpha = alpha.value_or(1.0);

    const auto _numContext = at::zeros_like(acNumTarget);

    std::cerr << "[HSTU_PAGED] Final params before EXEC_NPU_CMD:" << std::endl;
    std::cerr << "  realSiluScale: " << realSiluScale << std::endl;
    std::cerr << "  realAlpha: " << realAlpha << std::endl;
    std::cerr << "  maskType: " << maskType << std::endl;
    std::cerr << "  maxSeqLen: " << maxSeqLen << std::endl;
    std::cerr << "  maxSeqLenK: " << maxSeqLenK << std::endl;
    std::cerr << "  targetGroupSize: " << targetGroupSize << std::endl;

    const char *layout = "paged";
    const int64_t isDeltaQK = 1;

    std::cerr << "[HSTU_PAGED] Calling EXEC_NPU_CMD..." << std::endl;

    EXEC_NPU_CMD(aclnnHstuDenseForward,
                 denseQ,
                 denseK,
                 denseV,
                 maskNpu,
                 denseBias,
                 acSeqOffset,
                 acSeqOffsetK,
                 acSeqOffsetT,
                 denseKvCache,
                 acPageOffsets,
                 acPageIdsFlat,
                 acLastPageLen,
                 _numContext,
                 acNumTarget,
                 maskType,
                 maxSeqLen,
                 maxSeqLenK,
                 realSiluScale,
                 layout,
                 targetGroupSize,
                 isDeltaQK,
                 realAlpha,
                 attnOutput);

    std::cerr << "[HSTU_PAGED] EXEC_NPU_CMD completed." << std::endl;

    return attnOutput;
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("hstu_paged(Tensor q, "
          "           Tensor k, "
          "           Tensor v, "
          "           Tensor kv_cache=None, "
          "           Tensor? mask=None, "
          "           Tensor? attn_bias=None,"
          "           int mask_type=0, "
          "           int max_seq_len=0, "
          "           int max_seq_len_k=0, "
          "           float silu_scale=0.0, "
          "           Tensor seq_offset=None, "
          "           Tensor seq_offset_k=None, "
          "           Tensor seq_offset_t=None, "
          "           Tensor page_ids=None, "
          "           Tensor num_target=None, "
          "           int target_group_size=0, "
          "           float? alpha=1.0) -> Tensor");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("hstu_paged", TORCH_FN(hstu_paged_forward_impl_npu));
}
}
