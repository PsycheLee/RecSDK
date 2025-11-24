/**
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include "../../common/common_utils.h"
#include "../../common/pytorch_npu_helper.hpp"

using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;
using namespace at;

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> segmented_unique_op_npu(const at::Tensor& keys,
                                                                                   const at::Tensor& segmentRange)
{
    int64_t keysNum = keys.size(0);

    at::Tensor hSegmentRange =
        at::empty(segmentRange.sizes(), segmentRange.options().device(at::kCPU).pinned_memory(true));
    hSegmentRange.copy_(segmentRange);

    int tableNum = segmentRange.size(0) - 1;
    std::vector<at::Tensor> tmpUniqueIndices(tableNum);
    for (int i = 0; i < tableNum; ++i) {
        tmpUniqueIndices[i] = at::empty_like(keys);
    }

    at::Tensor dUniqueNums = at::empty(tableNum, segmentRange.options());
    at::Tensor inverseIdx = at::empty(keysNum, segmentRange.options());
    at::Tensor hUniqueIndicesTableRange = at::zeros(tableNum + 1, segmentRange.options().device(at::kCPU));

    // 分段去重
    for (int i = 0; i < tableNum; ++i) {
        int64_t indicesBegin = hSegmentRange[i].item<int64_t>();
        int64_t indicesEnd = hSegmentRange[i + 1].item<int64_t>();
        int64_t indicesLength = indicesEnd - indicesBegin;

        if (indicesLength == 0) {
            dUniqueNums.slice(0, i, i + 1).fill_(0);
            hUniqueIndicesTableRange[i + 1] = hUniqueIndicesTableRange[i];
        } else {
            at::Tensor tmpIndices = keys.slice(0, indicesBegin, indicesEnd).contiguous();
            at::Tensor tmpInverseIdx = inverseIdx.slice(0, indicesBegin, indicesEnd);
            at::Tensor tmpUnique = at::empty_like(tmpIndices);
            at::Tensor tmpCount = at::zeros_like(tmpUnique, at::kLong);

            EXEC_NPU_CMD(aclnnUniqueOp, tmpIndices, tmpUnique, tmpInverseIdx, tmpCount);

            // 获取有效uniquekey个数
            int64_t tmpUniqueNum = at::nonzero(tmpCount > 0).numel();
            tmpUnique = tmpUnique.narrow(0, 0, tmpUniqueNum);
            tmpUniqueIndices[i].narrow(0, 0, tmpUniqueNum).copy_(tmpUnique);
            dUniqueNums.slice(0, i, i + 1).fill_(tmpUniqueNum);
            hUniqueIndicesTableRange[i + 1] = hUniqueIndicesTableRange[i] + tmpUniqueNum;
        }
    }

    at::Tensor dUniqueIndicesTableRange = at::zeros(tableNum + 1, segmentRange.options());
    dUniqueIndicesTableRange.copy_(hUniqueIndicesTableRange);

    // 合并所有分段的唯一 keys
    int64_t numUniqueTotal = hUniqueIndicesTableRange[tableNum].item<int64_t>();
    at::Tensor uniqueKeys = at::empty(numUniqueTotal, keys.options());
    int64_t uniqueEmbsOffset = 0;

    for (int i = 0; i < tableNum; ++i) {
        int64_t tmpUniqueNum =
            hUniqueIndicesTableRange[i + 1].item<int64_t>() - hUniqueIndicesTableRange[i].item<int64_t>();
        if (tmpUniqueNum != 0) {
            uniqueKeys.slice(0, uniqueEmbsOffset, uniqueEmbsOffset + tmpUniqueNum)
                .copy_(tmpUniqueIndices[i].slice(0, 0, tmpUniqueNum));
            uniqueEmbsOffset += tmpUniqueNum;
        }
    }

    return std::make_tuple(uniqueKeys, inverseIdx, dUniqueIndicesTableRange, hUniqueIndicesTableRange);
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("segmented_unique_op(Tensor keys, Tensor segmentRange) \
        ->(Tensor uniqueKeys, Tensor inverseIdx, Tensor dUniqueIndicesTableRange, Tensor hUniqueIndicesTableRange)");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("segmented_unique_op", &segmented_unique_op_npu);
}

TORCH_LIBRARY_IMPL(fbgemm, PrivateUse1, m)
{
    m.impl("segmented_unique_op", &segmented_unique_op_npu);
}
