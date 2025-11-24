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

at::Tensor get_table_range_npu(const at::Tensor& offsets, const at::Tensor& featureOffsets)
{
    const at::OptionalDeviceGuard guard(device_of(offsets));
    check_tensor_non_empty(offsets, "offsets");
    check_tensor_non_empty(featureOffsets, "featureOffsets");
    auto inputOffsets = offsets.contiguous();
    auto inputFeatureOffsets = featureOffsets.contiguous();
    auto tableRange = at::zeros_like(inputFeatureOffsets);

    EXEC_NPU_CMD(aclnnGetTableRangeOp, inputOffsets, inputFeatureOffsets, tableRange);

    return tableRange;
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("get_table_range_op(Tensor offsets, Tensor featureOffsets) -> Tensor table_range");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("get_table_range_op", &get_table_range_npu);
}

TORCH_LIBRARY_IMPL(fbgemm, PrivateUse1, m)
{
    m.impl("get_table_range_op", &get_table_range_npu);
}
