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

std::tuple<at::Tensor, at::Tensor, at::Tensor> unique_op_npu(const at::Tensor& key)
{
    const at::OptionalDeviceGuard guard(device_of(key));
    check_tensor_non_empty(key, "key");
    auto input_key = key.contiguous();
    int64_t key_numel = key.numel();
    TORCH_CHECK(key_numel > 0 && key_numel < std::numeric_limits<int64_t>::max(),
                "key.numel() limit (0, %lld), but get %lld\n", std::numeric_limits<int64_t>::max(), key_numel);

    auto unique_key = at::empty_like(key);
    auto restore_index = at::empty(key.sizes(), key.options().dtype(kLong));
    auto count = at::zeros_like(unique_key, key.options().dtype(kLong));

    EXEC_NPU_CMD(aclnnUniqueOp, input_key, unique_key, restore_index, count);

    auto valid_count = at::nonzero(count > 0).numel();
    unique_key = unique_key.narrow(0, 0, valid_count);
    count = count.narrow(0, 0, valid_count);

    return std::make_tuple(unique_key, restore_index, count);
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("unique_op(Tensor key) -> (Tensor unique_key, Tensor restore_index, Tensor count)");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("unique_op", &unique_op_npu);
}

TORCH_LIBRARY_IMPL(fbgemm, PrivateUse1, m)
{
    m.impl("unique_op", &unique_op_npu);
}