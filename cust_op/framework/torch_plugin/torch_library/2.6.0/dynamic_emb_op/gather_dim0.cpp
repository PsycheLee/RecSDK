/**
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include "../common/pytorch_npu_helper.hpp"
#include "../common/common_utils.h"
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;
using namespace at;

at::Tensor gather_dim0_npu(const at::Tensor& inputs, const at::Tensor& indices)

{
    check_tensor_dim(inputs, 2, "values");
    check_tensor_dim(indices, 1, "indices");

    std::vector<at::Tensor> tensors = {inputs, indices};
    std::vector<std::string> names = {"inputs", "indices"};
    check_tensor_npu_device(tensors, names);

    auto inputs_contin = inputs.contiguous();
    auto indices_contin = indices.contiguous();

    int64_t indices_size = indices.size(0);
    auto output = at::empty({indices_size, inputs.size(1)}, inputs.options());
    if (indices_size == 0) {
        return output;
    }
    EXEC_NPU_CMD(aclnnGatherDim0, inputs_contin, indices_contin, output);
    return output;
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("gather_dim0(Tensor inputs, Tensor indices) -> Tensor");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("gather_dim0", &gather_dim0_npu);
}

TORCH_LIBRARY_IMPL(fbgemm, PrivateUse1, m)
{
    m.impl("gather_dim0", &gather_dim0_npu);
}
