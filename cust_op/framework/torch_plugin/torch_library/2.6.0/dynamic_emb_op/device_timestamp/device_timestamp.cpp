/**
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include "../../common/pytorch_npu_helper.hpp"
#include "../../common/common_utils.h"
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;
using namespace at;

at::Tensor device_timestamp_npu()
{
    // 创建输出张量
    at::Tensor output = at::empty({}, at::TensorOptions().dtype(at::kLong).device(at::kPrivateUse1));
    
    // 调用底层算子
    EXEC_NPU_CMD(aclnnDeviceTimestamp, output);
    
    return output;
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("device_timestamp() -> Tensor");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("device_timestamp", &device_timestamp_npu);
}

// 由于device_timestamp_npu输入为空，需要设置BackendSelect
TORCH_LIBRARY_IMPL(mxrec, BackendSelect, m)
{
    m.impl("device_timestamp", &device_timestamp_npu);
}