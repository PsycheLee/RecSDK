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
    // 创建输入张量
    at::Tensor dummyInput = at::empty({}, at::TensorOptions().dtype(at::kLong).device(at::kPrivateUse1));
    // 填充输入张量
    dummyInput.fill_(0);
    
    // 调用底层算子
    EXEC_NPU_CMD(aclnnDeviceTimestamp, dummyInput, output);
    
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
