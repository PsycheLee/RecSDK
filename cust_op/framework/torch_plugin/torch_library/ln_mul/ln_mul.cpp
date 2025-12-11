/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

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

#include "../common/pytorch_npu_helper.hpp"
#include "../common/common_utils.h"
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using torch::autograd::Variable;
using tensor_list = std::vector<at::Tensor>;
using namespace at;

// 为NPU设备注册前向实现
at::Tensor ln_mul_impl_npu(const at::Tensor& x, const at::Tensor& u, const c10::optional<at::Tensor>& weight,
                           const c10::optional<at::Tensor>& bias)
{
    check_tensor_non_empty(x, "x");
    check_tensor_non_empty(u, "u");

    // 检查NPU设备且设备ID一致
    std::vector<at::Tensor> tensors = {x, u};
    std::vector<std::string> names = {"x", "u"};

    // 如果weight和bias有值，也需要检查
    if (weight.has_value()) {
        check_tensor_non_empty(weight.value(), "weight");
        tensors.push_back(weight.value());
        names.push_back("weight");
    }
    if (bias.has_value()) {
        check_tensor_non_empty(bias.value(), "bias");
        tensors.push_back(bias.value());
        names.push_back("bias");
    }

    check_tensor_npu_device(tensors, names);

    TORCH_CHECK(x.dim() == 2, "The x should be 2D");
    TORCH_CHECK(u.dim() == 2, "The u should be 2D");
    TORCH_CHECK(x.sizes() == u.sizes(), "x and u must have identical shape");

    // 创建weight和bias的默认值（如果有需要）
    at::Tensor weight_conti, bias_conti;

    if (weight.has_value()) {
        TORCH_CHECK(weight->dim() == 1, "The weight should be 1D");
        TORCH_CHECK(weight->size(0) == x.size(1), "weight size should match x.size(1)");
        weight_conti = weight->contiguous();
    } else {
        weight_conti = at::empty({0}, x.options());
    }

    if (bias.has_value()) {
        TORCH_CHECK(bias->dim() == 1, "The bias should be 1D");
        TORCH_CHECK(bias->size(0) == x.size(1), "bias size should match x.size(1)");
        bias_conti = bias->contiguous();
    } else {
        bias_conti = at::empty({0}, x.options());
    }

    auto x_conti = x.contiguous();
    auto u_conti = u.contiguous();
    at::Tensor y = at::empty_like(x_conti);

    EXEC_NPU_CMD(aclnnLnMul, x_conti, u_conti, weight_conti, bias_conti, y);
    return y;
}

// 通过继承torch::autograd::Function类实现前向绑定
class LnMul : public torch::autograd::Function<LnMul> {
public:
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x, at::Tensor u, c10::optional<at::Tensor> weight,
                              c10::optional<at::Tensor> bias)
    {
        at::AutoDispatchBelowADInplaceOrView guard;
        auto y = ln_mul_impl_npu(x, u, weight, bias);

        std::vector<at::Tensor> to_save = {x, u};
        if (weight.has_value())
            to_save.push_back(weight.value());
        if (bias.has_value())
            to_save.push_back(bias.value());
        ctx->save_for_backward(to_save);

        return y;
    }
};

// 在npu命名空间里注册ln_mul的schema
TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("ln_mul(Tensor x, Tensor u, Tensor? weight=None, Tensor? bias=None) -> Tensor");
}

// 为NPU设备注册前向实现
// NPU设备在pytorch 2.1及以上版本使用的设备名称是PrivateUse1，在2.1以下版本用的是XLA，如果是2.1以下版本PrivateUse1需要改成XLA
TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("ln_mul", &ln_mul_impl_npu);
}