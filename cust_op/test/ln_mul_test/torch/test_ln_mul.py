#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from pathlib import Path
import pytest
import torch
import torch_npu
import numpy as np

torch.npu.config.allow_internal_format = False
CURR_DIR = Path(__file__).resolve().parent
torch.ops.load_library(str(CURR_DIR.parent.parent.parent /
                           "framework/torch_plugin/torch_library/ln_mul/build/libln_mul.so"))


def get_golden(x: np.ndarray, u: np.ndarray, weight: np.ndarray, bias: np.ndarray, enable_weight: bool,
               enable_bias: bool, eps: float = 1e-6):
    """
    x,u    : [A, R]  float32
    weight : [R]     同一 dtype
    bias   : [R]     同一 dtype
    return : y       float32
    """
    x_f = x.astype(np.float32)
    u_f = u.astype(np.float32)
    weight_f = weight.astype(np.float32)
    bias_f = bias.astype(np.float32)

    mean = x_f.mean(axis=1, keepdims=True)          # [A, 1]
    var = x_f.var(axis=1, keepdims=True, ddof=0)    # [A, 1]
    rstd = 1.0 / np.sqrt(var + eps)                 # [A, 1]
    y = (x_f - mean) * rstd

    if enable_weight:
        y = y * weight_f
    if enable_bias:
        y = y + bias_f
    y = y * u_f
    return y.astype(x.dtype)


def get_op(x: torch.Tensor, u: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, enable_weight, enable_bias):
    if enable_weight and enable_bias:
        y = torch.ops.mxrec.ln_mul(x, u, weight, bias)
    elif enable_weight and (not enable_bias):
        y = torch.ops.mxrec.ln_mul(x, u, weight, None)
    elif (not enable_weight) and enable_bias:
        y = torch.ops.mxrec.ln_mul(x, u, None, bias)
    else:
        y = torch.ops.mxrec.ln_mul(x, u)
    return y.cpu().numpy()


@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("a", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("r", [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("enable_weight", [True, False])
@pytest.mark.parametrize("enable_bias", [True, False])
def test_ln_mul(dtype, a, r, enable_weight, enable_bias):
    torch.npu.set_device(0)
    # 构造随机输入
    x = torch.randn(a, r, device="npu", dtype=dtype)
    u = torch.randn(a, r, device="npu", dtype=dtype)
    weight = torch.randn(r, device="npu", dtype=dtype)
    bias = torch.randn(r, device="npu", dtype=dtype)

    # golden
    y_golden = get_golden(x.cpu().numpy(), u.cpu().numpy(), weight.cpu().numpy(), bias.cpu().numpy(),
                          enable_weight, enable_bias)

    # 自定义算子
    y_op = get_op(x, u, weight, bias, enable_weight, enable_bias)

    # 断言
    rtol = 1e-3 if dtype == torch.float16 else 1e-4
    atol = 1e-4 if dtype == torch.float32 else 1e-3
    np.testing.assert_allclose(y_op, y_golden, rtol=rtol, atol=atol)


if __name__ == "__main__":
    pytest.main([__file__, "-sv"])