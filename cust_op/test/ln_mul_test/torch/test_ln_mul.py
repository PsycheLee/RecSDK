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
import torch.nn.functional as F

torch.npu.config.allow_internal_format = False
CURR_DIR = Path(__file__).resolve().parent
torch.ops.load_library(str(CURR_DIR.parent.parent.parent /
                           "framework/torch_plugin/torch_library/ln_mul/build/libln_mul.so"))


def get_golden(x: torch.Tensor, u: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, enable_weight_bias: bool,
               eps: float):
    """
    x,u    : [A, R]  float32/float16
    weight : [R]     同一 dtype
    bias   : [R]     同一 dtype
    return : y       float32/float16
    """
    normalized_shape = [x.shape[1]]
    if enable_weight_bias:
        y = F.layer_norm(x, normalized_shape=normalized_shape, weight=weight, bias=bias, eps=eps)
    else:
        y = F.layer_norm(x, normalized_shape=normalized_shape, eps=eps)
    y = y * u
    return y.cpu().numpy()


def get_op(x: torch.Tensor, u: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, enable_weight_bias):
    if enable_weight_bias:
        y = torch.ops.mxrec.ln_mul(x, u, weight, bias)
    else:
        y = torch.ops.mxrec.ln_mul(x, u)
    return y.cpu().numpy()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("a", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("r", [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("enable_weight_bias", [True, False])
def test_ln_mul(dtype, a, r, enable_weight_bias):
    torch.npu.set_device(0)
    # 构造随机输入
    x = torch.randn(a, r, device="npu", dtype=dtype)
    u = torch.randn(a, r, device="npu", dtype=dtype)
    weight = torch.randn(r, device="npu", dtype=dtype)
    bias = torch.randn(r, device="npu", dtype=dtype)
    eps = 1e-6 if dtype == torch.float32 else 1e-5

    # golden
    y_golden = get_golden(x, u, weight, bias, enable_weight_bias, eps)

    # 自定义算子
    y_op = get_op(x, u, weight, bias, enable_weight_bias)

    # 断言
    rtol = 2 ** (-8) if dtype == torch.float16 else 2 ** (-11)
    atol = 2 ** (-11) if dtype == torch.float32 else 2 ** (-8)
    np.testing.assert_allclose(y_op, y_golden, rtol=rtol, atol=atol)


if __name__ == "__main__":
    pytest.main([__file__, "-sv"])