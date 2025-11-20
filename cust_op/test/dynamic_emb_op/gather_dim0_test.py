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

import sysconfig
import time
import pytest
import torch
import torch_npu
import fbgemm_gpu
import numpy as np

torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")


def get_result(inputs, indices):
    return torch.gather(inputs, 0, indices.unsqueeze(1).expand(-1, inputs.size(1)))


def get_ops_result(inputs, indices):
    return torch.ops.mxrec.gather_dim0(inputs, indices)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("device", ["npu:0"])
@pytest.mark.parametrize("N", [1, 10, 100, 1000, 10000])
@pytest.mark.parametrize("M", [5, 50, 500, 5000, 50000])
@pytest.mark.parametrize("dim", [8, 64, 128])
def test_gather_dim0(dtype, device, N, M,dim):
    inputs = torch.randn(N, dim, dtype=torch.float32, device=device)
    indices = torch.randint(0, N,(M,), dtype=dtype, device=device)
    result = get_ops_result(inputs, indices).cpu()
    expected = get_result(inputs, indices).cpu()
    diff = torch.abs(result - expected)
    max_diff = torch.max(diff).item()
    assert max_diff == 0

    # 性能对比测试
    # 预热
    for _ in range(10):
        _ = get_ops_result(inputs, indices)
        _ = get_result(inputs, indices)
    
    # 测试自定义op性能
    torch.npu.synchronize()  # 确保NPU操作完成
    start_time = time.time()
    for _ in range(100):
        result_custom = get_ops_result(inputs, indices)
    torch.npu.synchronize()
    custom_time = time.time() - start_time
    
    # 测试基准方法性能
    torch.npu.synchronize()
    start_time = time.time()
    for _ in range(100):
        result_base = get_result(inputs, indices)
    torch.npu.synchronize()
    base_time = time.time() - start_time
    
    # 计算加速比
    speedup = base_time / custom_time if custom_time > 0 else float('inf')
    
    print(f"\nN={N}, M={M}, dim={dim}, dtype={dtype}")
    print(f"自定义op时间: {custom_time:.6f}s")
    print(f"基准方法时间: {base_time:.6f}s")
    print(f"加速比: {speedup:.2f}x")