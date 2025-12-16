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

import pytest
import torch

from dynamic_emb_extensions import (
    DynamicEmbDataType,
    dynamic_emb_Adam_with_pointer,
)


class OptimizerParams:
    '''优化器参数f
        lr: 学习率
        beta1: 一阶衰减系数
        beta2: 二阶衰减系数
        eps: 小常数，防止除零
        weight_decay: 权重衰减系数
    '''
    def __init__(self, lr, beta1, beta2, eps, weight_decay):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay


@pytest.fixture
def optimizer_params(lr, beta1, beta2, eps, weight_decay):
    return OptimizerParams(
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
    )


def get_dim_pointers_optimized(x_2d):
    """利用内存布局特性高效计算每行首地址"""
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    # 取出二维张量的维度
    n, m = x_2d.size()
    # 计算每个元素的字节大小
    elem_size = x_2d.element_size()
    # 计算每行的字节偏移量
    row_stride = m * elem_size
    # 计算指针数组
    pointers = [x_2d.data_ptr() + i * row_stride for i in range(n)]
    return torch.tensor(pointers, dtype=torch.int64, device=x_2d.device)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", [1, 1024, 4096, 8192, 10240, 102400])
@pytest.mark.parametrize("embedding_dim", [8, 64, 128, 256, 512, 1024])
@pytest.mark.parametrize("lr", [0.001, 0.01, 0.1])
@pytest.mark.parametrize("beta1", [0.9])
@pytest.mark.parametrize("beta2", [0.999])
@pytest.mark.parametrize("eps", [1e-8])
@pytest.mark.parametrize("weight_decay", [0.0, 0.001, 0.01, 0.1])
def test_dynamic_emb_Adam_with_pointer(device, batch_size, embedding_dim, optimizer_params):
    """测试动态嵌入 Adam 更新算子"""
    # 从optimizer_params中提取参数
    lr = optimizer_params.lr
    beta1 = optimizer_params.beta1
    beta2 = optimizer_params.beta2
    eps = optimizer_params.eps
    weight_decay = optimizer_params.weight_decay
    # 最大迭代次数
    iter_num_max = 20
    # 设置device
    torch.npu.set_device(device)
    # 生成初始随机参数
    params_init = torch.randn(batch_size, embedding_dim, dtype=torch.float32, device=f'npu:{device}')
    params = params_init.clone()
    m = torch.zeros_like(params, dtype=torch.float32)
    v = torch.zeros_like(params, dtype=torch.float32)
    # # 合并参数和优化器状态
    values = torch.cat([params, m, v], dim=1)
    # # 计算指针数组
    val_pointers = get_dim_pointers_optimized(values)
    # torch.optim.Adam (基准) 准备参数，需要 nn.Parameter 包装
    param_torch = torch.nn.Parameter(params_init.clone().detach())
    # 实例化优化器
    optimizer_torch = torch.optim.Adam([param_torch], 
                                 lr=lr, 
                                 betas=(beta1, beta2), 
                                 eps=eps, 
                                 weight_decay=weight_decay)

    for iter_num in range(1, iter_num_max + 1):
        grads = torch.randn(batch_size, embedding_dim, dtype=torch.float32, device=f'npu:{device}')
        dynamic_emb_Adam_with_pointer(grads, val_pointers, DynamicEmbDataType.Float32, embedding_dim * 2, 
                                   lr, beta1, beta2, eps, weight_decay, iter_num)
        torch.npu.synchronize()

        # 赋值梯度
        optimizer_torch.zero_grad()
        param_torch.grad = grads.clone().detach()
        # 执行更新
        optimizer_torch.step()
        # 提取结果
        result_torch_Adam = param_torch.data
        updated_params_custom = values[:, :embedding_dim]  # 从被原地更新的 values 中提取参数
        # 对比差异
        diff = torch.abs(updated_params_custom.cpu() - result_torch_Adam.cpu())
        max_diff = diff.max().item()

        assert max_diff < 1e-5, f"Max diff {max_diff} exceeds tolerance"
