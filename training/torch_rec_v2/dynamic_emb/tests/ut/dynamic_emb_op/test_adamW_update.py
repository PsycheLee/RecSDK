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
    dynamic_emb_adamW_with_pointer,
)


class OptimizerParams:
    '''优化器参数
        beta1: 一阶衰减系数，默认0.9
        beta2: 二阶衰减系数，默认0.999
        eps: 小常数，防止除零，默认1e-8
        weight_decay: 权重衰减系数，默认0.0
        iter_num: 当前迭代次数，默认1
    '''
    def __init__(self, beta1, beta2, eps, weight_decay, iter_num):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.iter_num = iter_num


@pytest.fixture
def optimizer_params(beta1, beta2, eps, weight_decay, iter_num):
    return OptimizerParams(
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        iter_num=iter_num,
    )


def get_dim_pointers_optimized(x_2d):
    """利用内存布局特性高效计算首地址"""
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


def adamW_update_basic_python(
    grads: torch.Tensor,
    values: torch.Tensor,
    lr: float,
    optimizer_params: OptimizerParams,
) -> torch.Tensor:
    """Python 实现 AdamW 更新
    Args:
        grads: 梯度张量，形状为 (num_embeddings, embedding_dim)
        values: 值张量，包含参数和优化器状态，形状为 (num_embeddings, embedding_dim * 3)
            每一行包含 [参数, 一阶矩m, 二阶矩v]
        optimizer_params: 优化器参数，包含 lr, beta1, beta2, eps, weight_decay, iter_num
    Returns:
        更新后的参数张量，形状为 (num_embeddings, embedding_dim)
    """
    # 从optimizer_params中提取参数
    beta1 = optimizer_params.beta1
    beta2 = optimizer_params.beta2
    eps = optimizer_params.eps
    weight_decay = optimizer_params.weight_decay
    iter_num = optimizer_params.iter_num

    # 分离张量，避免梯度传播到优化器参数
    grads = grads.detach()
    values = values.detach()
    # 从values中提取参数和优化器状态
    embedding_dim = grads.shape[1]
    params = values[:, :embedding_dim].clone()
    
    m = values[:, embedding_dim:embedding_dim * 2].clone()
    v = values[:, embedding_dim * 2:].clone()

    # 更新一阶矩和二阶矩
    m = beta1 * m + (1 - beta1) * grads
    v = beta2 * v + (1 - beta2) * grads**2
    # 计算修正后的一阶矩和二阶矩
    m_hat = m / (1 - beta1**iter_num)
    v_hat = v / (1 - beta2**iter_num)
    # 更新参数
    params -= lr * ((m_hat / (torch.sqrt(v_hat) + eps)) + weight_decay * params)
    # 将更新后的参数和优化器状态合并回values
    updated_values = torch.cat([params, m, v], dim=1)

    return updated_values


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", [1, 1024, 4096, 8192, 10240, 102400])
@pytest.mark.parametrize("embedding_dim", [8, 64, 128, 256, 512, 1024])
@pytest.mark.parametrize("lr", [0.001, 0.01, 0.1])
@pytest.mark.parametrize("beta1", [0.9])
@pytest.mark.parametrize("beta2", [0.999])
@pytest.mark.parametrize("eps", [1e-8])
@pytest.mark.parametrize("weight_decay", [0.0, 0.01, 0.1])
@pytest.mark.parametrize("iter_num", [1, 10, 20])
def test_dynamic_emb_adamW_with_pointer(device, batch_size, embedding_dim, lr, optimizer_params):
    """测试动态嵌入 AdamW 更新算子"""
    # 从optimizer_params中提取参数
    beta1 = optimizer_params.beta1
    beta2 = optimizer_params.beta2
    eps = optimizer_params.eps
    weight_decay = optimizer_params.weight_decay
    iter_num = optimizer_params.iter_num

    torch.npu.set_device(device)
    # 生成随机梯度和参数
    grads = torch.randn(batch_size, embedding_dim, dtype=torch.float32, device=f'npu:{device}')
    params = torch.randn(batch_size, embedding_dim, dtype=torch.float32, device=f'npu:{device}')
    m = torch.zeros_like(grads, dtype=torch.float32)
    v = torch.zeros_like(grads, dtype=torch.float32)
    # 合并参数和优化器状态
    values = torch.cat([params, m, v], dim=1)

    values_copy = values.clone()
    val_pointers = get_dim_pointers_optimized(values)

    dynamic_emb_adamW_with_pointer(grads, val_pointers, DynamicEmbDataType.Float32, embedding_dim * 2, 
                                   lr, beta1, beta2, eps, weight_decay, iter_num)
    updated_values = adamW_update_basic_python(grads, values_copy, lr, optimizer_params)

    diff = torch.abs(values.cpu() - updated_values.cpu())
    max_diff = diff.max().item()

    assert max_diff < 1e-5, f"Max diff {max_diff} exceeds tolerance"


@pytest.mark.parametrize("device", [0])
def test_dynamic_emb_adamW_with_pointer_invalid_inputs(device):
    """测试动态嵌入 AdamW 更新算子的无效输入"""
    torch.npu.set_device(device)
    # 测试空梯度张量
    grads = torch.empty(0, 128, dtype=torch.float32, device=f'npu:{device}')
    values = torch.randn(1024, 128 * 3, dtype=torch.float32, device=f'npu:{device}')
    val_pointers = get_dim_pointers_optimized(values)

    with pytest.raises(ValueError, match="grads must have at least one element"):
        dynamic_emb_adamW_with_pointer(grads, val_pointers, DynamicEmbDataType.Float32, 128 * 2, 
                                       0.001, 0.9, 0.999, 1e-8, 0.0, 1)
