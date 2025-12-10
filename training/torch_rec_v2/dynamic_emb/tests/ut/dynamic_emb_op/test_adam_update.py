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
import torch_npu

from dynamic_emb_extensions import (
    DynamicEmbDataType,
    dynamic_emb_adam_with_pointer,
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


def adam_update_npu_reference(
    grads: torch.Tensor,
    values: torch.Tensor,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    iter_num: int = 1,
) -> torch.Tensor:
    """
    NPU-native reference implementation for Adam update.
    All computations are done on NPU using torch ops that mimic NPU kernel behavior.
    """
    assert grads.device == values.device and "npu" in str(grads.device), "Must run on NPU"
    
    # 分离张量（但仍在 NPU）
    grads = grads.detach()
    values = values.detach()
    
    embedding_dim = grads.shape[1]
    params = values[:, :embedding_dim]
    m = values[:, embedding_dim:2*embedding_dim]
    v = values[:, 2*embedding_dim:]
    
    # effective_grad = grad + weight_decay * param (on NPU)
    effective_grad = grads + weight_decay * params

    # Update moments
    new_m = beta1 * m + (1.0 - beta1) * effective_grad
    new_v = beta2 * v + (1.0 - beta2) * (effective_grad * effective_grad)

    # ⭐ 关键：在 NPU 上计算 bias_correction 使用 torch.pow
    # 注意：beta1, beta2 是 scalar float，需转为 tensor 并放到 NPU
    device = grads.device
    beta1_t = torch.tensor(beta1, dtype=torch.float32, device=device)
    beta2_t = torch.tensor(beta2, dtype=torch.float32, device=device)
    iter_t = torch.tensor(float(iter_num), dtype=torch.float32, device=device)

    # Compute 1 - beta^iter on NPU
    bias_correction1 = 1.0 - torch.pow(beta1_t, iter_t)  # shape: ()
    bias_correction2 = 1.0 - torch.pow(beta2_t, iter_t)

    # Avoid division by zero (though unlikely)
    m_hat = new_m / bias_correction1
    v_hat = new_v / bias_correction2

    # Update params: delta = lr * m_hat / (sqrt(v_hat) + eps)
    sqrt_vhat = torch.sqrt(v_hat)
    denom = sqrt_vhat + eps
    delta_w = lr * (m_hat / denom)
    new_params = params - delta_w

    # Concatenate back
    updated_values = torch.cat([new_params, new_m, new_v], dim=1)
    return updated_values

def adam_update_basic_python(
    grads: torch.Tensor,
    values: torch.Tensor,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    iter_num: int = 1,
) -> torch.Tensor:
    """Python 实现 Adam 更新
    Args:
        grads: 梯度张量，形状为 (num_embeddings, embedding_dim)
        values: 值张量，包含参数和优化器状态，形状为 (num_embeddings, embedding_dim * 3)
            每一行包含 [参数, 一阶矩m, 二阶矩v]
        lr: 学习率
        beta1: 一阶衰减系数，默认0.9
        beta2: 二阶衰减系数，默认0.999
        eps: 小常数，防止除零，默认1e-8
        weight_decay: 权重衰减系数，默认0.0
        iter_num: 当前迭代次数，默认1
    
    Returns:
        更新后的参数张量，形状为 (num_embeddings, embedding_dim)
    """
    # 分离张量，避免梯度传播到优化器参数
    grads = grads.detach()
    values = values.detach()
    # 从values中提取参数和优化器状态
    embedding_dim = grads.shape[1]
    params = values[:, :embedding_dim].clone()
    m = values[:, embedding_dim:embedding_dim*2].clone()
    v = values[:, embedding_dim*2:].clone()

    # 计算有效梯度 g'_t = g_t + l2_grad, 其中 l2_grad = weight_decay * params
    effective_grad = grads + weight_decay * params
    # 更新一阶矩和二阶矩
    new_m = beta1 * m + (1.0 - beta1) * effective_grad
    new_v = beta2 * v + (1.0 - beta2) * effective_grad * effective_grad
    # 计算修正后的一阶矩和二阶矩
    # m_hat = new_m / (1.0 - beta1**(float(iter_num)))
    # v_hat = new_v / (1.0 - beta2**(float(iter_num)))
    m_hat = new_m / (1.0 - beta1**iter_num)
    v_hat = new_v / (1.0 - beta2**iter_num)
    # 更新参数
    delta_w = lr * (m_hat / (torch.sqrt(v_hat) + eps))
    params = params - delta_w
    # 将更新后的参数和优化器状态合并回values
    updated_values = torch.cat([params, new_m, new_v], dim=1)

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
def test_dynamic_emb_adam_with_pointer(device, batch_size, embedding_dim, lr, beta1, beta2, eps, weight_decay, iter_num):
    """测试动态嵌入 Adam 更新算子"""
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


    # print(f"grads: {grads}")
    # print(f"values: {values}")

    dynamic_emb_adam_with_pointer(grads, val_pointers, DynamicEmbDataType.Float32, embedding_dim * 2, lr, beta1, beta2, eps, weight_decay, iter_num)
    # updated_values = adam_update_basic_python(grads, values_copy, lr, beta1, beta2, eps, weight_decay, iter_num)
    updated_values = adam_update_npu_reference(grads, values_copy, lr, beta1, beta2, eps, weight_decay, iter_num)
    
    # print(f"updated_values_python: {updated_values}")
    # print(f"values_npu: {values}")


    values_cpu = values.cpu()
    updated_values_cpu = updated_values.cpu()
    rtol = 1e-4
    atol = 1e-4
    # 使用 torch.allclose 进行混合容忍度校验
    is_close = torch.allclose(values_cpu, updated_values_cpu, rtol=rtol, atol=atol)

    if not is_close:
        # 如果不通过，计算 Max Diff 并报告详细信息，帮助调试
        diff = torch.abs(values_cpu - updated_values_cpu)
        max_diff = diff.max().item()
        
        # 找出 Max Diff 对应的预期容忍度
        # expected_tolerance = atol + rtol * |updated_values_cpu|
        expected_tolerance = atol + rtol * torch.abs(updated_values_cpu)
        max_expected_tolerance = expected_tolerance.max().item()
        
        # 断言失败，并报告详细的误差和容忍度信息
        assert is_close, (
            f"Test failed with Max Diff: {max_diff:.8e}. "
            f"Expected error <= atol + rtol * |ref| (Max Expected Tolerance: {max_expected_tolerance:.8e}). "
            f"Current settings: rtol={rtol}, atol={atol}. "
            "Please check NPU kernel logic or adjust tolerance."
        )


    # diff = torch.abs(values_cpu - updated_values_cpu)
    # max_diff = diff.max().item()
    # print(f"diff: {diff}")
    # assert max_diff < 1e-5, f"Max diff {max_diff} exceeds tolerance"
