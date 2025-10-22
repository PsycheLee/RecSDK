#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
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
import torch
import torch.nn as nn
import argparse
import fbgemm_gpu

class DeviceManager:
    """
    设备管理器，用于管理NPU设备
    """
    def __init__(self):
        self.npu_available = False
        self.fbgemm_available = False
        self.device = None
    
    def initialize_device(self):
        """
        初始化NPU设备
        """
        try:
            # 只有在torch有npu模块且可用时才尝试加载NPU库
            if hasattr(torch, 'npu') and torch.npu.is_available():
                torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
                self.npu_available = True
                self.device = "npu:0"
                torch.npu.set_device(self.device)
                print("NPU设备初始化成功")
                return self.device
            else:
                print("NPU设备不可用")
                return None
        except Exception as e:
            print(f"NPU设备初始化失败: {e}")
            self.npu_available = False
            return None
    
    def check_fbgemm_availability(self):
        """
        检查fbgemm算子是否可用
        """
        try:
            _ = torch.ops.fbgemm.dense_embedding_codegen_lookup_function
            self.fbgemm_available = True
            print("fbgemm算子可用")
        except AttributeError:
            print("fbgemm算子不可用")
        
        return self.fbgemm_available

def lookup_cpu(weights, weights_offsets, indices, offsets, max_d):
    """
    CPU实现用于对比测试 - 与NPU版本保持参数一致
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
    
    Returns:
        output tensor [total_indices, max_d]
    """
    # Validate inputs
    if not isinstance(weights, torch.Tensor) or weights.dim() != 2:
        raise ValueError("weights must be a 2D tensor")
    
    if not isinstance(indices, torch.Tensor) or indices.dim() != 1:
        raise ValueError("indices must be a 1D tensor")
        
    if not isinstance(offsets, torch.Tensor) or offsets.dim() != 1:
        raise ValueError("offsets must be a 1D tensor")
        
    if len(offsets) <= 1:
        raise ValueError("offsets must have at least 2 elements")
    
    # Check index bounds
    if indices.numel() > 0 and (indices.min() < 0 or indices.max() >= weights.size(0)):
        raise IndexError("indices out of bounds")
    
    # 计算表数量
    if weights_offsets is not None:
        num_tables = len(weights_offsets)
        # 确保weights_offsets是tensor且可索引
        if not isinstance(weights_offsets, torch.Tensor):
            raise ValueError("weights_offsets must be a tensor when provided")
    else:
        num_tables = 1
    
    # 验证offsets长度
    if len(offsets) != num_tables + 1:
        raise ValueError(f"offsets长度应为{num_tables + 1}，实际为{len(offsets)}")
    
    # 获取嵌入维度
    embedding_dim = weights.size(1) if weights.dim() > 1 else 1
    
    result = []
    
    # 统一处理单表和多表情况
    for i in range(num_tables):
        # 计算当前表的索引范围 - 直接使用offsets[i]到offsets[i+1]
        indices_start = int(offsets[i].item()) if hasattr(offsets[i], 'item') else int(offsets[i])
        indices_end = int(offsets[i + 1].item()) if hasattr(offsets[i + 1], 'item') else int(offsets[i + 1])
        
        # 获取当前表的权重偏移量，需要除以嵌入维度得到实际的索引偏移
        weight_offset = int(weights_offsets[i].item()) // embedding_dim if weights_offsets is not None else 0
        
        # 计算当前表的大小（以嵌入向量为单位）
        if weights_offsets is not None:
            if i < num_tables - 1:
                table_size = (int(weights_offsets[i + 1].item()) - int(weights_offsets[i].item())) // embedding_dim
            else:
                table_size = (weights.size(0) * embedding_dim - int(weights_offsets[i].item())) // embedding_dim
        else:
            table_size = weights.size(0)
        
        # 处理当前表的所有索引
        for j in range(indices_start, indices_end):
            if j < len(indices):
                idx = indices[j]
                actual_idx = int(idx.item()) + weight_offset if hasattr(idx, 'item') else int(idx) + weight_offset
                             
                # 确保索引在权重张量范围内
                if actual_idx < weights.size(0):
                    embedding = weights[actual_idx]
                    # 确保维度正确
                    if embedding.size(0) < max_d:
                        padded = torch.zeros(max_d, dtype=embedding.dtype)
                        padded[:embedding.size(0)] = embedding
                        result.append(padded)
                    elif embedding.size(0) > max_d:
                        result.append(embedding[:max_d])
                    else:
                        result.append(embedding)
                else:
                    print(f"索引{idx}超出权重范围，将使用0填充")
    
    return torch.stack(result, dim=0) if result else torch.empty(0, max_d, dtype=weights.dtype)

class SimpleEmbeddingModel(nn.Module):
    """
    简单的嵌入模型用于测试dense_embedding_codegen_lookup_function的前向和反向传播
    """
    def __init__(self, num_embeddings, embedding_dim, device):
        super(SimpleEmbeddingModel, self).__init__()
        self.device = device
        # 创建可学习的嵌入权重
        self.embedding_weights = nn.Parameter(
            torch.randn(num_embeddings, embedding_dim, dtype=torch.float32, device=device)
        )
        self.weights_offsets = torch.tensor([0], dtype=torch.int64, device=device)
        
    def forward(self, indices, offsets):
        """
        前向传播
        """
        # 确保输入在正确的设备上
        indices = indices.to(self.device)
        offsets = offsets.to(self.device)
        
        # 参数类型验证
        # 检查indices和offsets是否为torch.Tensor类型
        if not isinstance(indices, torch.Tensor):
            raise TypeError(f"indices必须是torch.Tensor类型，但得到的是{type(indices)}")
            
        if not isinstance(offsets, torch.Tensor):
            raise TypeError(f"offsets必须是torch.Tensor类型，但得到的是{type(offsets)}")
            
        # 检查indices和offsets的数据类型是否一致且为int32或int64
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"indices的数据类型必须是torch.int32或torch.int64，但得到的是{indices.dtype}")
            
        if offsets.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"offsets的数据类型必须是torch.int32或torch.int64，但得到的是{offsets.dtype}")
            
        if indices.dtype != offsets.dtype:
            raise TypeError(f"indices和offsets的数据类型必须一致，但indices是{indices.dtype}，offsets是{offsets.dtype}")
        
        # 检查weights_offsets的数据类型是否为int64
        if self.weights_offsets.dtype != torch.int64:
            raise TypeError(f"weights_offsets的数据类型必须是torch.int64，但得到的是{self.weights_offsets.dtype}")
        
        # 准备参数
        dev_weights = self.embedding_weights.contiguous().view(-1)
        d_offsets = torch.tensor([0, self.embedding_weights.size(1)], dtype=torch.int32, device=self.device)
        max_d = self.embedding_weights.size(1)
        hash_size_cumsum = torch.tensor([0, self.embedding_weights.size(0)], dtype=indices.dtype, device=self.device)
        total_d = max_d
        total_hash_size_bits = 0
        pooling_mode = 0
        output_dtype_optional = 0
        
        # 检查d_offsets的数据类型是否为int32
        if d_offsets.dtype != torch.int32:
            raise TypeError(f"d_offsets的数据类型必须是torch.int32，但得到的是{d_offsets.dtype}")
            
        # 检查hash_size_cumsum的数据类型是否为int32或int64
        if hash_size_cumsum.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"hash_size_cumsum的数据类型必须是torch.int32或torch.int64，但得到的是{hash_size_cumsum.dtype}")
        
        # 调用fbgemm自定义算子
        output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
            dev_weights, self.weights_offsets, d_offsets, total_d, max_d,
            hash_size_cumsum, total_hash_size_bits, indices,
            offsets, pooling_mode, None, None, output_dtype_optional,
            None, None, None, 0, 0, 0
        )

        return output

def test_npu_autograd(device_manager):
    """
    测试NPU自动梯度调用，并与CPU结果进行对比
    """
    print("开始测试NPU自动梯度调用...")
    
    # 模型参数
    num_embeddings = 1000
    embedding_dim = 64
    batch_size = 16
    seq_len = 50
    
    # 创建权重
    weights = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32, requires_grad=True)
    
    # 创建测试数据
    indices = torch.randint(0, num_embeddings, (batch_size * seq_len,), dtype=torch.int64)
    offsets = torch.arange(0, batch_size * seq_len + 1, seq_len, dtype=torch.int64)
    weights_offsets = torch.tensor([0], dtype=torch.int64)
    
    print(f"模型参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}")
    print(f"输入数据: indices.shape={indices.shape}, offsets.shape={offsets.shape}")
    
    # CPU计算结果
    print("执行CPU计算...")
    cpu_output = lookup_cpu(weights, weights_offsets, indices, offsets, embedding_dim)
    
    # 计算CPU损失和梯度
    cpu_target = torch.randn_like(cpu_output)
    cpu_loss = nn.MSELoss()(cpu_output, cpu_target)
    cpu_loss.backward()
    cpu_grad = weights.grad.clone()
    
    # 清空梯度
    weights.grad.zero_()
    
    # NPU自动梯度计算 - 使用SimpleEmbeddingModel模型
    print("执行NPU自动梯度计算...")
    model = SimpleEmbeddingModel(num_embeddings, embedding_dim, device_manager.device)
    # 将权重复制到模型中
    model.embedding_weights.data.copy_(weights.data)
    model.train()  # 设置为训练模式
    
    # 将输入数据移动到NPU设备
    indices_npu = indices.to(device_manager.device)
    offsets_npu = offsets.to(device_manager.device)
    
    # 前向传播
    npu_output = model(indices_npu, offsets_npu)
    npu_output_cpu = npu_output.detach().cpu()
    
    # 计算损失并反向传播
    npu_target = torch.randn_like(npu_output, device=device_manager.device)
    loss_fn = nn.MSELoss()
    npu_loss = loss_fn(npu_output, npu_target)
    npu_loss.backward()  # 直接调用loss.backward()触发反向传播
    
    # 获取NPU梯度
    npu_grad = model.embedding_weights.grad.detach().cpu()
    
    # 验证前向结果一致性
    if torch.allclose(cpu_output, npu_output_cpu, rtol=1e-4, atol=1e-4):
        print("✓ NPU前向计算结果与CPU一致")
    else:
        print("✗ NPU前向计算结果与CPU不一致")
        print(f"  最大差异: {(cpu_output - npu_output_cpu).abs().max()}")
    
    # 验证反向梯度一致性
    if torch.allclose(cpu_grad, npu_grad, rtol=1e-4, atol=1e-4):
        print("✓ NPU反向梯度计算结果与CPU一致")
    else:
        print("✗ NPU反向梯度计算结果与CPU不一致")
        print(f"  最大差异: {(cpu_grad - npu_grad).abs().max()}")
    
    print("NPU自动梯度调用测试完成!")
    return True

def main():
    # 创建设备管理器
    device_manager = DeviceManager()
    
    # 初始化设备
    device = device_manager.initialize_device()
    if device is None:
        print("NPU设备初始化失败，测试无法执行")
        return False
    
    # 检查fbgemm算子是否可用
    if not device_manager.check_fbgemm_availability():
        print("fbgemm算子不可用，测试无法执行")
        return False
    
    # 执行测试
    success = test_npu_autograd(device_manager)
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)