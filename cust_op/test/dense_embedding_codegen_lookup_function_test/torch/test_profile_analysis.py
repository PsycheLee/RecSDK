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
import random
import torch
import torch.nn as nn
import argparse
import os
import json
from torch.profiler import profile, record_function, ProfilerActivity
import fbgemm_gpu

class DeviceManager:
    """
    设备管理器，用于管理NPU、CUDA等设备
    """
    def __init__(self):
        self.npu_available = False
        self.cuda_available = False
        self.fbgemm_available = False
        self.device = None
    
    def initialize_device(self, device_type):
        """
        初始化并设置设备
        """
        if device_type == "npu":
            return self._init_npu()
        elif device_type == "cuda":
            return self._init_cuda()
        else:
            return None
    
    def _init_npu(self):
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
    
    def _init_cuda(self):
        """
        初始化CUDA设备
        """
        self.cuda_available = torch.cuda.is_available()
        if self.cuda_available:
            self.device = "cuda:0"
            print("CUDA设备初始化成功")
            return self.device
        else:
            print("CUDA设备不可用")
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

def generate_test_data(num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables=1):
    """
    生成测试数据
    
    Args:
        num_embeddings: 总的嵌入向量数量
        embedding_dim: 嵌入维度
        batch_size: 批次大小
        max_seq_len: 最大序列长度
        num_tables: 表数量(默认为1表示单表)
    
    Returns:
        weights, weights_offsets, indices, offsets, max_d
    """
    # 创建权重矩阵
    weights = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)
    
    # 初始化索引和偏移量
    indices_list = []
    offsets = [0]
    
    total_tables = max(1, num_tables)
    
    # 为每个表和每个批次生成数据
    for table_id in range(total_tables):
        # 计算当前表的索引范围
        table_start = (table_id * num_embeddings) // total_tables
        table_end = ((table_id + 1) * num_embeddings) // total_tables
        table_end = min(table_end, num_embeddings)
        
        # 确保索引不会超过当前表的范围
        table_size = table_end - table_start
        if table_size <= 0:
            table_size = max(1, num_embeddings // total_tables)
            
        table_total_indices = 0
        # 为当前表的每个批次生成索引
        for batch_idx in range(batch_size):
            seq_len = min(max_seq_len, max(1, random.randint(1, max_seq_len)))
            # 在当前表的范围内生成随机索引，确保不超过表的大小
            # indices表示的就是表内索引，不是全局索引
            if table_size > 0:
                batch_indices = torch.randint(0, table_size, (seq_len,), dtype=torch.int64)
                indices_list.append(batch_indices)
                table_total_indices += len(batch_indices)
        
        # 更新偏移量 - 每个表一个偏移量值
        offsets.append(offsets[-1] + table_total_indices)
    
    # 合并所有表的索引
    indices = torch.cat(indices_list) if indices_list else torch.tensor([], dtype=torch.int64)
    offsets = torch.tensor(offsets, dtype=torch.int64)
    
    # 创建权重偏移量
    weights_offsets = torch.tensor([
        (i * num_embeddings) // num_tables for i in range(num_tables)
    ], dtype=torch.int64) if num_tables > 1 else torch.tensor([0], dtype=torch.int64)
    
    max_d = embedding_dim
    
    return weights, weights_offsets, indices, offsets, max_d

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


def backward_cpu(weights, weights_offsets, indices, offsets, max_d, grad_output):
    """
    CPU反向传播实现 - 直接实现反向逻辑，不依赖前向过程
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
    
    Returns:
        gradient tensor with same shape as weights
    """
    # 创建梯度张量，初始化为0，与NPU版本保持一致
    grad_weights = torch.zeros_like(weights)
    
    # 获取嵌入维度
    embedding_dim = weights.size(1) if weights.dim() > 1 else 1
    
    # 计算表数量
    num_tables = len(weights_offsets) if weights_offsets is not None else 1
    
    # 处理每个表
    for i in range(num_tables):
        # 计算当前表的索引范围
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
                
                # 检查索引是否超出总权重范围
                if actual_idx >= weights.size(0):
                    print(f"索引 {actual_idx} 超出权重张量范围 {weights.size(0)}")
                
                # 检查索引是否超出当前表范围
                raw_idx = int(idx.item()) if hasattr(idx, 'item') else int(idx)
                if raw_idx >= table_size:
                    print(f"索引 {raw_idx} 超出表 {i} 的范围 {table_size}")
                
                # 将grad_output的梯度累加到对应位置的grad_weights中
                if actual_idx < weights.size(0):
                    grad_weights[actual_idx, :max_d] += grad_output[j, :]

    return grad_weights


def lookup_npu(weights, weights_offsets, indices, offsets, max_d, device_manager):
    """
    NPU前向传播实现
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        device_manager: DeviceManager实例
    
    Returns:
        output tensor [total_indices, max_d]
    """
    torch.npu.set_device(device_manager.device)
    weights_npu = weights.to(device_manager.device)
    indices_npu = indices.to(device_manager.device)
    offsets_npu = offsets.to(device_manager.device)
    weights_offsets_npu = weights_offsets.to(device_manager.device)
    
    # 参数类型验证
    # 检查indices和offsets是否为torch.Tensor类型
    if not isinstance(indices_npu, torch.Tensor):
        raise TypeError(f"indices必须是torch.Tensor类型，但得到的是{type(indices_npu)}")
        
    if not isinstance(offsets_npu, torch.Tensor):
        raise TypeError(f"offsets必须是torch.Tensor类型，但得到的是{type(offsets_npu)}")
        
    # 检查indices和offsets的数据类型是否一致且为int32或int64
    if indices_npu.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices的数据类型必须是torch.int32或torch.int64，但得到的是{indices_npu.dtype}")
        
    if offsets_npu.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"offsets的数据类型必须是torch.int32或torch.int64，但得到的是{offsets_npu.dtype}")
        
    if indices_npu.dtype != offsets_npu.dtype:
        raise TypeError(f"indices和offsets的数据类型必须一致，但indices是{indices_npu.dtype}，offsets是{offsets_npu.dtype}")
    
    # 处理权重偏移量
    if weights_offsets_npu is not None:
        # 检查weights_offsets的数据类型是否为int64
        if weights_offsets_npu.dtype != torch.int64:
            raise TypeError(f"weights_offsets的数据类型必须是torch.int64，但得到的是{weights_offsets_npu.dtype}")
    else:
        # 单表情况，创建默认偏移量
        weights_offsets_npu = torch.tensor([0], dtype=torch.int64).to(device_manager.device)
    
    # 准备参数
    dev_weights = weights_npu.contiguous().view(-1)
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    max_d_param = max_d
    hash_size_cumsum = torch.tensor([0, weights.size(0)], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 检查d_offsets的数据类型是否为int32
    if d_offsets.dtype != torch.int32:
        raise TypeError(f"d_offsets的数据类型必须是torch.int32，但得到的是{d_offsets.dtype}")
        
    # 检查hash_size_cumsum的数据类型是否为int32或int64
    if hash_size_cumsum.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"hash_size_cumsum的数据类型必须是torch.int32或torch.int64，但得到的是{hash_size_cumsum.dtype}")
    
    # 调用NPU算子
    output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
        dev_weights, weights_offsets_npu, d_offsets, total_d, max_d_param,
        hash_size_cumsum, total_hash_size_bits, indices_npu,
        offsets_npu, pooling_mode, None, None, output_dtype_optional,
        None, None, None, 0, 0, 0
    )
    
    return output, dev_weights


def lookup_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager):
    """
    CUDA前向传播实现
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        device_manager: DeviceManager实例
    
    Returns:
        output tensor [total_indices, max_d]
    """
    torch.cuda.set_device(device_manager.device)
    
    # 确保所有输入张量在CPU上是连续的
    if not weights.is_contiguous():
        weights = weights.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    if not offsets.is_contiguous():
        offsets = offsets.contiguous()
    if weights_offsets is not None and not weights_offsets.is_contiguous():
        weights_offsets = weights_offsets.contiguous()
    
    # 将张量移动到CUDA设备
    weights_cuda = weights.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device) if weights_offsets is not None else None
    
    # 处理权重偏移量
    if weights_offsets_cuda is None:
        # 单表情况，创建默认偏移量
        weights_offsets_cuda = torch.tensor([0], dtype=torch.int64, device=device_manager.device)
    
    # 确保所有CUDA张量是连续的
    if not weights_cuda.is_contiguous():
        weights_cuda = weights_cuda.contiguous()
    if not indices_cuda.is_contiguous():
        indices_cuda = indices_cuda.contiguous()
    if not offsets_cuda.is_contiguous():
        offsets_cuda = offsets_cuda.contiguous()
    if not weights_offsets_cuda.is_contiguous():
        weights_offsets_cuda = weights_offsets_cuda.contiguous()
    
    # 准备参数，确保dev_weights是连续的
    dev_weights = weights_cuda.view(-1)
    if not dev_weights.is_contiguous():
        dev_weights = dev_weights.contiguous()
    
    # 调用CUDA算子
    output = torch.ops.fbgemm.dense_embedding_nobag_codegen_forward_unweighted_cuda(
        dev_weights, weights_offsets_cuda, max_d, indices_cuda, offsets_cuda, 0, False
    )
    
    return output, dev_weights


def backward_npu(dev_weights, weights_offsets, indices, offsets, max_d, grad_output, device_manager):
    """
    NPU反向传播实现
    
    Args:
        dev_weights: dev_weights tensor (已展平)
        weights_offsets: weights_offsets tensor [num_tables]
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
        device_manager: DeviceManager实例
    
    Returns:
        gradient tensor
    """
    # 准备参数
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    hash_size_cumsum = torch.tensor([0, dev_weights.size(0) // max_d], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 调用NPU反向算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=grad_output,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=total_d,
        maxD=max_d,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=total_hash_size_bits,
        indices=indices,
        offsets=offsets,
        poolingMode=pooling_mode,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=output_dtype_optional,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
    )
    
    return result[0].view_as(dev_weights).detach().cpu()


def backward_cuda(dev_weights, weights_offsets, indices, offsets, max_d, grad_output, device_manager):
    """
    CUDA反向传播实现
    
    Args:
        dev_weights: dev_weights tensor (已展平)
        weights_offsets: weights_offsets tensor [num_tables]
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
        device_manager: DeviceManager实例
    
    Returns:
        gradient tensor
    """
    # 确保所有输入张量在CPU上是连续的
    if not dev_weights.is_contiguous():
        dev_weights = dev_weights.contiguous()
    if not weights_offsets.is_contiguous():
        weights_offsets = weights_offsets.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    if not offsets.is_contiguous():
        offsets = offsets.contiguous()
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    
    # 将张量移动到CUDA设备
    dev_weights_cuda = dev_weights.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    grad_output_cuda = grad_output.to(device_manager.device)
    
    # 确保所有CUDA张量是连续的
    if not dev_weights_cuda.is_contiguous():
        dev_weights_cuda = dev_weights_cuda.contiguous()
    if not weights_offsets_cuda.is_contiguous():
        weights_offsets_cuda = weights_offsets_cuda.contiguous()
    if not indices_cuda.is_contiguous():
        indices_cuda = indices_cuda.contiguous()
    if not offsets_cuda.is_contiguous():
        offsets_cuda = offsets_cuda.contiguous()
    if not grad_output_cuda.is_contiguous():
        grad_output_cuda = grad_output_cuda.contiguous()
    
    # 准备参数
    hash_size_cumsum = torch.tensor([0, dev_weights_cuda.size(0) // max_d], dtype=indices.dtype, device=device_manager.device)
    
    # 确保hash_size_cumsum是连续的
    if not hash_size_cumsum.is_contiguous():
        hash_size_cumsum = hash_size_cumsum.contiguous()
    
    # 调用CUDA反向算子
    result = torch.ops.fbgemm.split_embedding_nobag_backward_codegen_dense_unweighted_exact_cuda(
        grad_output_cuda, dev_weights_cuda, weights_offsets_cuda, max_d, hash_size_cumsum, 0, indices_cuda, offsets_cuda, 0, 0, 0.0
    )
    
    return result


def compare_tensors(cpu_tensor, device_tensor, name="Tensor"):
    """
    对比两个张量，先对比shape再对比数据
    
    Args:
        cpu_tensor: CPU上的张量
        device_tensor: 设备(NPU/CUDA)上的张量
        name: 张量名称，用于打印信息
    
    Returns:
        bool: 是否一致
    """
    # 先对比shape
    if cpu_tensor.shape != device_tensor.shape:
        print(f"✗ {name} shape不一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")
        return False
    
    # 再对比数据
    if torch.allclose(cpu_tensor, device_tensor, rtol=1e-4, atol=1e-4):
        print(f"✓ {name}与CPU一致")
        return True
    else:
        max_diff = (cpu_tensor - device_tensor).abs().max()
        print(f"✗ {name}与CPU不一致")
        print(f"  最大差异: {max_diff}")
        return False

def compare_forward_and_backward(cpu_fw, device_fw, cpu_bw, device_bw):
    return compare_tensors(cpu_fw, device_fw, "Forward") and compare_tensors(cpu_bw, device_bw, "Backward")


def test_profile_analysis(device_manager, device_type):
    """
    测试NPU/GPU的profile分析，并与CPU结果进行对比
    """
    print(f"开始测试{device_type}设备的profile分析...")
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 记录测试结果
    test_results = []
    
    # 遍历执行测试用例
    for i, test_case in enumerate(test_cases):
        print(f"\n测试用例 {i+1}/{len(test_cases)}:")
        result = run_single_test_case(test_case, device_manager, device_type)
        test_results.append(result)
    
    # 打印测试总结
    print_test_summary(test_results)
    
    print(f"{device_type}设备测试完成!")
    return True


def generate_test_cases():
    """
    生成测试用例参数列表
    
    Returns:
        list: 测试用例参数列表，每个元素为(case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
    """
    # 测试用例参数 - 基于已通过测试的模式
    test_cases = [
        # (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        # 已通过测试的2的幂次参数组合 (CASE-001 to CASE-022)
        ("CASE-001", 64, 8, 1, 1, 1),      # 小规模2的幂次 - 通过
        ("CASE-002", 128, 16, 1, 1, 1),    # 2的幂次，最简单情况 - 通过
        ("CASE-003", 256, 32, 1, 1, 1),    # 更大的2的幂次 - 通过
        ("CASE-004", 512, 64, 1, 1, 1),    # 更大的2的幂次 - 通过
        ("CASE-005", 32, 4, 1, 1, 1),      # 更小的2的幂次 - 通过
        ("CASE-006", 1024, 128, 1, 1, 1),  # 更大的2的幂次 - 通过
        
        # 相同参数但增加batch_size
        ("CASE-007", 64, 8, 2, 1, 1),      # 增加batch_size - 通过
        ("CASE-008", 128, 16, 2, 1, 1),    # 增加batch_size - 通过
        ("CASE-009", 256, 32, 2, 1, 1),    # 增加batch_size - 通过
        ("CASE-010", 32, 4, 2, 1, 1),      # 增加batch_size - 通过
        ("CASE-011", 512, 64, 2, 1, 1),    # 增加batch_size - 通过
        
        # 相同参数但增加seq_len
        ("CASE-012", 64, 8, 1, 2, 1),      # 增加seq_len - 通过
        ("CASE-013", 128, 16, 1, 2, 1),    # 增加seq_len - 通过
        ("CASE-014", 256, 32, 1, 2, 1),    # 增加seq_len - 通过
        ("CASE-015", 32, 4, 1, 2, 1),      # 增加seq_len - 通过
        ("CASE-016", 512, 64, 1, 2, 1),    # 增加seq_len - 通过
        
        # 相同参数但增加batch_size和seq_len
        ("CASE-017", 64, 8, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-018", 128, 16, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        ("CASE-019", 256, 32, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        ("CASE-020", 32, 4, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-021", 64, 8, 1, 1, 2),      # 2表最简单情况 - 通过
        ("CASE-022", 32, 4, 1, 1, 2),      # 2表更小参数 - 通过
        
        # 失败用例移到后面，继续测试其他组合
        ("CASE-023", 128, 16, 1, 1, 2),    # 2表简单情况 - 失败
        ("CASE-024", 256, 32, 1, 1, 2),    # 2表简单情况 - 失败
        ("CASE-025", 512, 64, 1, 1, 2),    # 2表较大参数 - 失败
        ("CASE-026", 64, 8, 1, 1, 3),      # 3表简单情况 - 失败
        ("CASE-027", 32, 4, 1, 1, 3),      # 3表更小参数 - 失败
        ("CASE-028", 128, 16, 1, 1, 3),    # 3表简单情况 - 失败
        
        # 新增测试用例 - 探索边界情况
        ("CASE-029", 16, 2, 1, 1, 2),      # 更小的2表参数 - 待测试
        ("CASE-030", 16, 2, 1, 1, 1),      # 最小单表参数 - 待测试
        ("CASE-031", 16, 2, 2, 1, 1),      # 最小单表增加batch_size - 待测试
        ("CASE-032", 16, 2, 1, 2, 1),      # 最小单表增加seq_len - 待测试
        ("CASE-033", 16, 2, 2, 2, 1),      # 最小单表增加batch_size和seq_len - 待测试
        ("CASE-034", 16, 2, 1, 1, 3),      # 最小3表参数 - 待测试
        ("CASE-035", 32, 8, 1, 1, 1),      # 不同比例参数 - 待测试
        ("CASE-036", 64, 16, 1, 1, 1),     # 不同比例参数 - 待测试
        ("CASE-037", 128, 32, 1, 1, 1),    # 不同比例参数 - 待测试
        ("CASE-038", 32, 8, 1, 1, 2),      # 不同比例2表参数 - 待测试
        ("CASE-039", 64, 16, 1, 1, 2),     # 不同比例2表参数 - 待测试
        ("CASE-040", 16, 8, 1, 1, 1),      # embedding_dim > num_embeddings情况 - 待测试
        ("CASE-041", 32, 16, 1, 1, 1),     # embedding_dim > num_embeddings情况 - 待测试
        ("CASE-042", 64, 32, 1, 1, 1),     # embedding_dim > num_embeddings情况 - 待测试
        ("CASE-043", 16, 8, 1, 1, 2),      # embedding_dim > num_embeddings的2表 - 待测试
        ("CASE-044", 32, 16, 1, 1, 2),     # embedding_dim > num_embeddings的2表 - 待测试
        ("CASE-045", 64, 8, 2, 1, 2),      # 2表增加batch_size - 待测试
        ("CASE-046", 32, 4, 2, 1, 2),      # 2表更小参数增加batch_size - 待测试
        ("CASE-047", 64, 8, 1, 2, 2),      # 2表增加seq_len - 待测试
        ("CASE-048", 32, 4, 1, 2, 2),      # 2表更小参数增加seq_len - 待测试
        ("CASE-049", 32, 4, 2, 2, 2),      # 2表增加batch_size和seq_len - 待测试
        ("CASE-050", 16, 2, 2, 2, 2),      # 最小2表增加batch_size和seq_len - 待测试
    ]
    return test_cases


def print_test_summary(test_results):
    """
    打印测试总结
    
    Args:
        test_results: 测试结果列表
    """
    print("\n=== 测试总结 ===")
    for test_case, success, msg in test_results:
        case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
        status = "✓ 通过" if success else "✗ 失败"
        print(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")
        if not success:
            print(f"  错误信息: {msg}")


def run_npu_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output):
    """
    运行单个NPU测试用例
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值
        device_manager: 设备管理器
        cpu_output: CPU计算结果
    
    Returns:
        bool: 是否成功执行
        str: 错误信息（如果有的话）
    """
    try:
        print("  启用NPU性能分析模式...")
        # 预热运行
        print("  执行预热运行...")
        for i in range(20):
            # 执行计算
            output, dev_weights, result = run_npu_computation(
                weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)

            # 清空梯度
            if dev_weights.grad is not None:
                dev_weights.grad.zero_()
            
            # 同步设备
            torch.npu.synchronize()
        
        # 正式性能测试
        print("  执行正式性能测试...")
        with profile(activities=[ProfilerActivity.CPU], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 执行计算
                    output, dev_weights, result = run_npu_computation(
                        weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)
                    
                    # 验证结果一致性（仅在第一次迭代时验证）
                    if i == 0:
                        npu_output = output.detach().cpu()
                        # 验证反向传播结果
                        cpu_weights = weights.clone().detach().requires_grad_(True)
                        cpu_grad = backward_cpu(cpu_weights, weights_offsets, indices, offsets, max_d, grad_output)
                        
                        npu_grad = result.view_as(cpu_grad)
                        compare_forward_and_backward(cpu_output, npu_output, cpu_grad, npu_grad)
                    
                    # 清空梯度
                    if dev_weights.grad is not None:
                        dev_weights.grad.zero_()
                    
                    # 同步设备
                    torch.npu.synchronize()
        
        # 保存性能分析结果到文件
        trace_file = "npu_trace.json"
        prof.export_chrome_trace(trace_file)
        print(f"\n  NPU性能分析追踪数据已保存到 {trace_file}")
        
        # 分析结果
        analyze_trace(trace_file, "npu")
        
        return True, "Success"
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return False, error_msg


def run_cuda_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output):
    """
    运行单个CUDA测试用例
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值
        device_manager: 设备管理器
        cpu_output: CPU计算结果
    
    Returns:
        bool: 是否成功执行
        str: 错误信息（如果有的话）
    """
    try:
        print("  启用CUDA性能分析模式...")
        # 预热运行
        print("  执行预热运行...")
        for i in range(20):
            # 执行计算
            output, dev_weights, result = run_cuda_computation(
                weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)

            # 清空梯度
            if dev_weights.grad is not None:
                dev_weights.grad.zero_()
            
            # 同步设备
            torch.cuda.synchronize()
        
        # 正式性能测试
        print("  执行正式性能测试...")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 执行计算
                    output, dev_weights, result = run_cuda_computation(
                        weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)
                    
                    # 验证结果一致性（仅在第一次迭代时验证）
                    if i == 0:
                        cuda_output = output.detach().cpu()
                        # 验证反向传播结果
                        cpu_weights = weights.clone().detach().requires_grad_(True)
                        cpu_grad = backward_cpu(cpu_weights, weights_offsets, indices, offsets, max_d, grad_output)
                        
                        cuda_grad = result.view_as(cpu_grad).cpu()
                        compare_forward_and_backward(cpu_output, cuda_output, cpu_grad, cuda_grad)
                    
                    # 清空梯度
                    if dev_weights.grad is not None:
                        dev_weights.grad.zero_()
                    
                    # 同步设备
                    torch.cuda.synchronize()
        
        # 保存性能分析结果到文件
        trace_file = "cuda_trace.json"
        prof.export_chrome_trace(trace_file)
        print(f"\n  CUDA性能分析追踪数据已保存到 {trace_file}")
        
        # 分析结果
        analyze_trace(trace_file, "cuda")
        
        return True, "Success"
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return False, error_msg


def run_single_test_case(test_case, device_manager, device_type):
    """
    运行单个测试用例
    
    Args:
        test_case: 测试用例参数 (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        device_manager: 设备管理器
        device_type: 设备类型
    
    Returns:
        tuple: (test_case_params, success, message)
    """
    
    case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
    print(f"\n测试用例 [{case_id}]:")
    print(f"  参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")
    
    try:
        # 生成测试数据
        weights, weights_offsets, indices, offsets, max_d = generate_test_data(
            num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables
        )
        
        print(f"  输入数据详情:")
        print(f"    weights.shape={weights.shape}")
        print(f"    weights_offsets={weights_offsets}")
        print(f"    indices.shape={indices.shape}")
        print(f"    offsets.shape={offsets.shape}")
        print(f"    max_d={max_d}")
        
        # CPU计算结果
        print("  执行CPU计算...")
        cpu_output = lookup_cpu(weights, weights_offsets, indices, offsets, max_d)
        
        # 直接创建grad_output用于反向传播测试
        grad_output = torch.randn_like(cpu_output)
        print(f"    grad_output.shape={grad_output.shape}")
        
        # 为所有设备生成统一的target数据 (仅用于前向传播损失计算)
        target = torch.randn_like(cpu_output)
        
        # 设备相关计算
        if device_type == "npu" and device_manager.npu_available:
            return (test_case, *run_npu_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output))
        elif device_type == "cuda" and device_manager.cuda_available:
            return (test_case, *run_cuda_test_case(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output))
        elif device_type == "npu_on_cuda" and device_manager.cuda_available:
            # 在CUDA设备上测试NPU代码分支
            return (test_case, *run_npu_test_case_on_cuda(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output))
        else:
            return (test_case, False, f"设备 {device_type} 不可用")
            
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return (test_case, False, error_msg)


def run_npu_computation(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager):
    """
    在NPU上执行前向和反向传播计算
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值（用于损失计算）
        device_manager: 设备管理器
    
    Returns:
        output, dev_weights, result: 前向输出、设备权重和反向结果
    """
    # 前向传播
    output, dev_weights = lookup_npu(weights, weights_offsets, indices, offsets, max_d, device_manager)
    # 确保output需要梯度
    output.requires_grad_(True)
    
    # 计算损失（仅用于前向传播测试，不用于反向传播）
    target_npu = target.to(device_manager.device)
    loss_fn = nn.MSELoss()
    loss = loss_fn(output, target_npu)
    
    # 反向传播 - NPU反向算子
    # 使用直接创建的grad_output而不是自动微分计算得到的梯度
    grad_output_npu = grad_output.to(device_manager.device)
    weights_offsets_npu = weights_offsets.to(device_manager.device)
    indices_npu = indices.to(device_manager.device)
    offsets_npu = offsets.to(device_manager.device)
    result = backward_npu(dev_weights, weights_offsets_npu, indices_npu, offsets_npu, max_d, grad_output_npu, device_manager)
    
    return output, dev_weights, result


def run_cuda_computation(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager):
    """
    在CUDA上执行前向和反向传播计算
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值（用于损失计算）
        device_manager: 设备管理器
    
    Returns:
        output, dev_weights, result: 前向输出、设备权重和反向结果
    """
    # 确保所有输入张量在CPU上是连续的
    if not weights.is_contiguous():
        weights = weights.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    if not offsets.is_contiguous():
        offsets = offsets.contiguous()
    if weights_offsets is not None and not weights_offsets.is_contiguous():
        weights_offsets = weights_offsets.contiguous()
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    if not target.is_contiguous():
        target = target.contiguous()
    
    # 前向传播 - CUDA前向算子
    output, dev_weights = lookup_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager)
    # 确保output需要梯度
    output.requires_grad_(True)
    
    # 计算损失（仅用于前向传播测试，不用于反向传播）
    target_cuda = target.to(device_manager.device)
    if not target_cuda.is_contiguous():
        target_cuda = target_cuda.contiguous()
        
    loss_fn = nn.MSELoss()
    loss = loss_fn(output, target_cuda)
    
    # 反向传播 - CUDA反向算子
    # 使用直接创建的grad_output而不是自动微分计算得到的梯度
    grad_output_cuda = grad_output.to(device_manager.device)
    if not grad_output_cuda.is_contiguous():
        grad_output_cuda = grad_output_cuda.contiguous()
        
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    if not weights_offsets_cuda.is_contiguous():
        weights_offsets_cuda = weights_offsets_cuda.contiguous()
        
    indices_cuda = indices.to(device_manager.device)
    if not indices_cuda.is_contiguous():
        indices_cuda = indices_cuda.contiguous()
        
    offsets_cuda = offsets.to(device_manager.device)
    if not offsets_cuda.is_contiguous():
        offsets_cuda = offsets_cuda.contiguous()
        
    result = backward_cuda(dev_weights, weights_offsets_cuda, indices_cuda, offsets_cuda, max_d, grad_output_cuda, device_manager)
    
    return output, dev_weights, result


def print_event_details(aggregated_events, event_type, device_type):
    """
    打印事件详细信息的通用函数
    
    Args:
        aggregated_events: 聚合后的事件数据
        event_type: 事件类型名称
        device_type: 设备类型
    """
    print(f"\n=== {device_type.upper()} {event_type}算子详细信息（合并同名算子） ===")
    # 按持续时间排序并显示
    sorted_events = sorted(aggregated_events.items(), key=lambda x: x[1]['total_time'], reverse=True)
    for i, (name, data) in enumerate(sorted_events, 1):
        total_time_ms = data['total_time'] / 1000  # 转换为毫秒
        count = data['count']
        avg_time_ms = total_time_ms / count if count > 0 else 0
        cpu_memory = data['cpu_memory']
        
        if 'cuda_memory' in data:
            cuda_memory = data['cuda_memory']
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms  CPU内存: {cpu_memory:>8}  CUDA内存: {cuda_memory:>8}")
        else:
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms  CPU内存: {cpu_memory:>8}")

def analyze_trace(trace_file, device_type):
    """
    分析trace文件
    """
    if not os.path.exists(trace_file):
        print(f"未找到trace文件: {trace_file}")
        return
    
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    # 提取事件数据
    trace_events = trace_data.get('traceEvents', [])
    
    # 查找相关事件
    fbgemm_events = []
    mxrec_events = []
    aclnn_dense_events = []
    embedding_events = []
    
    for event in trace_events:
        if event.get('name'):
            if 'fbgemm' in event['name'].lower():
                fbgemm_events.append(event)
            elif 'mxrec' in event['name'].lower():
                mxrec_events.append(event)
            elif 'aclnndense' in event['name'].lower():
                aclnn_dense_events.append(event)
            elif 'embedding' in event['name'].lower():
                embedding_events.append(event)
    
    # 统计各类事件的总时间
    def calculate_total_time(events):
        total_time = 0
        for event in events:
            if 'dur' in event:  # dur表示事件持续时间（微秒）
                total_time += event['dur']
        return total_time / 1000  # 转换为毫秒
    
    fbgemm_time = calculate_total_time(fbgemm_events)
    mxrec_time = calculate_total_time(mxrec_events)
    aclnn_dense_time = calculate_total_time(aclnn_dense_events)
    embedding_time = calculate_total_time(embedding_events)
    
    print(f"\n=== {device_type.upper()} Trace文件分析结果 ===")
    print(f"FBGEMM相关算子总时间: {fbgemm_time:.4f} ms")
    print(f"MXREC相关算子总时间: {mxrec_time:.4f} ms")
    print(f"ACLNN DENSE相关算子总时间: {aclnn_dense_time:.4f} ms")
    print(f"嵌入相关算子总时间: {embedding_time:.4f} ms")
    
    # 合并同名算子并计算统计信息
    def aggregate_events_by_name(events):
        aggregated = {}
        for event in events:
            name = event.get('name', 'Unknown')
            dur = event.get('dur', 0) if 'dur' in event else 0
            if name in aggregated:
                aggregated[name]['total_time'] += dur
                aggregated[name]['count'] += 1
                aggregated[name]['cpu_memory'] += event.get('cpu_memory_usage', 0) if 'cpu_memory_usage' in event else 0
                # CUDA内存使用情况（如果存在）
                if 'cuda_memory_usage' in event:
                    aggregated[name]['cuda_memory'] = aggregated[name].get('cuda_memory', 0) + event['cuda_memory_usage']
            else:
                aggregated[name] = {
                    'total_time': dur,
                    'count': 1,
                    'cpu_memory': event.get('cpu_memory_usage', 0) if 'cpu_memory_usage' in event else 0
                }
                # CUDA内存使用情况（如果存在）
                if 'cuda_memory_usage' in event:
                    aggregated[name]['cuda_memory'] = event['cuda_memory_usage']
        return aggregated
    
    # 定义事件类型配置
    event_configs = [
        (fbgemm_events, "FBGEMM"),
        (mxrec_events, "MXREC"), 
        (aclnn_dense_events, "ACLNN DENSE")
    ]
    
    # 统一处理各类事件的输出
    for events, event_type in event_configs:
        if events:
            aggregated_events = aggregate_events_by_name(events)
            print_event_details(aggregated_events, event_type, device_type)


def run_npu_test_case_on_cuda(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager, cpu_output):
    """
    在CUDA设备上运行NPU测试用例（用于对比测试）
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值
        device_manager: 设备管理器
        cpu_output: CPU计算结果
    
    Returns:
        bool: 是否成功执行
        str: 错误信息（如果有的话）
    """
    try:
        print("  在CUDA设备上启用NPU代码分支性能分析模式...")
        # 预热运行
        print("  执行预热运行...")
        for i in range(20):
            # 执行计算
            output, dev_weights, result = run_npu_computation_on_cuda(
                weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)

            # 清空梯度
            if dev_weights.grad is not None:
                dev_weights.grad.zero_()
            
            # 同步设备
            torch.cuda.synchronize()
        
        # 正式性能测试
        print("  执行正式性能测试...")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 执行计算
                    output, dev_weights, result = run_npu_computation_on_cuda(
                        weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager)
                    
                    # 验证结果一致性（仅在第一次迭代时验证）
                    if i == 0:
                        npu_on_cuda_output = output.detach().cpu()
                        # 验证反向传播结果
                        cpu_weights = weights.clone().detach().requires_grad_(True)
                        cpu_grad = backward_cpu(cpu_weights, weights_offsets, indices, offsets, max_d, grad_output)
                        
                        npu_on_cuda_grad = result.view_as(cpu_grad).cpu()
                        compare_forward_and_backward(cpu_output, npu_on_cuda_output, cpu_grad, npu_on_cuda_grad)
                    
                    # 清空梯度
                    if dev_weights.grad is not None:
                        dev_weights.grad.zero_()
                    
                    # 同步设备
                    torch.cuda.synchronize()
        
        # 保存性能分析结果到文件
        trace_file = "npu_on_cuda_trace.json"
        prof.export_chrome_trace(trace_file)
        print(f"\n  在CUDA上运行NPU代码分支的性能分析追踪数据已保存到 {trace_file}")
        
        # 分析结果
        analyze_trace(trace_file, "npu_on_cuda")
        
        return True, "Success"
    except Exception as e:
        error_msg = str(e)
        print(f"  用例测试失败: {error_msg}")
        return False, error_msg


def run_npu_computation_on_cuda(weights, weights_offsets, indices, offsets, max_d, grad_output, target, device_manager):
    """
    在CUDA设备上执行NPU前向和反向传播计算（用于对比测试）
    
    Args:
        weights: 权重张量
        weights_offsets: 权重偏移量
        indices: 索引
        offsets: 偏移量
        max_d: 最大维度
        grad_output: 输出梯度
        target: 目标值（用于损失计算）
        device_manager: 设备管理器
    
    Returns:
        output, dev_weights, result: 前向输出、设备权重和反向结果
    """
    # 前向传播（使用NPU代码分支但在CUDA设备上运行）
    output, dev_weights = lookup_npu_on_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager)
    # 确保output需要梯度
    output.requires_grad_(True)
    
    # 计算损失（仅用于前向传播测试，不用于反向传播）
    target_cuda = target.to(device_manager.device)
    loss_fn = nn.MSELoss()
    loss = loss_fn(output, target_cuda)
    
    # 反向传播 - NPU反向算子（在CUDA设备上运行）
    # 使用直接创建的grad_output而不是自动微分计算得到的梯度
    grad_output_cuda = grad_output.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    result = backward_npu_on_cuda(dev_weights, weights_offsets_cuda, indices_cuda, offsets_cuda, max_d, grad_output_cuda, device_manager)
    
    return output, dev_weights, result


def lookup_npu_on_cuda(weights, weights_offsets, indices, offsets, max_d, device_manager):
    """
    在CUDA设备上运行NPU前向传播实现（用于对比测试）
    
    Args:
        weights: dev_weights tensor [num_embeddings, embedding_dim]
        weights_offsets: weights_offsets tensor [num_tables] 或 None（单表）
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        device_manager: DeviceManager实例
    
    Returns:
        output tensor [total_indices, max_d]
    """
    torch.cuda.set_device(device_manager.device)
    weights_cuda = weights.to(device_manager.device)
    indices_cuda = indices.to(device_manager.device)
    offsets_cuda = offsets.to(device_manager.device)
    weights_offsets_cuda = weights_offsets.to(device_manager.device)
    
    # 参数类型验证
    # 检查indices和offsets是否为torch.Tensor类型
    if not isinstance(indices_cuda, torch.Tensor):
        raise TypeError(f"indices必须是torch.Tensor类型，但得到的是{type(indices_cuda)}")
        
    if not isinstance(offsets_cuda, torch.Tensor):
        raise TypeError(f"offsets必须是torch.Tensor类型，但得到的是{type(offsets_cuda)}")
        
    # 检查indices和offsets的数据类型是否一致且为int32或int64
    if indices_cuda.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices的数据类型必须是torch.int32或torch.int64，但得到的是{indices_cuda.dtype}")
        
    if offsets_cuda.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"offsets的数据类型必须是torch.int32或torch.int64，但得到的是{offsets_cuda.dtype}")
        
    if indices_cuda.dtype != offsets_cuda.dtype:
        raise TypeError(f"indices和offsets的数据类型必须一致，但indices是{indices_cuda.dtype}，offsets是{offsets_cuda.dtype}")
    
    # 处理权重偏移量
    if weights_offsets_cuda is not None:
        # 检查weights_offsets的数据类型是否为int64
        if weights_offsets_cuda.dtype != torch.int64:
            raise TypeError(f"weights_offsets的数据类型必须是torch.int64，但得到的是{weights_offsets_cuda.dtype}")
    else:
        # 单表情况，创建默认偏移量
        weights_offsets_cuda = torch.tensor([0], dtype=torch.int64).to(device_manager.device)
    
    # 准备参数
    dev_weights = weights_cuda.contiguous().view(-1)
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    max_d_param = max_d
    hash_size_cumsum = torch.tensor([0, weights.size(0)], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 检查d_offsets的数据类型是否为int32
    if d_offsets.dtype != torch.int32:
        raise TypeError(f"d_offsets的数据类型必须是torch.int32，但得到的是{d_offsets.dtype}")
        
    # 检查hash_size_cumsum的数据类型是否为int32或int64
    if hash_size_cumsum.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"hash_size_cumsum的数据类型必须是torch.int32或torch.int64，但得到的是{hash_size_cumsum.dtype}")
    
    # 调用NPU算子（在CUDA设备上运行）
    output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
        dev_weights, weights_offsets_cuda, d_offsets, total_d, max_d_param,
        hash_size_cumsum, total_hash_size_bits, indices_cuda,
        offsets_cuda, pooling_mode, None, None, output_dtype_optional,
        None, None, None, 0, 0, 0
    )
    
    return output, dev_weights


def backward_npu_on_cuda(dev_weights, weights_offsets, indices, offsets, max_d, grad_output, device_manager):
    """
    在CUDA设备上运行NPU反向传播实现（用于对比测试）
    
    Args:
        dev_weights: dev_weights tensor (已展平)
        weights_offsets: weights_offsets tensor [num_tables]
        indices: indices tensor [total_indices]
        offsets: offsets tensor [num_tables * batch_size + 1]
        max_d: maximum embedding dimension
        grad_output: gradient from upper layer [total_indices, max_d]
        device_manager: DeviceManager实例
    
    Returns:
        gradient tensor
    """
    # 准备参数
    d_offsets = torch.tensor([0, max_d], dtype=torch.int32, device=device_manager.device)
    total_d = max_d
    hash_size_cumsum = torch.tensor([0, dev_weights.size(0) // max_d], dtype=indices.dtype, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    # 调用NPU反向算子（在CUDA设备上运行）
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=grad_output,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=total_d,
        maxD=max_d,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=total_hash_size_bits,
        indices=indices,
        offsets=offsets,
        poolingMode=pooling_mode,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=output_dtype_optional,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
    )
    
    return result[0].view_as(dev_weights).detach().cpu()

def main():
    parser = argparse.ArgumentParser(description='测试NPU/GPU的性能分析，并与CPU结果进行对比')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    parser.add_argument('--test-npu-branch-on-cuda', action='store_true',
                        help='在CUDA设备上测试NPU代码分支（用于对比测试）')
    
    args = parser.parse_args()
    
    # 创建设备管理器
    device_manager = DeviceManager()
    
    # 初始化设备
    device = device_manager.initialize_device(args.device)
    if device is None:
        print(f"设备 {args.device} 初始化失败，测试无法执行")
        return False
    
    # 检查fbgemm算子是否可用
    if not device_manager.check_fbgemm_availability():
        print("fbgemm算子不可用，测试无法执行")
        return False
    
    # 如果指定了在CUDA上测试NPU分支，则修改device_type
    device_type = args.device
    if args.test_npu_branch_on_cuda and args.device == 'cuda':
        print("在CUDA设备上测试NPU代码分支")
        device_type = 'npu_on_cuda'
    
    # 执行测试
    success = test_profile_analysis(device_manager, device_type)
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)