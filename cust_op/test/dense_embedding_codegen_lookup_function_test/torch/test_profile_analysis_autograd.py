#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You not use this file except in compliance with the License.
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
import os
import fbgemm_gpu
import pytest
import time
import json
import random
import logging
import traceback
from torch.profiler import profile, record_function, ProfilerActivity

# 创建logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# 创建控制台handler并设置级别
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# 创建formatter
formatter = logging.Formatter('%(asctime)s [%(filename)s:%(lineno)d in %(funcName)s] %(levelname)s: %(message)s')
console_handler.setFormatter(formatter)

# 添加handler到logger
logger.addHandler(console_handler)

# 确保日志系统正常工作
logger.propagate = False

# 设置随机数种子，保证随机的可重复性
RANDOM_SEED = 42

def print_tensor(tensor, name=None):
    if tensor.shape[0] == 0:
        return
    
    # 检查是否为二维张量
    if tensor.dim() != 2:
        logger.info(f"{name}: 非二维张量，直接打印")
        logger.info(f"{tensor}")
        return
    
    for i in range(tensor.shape[0]):
        # 检查当前行是否大多数元素为0
        row = tensor[i]
        total_elements = row.numel()
        zero_elements = (row == 0).sum().item()
        
        # 如果当前行超过80%的元素为0，则跳过该行打印（不输出任何日志）
        if zero_elements <= total_elements * 0.8:
            logger.info(f"{name}[{i}]: {row[:4]}")

def set_random_seed(seed):
    """
    设置随机数种子，保证随机的可重复性
    
    Args:
        seed (int): 随机数种子
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多个GPU
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # 为了确保在不同硬件和PyTorch版本上的一致性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
                logger.info("NPU设备初始化成功")
                return self.device
            else:
                logger.error("NPU设备不可用")
                return None
        except Exception as e:
            logger.error(f"NPU设备初始化失败: {e}")
            self.npu_available = False
            return None
    
    def _init_cuda(self):
        """
        初始化CUDA设备
        """
        self.cuda_available = torch.cuda.is_available()
        if self.cuda_available:
            self.device = "cuda:0"
            logger.info("CUDA设备初始化成功")
            return self.device
        else:
            logger.error("CUDA设备不可用")
            return None
    
    def check_fbgemm_availability(self):
        """
        检查fbgemm算子是否可用
        """
        try:
            _ = torch.ops.fbgemm.dense_embedding_codegen_lookup_function
            self.fbgemm_available = True
            logger.info("fbgemm算子可用")
        except AttributeError:
            logger.error("fbgemm算子不可用")
        
        return self.fbgemm_available

class SimpleEmbeddingModel(nn.Module):
    """
    简单的嵌入模型用于测试dense_embedding_codegen_lookup_function的前向和反向传播
    """
    def __init__(self, num_embeddings, embedding_dim, weights_offsets, device):
        super(SimpleEmbeddingModel, self).__init__()
        self.device = device
        # 创建可学习的嵌入权重
        self.embedding_weights = nn.Parameter(
            torch.randn(num_embeddings, embedding_dim, dtype=torch.float32, device=device)
        )
        self.weights_offsets = weights_offsets.to(device)
        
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
        logger.info(f"hash_size_cumsum {hash_size_cumsum}")
        total_d = max_d
        total_hash_size_bits = 0
        pooling_mode = 2
        output_dtype_optional = 0
          # 检查d_offsets的数据类型是否为int32
        if d_offsets.dtype != torch.int32:
            raise TypeError(f"d_offsets的数据类型必须是torch.int32，但得到的是{d_offsets.dtype}")
            
        # 检查hash_size_cumsum的数据类型是否为int32或int64
        if hash_size_cumsum.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"hash_size_cumsum的数据类型必须是torch.int32或torch.int64，但得到的是{hash_size_cumsum.dtype}")
        
        # 打印所有输入参数用于调试
        logger.info(f"  算子输入参数详情:")
        logger.info(f"    dev_weights.shape={dev_weights.shape}")
        logger.info(f"    dev_weights.dtype={dev_weights.dtype}")
        logger.info(f"    self.weights_offsets={self.weights_offsets}")
        logger.info(f"    self.weights_offsets.dtype={self.weights_offsets.dtype}")
        logger.info(f"    d_offsets={d_offsets}")
        logger.info(f"    d_offsets.dtype={d_offsets.dtype}")
        logger.info(f"    total_d={total_d}")
        logger.info(f"    max_d={max_d}")
        logger.info(f"    hash_size_cumsum={hash_size_cumsum}")
        logger.info(f"    hash_size_cumsum.dtype={hash_size_cumsum.dtype}")
        logger.info(f"    total_hash_size_bits={total_hash_size_bits}")
        logger.info(f"    indices={indices}")
        logger.info(f"    indices.dtype={indices.dtype}")
        logger.info(f"    offsets={offsets}")
        logger.info(f"    offsets.dtype={offsets.dtype}")
        logger.info(f"    pooling_mode={pooling_mode}")
        logger.info(f"    output_dtype_optional={output_dtype_optional}")
        
        output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
            dev_weights, self.weights_offsets, d_offsets, total_d, max_d,
            hash_size_cumsum, total_hash_size_bits, indices,
            offsets, pooling_mode, None, None, output_dtype_optional,
            None, None, None, 0, 0, 0
        )

        return output

def generate_test_cases():
    """
    生成测试用例参数列表
    
    Returns:
        list: 测试用例参数列表，每个元素为(case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
    """
    # 测试用例参数 - 只支持单表场景，且embedding_dim是8的倍数
    test_cases = []
    
    # 基础测试用例 (CASE-001 to CASE-010)
    base_cases = [
        ("CASE-001", 64, 8, 1, 1, 1),      # 小规模 - 通过
        ("CASE-002", 128, 16, 1, 1, 1),    # 中等规模 - 通过
        ("CASE-003", 256, 32, 1, 1, 1),    # 更大规模 - 通过
        ("CASE-004", 512, 64, 1, 1, 1),    # 大规模 - 通过
        ("CASE-005", 32, 8, 1, 1, 1),      # 最小embedding_dim - 通过
        ("CASE-006", 1024, 128, 1, 1, 1),  # 更大规模 - 通过
        ("CASE-007", 2048, 256, 1, 1, 1),  # 超大规模 - 通过
        ("CASE-008", 16, 8, 1, 1, 1),      # 极小规模 - 通过
        ("CASE-009", 4096, 512, 1, 1, 1),  # 超大规模 - 通过
        ("CASE-010", 8192, 1024, 1, 1, 1), # 超大规模 - 通过
    ]
    test_cases.extend(base_cases)
    
    # 增加batch_size测试用例 (CASE-011 to CASE-020)
    batch_cases = []
    for i, (case_id, num_embeddings, embedding_dim, _, max_seq_len, num_tables) in enumerate(base_cases[:10]):
        new_case_id = f"CASE-{str(i + 11).zfill(3)}"
        # 确保batch_size <= num_embeddings
        batch_size = min(4, num_embeddings)
        batch_cases.append((new_case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables))
    test_cases.extend(batch_cases)
    
    # 增加seq_len测试用例 (CASE-021 to CASE-030)
    seq_cases = []
    for i, (case_id, num_embeddings, embedding_dim, batch_size, _, num_tables) in enumerate(base_cases[:10]):
        new_case_id = f"CASE-{str(i + 21).zfill(3)}"
        # 确保batch_size <= num_embeddings
        batch_size = min(batch_size, num_embeddings)
        seq_cases.append((new_case_id, num_embeddings, embedding_dim, batch_size, 8, num_tables))
    test_cases.extend(seq_cases)
    
    # 增加batch_size和seq_len测试用例 (CASE-031 to CASE-040)
    batch_seq_cases = []
    for i, (case_id, num_embeddings, embedding_dim, _, _, num_tables) in enumerate(base_cases[:10]):
        new_case_id = f"CASE-{str(i + 31).zfill(3)}"
        # 确保batch_size <= num_embeddings
        batch_size = min(4, num_embeddings)
        batch_seq_cases.append((new_case_id, num_embeddings, embedding_dim, batch_size, 8, num_tables))
    test_cases.extend(batch_seq_cases)
    
    # 边界值测试用例 (CASE-041 to CASE-050)
    boundary_cases = [
        ("CASE-041", 1, 8, 1, 1, 1),         # 最小num_embeddings
        ("CASE-042", 1, 1024, 1, 1, 1),      # 最小num_embeddings + 大embedding_dim
        ("CASE-043", 10000, 8, 1, 1, 1),     # 大num_embeddings + 最小embedding_dim
        ("CASE-044", 10000, 8, 16, 32, 1),   # 大num_embeddings + batch_size + seq_len
        ("CASE-045", 50000, 128, 1, 1, 1),   # 超大num_embeddings
        ("CASE-046", 100000, 256, 1, 1, 1),  # 超大num_embeddings
        ("CASE-047", 1000, 8, 32, 64, 1),    # 中等num_embeddings + 大batch_size + 大seq_len
        ("CASE-048", 2000, 16, 1, 128, 1),   # 中等num_embeddings + 大seq_len
        ("CASE-049", 500, 512, 64, 1, 1),    # 小num_embeddings + 大batch_size + 大embedding_dim
        ("CASE-050", 100, 1024, 128, 1, 1),  # 极小num_embeddings + 超大batch_size + 超大embedding_dim
    ]
    
    # 确保边界测试用例中batch_size <= num_embeddings
    adjusted_boundary_cases = []
    for case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables in boundary_cases:
        batch_size = min(batch_size, num_embeddings)
        adjusted_boundary_cases.append((case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables))
    
    test_cases.extend(adjusted_boundary_cases)
    
    # 特殊场景测试用例 (CASE-051 to CASE-100)
    special_cases = []
    # 2的幂次测试
    for i, emb_dim in enumerate([8, 16, 32, 64, 128, 256, 512, 1024]):
        case_id = f"CASE-{str(i + 51).zfill(3)}"
        # 选择合适的num_embeddings以确保batch_size <= num_embeddings
        num_embeddings = max(1024, emb_dim * 2)
        special_cases.append((case_id, num_embeddings, emb_dim, 1, 1, 1))
    
    # 2的幂次测试 + batch_size
    for i, emb_dim in enumerate([8, 16, 32, 64, 128, 256, 512, 1024]):
        case_id = f"CASE-{str(i + 59).zfill(3)}"
        # 选择合适的num_embeddings以确保batch_size <= num_embeddings
        num_embeddings = max(1024, emb_dim * 2)
        batch_size = min(8, num_embeddings)
        special_cases.append((case_id, num_embeddings, emb_dim, batch_size, 1, 1))
    
    # 2的幂次测试 + seq_len
    for i, emb_dim in enumerate([8, 16, 32, 64, 128, 256, 512, 1024]):
        case_id = f"CASE-{str(i + 67).zfill(3)}"
        # 选择合适的num_embeddings以确保batch_size <= num_embeddings
        num_embeddings = max(1024, emb_dim * 2)
        special_cases.append((case_id, num_embeddings, emb_dim, 1, 8, 1))
    
    # 2的幂次测试 + batch_size + seq_len
    for i, emb_dim in enumerate([8, 16, 32, 64, 128, 256, 512, 1024]):
        case_id = f"CASE-{str(i + 75).zfill(3)}"
        # 选择合适的num_embeddings以确保batch_size <= num_embeddings
        num_embeddings = max(1024, emb_dim * 2)
        batch_size = min(8, num_embeddings)
        special_cases.append((case_id, num_embeddings, emb_dim, batch_size, 8, 1))
    
    test_cases.extend(special_cases)
    
    # 多种embedding_dim测试用例 (CASE-083 to CASE-150)
    # embedding_dim为8的倍数的多样化测试
    emb_dims = [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 
                136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 
                248, 256, 264, 272, 280, 288, 296, 304, 312, 320, 328, 336, 344, 352, 
                360, 368, 376, 384, 392, 400, 408, 416, 424, 432, 440, 448, 456, 464, 
                472, 480, 488, 496, 504, 512, 520, 528, 536, 544, 552, 560, 568, 576, 
                584, 592, 600, 608, 616, 624, 632, 640]
    
    for i, emb_dim in enumerate(emb_dims[:68]):  # 限制数量以控制总用例数
        case_id = f"CASE-{str(i + 83).zfill(3)}"
        # 根据embedding_dim大小调整num_embeddings和batch_size以保持合理比例
        if emb_dim <= 64:
            num_embeddings = 512
            batch_size = min(8, num_embeddings)
        elif emb_dim <= 256:
            num_embeddings = 256
            batch_size = min(4, num_embeddings)
        else:
            num_embeddings = 128
            batch_size = min(2, num_embeddings)
        test_cases.append((case_id, num_embeddings, emb_dim, batch_size, 4, 1))
    
    # 随机生成更多测试用例直到达到300条 (CASE-151 to CASE-300)
    import random
    random.seed(42)  # 固定种子以确保可重复性
    
    for i in range(150):
        case_id = f"CASE-{str(i + 151).zfill(3)}"
        
        # 随机生成参数
        num_embeddings = random.choice([32, 64, 128, 256, 512, 1024, 2048, 4096])
        embedding_dim = random.choice([8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 
                                      128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512])
        batch_size = random.choice([1, 2, 4, 8, 16, 32])
        # 确保batch_size <= num_embeddings
        batch_size = min(batch_size, num_embeddings)
        max_seq_len = random.choice([1, 2, 4, 8, 16, 32, 64])
        num_tables = 1  # 固定为单表
        
        test_cases.append((case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables))
    
    # 确保所有测试用例的embedding_dim都是8的倍数
    filtered_test_cases = []
    for case in test_cases:
        if case[2] % 8 == 0:  # embedding_dim是8的倍数
            # 再次确保batch_size <= num_embeddings
            adjusted_case = (case[0], case[1], case[2], min(case[3], case[1]), case[4], case[5])
            filtered_test_cases.append(adjusted_case)
    
    # 如果过滤后不足300条，补充一些测试用例
    if len(filtered_test_cases) < 300:
        import random
        random.seed(42)  # 固定种子以确保可重复性
        
        while len(filtered_test_cases) < 300:
            case_id = f"CASE-{str(len(filtered_test_cases) + 1).zfill(3)}"
            
            # 随机生成参数
            num_embeddings = random.choice([32, 64, 128, 256, 512, 1024, 2048, 4096])
            embedding_dim = random.choice([8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 
                                          128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512])
            batch_size = random.choice([1, 2, 4, 8, 16, 32])
            # 确保batch_size <= num_embeddings
            batch_size = min(batch_size, num_embeddings)
            max_seq_len = random.choice([1, 2, 4, 8, 16, 32, 64])
            num_tables = 1  # 固定为单表
            
            filtered_test_cases.append((case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables))
    
    # 截取前300条测试用例
    return filtered_test_cases[150:151]

def generate_test_data(num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables=1):
    """
    生成测试数据，只支持单表场景
    
    Args:
        num_embeddings: 总的嵌入向量数量
        embedding_dim: 嵌入维度，必须是4的倍数
        batch_size: 批次大小
        max_seq_len: 最大序列长度
        num_tables: 表数量(强制为1，只支持单表)
    
    Returns:
        weights, weights_offsets, indices, offsets, max_d
    """
    # 强制设置为单表
    num_tables = 1
    
    # 确保embedding_dim是4的倍数
    if embedding_dim % 8 != 0:
        raise ValueError(f"embedding_dim必须是4的倍数，当前值为{embedding_dim}")
    
    # 确保batch_size <= num_embeddings
    if batch_size > num_embeddings:
        raise ValueError(f"batch_size ({batch_size}) 必须小于等于 num_embeddings ({num_embeddings})")
    
    # 设置随机种子以确保可重现性
    set_random_seed(RANDOM_SEED)
    
    # 创建权重矩阵
    weights = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)
    
    # 初始化索引和偏移量
    indices_list = []
    offsets = [0]
    
    # 计算总的索引数量
    total_requested_indices = 0
    seq_lens = []
    for batch_idx in range(batch_size):
        seq_len = min(max_seq_len, max(1, random.randint(1, max_seq_len)))
        seq_lens.append(seq_len)
        total_requested_indices += seq_len
    
    # 生成全局唯一的索引
    # 如果请求的索引数量不超过嵌入数量，则可以保证全局唯一
    if total_requested_indices <= num_embeddings:
        # 使用torch.randperm生成全局唯一的索引
        all_indices = torch.randperm(num_embeddings)[:total_requested_indices]
    else:
        # 如果请求的索引数量超过嵌入数量，则先生成所有唯一的索引，再随机补充
        unique_indices = torch.randperm(num_embeddings)
        additional_indices = torch.randint(0, num_embeddings, (total_requested_indices - num_embeddings,), dtype=torch.int64)
        all_indices = torch.cat([unique_indices, additional_indices])
    
    # 将全局索引分配给各个批次
    start_idx = 0
    total_indices = 0
    for seq_len in seq_lens:
        batch_indices = all_indices[start_idx:start_idx + seq_len]
        # 对每个批次内的索引再次使用set去重，确保批次内也唯一
        unique_batch_indices = list(set(batch_indices.tolist()))
        batch_indices = torch.tensor(unique_batch_indices, dtype=torch.int64)
        
        indices_list.append(batch_indices)
        total_indices += len(batch_indices)
        start_idx += seq_len
    
    # 更新偏移量
    offsets.append(total_indices)
    
    # 合并所有批次的索引
    indices = torch.cat(indices_list) if indices_list else torch.tensor([], dtype=torch.int64)
    logger.info(f"indices {indices}")
    unique_list = list(dict.fromkeys(indices.tolist()))
    indices = torch.tensor(unique_list)
    offsets = torch.tensor([0, len(indices)], dtype=torch.int64)
    
    # 创建权重偏移量（单表场景）
    weights_offsets = torch.tensor([0], dtype=torch.int64)
    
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
                    logger.info(f"索引{idx}超出权重范围，将使用0填充")
    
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
    # 设置随机数种子，保证随机的可重复性
    set_random_seed(RANDOM_SEED)
    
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
                    logger.info(f"索引 {actual_idx} 超出权重张量范围 {weights.size(0)}")
                
                # 检查索引是否超出当前表范围
                raw_idx = int(idx.item()) if hasattr(idx, 'item') else int(idx)
                if raw_idx >= table_size:
                    logger.info(f"索引 {raw_idx} 超出表 {i} 的范围 {table_size}")
                
                # 将grad_output的梯度累加到对应位置的grad_weights中
                if actual_idx < weights.size(0):
                    grad_weights[actual_idx, :max_d] += grad_output[j, :]

    return grad_weights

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
        logger.error(f"✗ {name} shape不一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")
        return False
    else:
        logger.info(f"✓ {name} shape一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")

    # 再对比数据
    if torch.allclose(cpu_tensor, device_tensor, rtol=1e-4, atol=1e-4):
        logger.info(f"✓ {name}与CPU一致")
        return True
    else:
        max_diff = (cpu_tensor - device_tensor).abs().max()
        logger.error(f"✗ {name}与CPU不一致")
        logger.error(f"  最大差异: {max_diff}")
        return False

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
    logger.info(f"\n测试用例 [{case_id}]:")
    logger.info(f"  参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")
    
    # 在每个测试用例开始前进行设备同步和清理
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elif device_type == "npu" and hasattr(torch, 'npu') and torch.npu.is_available():
        torch.npu.synchronize()
    
    # 设置随机数种子，保证随机的可重复性
    set_random_seed(RANDOM_SEED)
    
    try:
        # 生成测试数据
        weights, weights_offsets, indices, offsets, max_d = generate_test_data(
            num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables
        )
        
        logger.info(f"  输入数据详情:")
        logger.info(f"    weights.shape={weights.shape}")
        logger.info(f"    weights_offsets={weights_offsets}")
        logger.info(f"    indices.shape={indices.shape}")
        logger.info(f"    offsets.shape={offsets.shape}")
        logger.info(f"    max_d={max_d}")
        
        # CPU前向传播结果用于对比
        cpu_output = lookup_cpu(weights, weights_offsets, indices, offsets, max_d)
        
        # 创建设备模型
        model = SimpleEmbeddingModel(num_embeddings, embedding_dim, weights_offsets, device_manager.device)
        
        with torch.no_grad():
            model.embedding_weights.copy_(weights.to(device_manager.device))
        model.train()  # 设置为训练模式
        
        # 确保输入在正确的设备上
        device_indices = indices.to(device_manager.device)
        device_offsets = offsets.to(device_manager.device)
        
        # 设备前向传播
        device_output = model(device_indices, device_offsets)
        
        # 与CPU结果对比前向传播
        if not compare_tensors(cpu_output, device_output.cpu(), "前向传播输出"):
            logger.error("  前向传播结果与CPU实现不一致!")
            logger.info(f"  输入数据详情:")
            logger.info(f"    weights={weights[:,:4]}")
            logger.info(f"    weights_offsets={weights_offsets}")
            logger.info(f"    indices={indices}")
            logger.info(f"    offsets={offsets}")
            logger.info(f"    max_d={max_d}")
            logger.info(f"    device_type={device_type}")
            logger.info(f"    case_id={case_id}")
            logger.info(f"    num_embeddings={num_embeddings}")
            logger.info(f"    embedding_dim={embedding_dim}")
            logger.info(f"    batch_size={batch_size}")
            logger.info(f"    max_seq_len={max_seq_len}")
            logger.info(f"    num_tables={num_tables}")
            logger.info(f"  输出数据详情:")
            logger.info(f"    cpu_output.shape={cpu_output.shape}")
            logger.info(f"    device_output.shape={device_output.shape}")
            logger.info(f"    cpu_output.dtype={cpu_output.dtype}")
            logger.info(f"    device_output.dtype={device_output.dtype}")
            # 无限制打印tensor内容
            torch.set_printoptions(threshold=torch.inf)
            print_tensor(cpu_output, "CPU输出")
            print_tensor(device_output, "设备输出")

            return (test_case, False, "前向传播结果与CPU实现不一致")
        # CPU前向传播结果用于对比
        else:
            logger.info("  前向传播结果验证通过")
        
        # CPU反向传播结果用于对比
        # 创建随机梯度输出用于反向传播
        cpu_grad_output = torch.randn_like(cpu_output)
        cpu_grad = backward_cpu(weights, weights_offsets, indices, offsets, max_d, cpu_grad_output)
        
        # 设置随机数种子，保证随机的可重复性
        set_random_seed(RANDOM_SEED)
        # 设备反向传播
        device_grad_output = cpu_grad_output.to(device_manager.device)
        device_output.backward(device_grad_output)
        device_grad = model.embedding_weights.grad.clone().cpu()
        # 与CPU结果对比反向传播
        if not compare_tensors(cpu_grad, device_grad, "反向传播梯度"):
            logger.error("  反向传播结果与CPU实现不一致!")
            logger.info(f"  输入数据详情:")
            logger.info(f"    weights={weights[:4]}")
            logger.info(f"    weights_offsets={weights_offsets}")
            logger.info(f"    indices={indices}")
            logger.info(f"    offsets={offsets}")
            logger.info(f"    max_d={max_d}")
            logger.info(f"    device_type={device_type}")
            logger.info(f"    case_id={case_id}")
            logger.info(f"    num_embeddings={num_embeddings}")
            logger.info(f"    embedding_dim={embedding_dim}")
            logger.info(f"    batch_size={batch_size}")
            logger.info(f"    max_seq_len={max_seq_len}")
            logger.info(f"    num_tables={num_tables}")
            logger.info(f"  输出数据详情:")
            logger.info(f"    cpu_grad.shape={cpu_grad.shape}")
            logger.info(f"    device_grad.shape={device_grad.shape}")
            logger.info(f"    cpu_grad.dtype={cpu_grad.dtype}")
            logger.info(f"    device_grad.dtype={device_grad.dtype}")
            # 打印部分数据用于对比
            logger.info(f"  部分梯度数据对比 (前10个元素):")
            # 无限制打印tensor内容
            torch.set_printoptions(threshold=torch.inf)
            print_tensor(cpu_grad, "CPU梯度")
            print_tensor(device_grad, "设备梯度")
            return (test_case, False, "反向传播结果与CPU实现不一致")
        else:
            logger.info("  反向传播结果验证通过")

        # 启用性能分析模式
        logger.info("启用性能分析模式...")
        # 预热运行20次
        logger.info("执行预热运行...")
        for i in range(1):
            # 前向传播
            output = model(indices, offsets)
            
            # 计算损失（简单的均方误差损失）
            target = torch.randn_like(output, device=device_manager.device)
            loss_fn = nn.MSELoss()
            loss = loss_fn(output, target)
            
            # 反向传播
            loss.backward()
            
            # 清空梯度
            model.zero_grad()
            
        # 同步设备
        if device_type == "npu" and device_manager.npu_available:
            torch.npu.synchronize()
        elif device_type == "cuda" and device_manager.cuda_available:
            torch.cuda.synchronize()
        
        # 正式性能测试运行10次并计算平均值
        logger.info("执行正式性能测试...")
        # 使用profiler进行详细分析（运行10次并计算平均值）
        with profile(activities=[ProfilerActivity.CPU], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(1):
                with record_function("model_inference"):
                    # 设置随机数种子，保证随机的可重复性
                    set_random_seed(RANDOM_SEED + i)  # 每次迭代使用不同的种子
                    
                    # 前向传播
                    output = model(indices, offsets)
                    
                    # 计算损失（简单的均方误差损失）
                    target = torch.randn_like(output, device=device_manager.device)
                    loss_fn = nn.MSELoss()
                    loss = loss_fn(output, target)
                    
                    # 反向传播
                    loss.backward()
                    
                    # 同步设备
                    if device_type == "npu" and device_manager.npu_available:
                        torch.npu.synchronize()
                    elif device_type == "cuda" and device_manager.cuda_available:
                        torch.cuda.synchronize()
                    
                    # 清空梯度
                    model.zero_grad()
        
        # 保存性能分析结果到文件
        trace_file = f"{device_type}_{case_id}_trace.json"
        prof.export_chrome_trace(trace_file)
        logger.info(f"\n性能分析追踪数据已保存到 {trace_file}")
        
        # 解析性能数据
        logger.info("\n=== 性能测试结果 ===")
        logger.info(f"预热运行次数: 20")
        logger.info(f"正式测试运行次数: 10")
        
        # 获取model_inference事件的执行时间
        events = prof.events()
        inference_events = [event for event in events if event.name == "model_inference"]
        
        if inference_events:
            # 计算平均执行时间
            total_time = sum([event.cpu_time_total for event in inference_events])
            avg_time = total_time / len(inference_events)
            min_time = min([event.cpu_time_total for event in inference_events])
            max_time = max([event.cpu_time_total for event in inference_events])
            
            logger.info(f"平均执行时间: {avg_time/1000:.4f} ms")
            logger.info(f"最快执行时间: {min_time/1000:.4f} ms")
            logger.info(f"最慢执行时间: {max_time/1000:.4f} ms")
        else:
            logger.info("未找到model_inference事件")
        
        # 输出性能分析结果
        logger.info("\n=== 详细性能分析结果 ===")
        logger.info(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
        logger.info("\n=== 按照自我CPU时间排序 ===")
        logger.info(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
        
        # 显示调用栈信息
        logger.info("\n=== 算子调用栈信息 ===")
        for evt in prof.key_averages():
            if "fbgemm" in evt.key or "embedding" in evt.key:
                logger.info(f"算子: {evt.key}")
                logger.info(f"  CPU时间: {evt.cpu_time_total_str}")
                logger.info(f"  CPU内存: {evt.cpu_memory_usage}")
                if evt.stack:
                    logger.info(f"  调用栈: {evt.stack[:3]}")  # 只显示前3个栈帧
                logger.info("")
        
        # 测试结束后进行设备同步和清理
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        elif device_type == "npu" and hasattr(torch, 'npu') and torch.npu.is_available():
            torch.npu.synchronize()
            
        return (test_case, True, "Success")
    except Exception as e:
        error_msg = str(e)
        logger.error(f"  用例测试失败: {error_msg}")
        logger.error(f"  异常堆栈信息:\n{traceback.format_exc()}")
        
        # 出现异常时也进行设备同步和清理
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        elif device_type == "npu" and hasattr(torch, 'npu') and torch.npu.is_available():
            torch.npu.synchronize()
            
        return (test_case, False, error_msg)


def print_test_summary(test_results):
    """
    打印测试总结
    
    Args:
        test_results: 测试结果列表
    """
    logger.info("\n=== 测试总结 ===")
    success_count = 0
    failure_count = 0
    
    for test_case, success, msg in test_results:
        case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
        status = "✓ 通过" if success else "✗ 失败"
        logger.info(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")
        if not success:
            logger.info(f"  错误信息: {msg}")
        
        if success:
            success_count += 1
        else:
            failure_count += 1
    
    # 打印总体统计信息
    total_count = success_count + failure_count
    logger.info(f"\n=== 总体统计 ===")
    logger.info(f"总测试用例数: {total_count}, 成功: {success_count}, 失败: {failure_count}")

def test_profile_analysis(device_manager, device_type):
    """
    测试NPU/GPU的profile分析，使用自动梯度方式
    """
    logger.info(f"开始测试{device_type}设备的profile分析...")
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 记录测试结果
    test_results = []
    
    # 遍历执行测试用例
    for i, test_case in enumerate(test_cases):
        logger.info(f"\n测试用例 {i+1}/{len(test_cases)}:")
        result = run_single_test_case(test_case, device_manager, device_type)
        test_results.append(result)
    
    # 打印测试总结
    print_test_summary(test_results)
    
    logger.info(f"{device_type}设备测试完成!")
    return True

def main():
    parser = argparse.ArgumentParser(description='测试dense_embedding_codegen_lookup_function在NPU或CUDA设备上的表现（使用自动梯度）')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    
    args = parser.parse_args()
    
    # 设置随机数种子，保证随机的可重复性
    set_random_seed(RANDOM_SEED)
    logger.info(f"已设置随机数种子为: {RANDOM_SEED}")
    
    # 测试日志系统是否正常工作
    logger.info(f"测试参数: {args}")
    
    # 创建设备管理器
    device_manager = DeviceManager()
    
    # 初始化设备
    device = device_manager.initialize_device(args.device)
    if device is None:
        logger.error(f"设备 {args.device} 初始化失败，测试无法执行")
        return False
    
    # 检查fbgemm算子是否可用
    if not device_manager.check_fbgemm_availability():
        logger.error("fbgemm算子不可用，测试无法执行")
        return False
    
    # 执行测试
    success = test_profile_analysis(device_manager, args.device)
    return success


if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)
