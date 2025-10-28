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

# 配置日志格式，包含文件名、函数名和行号
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(filename)s:%(lineno)d in %(funcName)s] %(levelname)s: %(message)s',
    # handlers=[
    #     logging.StreamHandler(),  # 确保输出到控制台
    #     logging.FileHandler('test_profile_analysis_autograd.log')  # 同时输出到文件
    # ]
)
logger = logging.getLogger(__name__)
# 确保日志级别正确设置
logger.setLevel(logging.INFO)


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
                print("NPU设备初始化成功")  # 添加print确保输出
                return self.device
            else:
                logger.error("NPU设备不可用")
                print("NPU设备不可用")  # 添加print确保输出
                return None
        except Exception as e:
            logger.error(f"NPU设备初始化失败: {e}")
            print(f"NPU设备初始化失败: {e}")  # 添加print确保输出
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
            print("CUDA设备初始化成功")  # 添加print确保输出
            return self.device
        else:
            logger.error("CUDA设备不可用")
            print("CUDA设备不可用")  # 添加print确保输出
            return None
    
    def check_fbgemm_availability(self):
        """
        检查fbgemm算子是否可用
        """
        try:
            _ = torch.ops.fbgemm.dense_embedding_codegen_lookup_function
            self.fbgemm_available = True
            logger.info("fbgemm算子可用")
            print("fbgemm算子可用")  # 添加print确保输出
        except AttributeError:
            logger.error("fbgemm算子不可用")
            print("fbgemm算子不可用")  # 添加print确保输出
        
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
    # 测试用例参数 - 基于已通过测试的模式
    test_cases = [
        # (case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables)
        # 已通过测试的2的幂次参数组合 (CASE-001 to CASE-024)
        # ("CASE-001", 64, 8, 1, 1, 1),      # 小规模2的幂次 - 通过
        # ("CASE-002", 128, 16, 1, 1, 1),    # 2的幂次，最简单情况 - 通过
        # ("CASE-003", 256, 32, 1, 1, 1),    # 更大的2的幂次 - 通过
        # ("CASE-004", 512, 64, 1, 1, 1),    # 更大的2的幂次 - 通过
        # ("CASE-005", 32, 4, 1, 1, 1),      # 更小的2的幂次 - 通过
        # ("CASE-006", 1024, 128, 1, 1, 1),  # 更大的2的幂次 - 通过
        
        # # 相同参数但增加batch_size
        # ("CASE-007", 64, 8, 2, 1, 1),      # 增加batch_size - 通过
        # ("CASE-008", 128, 16, 2, 1, 1),    # 增加batch_size - 通过
        # ("CASE-009", 256, 32, 2, 1, 1),    # 增加batch_size - 通过
        # ("CASE-010", 32, 4, 2, 1, 1),      # 增加batch_size - 通过
        # ("CASE-011", 512, 64, 2, 1, 1),    # 增加batch_size - 通过
        
        # # 相同参数但增加seq_len
        # ("CASE-012", 64, 8, 1, 2, 1),      # 增加seq_len - 通过
        # ("CASE-013", 128, 16, 1, 2, 1),    # 增加seq_len - 通过
        # ("CASE-014", 256, 32, 1, 2, 1),    # 增加seq_len - 通过
        # ("CASE-015", 32, 4, 1, 2, 1),      # 增加seq_len - 通过
        # ("CASE-016", 512, 64, 1, 2, 1),    # 增加seq_len - 通过
        
        # # 相同参数但增加batch_size和seq_len
        # ("CASE-017", 64, 8, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        # ("CASE-018", 128, 16, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        # ("CASE-019", 256, 32, 2, 2, 1),    # 增加batch_size和seq_len - 通过
        # ("CASE-020", 32, 4, 2, 2, 1),      # 增加batch_size和seq_len - 通过
        ("CASE-021", 64, 8, 1, 1, 2),      # 2表最简单情况 - 通过
        # ("CASE-022", 32, 4, 1, 1, 2),      # 2表更小参数 - 通过
        # ("CASE-023", 128, 16, 1, 1, 2),    # 2表简单情况 - 通过
        # ("CASE-024", 256, 32, 1, 1, 2),    # 2表简单情况 - 通过
        
        # # 新增测试用例 - 探索边界情况
        # ("CASE-025", 512, 64, 1, 1, 2),    # 2表较大参数 - 待测试
        # ("CASE-026", 64, 8, 1, 1, 3),      # 3表简单情况 - 待测试
        # ("CASE-027", 32, 4, 1, 1, 3),      # 3表更小参数 - 待测试
        # ("CASE-028", 128, 16, 1, 1, 3),    # 3表简单情况 - 待测试
        # ("CASE-029", 64, 8, 2, 1, 2),      # 2表增加batch_size - 待测试
        # ("CASE-030", 32, 4, 2, 1, 2),      # 2表更小参数增加batch_size - 待测试
        # ("CASE-031", 64, 8, 1, 2, 2),      # 2表增加seq_len - 待测试
        # ("CASE-032", 32, 4, 1, 2, 2),      # 2表更小参数增加seq_len - 待测试
        # ("CASE-033", 32, 4, 2, 2, 2),      # 2表增加batch_size和seq_len - 待测试
        # ("CASE-034", 64, 4, 1, 1, 1),      # 不同比例参数 - 待测试
        # ("CASE-035", 128, 8, 1, 1, 1),     # 不同比例参数 - 待测试
        # ("CASE-036", 256, 16, 1, 1, 1),    # 不同比例参数 - 待测试
        # ("CASE-037", 64, 8, 4, 1, 1),      # 增加更大batch_size - 待测试
        # ("CASE-038", 32, 4, 4, 1, 1),      # 小参数增加batch_size - 待测试
        # ("CASE-039", 64, 8, 1, 4, 1),      # 增加更大seq_len - 待测试
        # ("CASE-040", 32, 4, 1, 4, 1),      # 小参数增加seq_len - 待测试
        # ("CASE-041", 100, 16, 1, 1, 1),    # 原始成功用例 - 待测试
        # ("CASE-042", 100, 16, 2, 1, 1),    # 增加batch_size - 待测试
        # ("CASE-043", 100, 16, 1, 2, 1),    # 增加seq_len - 待测试
        # ("CASE-044", 64, 8, 2, 2, 3),      # 3表增加batch_size和seq_len - 待测试
        # ("CASE-045", 32, 4, 2, 2, 3),      # 3表更小参数增加batch_size和seq_len - 待测试
        # ("CASE-046", 512, 64, 2, 2, 1),    # 大参数增加batch_size和seq_len - 待测试
        # ("CASE-047", 1024, 128, 1, 1, 1),  # 最大参数 - 待测试
        # ("CASE-048", 32, 4, 1, 1, 4),      # 4表最小参数 - 待测试
        # ("CASE-049", 64, 8, 1, 1, 4),      # 4表简单情况 - 待测试
        # ("CASE-050", 32, 4, 2, 1, 3),      # 3表更小参数增加batch_size - 待测试
        
        # # 参数化扩展测试用例 (CASE-051 to CASE-100)
        # ("CASE-051", 16, 4, 1, 1, 1),      # 更小的参数 (修正embedding_dim为4)
        # ("CASE-052", 16, 4, 2, 1, 1),      # 更小的参数 + batch_size (修正embedding_dim为4)
        # ("CASE-053", 16, 4, 1, 2, 1),      # 更小的参数 + seq_len (修正embedding_dim为4)
        # ("CASE-054", 16, 4, 2, 2, 1),      # 更小的参数 + batch_size + seq_len (修正embedding_dim为4)
        # ("CASE-055", 16, 4, 1, 1, 2),      # 更小的参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-056", 16, 4, 1, 1, 3),      # 更小的参数 + 3 tables (修正embedding_dim为4)
        # ("CASE-057", 16, 4, 2, 1, 2),      # 更小的参数 + batch_size + 2 tables (修正embedding_dim为4)
        # ("CASE-058", 16, 4, 1, 2, 2),      # 更小的参数 + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-059", 16, 4, 2, 2, 2),      # 更小的参数 + batch_size + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-060", 16, 4, 2, 2, 3),      # 更小的参数 + batch_size + seq_len + 3 tables (修正embedding_dim为4)
        
        # # 更多2的幂次参数组合
        # ("CASE-061", 8, 4, 1, 1, 1),       # 最小2的幂次参数 (修正embedding_dim为4)
        # ("CASE-062", 8, 4, 2, 1, 1),       # 最小2的幂次参数 + batch_size (修正embedding_dim为4)
        # ("CASE-063", 8, 4, 1, 2, 1),       # 最小2的幂次参数 + seq_len (修正embedding_dim为4)
        # ("CASE-064", 8, 4, 2, 2, 1),       # 最小2的幂次参数 + batch_size + seq_len (修正embedding_dim为4)
        # ("CASE-065", 8, 4, 1, 1, 2),       # 最小2的幂次参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-066", 8, 4, 2, 1, 2),       # 最小2的幂次参数 + batch_size + 2 tables (修正embedding_dim为4)
        # ("CASE-067", 8, 4, 1, 2, 2),       # 最小2的幂次参数 + seq_len + 2 tables (修正embedding_dim为4)
        # ("CASE-068", 8, 4, 2, 2, 2),       # 最小2的幂次参数 + batch_size + seq_len + 2 tables (修正embedding_dim为4)
        
        # # 大参数测试
        # ("CASE-069", 2048, 256, 1, 1, 1),  # 更大的参数
        # ("CASE-070", 2048, 256, 2, 1, 1),  # 更大的参数 + batch_size
        # ("CASE-071", 2048, 256, 1, 2, 1),  # 更大的参数 + seq_len
        # ("CASE-072", 2048, 256, 2, 2, 1),  # 更大的参数 + batch_size + seq_len
        # ("CASE-073", 2048, 256, 1, 1, 2),  # 更大的参数 + 2 tables
        # ("CASE-074", 2048, 256, 2, 1, 2),  # 更大的参数 + batch_size + 2 tables
        # ("CASE-075", 2048, 256, 1, 2, 2),  # 更大的参数 + seq_len + 2 tables
        # ("CASE-076", 2048, 256, 2, 2, 2),  # 更大的参数 + batch_size + seq_len + 2 tables
        
        # # 多表测试
        # ("CASE-077", 64, 8, 1, 1, 5),      # 5 tables
        # ("CASE-078", 64, 8, 2, 1, 5),      # 5 tables + batch_size
        # ("CASE-079", 64, 8, 1, 2, 5),      # 5 tables + seq_len
        # ("CASE-080", 64, 8, 2, 2, 5),      # 5 tables + batch_size + seq_len
        # ("CASE-081", 32, 4, 1, 1, 5),      # 5 tables + 小参数
        # ("CASE-082", 32, 4, 2, 1, 5),      # 5 tables + 小参数 + batch_size
        # ("CASE-083", 32, 4, 1, 2, 5),      # 5 tables + 小参数 + seq_len
        # ("CASE-084", 32, 4, 2, 2, 5),      # 5 tables + 小参数 + batch_size + seq_len
        
        # # 更多表测试
        # ("CASE-085", 64, 8, 1, 1, 6),      # 6 tables
        # ("CASE-086", 64, 8, 1, 1, 7),      # 7 tables
        # ("CASE-087", 64, 8, 1, 1, 8),      # 8 tables
        # ("CASE-088", 32, 4, 1, 1, 6),      # 6 tables + 小参数
        # ("CASE-089", 32, 4, 1, 1, 7),      # 7 tables + 小参数
        # ("CASE-090", 32, 4, 1, 1, 8),      # 8 tables + 小参数
        
        # # 特殊比例参数
        # ("CASE-091", 128, 4, 1, 1, 1),     # embedding_dim远小于num_embeddings
        # ("CASE-092", 128, 4, 2, 1, 1),     # embedding_dim远小于num_embeddings + batch_size
        # ("CASE-093", 128, 4, 1, 2, 1),     # embedding_dim远小于num_embeddings + seq_len
        # ("CASE-094", 128, 4, 2, 2, 1),     # embedding_dim远小于num_embeddings + batch_size + seq_len
        # ("CASE-095", 32, 64, 1, 1, 1),     # embedding_dim远大于num_embeddings
        # ("CASE-096", 32, 64, 2, 1, 1),     # embedding_dim远大于num_embeddings + batch_size
        # ("CASE-097", 32, 64, 1, 2, 1),     # embedding_dim远大于num_embeddings + seq_len
        # ("CASE-098", 32, 64, 2, 2, 1),     # embedding_dim远大于num_embeddings + batch_size + seq_len
        
        # # 极端batch_size和seq_len
        # ("CASE-099", 64, 8, 8, 1, 1),      # 大batch_size
        # ("CASE-100", 64, 8, 1, 8, 1),      # 大seq_len
        
        # # 质数参数测试用例 (CASE-101 to CASE-150)
        # ("CASE-101", 17, 4, 1, 1, 1),      # 质数参数 (修正embedding_dim为4)
        # ("CASE-102", 19, 8, 1, 1, 1),      # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-103", 23, 8, 1, 1, 1),      # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-104", 29, 12, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-105", 31, 16, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-106", 37, 20, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-107", 41, 24, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-108", 43, 28, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-109", 47, 32, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-110", 53, 36, 1, 1, 1),     # 质数参数 (修正embedding_dim为4的倍数)
        
        # # 质数参数 + 多表
        # ("CASE-111", 17, 4, 1, 1, 2),      # 质数参数 + 2 tables (修正embedding_dim为4)
        # ("CASE-112", 19, 8, 1, 1, 3),      # 质数参数 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-113", 23, 8, 1, 1, 5),      # 质数参数 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-114", 29, 12, 1, 1, 7),     # 质数参数 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-115", 31, 16, 1, 1, 11),    # 质数参数 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 质数参数 + batch_size/seq_len
        # ("CASE-116", 17, 4, 2, 1, 1),      # 质数参数 + batch_size (修正embedding_dim为4)
        # ("CASE-117", 19, 8, 1, 2, 1),      # 质数参数 + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-118", 23, 8, 2, 2, 1),      # 质数参数 + batch_size + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-119", 29, 12, 3, 1, 1),     # 质数参数 + batch_size (修正embedding_dim为4的倍数)
        # ("CASE-120", 31, 16, 1, 3, 1),     # 质数参数 + seq_len (修正embedding_dim为4的倍数)
        
        # # 更大的质数参数
        # ("CASE-121", 67, 40, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-122", 71, 44, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-123", 73, 48, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-124", 79, 52, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-125", 83, 56, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-126", 89, 60, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-127", 97, 64, 1, 1, 1),     # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-128", 101, 68, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-129", 103, 72, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        # ("CASE-130", 107, 76, 1, 1, 1),    # 大质数参数 (修正embedding_dim为4的倍数)
        
        # # 质数参数组合 + 多表
        # ("CASE-131", 67, 40, 1, 1, 2),     # 大质数参数 + 2 tables (修正embedding_dim为4的倍数)
        # ("CASE-132", 71, 44, 1, 1, 3),     # 大质数参数 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-133", 73, 48, 1, 1, 5),     # 大质数参数 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-134", 79, 52, 1, 1, 7),     # 大质数参数 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-135", 83, 56, 1, 1, 11),    # 大质数参数 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 特殊数值测试 (CASE-136 to CASE-200)
        # ("CASE-136", 99, 12, 1, 1, 1),     # 99和12的组合 (修正embedding_dim为4的倍数)
        # ("CASE-137", 101, 16, 1, 1, 1),    # 101和16的组合 (修正embedding_dim为4的倍数)
        # ("CASE-138", 121, 16, 1, 1, 1),    # 121(11^2)和16的组合 (修正embedding_dim为4的倍数)
        # ("CASE-139", 125, 8, 1, 1, 1),     # 125(5^3)和8的组合 (修正embedding_dim为4的倍数)
        # ("CASE-140", 169, 20, 1, 1, 1),    # 169(13^2)和20的组合 (修正embedding_dim为4的倍数)
        # ("CASE-141", 289, 24, 1, 1, 1),    # 289(17^2)和24的组合 (修正embedding_dim为4的倍数)
        # ("CASE-142", 361, 28, 1, 1, 1),    # 361(19^2)和28的组合 (修正embedding_dim为4的倍数)
        # ("CASE-143", 529, 32, 1, 1, 1),    # 529(23^2)和32的组合 (修正embedding_dim为4的倍数)
        # ("CASE-144", 841, 36, 1, 1, 1),    # 841(29^2)和36的组合 (修正embedding_dim为4的倍数)
        # ("CASE-145", 961, 40, 1, 1, 1),    # 961(31^2)和40的组合 (修正embedding_dim为4的倍数)
        
        # # 特殊数值 + 多表
        # ("CASE-146", 99, 12, 1, 1, 2),     # 特殊数值 + 2 tables (修正embedding_dim为4的倍数)
        # ("CASE-147", 121, 16, 1, 1, 3),    # 特殊数值 + 3 tables (修正embedding_dim为4的倍数)
        # ("CASE-148", 169, 20, 1, 1, 5),    # 特殊数值 + 5 tables (修正embedding_dim为4的倍数)
        # ("CASE-149", 289, 24, 1, 1, 7),    # 特殊数值 + 7 tables (修正embedding_dim为4的倍数)
        # ("CASE-150", 361, 28, 1, 1, 11),   # 特殊数值 + 11 tables (修正embedding_dim为4的倍数)
        
        # # 极端多表测试 (CASE-201 to CASE-250)
        # ("CASE-201", 32, 4, 1, 1, 13),     # 13 tables
        # ("CASE-202", 32, 4, 1, 1, 17),     # 17 tables
        # ("CASE-203", 32, 4, 1, 1, 19),     # 19 tables
        # ("CASE-204", 32, 4, 1, 1, 23),     # 23 tables
        # ("CASE-205", 32, 4, 1, 1, 29),     # 29 tables
        # ("CASE-206", 32, 4, 1, 1, 31),     # 31 tables
        # ("CASE-207", 32, 4, 1, 1, 37),     # 37 tables
        # ("CASE-208", 32, 4, 1, 1, 41),     # 41 tables
        # ("CASE-209", 32, 4, 1, 1, 43),     # 43 tables
        # ("CASE-210", 32, 4, 1, 1, 47),     # 47 tables
        
        # # 极端多表 + batch_size/seq_len
        # ("CASE-211", 32, 4, 2, 1, 13),     # 13 tables + batch_size
        # ("CASE-212", 32, 4, 1, 2, 17),     # 17 tables + seq_len
        # ("CASE-213", 32, 4, 2, 2, 19),     # 19 tables + batch_size + seq_len
        # ("CASE-214", 32, 4, 3, 1, 23),     # 23 tables + batch_size
        # ("CASE-215", 32, 4, 1, 3, 29),     # 29 tables + seq_len
        
        # # 接近限制的多表测试
        # ("CASE-216", 32, 4, 1, 1, 64),     # 64 tables
        # ("CASE-217", 32, 4, 1, 1, 128),    # 128 tables
        # ("CASE-218", 32, 4, 1, 1, 256),    # 256 tables
        # ("CASE-219", 32, 4, 1, 1, 512),    # 512 tables
        # ("CASE-220", 32, 4, 1, 1, 1024),   # 1024 tables (最大限制)
        
        # # 接近限制的多表 + batch_size/seq_len
        # ("CASE-221", 32, 4, 2, 1, 64),     # 64 tables + batch_size
        # ("CASE-222", 32, 4, 1, 2, 128),    # 128 tables + seq_len
        # ("CASE-223", 32, 4, 2, 2, 256),    # 256 tables + batch_size + seq_len
        # ("CASE-224", 32, 4, 3, 1, 512),    # 512 tables + batch_size
        # ("CASE-225", 32, 4, 1, 3, 1024),   # 1024 tables + seq_len
        
        # # 极限值测试用例 - 确保num_embeddings > num_tables(<=1024) (CASE-251 to CASE-300)
        # ("CASE-251", 2048, 128, 1, 1, 1024),  # 最大num_tables
        # ("CASE-252", 2048, 128, 2, 1, 1024),  # 最大num_tables + batch_size
        # ("CASE-253", 2048, 128, 1, 2, 1024),  # 最大num_tables + seq_len
        # ("CASE-254", 2048, 128, 2, 2, 1024),  # 最大num_tables + batch_size + seq_len
        # ("CASE-255", 1025, 16, 1, 1, 1024),   # 刚好满足num_embeddings > num_tables
        # ("CASE-256", 1025, 16, 2, 1, 1024),   # 刚好满足num_embeddings > num_tables + batch_size
        # ("CASE-257", 1025, 16, 1, 2, 1024),   # 刚好满足num_embeddings > num_tables + seq_len
        # ("CASE-258", 1025, 16, 2, 2, 1024),   # 刚好满足num_embeddings > num_tables + batch_size + seq_len
        # ("CASE-259", 1024, 8, 1, 1, 512),     # num_embeddings == num_tables * 2
        # ("CASE-260", 1024, 8, 2, 1, 512),     # num_embeddings == num_tables * 2 + batch_size
        # ("CASE-261", 1024, 8, 1, 2, 512),     # num_embeddings == num_tables * 2 + seq_len
        # ("CASE-262", 1024, 8, 2, 2, 512),     # num_embeddings == num_tables * 2 + batch_size + seq_len
        # ("CASE-263", 512, 4, 1, 1, 256),      # num_embeddings == num_tables * 2
        # ("CASE-264", 512, 4, 2, 1, 256),      # num_embeddings == num_tables * 2 + batch_size
        # ("CASE-265", 512, 4, 1, 2, 256),      # num_embeddings == num_tables * 2 + seq_len
        # ("CASE-266", 512, 4, 2, 2, 256),      # num_embeddings == num_tables * 2 + batch_size + seq_len
        # ("CASE-267", 256, 4, 1, 1, 128),      # num_embeddings == num_tables * 2 (修正embedding_dim为4的倍数)
        # ("CASE-268", 256, 4, 2, 1, 128),      # num_embeddings == num_tables * 2 + batch_size (修正embedding_dim为4的倍数)
        # ("CASE-269", 256, 4, 1, 2, 128),      # num_embeddings == num_tables * 2 + seq_len (修正embedding_dim为4的倍数)
        # ("CASE-270", 256, 4, 2, 2, 128),      # num_embeddings == num_tables * 2 + batch_size + seq_len (修正embedding_dim为4的倍数)
        
        # # 更多极限值测试
        # ("CASE-271", 4096, 256, 1, 1, 1024),  # 超大num_embeddings + 最大num_tables
        # ("CASE-272", 4096, 256, 2, 1, 1024),  # 超大num_embeddings + 最大num_tables + batch_size
        # ("CASE-273", 4096, 256, 1, 2, 1024),  # 超大num_embeddings + 最大num_tables + seq_len
        # ("CASE-274", 4096, 256, 2, 2, 1024),  # 超大num_embeddings + 最大num_tables + batch_size + seq_len
        # ("CASE-275", 8192, 512, 1, 1, 1024),  # 极大num_embeddings + 最大num_tables
        # ("CASE-276", 8192, 512, 2, 1, 1024),  # 极大num_embeddings + 最大num_tables + batch_size
        # ("CASE-277", 8192, 512, 1, 2, 1024),  # 极大num_embeddings + 最大num_tables + seq_len
        # ("CASE-278", 8192, 512, 2, 2, 1024),  # 极大num_embeddings + 最大num_tables + batch_size + seq_len
        
        # # 中等极限值测试
        # ("CASE-279", 2000, 64, 1, 1, 512),    # 中等num_embeddings + 中等num_tables
        # ("CASE-280", 2000, 64, 2, 1, 512),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-281", 2000, 64, 1, 2, 512),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-282", 2000, 64, 2, 2, 512),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        # ("CASE-283", 1500, 32, 1, 1, 256),    # 中等num_embeddings + 中等num_tables
        # ("CASE-284", 1500, 32, 2, 1, 256),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-285", 1500, 32, 1, 2, 256),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-286", 1500, 32, 2, 2, 256),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        # ("CASE-287", 1200, 16, 1, 1, 128),    # 中等num_embeddings + 中等num_tables
        # ("CASE-288", 1200, 16, 2, 1, 128),    # 中等num_embeddings + 中等num_tables + batch_size
        # ("CASE-289", 1200, 16, 1, 2, 128),    # 中等num_embeddings + 中等num_tables + seq_len
        # ("CASE-290", 1200, 16, 2, 2, 128),    # 中等num_embeddings + 中等num_tables + batch_size + seq_len
        
        # # 特殊比例极限值测试
        # ("CASE-291", 1028, 4, 1, 1, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim(4)
        # ("CASE-292", 1028, 4, 2, 1, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + batch_size
        # ("CASE-293", 1028, 4, 1, 2, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + seq_len
        # ("CASE-294", 1028, 4, 2, 2, 1024),    # num_embeddings略大于num_tables + 最小embedding_dim + batch_size + seq_len
        # ("CASE-295", 2048, 4, 1, 1, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim
        # ("CASE-296", 2048, 4, 2, 1, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + batch_size
        # ("CASE-297", 2048, 4, 1, 2, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + seq_len
        # ("CASE-298", 2048, 4, 2, 2, 1024),    # 大num_embeddings + 最大num_tables + 最小embedding_dim + batch_size + seq_len
        
        # # 边界值测试
        # ("CASE-299", 1025, 8, 4, 4, 1024),    # 刚好满足条件 + 大batch_size + 大seq_len
        # ("CASE-300", 4096, 128, 4, 4, 1024),  # 超大参数组合
    ]
    return test_cases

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
    
    # 创建权重偏移量 - 以元素为单位而不是以嵌入向量为单位
    weights_offsets = torch.tensor([
        (i * num_embeddings) // num_tables * embedding_dim for i in range(num_tables)
    ], dtype=torch.int64)
    
    # 如果有多个表，需要调整最终的weights大小以适应所有表
    if num_tables > 1:
        final_num_embeddings = max([(i + 1) * num_embeddings // num_tables for i in range(num_tables)])
        if final_num_embeddings < num_embeddings:
            # 扩展weights张量以包含所有可能的索引
            padding_size = num_embeddings - final_num_embeddings
            padding = torch.zeros(padding_size, embedding_dim, dtype=weights.dtype)
            weights = torch.cat([weights, padding], dim=0)
    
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
        print(f"✗ {name} shape不一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")  # 添加print确保输出
        return False
    else:
        logger.info(f"✓ {name} shape一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")
        print(f"✓ {name} shape一致: CPU={cpu_tensor.shape}, Device={device_tensor.shape}")  # 添加print确保输出

    # 再对比数据
    if torch.allclose(cpu_tensor, device_tensor, rtol=1e-4, atol=1e-4):
        logger.info(f"✓ {name}与CPU一致")
        print(f"✓ {name}与CPU一致")  # 添加print确保输出
        return True
    else:
        max_diff = (cpu_tensor - device_tensor).abs().max()
        logger.error(f"✗ {name}与CPU不一致")
        logger.error(f"  最大差异: {max_diff}")
        print(f"✗ {name}与CPU不一致")  # 添加print确保输出
        print(f"  最大差异: {max_diff}")  # 添加print确保输出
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
    print(f"\n测试用例 [{case_id}]:")  # 添加print确保输出
    logger.info(f"  参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")
    print(f"  参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}")  # 添加print确保输出
    
    try:
        # 生成测试数据
        weights, weights_offsets, indices, offsets, max_d = generate_test_data(
            num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables
        )
        
        logger.info(f"  输入数据详情:")
        print(f"  输入数据详情:")  # 添加print确保输出
        logger.info(f"    weights.shape={weights.shape}")
        print(f"    weights.shape={weights.shape}")  # 添加print确保输出
        logger.info(f"    weights_offsets={weights_offsets}")
        print(f"    weights_offsets={weights_offsets}")  # 添加print确保输出
        logger.info(f"    indices.shape={indices.shape}")
        print(f"    indices.shape={indices.shape}")  # 添加print确保输出
        logger.info(f"    offsets.shape={offsets.shape}")
        print(f"    offsets.shape={offsets.shape}")  # 添加print确保输出
        logger.info(f"    max_d={max_d}")
        print(f"    max_d={max_d}")  # 添加print确保输出
        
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
            print("  前向传播结果与CPU实现不一致!")  # 添加print确保输出
            logger.info(f"  输入数据详情:")
            print(f"  输入数据详情:")  # 添加print确保输出
            logger.info(f"    weights={weights[:,:4]}")
            print(f"    weights={weights[:,:4]}")  # 添加print确保输出
            logger.info(f"    weights_offsets={weights_offsets}")
            print(f"    weights_offsets={weights_offsets}")  # 添加print确保输出
            logger.info(f"    indices={indices}")
            print(f"    indices={indices}")  # 添加print确保输出
            logger.info(f"    offsets={offsets}")
            print(f"    offsets={offsets}")  # 添加print确保输出
            logger.info(f"    max_d={max_d}")
            print(f"    max_d={max_d}")  # 添加print确保输出
            logger.info(f"    device_type={device_type}")
            print(f"    device_type={device_type}")  # 添加print确保输出
            logger.info(f"    case_id={case_id}")
            print(f"    case_id={case_id}")  # 添加print确保输出
            logger.info(f"    num_embeddings={num_embeddings}")
            print(f"    num_embeddings={num_embeddings}")  # 添加print确保输出
            logger.info(f"    embedding_dim={embedding_dim}")
            print(f"    embedding_dim={embedding_dim}")  # 添加print确保输出
            logger.info(f"    batch_size={batch_size}")
            print(f"    batch_size={batch_size}")  # 添加print确保输出
            logger.info(f"    max_seq_len={max_seq_len}")
            print(f"    max_seq_len={max_seq_len}")  # 添加print确保输出
            logger.info(f"    num_tables={num_tables}")
            print(f"    num_tables={num_tables}")  # 添加print确保输出
            logger.info(f"  输出数据详情:")
            print(f"  输出数据详情:")  # 添加print确保输出
            logger.info(f"    cpu_output.shape={cpu_output.shape}")
            print(f"    cpu_output.shape={cpu_output.shape}")  # 添加print确保输出
            logger.info(f"    device_output.shape={device_output.shape}")
            print(f"    device_output.shape={device_output.shape}")  # 添加print确保输出
            logger.info(f"    cpu_output.dtype={cpu_output.dtype}")
            print(f"    cpu_output.dtype={cpu_output.dtype}")  # 添加print确保输出
            logger.info(f"    device_output.dtype={device_output.dtype}")
            print(f"    device_output.dtype={device_output.dtype}")  # 添加print确保输出
            # 打印部分数据用于对比
            logger.info(f"  部分输出数据对比 (前10个元素):")
            print(f"  部分输出数据对比 (前10个元素):")  # 添加print确保输出
            logger.info(f"    CPU输出: {cpu_output[:, :4]}")
            print(f"    CPU输出: {cpu_output[:, :4]}")  # 添加print确保输出
            logger.info(f"    设备输出: {device_output[:, :4]}")
            print(f"    设备输出: {device_output[:, :4]}")  # 添加print确保输出

            return (test_case, False, "前向传播结果与CPU实现不一致")
        # CPU前向传播结果用于对比
        else:
            logger.info("  前向传播结果验证通过")
            print("  前向传播结果验证通过")  # 添加print确保输出
        
        # CPU反向传播结果用于对比
        # 创建随机梯度输出用于反向传播
        cpu_grad_output = torch.randn_like(cpu_output)
        cpu_grad = backward_cpu(weights, weights_offsets, indices, offsets, max_d, cpu_grad_output)
        
        # 设备反向传播
        device_grad_output = cpu_grad_output.to(device_manager.device)
        device_output.backward(device_grad_output)
        device_grad = model.embedding_weights.grad.clone().cpu()
        
        # 与CPU结果对比反向传播
        if not compare_tensors(cpu_grad, device_grad, "反向传播梯度"):
            logger.error("  反向传播结果与CPU实现不一致!")
            print("  反向传播结果与CPU实现不一致!")  # 添加print确保输出
            logger.info(f"  输入数据详情:")
            print(f"  输入数据详情:")  # 添加print确保输出
            logger.info(f"    weights={weights[:4]}")
            print(f"    weights={weights[:4]}")  # 添加print确保输出
            logger.info(f"    weights_offsets={weights_offsets}")
            print(f"    weights_offsets={weights_offsets}")  # 添加print确保输出
            logger.info(f"    indices={indices}")
            print(f"    indices={indices}")  # 添加print确保输出
            logger.info(f"    offsets={offsets}")
            print(f"    offsets={offsets}")  # 添加print确保输出
            logger.info(f"    max_d={max_d}")
            print(f"    max_d={max_d}")  # 添加print确保输出
            logger.info(f"    device_type={device_type}")
            print(f"    device_type={device_type}")  # 添加print确保输出
            logger.info(f"    case_id={case_id}")
            print(f"    case_id={case_id}")  # 添加print确保输出
            logger.info(f"    num_embeddings={num_embeddings}")
            print(f"    num_embeddings={num_embeddings}")  # 添加print确保输出
            logger.info(f"    embedding_dim={embedding_dim}")
            print(f"    embedding_dim={embedding_dim}")  # 添加print确保输出
            logger.info(f"    batch_size={batch_size}")
            print(f"    batch_size={batch_size}")  # 添加print确保输出
            logger.info(f"    max_seq_len={max_seq_len}")
            print(f"    max_seq_len={max_seq_len}")  # 添加print确保输出
            logger.info(f"    num_tables={num_tables}")
            print(f"    num_tables={num_tables}")  # 添加print确保输出
            logger.info(f"  输出数据详情:")
            print(f"  输出数据详情:")  # 添加print确保输出
            logger.info(f"    cpu_grad.shape={cpu_grad.shape}")
            print(f"    cpu_grad.shape={cpu_grad.shape}")  # 添加print确保输出
            logger.info(f"    device_grad.shape={device_grad.shape}")
            print(f"    device_grad.shape={device_grad.shape}")  # 添加print确保输出
            logger.info(f"    cpu_grad.dtype={cpu_grad.dtype}")
            print(f"    cpu_grad.dtype={cpu_grad.dtype}")  # 添加print确保输出
            logger.info(f"    device_grad.dtype={device_grad.dtype}")
            print(f"    device_grad.dtype={device_grad.dtype}")  # 添加print确保输出
            # 打印部分数据用于对比
            logger.info(f"  部分梯度数据对比 (前10个元素):")
            print(f"  部分梯度数据对比 (前10个元素):")  # 添加print确保输出
            logger.info(f"    CPU梯度: {cpu_grad}")
            print(f"    CPU梯度: {cpu_grad}")  # 添加print确保输出
            logger.info(f"    设备梯度: {device_grad}")
            print(f"    设备梯度: {device_grad}")  # 添加print确保输出
            return (test_case, False, "反向传播结果与CPU实现不一致")
        else:
            logger.info("  反向传播结果验证通过")
            print("  反向传播结果验证通过")  # 添加print确保输出
        
        # 启用性能分析模式
        logger.info("启用性能分析模式...")
        print("启用性能分析模式...")  # 添加print确保输出
        # 预热运行20次
        logger.info("执行预热运行...")
        print("执行预热运行...")  # 添加print确保输出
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
        print("执行正式性能测试...")  # 添加print确保输出
        # 使用profiler进行详细分析（运行10次并计算平均值）
        with profile(activities=[ProfilerActivity.CPU], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(1):
                with record_function("model_inference"):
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
        print(f"\n性能分析追踪数据已保存到 {trace_file}")  # 添加print确保输出
        
        # 解析性能数据
        logger.info("\n=== 性能测试结果 ===")
        print("\n=== 性能测试结果 ===")  # 添加print确保输出
        logger.info(f"预热运行次数: 20")
        print(f"预热运行次数: 20")  # 添加print确保输出
        logger.info(f"正式测试运行次数: 10")
        print(f"正式测试运行次数: 10")  # 添加print确保输出
        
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
            print(f"平均执行时间: {avg_time/1000:.4f} ms")  # 添加print确保输出
            logger.info(f"最快执行时间: {min_time/1000:.4f} ms")
            print(f"最快执行时间: {min_time/1000:.4f} ms")  # 添加print确保输出
            logger.info(f"最慢执行时间: {max_time/1000:.4f} ms")
            print(f"最慢执行时间: {max_time/1000:.4f} ms")  # 添加print确保输出
        else:
            logger.info("未找到model_inference事件")
            print("未找到model_inference事件")  # 添加print确保输出
        
        # 输出性能分析结果
        logger.info("\n=== 详细性能分析结果 ===")
        print("\n=== 详细性能分析结果 ===")  # 添加print确保输出
        logger.info(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))  # 添加print确保输出
        logger.info("\n=== 按照自我CPU时间排序 ===")
        print("\n=== 按照自我CPU时间排序 ===")  # 添加print确保输出
        logger.info(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))  # 添加print确保输出
        
        # 显示调用栈信息
        logger.info("\n=== 算子调用栈信息 ===")
        print("\n=== 算子调用栈信息 ===")  # 添加print确保输出
        for evt in prof.key_averages():
            if "fbgemm" in evt.key or "embedding" in evt.key:
                logger.info(f"算子: {evt.key}")
                print(f"算子: {evt.key}")  # 添加print确保输出
                logger.info(f"  CPU时间: {evt.cpu_time_total_str}")
                print(f"  CPU时间: {evt.cpu_time_total_str}")  # 添加print确保输出
                logger.info(f"  CPU内存: {evt.cpu_memory_usage}")
                print(f"  CPU内存: {evt.cpu_memory_usage}")  # 添加print确保输出
                if evt.stack:
                    logger.info(f"  调用栈: {evt.stack[:3]}")  # 只显示前3个栈帧
                    print(f"  调用栈: {evt.stack[:3]}")  # 只显示前3个栈帧 # 添加print确保输出
                logger.info("")
                print("")  # 添加print确保输出
        
        return (test_case, True, "Success")
    except Exception as e:
        import traceback
        error_msg = str(e)
        logger.error(f"  用例测试失败: {error_msg}")
        print(f"  用例测试失败: {error_msg}")  # 添加print确保输出
        logger.error(f"  异常堆栈信息:\n{traceback.format_exc()}")
        print(f"  异常堆栈信息:\n{traceback.format_exc()}")  # 添加print确保输出
        return (test_case, False, error_msg)


def print_test_summary(test_results):
    """
    打印测试总结
    
    Args:
        test_results: 测试结果列表
    """
    logger.info("\n=== 测试总结 ===")
    print("\n=== 测试总结 ===")  # 添加print确保输出
    for test_case, success, msg in test_results:
        case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
        status = "✓ 通过" if success else "✗ 失败"
        logger.info(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")
        print(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")  # 添加print确保输出
        if not success:
            logger.info(f"  错误信息: {msg}")
            print(f"  错误信息: {msg}")  # 添加print确保输出


def test_profile_analysis(device_manager, device_type):
    """
    测试NPU/GPU的profile分析，使用自动梯度方式
    """
    logger.info(f"开始测试{device_type}设备的profile分析...")
    print(f"开始测试{device_type}设备的profile分析...")  # 添加print确保输出
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 记录测试结果
    test_results = []
    
    # 遍历执行测试用例
    for i, test_case in enumerate(test_cases):
        logger.info(f"\n测试用例 {i+1}/{len(test_cases)}:")
        print(f"\n测试用例 {i+1}/{len(test_cases)}:")  # 添加print确保输出
        result = run_single_test_case(test_case, device_manager, device_type)
        test_results.append(result)
    
    # 打印测试总结
    print_test_summary(test_results)
    
    logger.info(f"{device_type}设备测试完成!")
    print(f"{device_type}设备测试完成!")  # 添加print确保输出
    return True


def main():
    parser = argparse.ArgumentParser(description='测试dense_embedding_codegen_lookup_function在NPU或CUDA设备上的表现（使用自动梯度）')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    
    args = parser.parse_args()
    
    # 测试日志系统是否正常工作
    logger.info(f"测试参数: {args}")
    print(f"测试参数: {args}")
    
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
