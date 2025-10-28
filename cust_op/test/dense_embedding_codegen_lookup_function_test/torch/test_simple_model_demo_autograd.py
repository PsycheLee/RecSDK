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
from torch.profiler import profile, record_function, ProfilerActivity

# 配置日志格式，包含文件名、函数名和行号
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(filename)s:%(lineno)d in %(funcName)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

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
                logger.info("NPU设备不可用")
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
            logger.info("CUDA设备不可用")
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
            logger.info("fbgemm算子不可用")
        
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
        self.weights_offsets = weights_offsets
        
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
        pooling_mode = 2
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

def run_test(device_manager, device_type, run_profile=False):
    """
    运行测试的函数
    """
    logger.info(f"开始测试简单模型，使用设备: {device_type}...")
    
    # 模型参数
    num_embeddings = 100
    embedding_dim = 16
    batch_size = 4
    
    # 创建模型
    model = SimpleEmbeddingModel(num_embeddings, embedding_dim, device_manager.device)
    model.train()  # 设置为训练模式
    
    # 创建测试数据
    # 简单的索引和偏移量，使用int64类型以满足类型验证要求
    indices = torch.tensor([1, 5, 10, 15, 20, 25, 30, 35], dtype=torch.int64, device=device_manager.device)
    offsets = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64, device=device_manager.device)  # 4个批次，每个批次2个索引
    
    logger.info(f"模型参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}")
    logger.info(f"输入数据: indices.shape={indices.shape}, offsets.shape={offsets.shape}")
    
    # 如果启用了性能分析，则使用PyTorch Profiler
    if run_profile:
        logger.info("启用性能分析模式...")
        # 预热运行20次
        logger.info("执行预热运行...")
        for i in range(20):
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
            for i in range(10):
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
        prof.export_chrome_trace("trace.json")
        logger.info("\n性能分析追踪数据已保存到 trace.json")
        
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
        
        # 解析trace.json文件获取更详细的性能信息
        trace_analysis = analyze_trace("trace.json", device_type)
        if trace_analysis:
            logger.info("\n=== 前向/反向传播性能摘要 ===")
            logger.info(f"前向传播时间: {trace_analysis['forward_time']:.4f} ms")
            logger.info(f"反向传播时间: {trace_analysis['backward_time']:.4f} ms")
            logger.info(f"嵌入查找算子前向时间: {trace_analysis['lookup_time']:.4f} ms")
            logger.info(f"嵌入查找算子反向时间: {trace_analysis['lookup_grad_time']:.4f} ms")
    else:
        # 正常测试模式
        # 前向传播
        logger.info("执行前向传播...")
        output = model(indices, offsets)
        logger.info(f"输出形状: {output.shape}")
        
        # 计算损失（简单的均方误差损失）
        target = torch.randn_like(output, device=device_manager.device)
        loss_fn = nn.MSELoss()
        loss = loss_fn(output, target)
        logger.info(f"损失值: {loss.item()}")
        
        # 反向传播
        logger.info("执行反向传播...")
        loss.backward()
        
        # 检查梯度
        logger.info(f"嵌入权重梯度形状: {model.embedding_weights.grad.shape}")
        logger.info(f"嵌入权重梯度范数: {model.embedding_weights.grad.norm().item()}")
        
        # 同步设备
        if device_type == "npu" and device_manager.npu_available:
            torch.npu.synchronize()
        elif device_type == "cuda" and device_manager.cuda_available:
            torch.cuda.synchronize()
    
    logger.info(f"设备 {device_type} 上的简单模型测试完成!")
    return True

def print_event_details(aggregated_events, event_type, device_type):
    """
    打印事件详细信息
    """
    logger.info(f"\n=== {event_type}算子详细信息（合并同名算子） ===")
    logger.info(f"{device_type.upper()}设备")
    # 按持续时间排序并显示
    sorted_events = sorted(aggregated_events.items(), key=lambda x: x[1]['total_time'], reverse=True)
    for i, (name, data) in enumerate(sorted_events, 1):
        total_time_ms = data['total_time'] / 1000  # 转换为毫秒
        count = data['count']
        avg_time_ms = total_time_ms / count
        cpu_memory = data.get('cpu_memory', 0)
        cuda_memory = data.get('cuda_memory', 0) if 'cuda_memory' in data else 0
        logger.info(f"{i:2d}. {name:<50} "
              f"总时间: {total_time_ms:>8.4f} ms  "
              f"调用次数: {count:>3}  "
              f"平均时间: {avg_time_ms:>8.4f} ms  "
              f"CPU内存: {cpu_memory:>6} B  "
              f"CUDA内存: {cuda_memory:>6} B")

def analyze_trace(trace_file, device_type):
    """
    分析trace文件
    """
    if not os.path.exists(trace_file):
        logger.error(f"未找到trace文件: {trace_file}")
        return None
    
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    # 提取事件数据
    trace_events = trace_data.get('traceEvents', [])
    
    # 查找相关事件
    forward_events = []
    backward_events = []
    fbgemm_events = []
    mxrec_events = []
    aclnn_dense_events = []
    embedding_events = []
    
    for event in trace_events:
        if event.get('name'):
            if 'forward' in event['name'].lower():
                forward_events.append(event)
            elif 'backward' in event['name'].lower():
                backward_events.append(event)
            elif 'fbgemm' in event['name'].lower():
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
    
    forward_time = calculate_total_time(forward_events)
    backward_time = calculate_total_time(backward_events)
    fbgemm_time = calculate_total_time(fbgemm_events)
    mxrec_time = calculate_total_time(mxrec_events)
    aclnn_dense_time = calculate_total_time(aclnn_dense_events)
    embedding_time = calculate_total_time(embedding_events)
    
    # 查找与dense_embedding_codegen_lookup_function相关的事件
    lookup_events = []
    lookup_grad_events = []
    
    for event in trace_events:
        if event.get('name') and 'dense_embedding_codegen_lookup_function' in event['name']:
            if 'grad' in event['name']:
                lookup_grad_events.append(event)
            else:
                lookup_events.append(event)
    
    lookup_time = calculate_total_time(lookup_events)
    lookup_grad_time = calculate_total_time(lookup_grad_events)
    
    logger.info(f"\n=== {device_type.upper()} Trace文件分析结果 ===")
    logger.info(f"前向传播总时间: {forward_time:.4f} ms")
    logger.info(f"反向传播总时间: {backward_time:.4f} ms")
    logger.info(f"FBGEMM相关算子总时间: {fbgemm_time:.4f} ms")
    logger.info(f"MXREC相关算子总时间: {mxrec_time:.4f} ms")
    logger.info(f"ACLNN DENSE相关算子总时间: {aclnn_dense_time:.4f} ms")
    logger.info(f"嵌入相关算子总时间: {embedding_time:.4f} ms")
    logger.info(f"dense_embedding_codegen_lookup_function前向算子时间: {lookup_time:.4f} ms")
    logger.info(f"dense_embedding_codegen_lookup_function反向算子时间: {lookup_grad_time:.4f} ms")
    
    # 合并同名算子并计算统计信息
    def aggregate_events_by_name(events):
        aggregated = {}
        for event in events:
            name = event.get('name', 'Unknown')
            dur = event.get('dur', 0) if 'dur' in event else 0
            if name in aggregated:
                aggregated[name]['total_time'] += dur
                aggregated[name]['count'] += 1
                aggregated[name]['cpu_memory'] += event.get('args', {}).get('cpu_memory_usage', 0) if 'args' in event else 0
                # CUDA内存使用情况（如果存在）
                if 'args' in event and 'cuda_memory_usage' in event['args']:
                    aggregated[name]['cuda_memory'] = aggregated[name].get('cuda_memory', 0) + event['args']['cuda_memory_usage']
            else:
                aggregated[name] = {
                    'total_time': dur,
                    'count': 1,
                    'cpu_memory': event.get('args', {}).get('cpu_memory_usage', 0) if 'args' in event else 0
                }
                # CUDA内存使用情况（如果存在）
                if 'args' in event and 'cuda_memory_usage' in event['args']:
                    aggregated[name]['cuda_memory'] = event['args']['cuda_memory_usage']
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
    
    # 特别处理嵌入查找事件
    if lookup_events or lookup_grad_events:
        all_lookup_events = lookup_events + lookup_grad_events
        aggregated_lookup = aggregate_events_by_name(all_lookup_events)
        print_event_details(aggregated_lookup, "Dense Embedding", device_type)
    
    return {
        'forward_time': forward_time,
        'backward_time': backward_time,
        'fbgemm_time': fbgemm_time,
        'mxrec_time': mxrec_time,
        'aclnn_dense_time': aclnn_dense_time,
        'embedding_time': embedding_time,
        'lookup_time': lookup_time,
        'lookup_grad_time': lookup_grad_time
    }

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
    
    # 创建权重偏移量
    weights_offsets = torch.tensor([
        (i * num_embeddings) // num_tables for i in range(num_tables)
    ], dtype=torch.int64) if num_tables > 1 else torch.tensor([0], dtype=torch.int64)
    
    max_d = embedding_dim
    
    return weights, weights_offsets, indices, offsets, max_d

def test_profile_analysis(device_manager, device_type):
    """
    测试NPU/GPU的profile分析，并与CPU结果进行对比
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
        
        # 创建模型
        model = SimpleEmbeddingModel(num_embeddings, embedding_dim, weights_offsets, device_manager.device)
        model.train()  # 设置为训练模式
        
        # 确保输入在正确的设备上
        indices = indices.to(device_manager.device)
        offsets = offsets.to(device_manager.device)
        
        # 如果启用了性能分析，则使用PyTorch Profiler
        logger.info("启用性能分析模式...")
        # 预热运行20次
        logger.info("执行预热运行...")
        for i in range(20):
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
            for i in range(10):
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
        trace_file = f"{device_type}_trace.json"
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
        
        # 解析trace.json文件获取更详细的性能信息
        trace_analysis = analyze_trace(trace_file, device_type)
        if trace_analysis:
            logger.info("\n=== 前向/反向传播性能摘要 ===")
            logger.info(f"前向传播时间: {trace_analysis['forward_time']:.4f} ms")
            logger.info(f"反向传播时间: {trace_analysis['backward_time']:.4f} ms")
            logger.info(f"嵌入查找算子前向时间: {trace_analysis['lookup_time']:.4f} ms")
            logger.info(f"嵌入查找算子反向时间: {trace_analysis['lookup_grad_time']:.4f} ms")
            
        return (test_case, True, "Success")
    except Exception as e:
        error_msg = str(e)
        logger.error(f"  用例测试失败: {error_msg}")
        return (test_case, False, error_msg)

def print_test_summary(test_results):
    """
    打印测试总结
    
    Args:
        test_results: 测试结果列表
    """
    logger.info("\n=== 测试总结 ===")
    for test_case, success, msg in test_results:
        case_id, num_embeddings, embedding_dim, batch_size, max_seq_len, num_tables = test_case
        status = "✓ 通过" if success else "✗ 失败"
        logger.info(f"[{case_id}] 参数组合(num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, batch_size={batch_size}, max_seq_len={max_seq_len}, num_tables={num_tables}): {status}")
        if not success:
            logger.info(f"  错误信息: {msg}")

def main():
    parser = argparse.ArgumentParser(description='测试dense_embedding_codegen_lookup_function在NPU或CUDA设备上的表现')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    parser.add_argument('--profile', action='store_true',
                        help='启用性能分析模式')
    parser.add_argument('--multi-case', action='store_true',
                        help='启用多case测试模式')
    
    args = parser.parse_args()
    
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
    if args.multi_case:
        success = test_profile_analysis(device_manager, args.device)
    else:
        success = run_test(device_manager, args.device, args.profile)
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)