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
from torch.profiler import profile, record_function, ProfilerActivity

class DeviceManager:
    """
    设备管理器，用于管理CUDA等设备
    """
    def __init__(self):
        self.cuda_available = False
        self.fbgemm_available = False
        self.device = None
    
    def initialize_device(self, device_type):
        """
        初始化并设置设备
        """
        if device_type == "cuda":
            return self._init_cuda()
        else:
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

def test_embedding_trigger(device_manager, run_profile=False):
    """
    测试通过torch.nn.Embedding触发dense_embedding_no_bag_codegen_forward_unweighted_cuda算子
    """
    print("开始测试通过torch.nn.Embedding触发目标算子...")
    
    # 模型参数
    num_embeddings = 10000
    embedding_dim = 128
    batch_size = 32
    seq_len = 100
    
    # 创建Embedding层
    emb = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim).to(device_manager.device)
    
    # 创建测试数据
    indices = torch.randint(0, num_embeddings, (batch_size, seq_len), dtype=torch.int64, device=device_manager.device)
    
    print(f"模型参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}")
    print(f"输入数据: indices.shape={indices.shape}")
    
    # 如果启用了性能分析，则使用PyTorch Profiler
    if run_profile:
        print("启用性能分析模式...")
        # 预热运行20次
        print("执行预热运行...")
        for i in range(20):
            # 前向传播
            output = emb(indices)
            
            # 计算损失（简单的均方误差损失）
            target = torch.randn_like(output, device=device_manager.device)
            loss_fn = nn.MSELoss()
            loss = loss_fn(output, target)
            
            # 反向传播
            loss.backward()
            
            # 清空梯度
            emb.zero_grad()
        
        # 同步设备
        if device_manager.cuda_available:
            torch.cuda.synchronize()
        
        # 正式性能测试运行10次并计算平均值
        print("执行正式性能测试...")
        # 使用profiler进行详细分析（运行10次并计算平均值）
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], 
                     record_shapes=True,
                     profile_memory=True,
                     with_stack=True) as prof:
            for i in range(10):
                with record_function("model_inference"):
                    # 前向传播
                    output = emb(indices)
                    
                    # 计算损失（简单的均方误差损失）
                    target = torch.randn_like(output, device=device_manager.device)
                    loss_fn = nn.MSELoss()
                    loss = loss_fn(output, target)
                    
                    # 反向传播
                    loss.backward()
                    
                    # 同步设备
                    if device_manager.cuda_available:
                        torch.cuda.synchronize()
                    
                    # 清空梯度
                    emb.zero_grad()
        
        # 保存性能分析结果到文件
        prof.export_chrome_trace("embedding_trace.json")
        print("\n性能分析追踪数据已保存到 embedding_trace.json")
        
        # 输出性能分析结果
        print("\n=== 详细性能分析结果 ===")
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
        print("\n=== 按照自我CPU时间排序 ===")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
        print("\n=== 按照CUDA时间排序 ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
        print("\n=== 按照自我CUDA时间排序 ===")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        
        # 显示调用栈信息
        print("\n=== 算子调用栈信息 ===")
        for evt in prof.key_averages():
            if "embedding" in evt.key.lower() or "fbgemm" in evt.key.lower():
                print(f"算子: {evt.key}")
                print(f"  CPU时间: {evt.cpu_time_total_str}")
                print(f"  CUDA时间: {evt.cuda_time_total_str}")
                print(f"  CPU内存: {evt.cpu_memory_usage}")
                print(f"  CUDA内存: {evt.cuda_memory_usage}")
                if evt.stack:
                    print(f"  调用栈: {evt.stack[:3]}")  # 只显示前3个栈帧
                print("")
        
        # 分析trace文件
        analyze_trace("embedding_trace.json")
    else:
        # 正常测试模式
        # 前向传播
        print("执行前向传播...")
        output = emb(indices)
        print(f"输出形状: {output.shape}")
        
        # 计算损失（简单的均方误差损失）
        target = torch.randn_like(output, device=device_manager.device)
        loss_fn = nn.MSELoss()
        loss = loss_fn(output, target)
        print(f"损失值: {loss.item()}")
        
        # 反向传播
        print("执行反向传播...")
        loss.backward()
        
        # 检查梯度
        print(f"嵌入权重梯度形状: {emb.weight.grad.shape}")
        print(f"嵌入权重梯度范数: {emb.weight.grad.norm().item()}")
        
        # 同步设备
        if device_manager.cuda_available:
            torch.cuda.synchronize()
    
    print("通过torch.nn.Embedding触发算子测试完成!")
    return True

def analyze_trace(trace_file):
    """
    分析trace文件，查找FBGEMM相关算子
    """
    if not os.path.exists(trace_file):
        print(f"未找到trace文件: {trace_file}")
        return
    
    import json
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    # 提取事件数据
    trace_events = trace_data.get('traceEvents', [])
    
    # 查找FBGEMM相关事件
    fbgemm_events = []
    embedding_events = []
    
    for event in trace_events:
        if event.get('name') and 'fbgemm' in event['name'].lower():
            fbgemm_events.append(event)
        elif event.get('name') and 'embedding' in event['name'].lower():
            embedding_events.append(event)
    
    # 统计各类事件的总时间
    def calculate_total_time(events):
        total_time = 0
        for event in events:
            if 'dur' in event:  # dur表示事件持续时间（微秒）
                total_time += event['dur']
        return total_time / 1000  # 转换为毫秒
    
    fbgemm_time = calculate_total_time(fbgemm_events)
    embedding_time = calculate_total_time(embedding_events)
    
    print("\n=== Trace文件分析结果 ===")
    print(f"FBGEMM相关算子总时间: {fbgemm_time:.4f} ms")
    print(f"嵌入相关算子总时间: {embedding_time:.4f} ms")
    
    # 输出详细的FBGEMM事件信息
    if fbgemm_events:
        print("\n=== FBGEMM算子详细信息 ===")
        for i, event in enumerate(fbgemm_events[:10], 1):  # 只显示前10个
            name = event.get('name', 'Unknown')
            dur = event.get('dur', 0) / 1000  # 转换为毫秒
            print(f"{i:2d}. {name:<50} 时间: {dur:>8.4f} ms")

def test_fbgemm_directly(device_manager):
    """
    直接测试FBGEMM算子
    """
    print("开始直接测试FBGEMM算子...")
    
    # 模型参数
    num_embeddings = 10000
    embedding_dim = 128
    batch_size = 32
    seq_len = 100
    
    # 创建权重
    weights = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32, device=device_manager.device)
    dev_weights = weights.contiguous().view(-1)
    
    # 创建测试数据
    indices = torch.randint(0, num_embeddings, (batch_size * seq_len,), dtype=torch.int64, device=device_manager.device)
    offsets = torch.arange(0, batch_size * seq_len + 1, seq_len, dtype=torch.int64, device=device_manager.device)
    
    weights_offsets = torch.tensor([0], dtype=torch.int64, device=device_manager.device)
    d_offsets = torch.tensor([0, embedding_dim], dtype=torch.int32, device=device_manager.device)
    total_d = embedding_dim
    max_d = embedding_dim
    hash_size_cumsum = torch.tensor([0, num_embeddings], dtype=torch.int64, device=device_manager.device)
    total_hash_size_bits = 0
    pooling_mode = 0
    output_dtype_optional = 0
    
    print(f"模型参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}")
    print(f"输入数据: indices.shape={indices.shape}, offsets.shape={offsets.shape}")
    
    # 调用FBGEMM算子
    try:
        output = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
            dev_weights, weights_offsets, d_offsets, total_d, max_d,
            hash_size_cumsum, total_hash_size_bits, indices,
            offsets, pooling_mode, None, None, output_dtype_optional,
            None, None, None, 0, 0, 0
        )
        print(f"FBGEMM算子调用成功，输出形状: {output.shape}")
        return True
    except Exception as e:
        print(f"FBGEMM算子调用失败: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='测试通过torch.nn.Embedding触发dense_embedding_no_bag_codegen_forward_unweighted_cuda算子')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda'],
                        help='指定要测试的设备类型')
    parser.add_argument('--profile', action='store_true',
                        help='启用性能分析模式')
    parser.add_argument('--direct-fbgemm', action='store_true',
                        help='直接测试FBGEMM算子')
    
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
    
    # 根据参数决定执行哪种测试
    if args.direct_fbgemm:
        success = test_fbgemm_directly(device_manager)
    else:
        success = test_embedding_trigger(device_manager, args.profile)
    
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)