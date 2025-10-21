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
from torch.profiler import profile, record_function, ProfilerActivity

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

def run_test(device_manager, device_type, run_profile=False):
    """
    运行测试的函数
    """
    print(f"开始测试简单模型，使用设备: {device_type}...")
    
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
    
    print(f"模型参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}")
    print(f"输入数据: indices.shape={indices.shape}, offsets.shape={offsets.shape}")
    
    # 如果启用了性能分析，则使用PyTorch Profiler
    if run_profile:
        print("启用性能分析模式...")
        # 预热运行20次
        print("执行预热运行...")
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
        print("执行正式性能测试...")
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
        print("\n性能分析追踪数据已保存到 trace.json")
        
        # 解析性能数据
        print("\n=== 性能测试结果 ===")
        print(f"预热运行次数: 20")
        print(f"正式测试运行次数: 10")
        
        # 获取model_inference事件的执行时间
        events = prof.events()
        inference_events = [event for event in events if event.name == "model_inference"]
        
        if inference_events:
            # 计算平均执行时间
            total_time = sum([event.cpu_time_total for event in inference_events])
            avg_time = total_time / len(inference_events)
            min_time = min([event.cpu_time_total for event in inference_events])
            max_time = max([event.cpu_time_total for event in inference_events])
            
            print(f"平均执行时间: {avg_time/1000:.4f} ms")
            print(f"最快执行时间: {min_time/1000:.4f} ms")
            print(f"最慢执行时间: {max_time/1000:.4f} ms")
        else:
            print("未找到model_inference事件")
        
        # 输出性能分析结果
        print("\n=== 详细性能分析结果 ===")
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
        print("\n=== 按照自我CPU时间排序 ===")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
        
        # 显示调用栈信息
        print("\n=== 算子调用栈信息 ===")
        for evt in prof.key_averages():
            if "fbgemm" in evt.key or "embedding" in evt.key:
                print(f"算子: {evt.key}")
                print(f"  CPU时间: {evt.cpu_time_total_str}")
                print(f"  CPU内存: {evt.cpu_memory_usage}")
                if evt.stack:
                    print(f"  调用栈: {evt.stack[:3]}")  # 只显示前3个栈帧
                print("")
        
        # 解析trace.json文件获取更详细的性能信息
        trace_analysis = analyze_trace("trace.json")
        if trace_analysis:
            print("\n=== 前向/反向传播性能摘要 ===")
            print(f"前向传播时间: {trace_analysis['forward_time']:.4f} ms")
            print(f"反向传播时间: {trace_analysis['backward_time']:.4f} ms")
            print(f"嵌入查找算子前向时间: {trace_analysis['lookup_time']:.4f} ms")
            print(f"嵌入查找算子反向时间: {trace_analysis['lookup_grad_time']:.4f} ms")
    else:
        # 正常测试模式
        # 前向传播
        print("执行前向传播...")
        output = model(indices, offsets)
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
        print(f"嵌入权重梯度形状: {model.embedding_weights.grad.shape}")
        print(f"嵌入权重梯度范数: {model.embedding_weights.grad.norm().item()}")
        
        # 同步设备
        if device_type == "npu" and device_manager.npu_available:
            torch.npu.synchronize()
        elif device_type == "cuda" and device_manager.cuda_available:
            torch.cuda.synchronize()
    
    print(f"设备 {device_type} 上的简单模型测试完成!")
    return True

def analyze_trace(trace_file):
    """
    分析trace.json文件，提取前向和反向传播的性能数据
    """
    if not os.path.exists(trace_file):
        print(f"未找到trace文件: {trace_file}")
        return None
    
    with open(trace_file, 'r') as f:
        trace_data = json.load(f)
    
    # 提取事件数据
    trace_events = trace_data.get('traceEvents', [])
    
    # 查找前向和反向传播相关的事件
    forward_events = []
    backward_events = []
    fbgemm_events = []
    embedding_events = []
    
    for event in trace_events:
        if event.get('name') and 'forward' in event['name'].lower():
            forward_events.append(event)
        elif event.get('name') and 'backward' in event['name'].lower():
            backward_events.append(event)
        elif event.get('name') and 'fbgemm' in event['name'].lower():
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
    
    forward_time = calculate_total_time(forward_events)
    backward_time = calculate_total_time(backward_events)
    fbgemm_time = calculate_total_time(fbgemm_events)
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
    
    # 输出分析结果
    print("\n=== Trace文件性能分析结果 ===")
    print(f"前向传播总时间: {forward_time:.4f} ms")
    print(f"反向传播总时间: {backward_time:.4f} ms")
    print(f"FBGEMM相关算子总时间: {fbgemm_time:.4f} ms")
    print(f"嵌入相关算子总时间: {embedding_time:.4f} ms")
    print(f"dense_embedding_codegen_lookup_function前向算子时间: {lookup_time:.4f} ms")
    print(f"dense_embedding_codegen_lookup_function反向算子时间: {lookup_grad_time:.4f} ms")
    
    # 合并同名算子并计算CPU自时间、调用次数和平均时间
    def aggregate_events_by_name(events):
        aggregated = {}
        for event in events:
            name = event.get('name', 'Unknown')
            dur = event.get('dur', 0)
            if name in aggregated:
                aggregated[name]['total_time'] += dur
                aggregated[name]['count'] += 1
            else:
                aggregated[name] = {
                    'total_time': dur,
                    'count': 1
                }
        return aggregated
    
    # 输出详细的FBGEMM事件信息（合并同名算子）
    if fbgemm_events:
        print("\n=== FBGEMM算子详细信息（合并同名算子） ===")
        aggregated_fbgemm = aggregate_events_by_name(fbgemm_events)
        # 按持续时间排序并显示
        sorted_fbgemm_events = sorted(aggregated_fbgemm.items(), key=lambda x: x[1]['total_time'], reverse=True)
        for i, (name, data) in enumerate(sorted_fbgemm_events, 1):
            total_time_ms = data['total_time'] / 1000  # 转换为毫秒
            count = data['count']
            avg_time_ms = total_time_ms / count
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms")
    
    # 输出详细的嵌入查找事件信息（合并同名算子）
    if lookup_events or lookup_grad_events:
        print("\n=== Dense Embedding算子详细信息（合并同名算子） ===")
        all_lookup_events = lookup_events + lookup_grad_events
        aggregated_lookup = aggregate_events_by_name(all_lookup_events)
        # 按持续时间排序并显示
        sorted_lookup_events = sorted(aggregated_lookup.items(), key=lambda x: x[1]['total_time'], reverse=True)
        for i, (name, data) in enumerate(sorted_lookup_events, 1):
            total_time_ms = data['total_time'] / 1000  # 转换为毫秒
            count = data['count']
            avg_time_ms = total_time_ms / count
            print(f"{i:2d}. {name:<50} 总时间: {total_time_ms:>8.4f} ms  调用次数: {count:>3}  平均时间: {avg_time_ms:>8.4f} ms")
    
    return {
        'forward_time': forward_time,
        'backward_time': backward_time,
        'fbgemm_time': fbgemm_time,
        'embedding_time': embedding_time,
        'lookup_time': lookup_time,
        'lookup_grad_time': lookup_grad_time
    }

# Pytest测试函数
@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_simple_model_autograd(device_type):
    """
    使用pytest测试简单模型的自动梯度计算
    """
    # 创建设备管理器
    device_manager = DeviceManager()
    
    # 初始化设备
    device = device_manager.initialize_device(device_type)
    if device is None:
        pytest.skip(f"设备 {device_type} 不可用，跳过测试")
    
    # 检查fbgemm算子是否可用
    if not device_manager.check_fbgemm_availability():
        pytest.skip("fbgemm算子不可用，跳过测试")
    
    # 执行测试
    assert run_test(device_manager, device_type)

def main():
    parser = argparse.ArgumentParser(description='测试dense_embedding_codegen_lookup_function在NPU或CUDA设备上的表现')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'npu'],
                        help='指定要测试的设备类型')
    parser.add_argument('--profile', action='store_true',
                        help='启用性能分析模式')
    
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
    
    # 执行测试
    success = run_test(device_manager, args.device, args.profile)
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)