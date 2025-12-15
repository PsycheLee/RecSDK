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
# 系统库
import sysconfig
import time
from typing import Optional, Tuple, Dict, List

# 三方库
import pytest
import torch
import torch_npu
import numpy as np

# 本项目库
import dynamic_emb_extensions


def block_bucketize_sparse_features_cpu(
    lengths: torch.Tensor,
    indices: torch.Tensor,
    bucketize_pos: bool,
    sequence: bool,
    dist_type_per_feature: torch.Tensor,
    block_sizes: torch.Tensor,
    my_size: int,
    weights: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    
    lengths = lengths.cpu().to(dtype=torch.int64, non_blocking=True).contiguous()
    indices = indices.cpu().to(dtype=torch.int64, non_blocking=True).contiguous()
    dist_type_per_feature = dist_type_per_feature.cpu().to(dtype=torch.int64, non_blocking=True).contiguous()
    block_sizes = block_sizes.cpu().to(dtype=torch.int64, non_blocking=True).contiguous()
    weights_contig = weights.cpu().to(dtype=torch.float32, non_blocking=True).contiguous() \
        if weights is not None else None

    lengths_size = lengths.size(0)
    indices_size = indices.size(0)
    T = block_sizes.size(0)
    B = lengths_size // T 

    offsets = torch.cumsum(lengths, dim=0, dtype=torch.int64).contiguous()
    int_options = dict(dtype=torch.int64, device=torch.device("cpu"))
    new_lengths = torch.zeros((lengths_size * my_size,), **int_options)
    new_indices = torch.empty((indices_size,), **int_options) 

    # 权重
    new_weights: Optional[torch.Tensor] = None
    if weights_contig is not None:
        new_weights = torch.empty_like(weights_contig, dtype=torch.float32)

    # 分桶位置
    new_pos: Optional[torch.Tensor] = None
    if bucketize_pos:
        new_pos = torch.empty((indices_size,), **int_options)

    # 反桶化
    unbucketize_permute: Optional[torch.Tensor] = None
    if sequence:
        unbucketize_permute = torch.empty((indices_size,), **int_options)

 
    for b_t in range(lengths_size):
        t = b_t // B
        use_roundrobin = bool(dist_type_per_feature[t].item())
        blk_size = block_sizes[t].item()
        rowstart = 0 if b_t == 0 else offsets[b_t - 1].item()
        rowend = offsets[b_t].item()

        for i in range(rowstart, rowend):
            idx = indices[i].item()

            if use_roundrobin:
                p = idx % my_size
            else:
                if idx < blk_size * my_size:
                    p = idx // blk_size
                else:
                    p = idx % my_size

            new_lengths[p * lengths_size + b_t] += 1

    new_lengths_total_size = lengths_size * my_size
    current_offsets = torch.zeros_like(new_lengths, dtype=torch.int64)
    if new_lengths_total_size > 1:
        current_offsets[1:] = torch.cumsum(new_lengths[:-1], dim=0, dtype=torch.int64)

    for b_t in range(lengths_size):
        t = b_t // B
        use_roundrobin = bool(dist_type_per_feature[t].item())
        blk_size = block_sizes[t].item()

        rowstart = 0 if b_t == 0 else offsets[b_t - 1].item()
        rowend = offsets[b_t].item()

        for i in range(rowstart, rowend):
            idx = indices[i].item()

            if use_roundrobin:
                p = idx % my_size
                new_idx = idx
            else:
                if idx < blk_size * my_size:
                    p = idx // blk_size
                    new_idx = idx % blk_size
                else:
                    p = idx % my_size
                    new_idx = idx // my_size

            pos = current_offsets[p * lengths_size + b_t].item()
            current_offsets[p * lengths_size + b_t] += 1

            new_indices[pos] = new_idx

            if sequence:
                unbucketize_permute[i] = pos  

            if weights_contig is not None:
                new_weights[pos] = weights_contig[i]  

            if bucketize_pos:
                new_pos[pos] = i - rowstart 

    return new_lengths, new_indices, new_weights, new_pos, unbucketize_permute


def compare_tensors(
    name: str, 
    cpu_tensor: Optional[torch.Tensor], 
    npu_tensor: Optional[torch.Tensor], 
    rtol: float = 1e-5, 
    atol: float = 1e-5
) -> Tuple[bool, str]:
    """Compare two tensors, return (match status, error message)"""
    if cpu_tensor is None and npu_tensor is None:
        return True, f"{name}: both None (correct)"
    
    if cpu_tensor is None or npu_tensor is None:
        return False, f"{name}: one is None while the other is not"
    
    npu_cpu = npu_tensor.cpu()
    if cpu_tensor.dtype == torch.int64:
        npu_cpu = npu_cpu.to(dtype=torch.int64)
    elif cpu_tensor.dtype == torch.float32:
        npu_cpu = npu_cpu.to(dtype=torch.float32)
    
    if cpu_tensor.shape != npu_cpu.shape:
        return False, f"{name}: shape mismatch CPU={cpu_tensor.shape} vs NPU={npu_cpu.shape}"
    
    if torch.allclose(cpu_tensor, npu_cpu, rtol=rtol, atol=atol):
        max_diff = torch.max(torch.abs(cpu_tensor - npu_cpu)).item()
        return True, f"{name}: matched (max difference: {max_diff:.2e})"
    else:
        diff = torch.abs(cpu_tensor - npu_cpu)
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff.float()).item()
        mismatch_count = torch.sum(diff > atol).item()
        mismatch_ratio = mismatch_count / cpu_tensor.numel()
        
        error_msg = (
            f"{name}: not matched\n"
            f"  Max difference: {max_diff:.2e}\n"
            f"  Mean difference: {mean_diff:.2e}\n"
            f"  Mismatched elements: {mismatch_count}/{cpu_tensor.numel()} ({mismatch_ratio*100:.2f}%)"
        )
        return False, error_msg


def print_performance_comparison(test_name: str, npu_time_ms: float, 
                                total_indices: int, T: int, B: int, my_size: int):
    """Print performance comparison information"""
    print(f"\n=== Performance Analysis [{test_name}] ===")
    print(f"  NPU average execution time: {npu_time_ms:.3f} ms")
    print(f"  Throughput: {total_indices / (npu_time_ms / 1000) / 1e6:.2f} M indices/sec")
    print(f"  Data scale: T={T}, B={B}, my_size={my_size}, total_indices={total_indices}")


@pytest.mark.parametrize("device", ["npu:0"])
@pytest.mark.parametrize("data_scale", [
    # 100 total indices (20 lengths × 5 = 100)
    {
        "name": "100_indices", 
        "T": 2, "B": 10, "my_size": 4,  # T×B=20 
        "lengths_count": 20, "lengths_range": (5, 6),  
        "indices_range": (0, 10),  
        "iterations": 100
    },
    # 1000 total indices 
    {
        "name": "1000_indices", 
        "T": 4, "B": 50, "my_size": 4,   
        "lengths_count": 200, "lengths_range": (5, 6), # T×B=200
        "indices_range": (0, 10),  
        "iterations": 50
    },
    # 10000 total indices
    {
        "name": "10000_indices", 
        "T": 8, "B": 250, "my_size": 8,  # T×B=2000 
        "lengths_count": 2000, "lengths_range": (5, 6), 
        "indices_range": (0, 10), 
        "iterations": 10
    },
    # 100000 total indices
    {
        "name": "100000_indices", 
        "T": 16, "B": 1250, "my_size": 8, # T×B=20000 
        "lengths_count": 20000, "lengths_range": (5, 6), 
        "indices_range": (0, 10),  
        "iterations": 5
    },
])
def test_block_bucketsize_consistency_by_scale(device, data_scale):
    """
    Functional consistency test: cover 100/1000/10000 total indices scenarios
    Verify CPU and NPU calculation results match exactly
    """
    torch.manual_seed(789)
    cfg = data_scale
    print(f"\n=== Functional Test - {cfg['name']} ===")
    
    lengths = torch.randint(*cfg["lengths_range"], (cfg["lengths_count"],), dtype=torch.int64)
    total_indices = lengths.sum().item()
    print(f"  Generated total indices: {total_indices} (target: {cfg['name'].split('_')[0]})")
    
    indices = torch.randint(*cfg["indices_range"], (total_indices,), dtype=torch.int64)
    dist_type_per_feature = torch.tensor([0, 1] * (cfg["T"]//2) + [0]*(cfg["T"]%2), dtype=torch.int64)
    block_sizes = torch.tensor([3360]*cfg["T"], dtype=torch.int64)
    bucketize_pos = True
    sequence = True
    weights = torch.randn(total_indices, dtype=torch.float32)
    
    # CPU实现
    cpu_result = block_bucketize_sparse_features_cpu(
        lengths, indices, bucketize_pos, sequence,
        dist_type_per_feature, block_sizes, cfg["my_size"], weights
    )
    new_lengths_cpu, new_indices_cpu, new_weights_cpu, new_pos_cpu, unbucketize_permute_cpu = cpu_result
    
    # NPU实现
    torch.npu.set_device(device)
    lengths_npu = lengths.to(device, dtype=torch.int64)
    indices_npu = indices.to(device, dtype=torch.int64)
    dist_type_npu = dist_type_per_feature.to(device, dtype=torch.int64)
    block_sizes_npu = block_sizes.to(device, dtype=torch.int64)
    weights_npu = weights.to(device, dtype=torch.float32)
    
    npu_result = dynamic_emb_extensions.block_bucketize_sparse_features(
        lengths_npu, indices_npu, bucketize_pos, sequence,
        dist_type_npu, block_sizes_npu, cfg["my_size"], weights_npu
    )
    new_lengths_npu, new_indices_npu, new_weights_npu, new_pos_npu, unbucketize_permute_npu = npu_result
    
    # 结果校验
    checks = [
        ("new_lengths", new_lengths_cpu, new_lengths_npu),
        ("new_indices", new_indices_cpu, new_indices_npu),
        ("new_weights", new_weights_cpu, new_weights_npu, 1e-4, 1e-4),
        ("new_pos", new_pos_cpu, new_pos_npu),
        ("unbucketize_permute", unbucketize_permute_cpu, unbucketize_permute_npu)
    ]
    
    all_match = True
    error_messages = []
    for check in checks:
        name, cpu_t, npu_t = check[:3]
        rtol = check[3] if len(check) > 3 else 1e-5
        atol = check[4] if len(check) > 4 else 1e-5
        match, msg = compare_tensors(name, cpu_t, npu_t, rtol, atol)
        print(msg)
        if not match:
            all_match = False
            error_messages.append(msg)
    
    # 断言结果一致
    assert all_match, f"{cfg['name']} functional test failed\n{chr(10).join(error_messages)}"


@pytest.mark.parametrize("device", [0])                 
@pytest.mark.parametrize("T", [2, 8])                    # 特征数
@pytest.mark.parametrize("B", [10, 250])                 # Batch数
@pytest.mark.parametrize("my_size", [4, 8])              # 分片数
@pytest.mark.parametrize("lengths_range", [(5,6), (10,11)])
@pytest.mark.parametrize("indices_range", [(0,10)])      
@pytest.mark.parametrize("bucketize_pos", [True, False])
@pytest.mark.parametrize("sequence", [True, False])
@pytest.mark.parametrize("has_weights", [True, False])
def test_block_bucketsize_performance(device, T, B, my_size, lengths_range, indices_range, 
                                      bucketize_pos, sequence, has_weights):
    """
    性能测试：多维度参数化不同数据场景，对比CPU/NPU实现的耗时和加速比
    """
    torch.manual_seed(789)
    torch.npu.set_device(device)
    device_str = f"npu:{device}"
    # 1. 生成测试数据
    lengths_count = T * B  # lengths总数 = 特征数 × Batch数
    lengths = torch.randint(*lengths_range, (lengths_count,), dtype=torch.int64)
    total_indices = lengths.sum().item()  # 总索引数
    indices = torch.randint(*indices_range, (total_indices,), dtype=torch.int64)
    dist_type_per_feature = torch.tensor([0, 1] * (T//2) + [0]*(T%2), dtype=torch.int64)
    block_sizes = torch.tensor([3360]*T, dtype=torch.int64)
    weights = torch.randn(total_indices, dtype=torch.float32) if has_weights else None
    
    # 2. 准备NPU数据
    lengths_npu = lengths.to(device_str, dtype=torch.int64)
    indices_npu = indices.to(device_str, dtype=torch.int64)
    dist_type_npu = dist_type_per_feature.to(device_str, dtype=torch.int64)
    block_sizes_npu = block_sizes.to(device_str, dtype=torch.int64)
    weights_npu = weights.to(device_str, dtype=torch.float32) if has_weights else None
    
    # 3. 预热
    warmup_iter = 10
    for _ in range(warmup_iter):
        _ = block_bucketize_sparse_features_cpu(
            lengths, indices, bucketize_pos, sequence,
            dist_type_per_feature, block_sizes, my_size, weights
        )

    for _ in range(warmup_iter):
        _ = dynamic_emb_extensions.block_bucketize_sparse_features(
            lengths_npu, indices_npu, bucketize_pos, sequence,
            dist_type_npu, block_sizes_npu, my_size, weights_npu
        )
    torch.npu.synchronize(device) 
    
    # 4. 性能测试迭代次数
    if total_indices < 1000:
        test_iter = 2
    elif total_indices < 10000:
        test_iter = 1
    else:
        test_iter = 1
    
    # 5. 测试CPU性能
    start_time = time.time()
    for _ in range(test_iter):
        cpu_res = block_bucketize_sparse_features_cpu(
            lengths, indices, bucketize_pos, sequence,
            dist_type_per_feature, block_sizes, my_size, weights
        )
    cpu_total_time = time.time() - start_time
    cpu_avg_time_ms = (cpu_total_time / test_iter) * 1000  # 平均耗时(ms)
    cpu_throughput = total_indices / (cpu_total_time / test_iter) / 1e6  # 吞吐量(M indices/sec)
    
    # 6. 测试NPU性能
    start_time = time.time()
    for _ in range(test_iter):
        npu_res = dynamic_emb_extensions.block_bucketize_sparse_features(
            lengths_npu, indices_npu, bucketize_pos, sequence,
            dist_type_npu, block_sizes_npu, my_size, weights_npu
        )
    npu_total_time = time.time() - start_time
    npu_avg_time_ms = (npu_total_time / test_iter) * 1000
    npu_throughput = total_indices / (npu_total_time / test_iter) / 1e6
    
    # 7. 计算加速比
    speedup = cpu_avg_time_ms / npu_avg_time_ms if npu_avg_time_ms > 0 else float('inf')
    
    # 8. 打印性能结果
    print("\n" + "="*80)
    print(f"性能测试场景：")
    print(f"  T={T}, B={B}, my_size={my_size}, lengths_range={lengths_range}")
    print(f"  indices_range={indices_range}, bucketize_pos={bucketize_pos}, sequence={sequence}, has_weights={has_weights}")
    print(f"  总索引数: {total_indices}, 测试迭代次数: {test_iter}")
    print("-"*80)
    print(f"CPU 性能:")
    print(f"  总耗时: {cpu_total_time:.4f}s, 平均耗时: {cpu_avg_time_ms:.3f}ms/次")
    print(f"  吞吐量: {cpu_throughput:.2f} M indices/sec")
    print(f"NPU 性能:")
    print(f"  总耗时: {npu_total_time:.4f}s, 平均耗时: {npu_avg_time_ms:.3f}ms/次")
    print(f"  吞吐量: {npu_throughput:.2f} M indices/sec")
    print("-"*80)
    print(f"加速比 (CPU/NPU): {speedup:.2f}x")
    print("="*80)


if __name__ == "__main__":
    pytest.main([
        __file__,
        "-v",  
        "-s"
    ])