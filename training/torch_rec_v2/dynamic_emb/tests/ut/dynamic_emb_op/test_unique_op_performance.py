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


import time
import torch
import torch_npu
import dynamic_emb_extensions

def verify_and_profile(key_size, range_max, dtype, device_id):
    # 1. 环境准备
    torch.npu.set_device(device_id)
    torch.manual_seed(42)
    
    # 生成测试数据 (NPU Tensor)
    key = torch.randint(0, range_max, (key_size,), dtype=dtype, device=f"npu:{device_id}")

    # 2. 运行 torch 原生算子获取基准结果
    # torch.unique 返回: (unique_elements, inverse_indices, counts)
    # 注意：torch 原生 unique 默认会对结果进行排序
    t_start = time.perf_counter()
    expected_unique, expected_inverse, expected_counts = torch.unique(
        key, return_inverse=True, return_counts=True
    )
    torch.npu.synchronize()
    t_torch = (time.perf_counter() - t_start) * 1000000

    # 3. 运行自定义算子
    # 假设你的返回顺序是 (unique, reverse_idx, counts, ...)
    t_start = time.perf_counter()
    my_unique, my_reverse, my_counts = dynamic_emb_extensions.unique_op(key)
    torch.npu.synchronize()
    t_custom = (time.perf_counter() - t_start) * 1000000

    # 4. 准确性验证 (Accuracy Verification)
    # 由于你的实现是基于 Offset 的，顺序是按元素出现的先后顺序，与 torch.unique 的升序不同
    # 我们通过排序后再对比结果是否一致
    
    # 验证唯一元素集合是否一致
    my_unique_sorted, sorted_indices = torch.sort(my_unique.cpu())
    expected_unique_sorted = expected_unique.cpu()
    
    # 验证计数是否一致 (按排序后的顺序对齐)
    my_counts_sorted = my_counts.cpu()[sorted_indices]
    expected_counts_sorted = expected_counts.cpu()

    # 验证逆向索引 (通过恢复原始 Tensor 来验证最稳妥)
    # 用 unique_elements[inverse_indices] 应该能还原回原始 key
    reconstructed_key = my_unique.cpu()[my_reverse.cpu().long()]
    is_inverse_correct = torch.equal(reconstructed_key, key.cpu())

    print("-" * 30)
    print(f"Test Scale: KeySize={key_size}, Range={range_max}")
    print(f"Unique Elements Match: {torch.equal(my_unique_sorted, expected_unique_sorted)}")
    print(f"Counts Match:         {torch.equal(my_counts_sorted, expected_counts_sorted)}")
    print(f"Reverse Index Match:  {is_inverse_correct}")
    print("-" * 30)
    print(f"Torch Unique Time:   {t_torch:.2f} us")
    print(f"Custom Unique Time:  {t_custom:.2f} us")
    print(f"Speedup:             {t_torch / t_custom:.2x}x")
    print("-" * 30)

def main():
    data_type = torch.int64
    device_id = 0
    # 测试不同规模
    test_cases = [
        (1000, 500),      # 小规模
        (10000, 5000),    # 中规模
        (100000, 10000),  # 临界规模
    ]
    
    for key_size, range_max in test_cases:
        verify_and_profile(key_size, range_max, data_type, device_id)

if __name__ == "__main__":
    main()