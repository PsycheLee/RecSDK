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


def get_torch_unique_result(key: torch.Tensor) -> torch.Tensor:
    return torch.unique(key, return_counts=True, return_inverse=True)


def run_dynamic_emb_unique_test(key_size, range_max, dtype, device_id, warmup_iter=10, repeat_iter=100):
    # 1. set device
    torch.npu.set_device(device_id)

    # 2. generate random key
    torch.manual_seed(42)
    
    # key = torch.randint(0, range_max, (key_size,), dtype=dtype, device=f"npu:{device_id}")
    
    key = torch.randint(0, range_max, (key_size,), dtype=dtype, device=torch.device("cpu"))

    # 3. warm up
    for _ in range(warmup_iter):
        dynamic_emb_extensions.unique_op(key)
        torch_npu.synchronize(device_id)
        # torch.npu.synchronize()

    # 4. measure torch unique time
    torch_npu.synchronize(device_id)
    start_time = time.perf_counter()
    for _ in range(repeat_iter):
        dynamic_emb_extensions.unique_op(key)
        torch_npu.synchronize(device_id)
    end_time = time.perf_counter()

    avg_time = (end_time - start_time) * 1000000 / repeat_iter  # unit: us
    print(f"dynamic_emb unique time: {avg_time:.6f} us")
    return avg_time


def main():
    
    dtype = torch.int64
    device_id = 0
    warmup_iter = 10
    repeat_iter = 100

    key_size = 1000
    range_max = 1000

    run_dynamic_emb_unique_test(key_size, range_max, dtype, device_id, warmup_iter, repeat_iter)


if __name__ == "__main__":
    main()