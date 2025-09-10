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
import os
import itertools
import logging
import sysconfig

import pytest
import fbgemm_gpu
import numpy as np
import pandas as pd
import torch
import random

import perf_common

DEVICE = "cuda:3"
logging.getLogger().setLevel(logging.INFO)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True   # 确保CuDNN使用确定性算法
    torch.backends.cudnn.benchmark = False      # 关闭CuDNN自动优化

set_seed(10000)

DENSE_DIM0 = [128, 40] # 测试不同batch大小
DENSE_DIM1 = [210] # 固定特征维度1
DENSE_DIM2 = [1, 8] # 固定特征维度2
DIM_LIST = list(itertools.product(DENSE_DIM0, DENSE_DIM1, DENSE_DIM2))

DENSE_DATATYPE = [torch.float32, torch.int64] # 测试不同数据类型
OFFSET_DATATYPE = [torch.int32, torch.int64] # 偏移量数据类型
TYPE_LIST = list(itertools.product(DENSE_DATATYPE, OFFSET_DATATYPE))


def get_result(device, denses, offsets, types, use_output_size):
    dense_datatype, offset_datatype = types
    dense_torch = torch.from_numpy(denses).to(dense_datatype).to(device)
    offsets_torch = torch.from_numpy(offsets).to(offset_datatype).to(device)

    # 计算累积偏移量
    jagged_id_offset = torch.ops.fbgemm.asynchronous_complete_cumsum(offsets_torch)

    # 获取输出大小（最后一个偏移量即总元素数）
    output_size = None
    if use_output_size:
        output_size = jagged_id_offset[-1]

    # 执行核心操作：稠密张量→不规则张量
    jagged_embedding = torch.ops.fbgemm.dense_to_jagged(dense_torch, [jagged_id_offset], output_size)[0]
    return jagged_embedding.cpu()


@pytest.mark.parametrize("dims", DIM_LIST)
@pytest.mark.parametrize("types", TYPE_LIST)
@pytest.mark.parametrize("use_output_size", [True, False])  # 测试是否传入 output_size
def test_dense_to_jagged(dims, types, use_output_size):
    dense_dim0, dense_dim1, dense_dim2 = dims
    device = torch.device(DEVICE)

    # 1. 生成随机输入数据
    denses = np.random.randn(dense_dim0, dense_dim1, dense_dim2).astype(np.float32)
    offsets = np.random.randint(0, dense_dim1, dense_dim0) # 生成随机偏移量

    dense_datatype, offset_datatype = types
    dense_torch = torch.from_numpy(denses).to(dense_datatype).to(device)
    offsets_torch = torch.from_numpy(offsets).to(offset_datatype).to(device)

    # 计算累积偏移量
    jagged_id_offset = torch.ops.fbgemm.asynchronous_complete_cumsum(offsets_torch)

    # 获取输出大小（最后一个偏移量即总元素数）
    output_size = None
    if use_output_size:
        output_size = jagged_id_offset[-1]

    def test_function(dense_torch, jagged_id_offset, output_size):
        out = torch.ops.fbgemm.dense_to_jagged(dense_torch, [jagged_id_offset], output_size)[0]
        return out

    prof, run_iters ,jagged_embedding = perf_common.profile_core_gpu(test_function,dense_torch,
                                                                     jagged_id_offset, output_size, device = DEVICE)

    torch_perf_result = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)
    # print("==============torch_perf_result", torch_perf_result)

    durations = perf_common.get_performance_time(run_iters, torch_perf_result)

    gpu_result = jagged_embedding.cpu()
    golden_result = get_result(torch.device("cpu"), denses, offsets, types, use_output_size)

    # 3. 结果比对（允许1e-4的误差）
    result_forward = torch.abs(golden_result[0] - gpu_result[0]) < 1e-4
    logging.info(result_forward.all().item())  # 输出是否全部通过验证

    info = {
        "dim0":dense_dim0,
        "dim1":dense_dim1,
        "dim2":dense_dim2,
        "dtype": types,
        "use_output_size": use_output_size,
        "durations(us)": durations,
    }

    result_df = pd.DataFrame([info])
    file_name = f'result_dense_to_jagged.csv'

    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)



