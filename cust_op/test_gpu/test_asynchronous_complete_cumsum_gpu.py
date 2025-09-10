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
import re

import pytest
import random
import numpy as np
import pandas as pd
import torch
import fbgemm_gpu

import perf_common

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True   # 确保CuDNN使用确定性算法
    torch.backends.cudnn.benchmark = False      # 关闭CuDNN自动优化

set_seed(10000)

def get_result(t_in):
    return torch.ops.fbgemm.asynchronous_complete_cumsum(t_in)

def get_ops_result(t_in):
    return torch.ops.fbgemm.asynchronous_complete_cumsum(t_in).cpu()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("device", ["cuda:3"])
@pytest.mark.parametrize("length", [1, 10, 100, 1000, 10000])
def test_asynchronous_complete_cumsum(dtype, device, length):
    t_int = torch.randint(0, 100, (length,), dtype=dtype)
    golden = get_result(t_int)
    t_int = t_int.to(device)

    def test_function(t_int):
        out = torch.ops.fbgemm.asynchronous_complete_cumsum(t_int)
        return out

    prof, run_iters, result = perf_common.profile_core_gpu(test_function, t_int, device = device)
    torch_perf_result = prof.key_averages().table(sort_by="cuda_time_total", row_limit=-1)
    # print("==============torch_perf_result", torch_perf_result)

    durations = perf_common.get_performance_time(run_iters, torch_perf_result)

    result = result.cpu()
    assert torch.allclose(result, golden)

    info = {
        "dtype": dtype,
        "device": device,
        "length": length,
        "durations(us)": durations,
    }

    result_df = pd.DataFrame([info])
    file_name = f'result_asynchronous_complete_cumsum.csv'

    if not os.path.exists(file_name):
        result_df.to_csv(file_name, index=False)
    else:
        old_df = pd.read_csv(file_name)
        # 将新数据追加到现有数据中
        new_df = pd.concat([old_df, result_df], ignore_index=True)
        new_df.to_csv(file_name, index=False)