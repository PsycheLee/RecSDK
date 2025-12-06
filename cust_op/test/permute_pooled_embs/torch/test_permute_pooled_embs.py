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
from math import e
from typing import Any


from numpy import dtype, int64


import itertools
import random
import sysconfig

import pytest
import torch
import torch_npu
import fbgemm_gpu
import numpy as np

# 定义用到的卡以及so库的位置
DEVICE = "npu:0"
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

# 定义参数数据类型
POOLED_EMBS_TYPE = [np.float32, np.float16, np.bfloat16]                   # pooled_embs为可选参数
TYPE_LIST = list(itertools.product(POOLED_EMBS_TYPE))

# 定义参数shape
# permute shape为[BASE_T]
# lengths shape为[1 ~ (2T - 1)]
# extra_t用于测试permute和lengths不等长的情况，lengths[BASE_T + extra_T]
T = np.random.randint(2, 500, 5)
B = [128, 1024, 2048, 20480]
SHAPE_LIST = list(itertools.product(T, B))


def get_result(tensors: dict, device: str = 'cpu', is_mxrec: bool = False):
    tensors = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in tensors.items()}

    # 根据device类型进行npu转换
    if device and device.startswith('npu'):
        torch.npu.set_device(device)
        tensors = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}

    if is_mxrec:
        results = torch.ops.mxrec.permute_1D_sparse_data(**tensors)
    else:
        results = torch.ops.fbgemm.permute_1D_sparse_data(**tensors)

    if device and device.startswith('npu'):
        torch_npu.npu.synchronize()
    return [x.cpu() if isinstance(x, torch.Tensor) else x for x in results]


@pytest.mark.parametrize("types", TYPE_LIST)
@pytest.mark.parametrize("shapes", SHAPE_LIST)
@pytest.mark.parametrize("is_mxrec", [True, False])
def test_permute1d_sparse_data(types, shapes, is_mxrec):
    """
    测试正常情况下的permute_pooled_embs算子功能
    Params:
        pooled_embs: (B, sum(embs_dims)) dtype=etype
        offset_dim: (T + 1) dtype=int64
        permute: (T) dtype=int64
        inv_permute: (T) dtype=int64
        inv_offset_dim: (T + 1) dtype=int64
    """
    etype = types
    t, b = shapes

    #pooled_embs = np.random.randint(200, 2000, size=t, dtype=etype)
    embs_dims = np.random.randint(2, 2000, size=t, dtype=np.int64)
    offset_dim_list = [0] + list(itertools.accumulate(embs_dims), dtype=np.int64)
    permute = np.random.choice(t, t).astype(dtype=np.int64)
    inv_permute = [0] * len(permute)
    for i, p in enumerate(permute):
        inv_permute[p] = i
    inv_permute = inv_permute.astype(np.int64)
    inv_embs_dims = [embs_dims[i] for i in permute]
    inv_offset_dim_list = [0] + list(itertools.accumulate(inv_embs_dims), dtype=np.int64)
    pooled_embs = np.arange(0, embs_dims.sum() * b, dtype=etype).reshape(b, -1)


    params = {
        'pooled_embs': pooled_embs,
        'offset_dim_list': offset_dim_list,
        'permute': permute,
        'inv_offset_dim_list': inv_offset_dim_list,
        'inv_permute': inv_permute,
    }

    golden = get_result(params)
    result = get_result(params, DEVICE, is_mxrec)

    for gt, pred in zip(golden, result):
        assert type(gt) is type(pred)
        if isinstance(gt, torch.Tensor) and isinstance(pred, torch.Tensor):
            assert torch.allclose(gt, pred, atol=1e-4)


# @pytest.mark.parametrize("is_mxrec", [True, False])
# def test_small_permuted_dim_large_values_length(is_mxrec):
#     """
#     测试permutedim小,values长度大场景
#     """
#     t = 8

#     permute = np.random.choice(t, t).astype(dtype=np.int32)
#     lengths = np.random.randint(30000, 500000, size=t, dtype=np.int64)
#     total_length = int(lengths.sum())
#     values = np.arange(0, total_length, dtype=np.int32)
#     weights = np.arange(0, total_length, dtype=np.float32)
#     permuted_lengths_sum = lengths[permute].sum()
#     params = {
#         'permute': permute,
#         'lengths': lengths,
#         'values': values,
#         'weights': weights,
#         'permuted_lengths_sum': permuted_lengths_sum
#     }

#     golden = get_result(params)
#     result = get_result(params, DEVICE, is_mxrec)

#     for gt, pred in zip(golden, result):
#         assert type(gt) is type(pred)
#         if isinstance(gt, torch.Tensor) and isinstance(pred, torch.Tensor):
#             assert torch.allclose(gt, pred, atol=1e-4)


# @pytest.mark.parametrize("is_mxrec", [True, False])
# def test_large_permuted_dim_small_values_length(is_mxrec):
#     """
#     测试permutedim大,values长度小场景
#     """
#     t = 872

#     permute = np.random.choice(t, t).astype(dtype=np.int32)
#     lengths = np.random.randint(10, 15000, size=t, dtype=np.int64)
#     total_length = int(lengths.sum())
#     values = np.arange(0, total_length, dtype=np.int32)
#     weights = np.arange(0, total_length, dtype=np.float32)
#     permuted_lengths_sum = lengths[permute].sum()
#     params = {
#         'permute': permute,
#         'lengths': lengths,
#         'values': values,
#         'weights': weights,
#         'permuted_lengths_sum': permuted_lengths_sum
#     }

#     golden = get_result(params)
#     result = get_result(params, DEVICE, is_mxrec)

#     for gt, pred in zip(golden, result):
#         assert type(gt) is type(pred)
#         if isinstance(gt, torch.Tensor) and isinstance(pred, torch.Tensor):
#             assert torch.allclose(gt, pred, atol=1e-4)


# @pytest.mark.parametrize("is_mxrec", [True, False])
# def test_empty_input(is_mxrec):
#     """
#     测试空输入的情况
#     """
#     params = {
#         'permute': np.array([], dtype=np.int32),
#         'lengths': np.array([], dtype=np.int32),
#         'values': np.array([], dtype=np.int32),
#         'weights': None,
#         'permuted_lengths_sum': None
#     }

#     with pytest.raises(RuntimeError):
#         result = get_result(params, DEVICE, is_mxrec)
#         assert result is not None


# @pytest.mark.parametrize("is_mxrec", [True, False])
# def test_invalid_weights_length(is_mxrec):
#     """
#     测试weights长度与values不匹配的情况
#     """
#     t = 5
#     params = {
#         'permute': np.arange(t, dtype=np.int32),
#         'lengths': np.ones(t, dtype=np.int32),
#         'values': np.arange(t, dtype=np.int32),
#         'weights': np.arange(t + 1, dtype=np.float32),  # 长度不匹配
#         'permuted_lengths_sum': None
#     }

#     with pytest.raises(RuntimeError):
#         result = get_result(params, DEVICE, is_mxrec)
#         assert result is not None


# @pytest.mark.parametrize("is_mxrec", [True, False])
# def test_2d_input(is_mxrec):
#     """
#     测试输入为2D的情况
#     """
#     t = 5
#     params = {
#         'permute': np.arange(t, dtype=np.int32).reshape(1, -1),  # 2D permute
#         'lengths': np.ones(t, dtype=np.int32),
#         'values': np.arange(t, dtype=np.int32),
#         'weights': None,
#         'permuted_lengths_sum': None
#     }

#     with pytest.raises(RuntimeError):
#         result = get_result(params, DEVICE, is_mxrec)
#         assert result is not None


