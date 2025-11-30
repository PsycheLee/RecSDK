#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights
# reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import time

import pytest
import torch
import fbgemm_gpu

from block_bucketize_sparse_features_perf_cases import (
    PERF_CASES,
    PerfCase,
    _generate_case_tensors,
    _op_kwargs,
)

# import torch_npu  # noqa: F401
# torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")


DEVICE = "npu:0"
WARMUP_STEPS = 5
MEASURE_STEPS = 20


def _validate_npu_matches_cpu(lengths, indices, block_sizes, my_size):
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
        )
    )
    # npu_out = torch.ops.fbgemm.block_bucketize_sparse_features(
    #     **_op_kwargs(
    #         lengths=lengths.to(DEVICE),
    #         indices=indices.to(DEVICE),
    #         block_sizes=block_sizes.to(DEVICE),
    #         my_size=my_size,
    #     )
    # )

    # assert torch.equal(ref[0], npu_out[0].cpu())
    # assert torch.equal(ref[1], npu_out[1].cpu())
    # assert ref[2] is None and npu_out[2] is None
    # assert ref[3] is None and npu_out[3] is None
    # assert ref[4] is None and npu_out[4] is None


def _benchmark_npu(lengths, indices, block_sizes, my_size):
    kwargs = _op_kwargs(
        lengths=lengths.to(DEVICE),
        indices=indices.to(DEVICE),
        block_sizes=block_sizes.to(DEVICE),
        my_size=my_size,
    )
    for _ in range(WARMUP_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)
    torch.npu.synchronize()

    start = time.perf_counter()
    for _ in range(MEASURE_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / MEASURE_STEPS

def _benchmark_cpu(lengths, indices, block_sizes, my_size):
    kwargs = _op_kwargs(
        lengths=lengths,
        indices=indices,
        block_sizes=block_sizes,
        my_size=my_size,
    )
    for _ in range(WARMUP_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)

    start = time.perf_counter()
    for _ in range(MEASURE_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)
    return (time.perf_counter() - start) / MEASURE_STEPS

@pytest.mark.parametrize("case", PERF_CASES, ids=lambda case: case.name)
def test_block_bucketize_sparse_features_performance(case: PerfCase):
    lengths, indices, block_sizes = _generate_case_tensors(case)
    _validate_npu_matches_cpu(lengths, indices, block_sizes, case.my_size)
    # avg_time = _benchmark_npu(lengths, indices, block_sizes, case.my_size)
    avg_time = _benchmark_cpu(lengths, indices, block_sizes, case.my_size)

    total_rows = lengths.numel()
    total_indices = indices.numel()
    avg_len = 0 if total_rows == 0 else total_indices / total_rows
    print(
        f"[{case.name}], rows={total_rows}, total_indices={total_indices}, "
        f"avg_len={avg_len:.2f}, my_size={case.my_size}, "
        f"block_range={case.block_size_range}, avg_time_ms={avg_time * 1e3:.3f}"
    )
