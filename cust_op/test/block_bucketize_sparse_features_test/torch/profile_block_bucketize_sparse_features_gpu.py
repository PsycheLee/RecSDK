#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies
# Licensed under the Apache License, Version 2.0.

import pytest
import torch

from block_bucketize_sparse_features_perf_cases import (
    PERF_CASES,
    _generate_case_tensors,
    _op_kwargs,
)

WARMUP_STEPS = 5
MEASURE_STEPS = 20
DEFAULT_DEVICE = "cuda:0"

try:
    import torch.cuda.nvtx as nvtx
except ImportError:  # pragma: no cover
    nvtx = None


def _run_case_on_gpu(case, device):
    lengths, indices, block_sizes = _generate_case_tensors(case)
    kwargs = _op_kwargs(
        lengths=lengths.to(device, non_blocking=True),
        indices=indices.to(device, non_blocking=True),
        block_sizes=block_sizes.to(device, non_blocking=True),
        my_size=case.my_size,
    )
    if nvtx:
        nvtx.range_push(f"case::{case.name}")

    for _ in range(WARMUP_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)
    torch.cuda.synchronize(device)

    for _ in range(MEASURE_STEPS):
        torch.ops.fbgemm.block_bucketize_sparse_features(**kwargs)
    torch.cuda.synchronize(device)

    if nvtx:
        nvtx.range_pop()


@pytest.mark.cuda
def test_block_bucketize_sparse_features_gpu_perf():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available.")

    device = torch.device(DEFAULT_DEVICE)
    for case in PERF_CASES:
        _run_case_on_gpu(case, device)

# 生成时间线报告
# nsys profile --trace=cuda,nvtx -o block_bucketize_gpu pytest profile_block_bucketize_sparse_features_gpu.py -k gpu_perf

# 从报告导出 CSV（包含 kernel 耗时汇总）
# nsys stats --report cudaapisum,conckernsum --format csv -o block_bucketize_gpu_stats block_bucketize_gpu.qdrep
# 或者
# nsys export --type csv --output block_bucketize_gpu_csv block_bucketize_gpu.qdrep