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
import sysconfig

import pytest
import torch
import torch_npu  # noqa: F401

torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

DEVICE = "npu:0"


def _op_kwargs(**kwargs):
    args = dict(
        bucketize_pos=False,
        sequence=False,
        weights=None,
        batch_size_per_feature=None,
        max_B=-1,
        block_bucketize_pos=None,
        keep_orig_idx=False,
        total_num_blocks=None,
    )
    args.update(kwargs)
    return args


def _run_single_case(lengths, indices, block_sizes, my_size):
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
        )
    )

    npu_res = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths.to(DEVICE),
            indices=indices.to(DEVICE),
            block_sizes=block_sizes.to(DEVICE),
            my_size=my_size,
        )
    )

    assert torch.equal(ref[0], npu_res[0].cpu())
    assert torch.equal(ref[1], npu_res[1].cpu())
    assert ref[2] is None and npu_res[2] is None
    assert ref[3] is None and npu_res[3] is None
    assert ref[4] is None and npu_res[4] is None


def _run_sequence_case(lengths, indices, block_sizes, my_size):
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
            sequence=True,
        )
    )

    npu_res = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths.to(DEVICE),
            indices=indices.to(DEVICE),
            block_sizes=block_sizes.to(DEVICE),
            my_size=my_size,
            sequence=True,
        )
    )

    assert torch.equal(ref[0], npu_res[0].cpu())
    assert torch.equal(ref[1], npu_res[1].cpu())
    assert ref[2] is None and npu_res[2] is None
    assert ref[3] is None and npu_res[3] is None
    assert ref[4] is not None and npu_res[4] is not None
    assert torch.equal(ref[4], npu_res[4].cpu())


def _run_weights_case(lengths, indices, block_sizes, my_size, weight_dtype):
    weights = torch.linspace(0.0, 1.0, indices.numel(), dtype=weight_dtype)
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
            weights=weights,
        )
    )

    npu_res = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths.to(DEVICE),
            indices=indices.to(DEVICE),
            block_sizes=block_sizes.to(DEVICE),
            my_size=my_size,
            weights=weights.to(DEVICE),
        )
    )

    assert torch.equal(ref[0], npu_res[0].cpu())
    assert torch.equal(ref[1], npu_res[1].cpu())
    assert ref[2] is not None and npu_res[2] is not None
    assert torch.allclose(ref[2], npu_res[2].cpu())


def _run_bucketize_pos_case(lengths, indices, block_sizes, my_size):
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
            bucketize_pos=True,
        )
    )

    npu_res = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths.to(DEVICE),
            indices=indices.to(DEVICE),
            block_sizes=block_sizes.to(DEVICE),
            my_size=my_size,
            bucketize_pos=True,
        )
    )

    assert torch.equal(ref[0], npu_res[0].cpu())
    assert torch.equal(ref[1], npu_res[1].cpu())
    assert ref[3] is not None and npu_res[3] is not None
    assert torch.equal(ref[3], npu_res[3].cpu())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_block_bucketize_basic(dtype):
    lengths = torch.tensor([0, 3, 2, 0, 1, 5], dtype=dtype)
    indices = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0], dtype=dtype)
    block_sizes = torch.tensor([3, 4, 5], dtype=dtype)
    _run_single_case(lengths, indices, block_sizes, my_size=3)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_block_bucketize_large_indices(dtype):
    lengths = torch.tensor([0, 3, 2, 0, 1, 5], dtype=dtype)
    indices = torch.tensor([1, 2, 3, 100061827127359, 5, 6, 7, -8, 100058153792324, 10, 0], dtype=dtype)
    block_sizes = torch.tensor([3, 4, 5], dtype=dtype)
    _run_single_case(lengths, indices, block_sizes, my_size=3)


def test_block_bucketize_zero_block_size():
    dtype = torch.int64
    lengths = torch.tensor([3, 1], dtype=dtype)
    indices = torch.tensor([0, 1, 8, 3], dtype=dtype)
    block_sizes = torch.tensor([0, 0], dtype=dtype)
    _run_single_case(lengths, indices, block_sizes, my_size=4)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_block_bucketize_sequence_basic(dtype):
    lengths = torch.tensor([2, 1, 0, 3], dtype=dtype)
    indices = torch.tensor([3, 4, 1, 2, 5, 6], dtype=dtype)
    block_sizes = torch.tensor([5, 5], dtype=dtype)
    _run_sequence_case(lengths, indices, block_sizes, my_size=2)


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float16])
def test_block_bucketize_with_weights(weight_dtype):
    dtype = torch.int32
    lengths = torch.tensor([1, 2, 1, 0], dtype=dtype)
    indices = torch.tensor([0, 1, 2, 3], dtype=dtype)
    block_sizes = torch.tensor([2, 2], dtype=dtype)
    _run_weights_case(lengths, indices, block_sizes, my_size=2, weight_dtype=weight_dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_block_bucketize_bucketize_pos(dtype):
    lengths = torch.tensor([2, 0, 1, 1], dtype=dtype)
    indices = torch.tensor([4, 3, 2, 5], dtype=dtype)
    block_sizes = torch.tensor([4, 4], dtype=dtype)
    _run_bucketize_pos_case(lengths, indices, block_sizes, my_size=2)
