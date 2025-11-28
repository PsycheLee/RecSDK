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

import torch
import fbgemm_gpu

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


def test_block_bucketize_basic():
    dtype=torch.int32
    my_size=4
    lengths = torch.tensor([0, 0, 0, 3, 2, 1, 0, 0, 0], dtype=dtype)
    indices = torch.tensor([7, 18, 35, 13, 27, 33], dtype=dtype)
    block_sizes = torch.tensor([10, 10, 10], dtype=dtype)
    ref = torch.ops.fbgemm.block_bucketize_sparse_features(
        **_op_kwargs(
            lengths=lengths,
            indices=indices,
            block_sizes=block_sizes,
            my_size=my_size,
        )
    )
    print(f"new_length:{ref[0]}")
    print(f"new_indices:{ref[1]}")

test_block_bucketize_basic()
