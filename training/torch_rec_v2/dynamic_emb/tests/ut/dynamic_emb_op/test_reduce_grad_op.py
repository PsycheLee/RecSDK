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
import pytest
import torch
import dynamic_emb_extensions
import random
import logging

# 计算预期值
def reduce_grads(keys, grads):
    # 1.sort
    indices = torch.argsort(keys)
    keys_cpu = keys[indices]
    grads_cpu = grads[indices]

    # 2.unqiue
    exp_keys, inv, cnts = torch.unique(keys_cpu, sorted=True, return_inverse=True, return_counts=True)

    # 3.reduce
    input = torch.zeros(exp_keys.size(0), grads_cpu.size(1))
    exp_grads = input.scatter_reduce(0, inv.unsqueeze(1).expand_as(grads_cpu), grads_cpu, reduce='sum')

    return exp_keys, exp_grads

def test_reduce_grads_case1(length, seg):
    torch.npu.set_device(0)

    k2v = {1:[1.0, 1.1, 1.2], 2:[2.0, 2.2, 2.3], 3:[3.3, 3.4, 3.5]}
    valid_keys = [1, 2, 3]

    ks = [1, 2, 2, 3, 3, 3]
    vs = [k2v[i] for i in ks]

    keys = torch.tensor(ks, dtype=torch.int64)
    grads = torch.tensor(vs, dtype=torch.float32)

    segs = [0]
    chunks = torch.chunk(keys, chunks=2)
    for chunk in chunks:
        segs.append(segs[-1] + chunk.size(0))
    segments = torch.tensor(segs, dtype=torch.int64)

    logging.debug(f'org keys:\n{keys}')
    logging.debug(f'org grads:\n{grads}')
    logging.debug(f'org segs:\n{segments}')

    keys_npu = keys.to('npu:0')
    grads_npu = grads.to('npu:0')
    segs_npu = segments.to('npu:0')

    uk, ug = dynamic_emb_extensions.reduce_grads(keys_npu, grads_npu, segs_npu)

    # 分段校验
    unique_beg = 0
    unique_end = 0
    for i in range(segments.size(0) - 1):
        beg = segments[i]
        end = segments[i + 1]

        exp_keys, exp_grads = reduce_grads(keys[beg:end], grads[beg:end])
        logging.debug(f'seg {i}, expect keys:\n{exp_keys}')
        logging.debug(f'seg {i}, expect grads:\n{exp_grads}')

        unique_end = unique_beg + exp_keys.size(0)
        uk_cpu = uk.cpu()[unique_beg:unique_end]
        ug_cpu = ug.cpu()[unique_beg:unique_end]
        unique_beg = unique_end

        indices = torch.argsort(uk_cpu)

        sorted_key = uk_cpu[indices]
        sorted_grad = ug_cpu[indices]
        logging.debug(f'ret keys:\n{sorted_key}')
        logging.debug(f'ret grads:\n{sorted_grad}')

        assert torch.equal(sorted_key, exp_keys)
        assert torch.allclose(sorted_grads, exp_grads)

# 随机值
@pytest.mark.paramtrize('length', [10, 100, 1000])
@pytest.mark.paramtrize('seg', [5, 10, 15])
def test_reduce_grads_case2(length, seg):
    torch.npu.set_device(0)

    k2v = {1:[1.0, 1.1, 1.2], 2:[2.0, 2.2, 2.3], 3:[3.3, 3.4, 3.5]}
    valid_keys = [1, 2, 3]

    ks = [random.choice(valid_keys) for i in range(length)]
    vs = [k2v[i] for i in ks]

    keys = torch.tensor(ks, dtype=torch.int64)
    grads = torch.tensor(vs, dtype=torch.float32)

    segs = [0]
    chunks = torch.chunk(keys, chunks=seg)
    for chunk in chunks:
        segs.append(segs[-1] + chunk.size(0))
    segments = torch.tensor(segs, dtype=torch.int64)

    # 生成随机索引
    perm = torch.randperm(keys.size(0))
    keys = keys[perm]
    grads = grads[perm]

    logging.debug(f'org keys:\n{keys}')
    logging.debug(f'org grads:\n{grads}')
    logging.debug(f'org segs:\n{segments}')

    keys_npu = keys.to('npu:0')
    grads_npu = grads.to('npu:0')
    segs_npu = segments.to('npu:0')

    uk, ug = dynamic_emb_extensions.reduce_grads(keys_npu, grads_npu, segs_npu)

    # 分段校验
    unique_beg = 0
    unique_end = 0
    for i in range(segments.size(0) - 1):
        beg = segments[i]
        end = segments[i + 1]

        exp_keys, exp_grads = reduce_grads(keys[beg:end], grads[beg:end])
        logging.debug(f'seg {i}, expect keys:\n{exp_keys}')
        logging.debug(f'seg {i}, expect grads:\n{exp_grads}')

        unique_end = unique_beg + exp_keys.size(0)
        uk_cpu = uk.cpu()[unique_beg:unique_end]
        ug_cpu = ug.cpu()[unique_beg:unique_end]
        unique_beg = unique_end

        indices = torch.argsort(uk_cpu)

        sorted_key = uk_cpu[indices]
        sorted_grad = ug_cpu[indices]
        logging.debug(f'ret keys:\n{sorted_key}')
        logging.debug(f'ret grads:\n{sorted_grad}')

        assert torch.equal(sorted_key, exp_keys)
        assert torch.allclose(sorted_grads, exp_grads)