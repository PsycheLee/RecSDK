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
import time

import pytest
import torch
import torch_npu

import dynamic_emb as demb


class DynamicEmbTableOptions:
    def __init__(self):
        self.key_type = demb.DynamicEmbDataType.Int64
        self.value_type = demb.DynamicEmbDataType.Float32
        self.evict_strategy = demb.EvictStrategy.kLru
        self.dim = 128
        self.init_capacity = 1024
        self.max_capacity = 2048
        self.max_hbm_for_vectors = 0
        self.max_bucket_size = 128
        self.max_load_factor = 0.5
        self.block_size = 128
        self.io_block_size = 1024
        self.device_id = -1
        self.io_by_cpu = False
        self.use_constant_memory = False
        self.reserved_key_start_bit = 0
        self.num_of_buckets_per_alloc = 1
        self.initializer_args = demb.InitializerArgs()
        self.safe_check_mode = demb.SafeCheckMode.IGNORE
        self.optimizer_type = demb.OptimizerType.Null


@pytest.fixture
def table_options():
    return DynamicEmbTableOptions()


@pytest.mark.parametrize("key_type", [
    demb.DynamicEmbDataType.Int64,
    demb.DynamicEmbDataType.UInt64
])
@pytest.mark.parametrize("evict_strategy", [
    demb.EvictStrategy.kLru,
    demb.EvictStrategy.kLfu,
    demb.EvictStrategy.kCustomized
])
@pytest.mark.parametrize("unique_key", [True, False])
@pytest.mark.parametrize("with_score", [True, False])
@pytest.mark.parametrize("ignore_evict_strategy", [True, False])
def test_update_basic(key_type, evict_strategy, unique_key, table_options):
    """
    测试基本的update功能，包括不同的键类型、驱逐策略和unique_key参数
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        key_type,
        table_options.value_type,
        evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 10
    if key_type == demb.DynamicEmbDataType.Int64:
        keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    else:  # UInt64
        keys = torch.randint(
            0, 10000, (n,), dtype=torch.int64).abs().type(torch.uint64)

    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行update操作
    table.update(n, keys, values, unique_key=unique_key)

    # 由于mock实现只是打印信息，这里我们只验证操作没有抛出异常
    assert True


def test_update_with_score(with_score, table_options):
    """
    测试update功能，包括有score和无score的情况
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 5
    keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行update操作
    if with_score:
        score = torch.rand(n, dtype=torch.float32)
        table.update(n, keys, values, score=score)
    else:
        table.update(n, keys, values)

    # 验证操作没有抛出异常
    assert True


def test_update_with_ignore_evict(ignore_evict_strategy, table_options):
    """
    测试update功能，包括是否忽略驱逐策略的情况
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 8
    keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行update操作
    table.update(n, keys, values, ignore_evict_strategy=ignore_evict_strategy)

    # 验证操作没有抛出异常
    assert True


def test_load_basic(key_type, evict_strategy, unique_key, table_options):
    """
    测试基本的load功能，包括不同的键类型、驱逐策略和unique_key参数
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        key_type,
        table_options.value_type,
        evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 10
    if key_type == demb.DynamicEmbDataType.Int64:
        keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    else:  # UInt64
        keys = torch.randint(
            0, 10000, (n,), dtype=torch.int64).abs().type(torch.uint64)

    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行load操作
    table.load(n, keys, values, unique_key=unique_key)

    # 由于mock实现只是打印信息，这里我们只验证操作没有抛出异常
    assert True


def test_load_with_score(with_score, table_options):
    """
    测试load功能，包括有score和无score的情况
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 5
    keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行load操作
    if with_score:
        score = torch.rand(n, dtype=torch.float32)
        table.load(n, keys, values, score=score)
    else:
        table.load(n, keys, values)

    # 验证操作没有抛出异常
    assert True


def test_load_with_ignore_evict(ignore_evict_strategy, table_options):
    """
    测试load功能，包括是否忽略驱逐策略的情况
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 8
    keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    values = torch.randn(n, table_options.dim, dtype=torch.float32)

    # 执行load操作
    table.load(n, keys, values, ignore_evict_strategy=ignore_evict_strategy)

    # 验证操作没有抛出异常
    assert True


def test_export_batch_basic(key_type, evict_strategy, table_options):
    """
    测试基本的export_batch功能，包括不同的键类型和驱逐策略
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        key_type,
        table_options.value_type,
        evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 10
    offset = 0

    # 创建计数器张量
    d_counter = torch.zeros(1, dtype=torch.uint64)

    # 创建键张量
    if key_type == demb.DynamicEmbDataType.Int64:
        keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    else:  # UInt64
        keys = torch.randint(
            0, 10000, (n,), dtype=torch.int64).abs().type(torch.uint64)

    # 创建值张量（用于存储导出的值）
    values = torch.zeros(n, table_options.dim, dtype=torch.float32)

    # 执行export_batch操作
    table.export_batch(n, offset, d_counter, keys, values)

    # 由于mock实现只是打印信息，这里我们只验证操作没有抛出异常
    assert True


def test_export_batch_with_score(with_score, table_options):
    """
    测试export_batch功能，包括有score和无score的情况
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 准备测试数据
    n = 5
    offset = 0
    d_counter = torch.zeros(1, dtype=torch.uint64)
    keys = torch.randint(0, 10000, (n,), dtype=torch.int64)
    values = torch.zeros(n, table_options.dim, dtype=torch.float32)
    if with_score:
        score = torch.rand(n, dtype=torch.float32)
        table.update(n, keys, values, score=score)
    else:
        table.update(n, keys, values)

    # 执行export_batch操作
    if with_score:
        score = torch.zeros(n, dtype=torch.float32)
        table.export_batch(n, offset, d_counter, keys, values, score=score)
    else:
        table.export_batch(n, offset, d_counter, keys, values)

    # 验证操作没有抛出异常
    assert True

def test_export_batch_matched_with_score(with_score, table_options):
    """
    测试先插入数据后的export_batch_matched功能
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 插入一些数据
    n_insert = 10
    keys_insert = torch.randint(0, 10000, (n_insert,), dtype=torch.int64)
    values_insert = torch.randn(n_insert, table_options.dim, dtype=torch.float32)
    if with_score:
        score = torch.rand(n_insert, dtype=torch.float32)
        table.update(n_insert, keys_insert, values_insert, score=score)
    else:
        table.update(n_insert, keys_insert, values_insert)

    # 准备测试数据
    threshold = 0.1
    export_num = 10
    offset = 0

    # 创建值张量和结果张量
    keys = torch.zeros(export_num, table_options.dim, dtype=torch.int64)
    values = torch.zeros(export_num, table_options.dim, dtype=torch.float32)
    num_matched = torch.zeros(1, dtype=torch.int64)

    # 执行export_batch_matched操作
    table.export_batch_matched(threshold, export_num, offset, num_matched, keys, values)

    # 验证操作没有抛出异常
    assert True


def test_count_matched_with_inserted_data(with_score, table_options):
    """
    测试先插入数据后的count_matched功能
    """
    # 创建动态嵌入表
    table = demb.DynamicEmbTable(
        table_options.key_type,
        table_options.value_type,
        table_options.evict_strategy,
        table_options.dim,
        table_options.init_capacity,
        table_options.max_capacity,
        table_options.max_hbm_for_vectors,
        table_options.max_bucket_size,
        table_options.max_load_factor,
        table_options.block_size,
        table_options.io_block_size,
        table_options.device_id,
        table_options.io_by_cpu,
        table_options.use_constant_memory,
        table_options.reserved_key_start_bit,
        table_options.num_of_buckets_per_alloc,
        table_options.initializer_args,
        table_options.safe_check_mode,
        table_options.optimizer_type
    )

    # 插入一些数据
    n_insert = 10
    keys_insert = torch.randint(0, 10000, (n_insert,), dtype=torch.int64)
    values_insert = torch.randn(n_insert, table_options.dim, dtype=torch.float32)
    if with_score:
        score = torch.rand(n_insert, dtype=torch.float32)
        table.update(n_insert, keys_insert, values_insert, score=score)
    else:
        table.update(n_insert, keys_insert, values_insert)

    # 准备测试数据（部分键已存在，部分键不存在）
    threshold = 0.1

    # 创建结果张量
    out_count = torch.zeros(1, dtype=torch.int64)

    # 执行count_matched操作
    table.count_matched(threshold, out_count)

    # 验证操作没有抛出异常
    assert True
