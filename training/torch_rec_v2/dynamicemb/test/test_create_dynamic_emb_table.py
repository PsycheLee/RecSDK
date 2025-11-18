#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
import dynamicemb_extensions as de

class DynamicEmbTableOptions:
    def __init__(self):
        self.key_type = de.DynamicEmbDataType.Int64
        self.value_type = de.DynamicEmbDataType.Float32
        self.evict_strategy = de.EvictStrategy.kLru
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
        self.initializer_args = de.InitializerArgs()
        self.safe_check_mode = de.SafeCheckMode.IGNORE
        self.optimizer_type = de.OptimizerType.Null

@pytest.fixture
def table_options():
    return DynamicEmbTableOptions()

@pytest.fixture
def dynamic_table(table_options: DynamicEmbTableOptions):
    return de.DynamicEmbTable(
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

def test_create_dynamic_emb_table(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table is not None

def test_get_key_type(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table.get_key_type() == de.DynamicEmbDataType.Int64

def test_get_value_type(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table.get_value_type() == de.DynamicEmbDataType.Float32

def test_get_evict_strategy(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table.get_evict_strategy() == de.EvictStrategy.kLru

def test_get_max_capacity(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table.get_max_capacity() == 2048

def test_get_initializer_args(dynamic_table: de.DynamicEmbTable):
    assert dynamic_table.get_initializer_args() == de.InitializerArgs()
