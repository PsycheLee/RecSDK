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
import dynamic_emb_extensions as de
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

@pytest.fixture
def dynamic_table(table_options: DynamicEmbTableOptions):
    return demb.DynamicEmbTable(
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

def test_create_dynamic_emb_table(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table is not None

def test_get_key_type(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table.get_key_type() == demb.DynamicEmbDataType.Int64

def test_get_value_type(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table.get_value_type() == demb.DynamicEmbDataType.Float32

def test_get_evict_strategy(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table.get_evict_strategy() == demb.EvictStrategy.kLru

def test_get_max_capacity(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table.get_max_capacity() == 2048

def test_get_initializer_args(dynamic_table: demb.DynamicEmbTable):
    assert dynamic_table.get_initializer_args() == demb.InitializerArgs()


@pytest.mark.parametrize("key_type", [
    demb.DynamicEmbDataType.Int64,
    demb.DynamicEmbDataType.UInt64,
    demb.DynamicEmbDataType.Int32,
    demb.DynamicEmbDataType.UInt32,
    demb.DynamicEmbDataType.Size_t
])
def test_different_key_types(key_type):
    """测试不同的key_type组合"""
    # 使用与fixture中相同的完整参数列表
    table = demb.DynamicEmbTable(
        key_type,                               # key_type
        demb.DynamicEmbDataType.Float32,        # value_type
        demb.EvictStrategy.kLru,                # evict_strategy
        64,                                     # dim
        1024,                                   # init_capacity
        2048,                                   # max_capacity
        0,                                      # max_hbm_for_vectors
        128,                                    # max_bucket_size
        0.5,                                    # max_load_factor
        128,                                    # block_size
        1024,                                   # io_block_size
        -1,                                     # device_id
        False,                                  # io_by_cpu
        False,                                  # use_constant_memory
        0,                                      # reserved_key_start_bit
        1,                                      # num_of_buckets_per_alloc
        demb.InitializerArgs(),                 # initializer_args
        demb.SafeCheckMode.IGNORE,              # safe_check_mode
        demb.OptimizerType.Null                 # optimizer_type
    )
    assert table.get_key_type() == key_type

@pytest.mark.parametrize("value_type", [
    demb.DynamicEmbDataType.Float32,
    demb.DynamicEmbDataType.Float16,
    demb.DynamicEmbDataType.BFloat16
])
def test_different_value_types(value_type):
    """测试不同的value_type组合"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        value_type,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    assert table.get_value_type() == value_type

@pytest.mark.parametrize("optimizer_type", [
    demb.OptimizerType.Null,
    demb.OptimizerType.SGD,
    demb.OptimizerType.Adam,
    demb.OptimizerType.AdaGrad,
    demb.OptimizerType.RowWiseAdaGrad
])
def test_different_optimizer_types(optimizer_type):
    """测试不同的优化器类型"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        optimizer_type
    )
    # 验证表创建成功
    assert table is not None

@pytest.mark.parametrize("safe_check_mode", [
    demb.SafeCheckMode.ERROR,
    demb.SafeCheckMode.WARNING,
    demb.SafeCheckMode.IGNORE
])
def test_different_safe_check_modes(safe_check_mode):
    """测试不同的安全检查模式"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        demb.InitializerArgs(),
        safe_check_mode,
        demb.OptimizerType.Null
    )
    # 验证表创建成功
    assert table is not None

def test_invalid_dimension():
    """测试无效维度（错误处理路径）"""
    with pytest.raises(Exception):
        # 创建维度为0的表应该抛出异常
        demb.DynamicEmbTable(
            demb.DynamicEmbDataType.Int64,
            demb.DynamicEmbDataType.Float32,
            demb.EvictStrategy.kLru,
            0,  # 无效维度
            1024,
            2048,
            0,
            128,
            0.5,
            128,
            1024,
            -1,
            False,
            False,
            0,
            1,
            demb.InitializerArgs(),
            demb.SafeCheckMode.IGNORE,
            demb.OptimizerType.Null
        )

@pytest.mark.parametrize("key_type,evict_strategy", [
    (demb.DynamicEmbDataType.Int64, demb.EvictStrategy.kLru),
    (demb.DynamicEmbDataType.Int64, demb.EvictStrategy.kLfu),
    (demb.DynamicEmbDataType.Int64, demb.EvictStrategy.kCustomized),
    (demb.DynamicEmbDataType.UInt64, demb.EvictStrategy.kLru),
    (demb.DynamicEmbDataType.UInt64, demb.EvictStrategy.kLfu),
    (demb.DynamicEmbDataType.UInt64, demb.EvictStrategy.kCustomized)
])
def test_all_template_combinations(key_type, evict_strategy):
    """测试所有在mock_hkv_variable.cpp中实例化的模板组合"""
    table = demb.DynamicEmbTable(
        key_type,
        demb.DynamicEmbDataType.Float32,
        evict_strategy,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    assert table.get_key_type() == key_type
    assert table.get_evict_strategy() == evict_strategy

@pytest.mark.parametrize("init_args", [
    demb.InitializerArgs(),  # 默认参数
    demb.InitializerArgs("normal", 0.0, 0.1, 0.0, 1.0, 0.0),
    demb.InitializerArgs("uniform", 0.0, 1.0, -1.0, 1.0, 0.0),
    demb.InitializerArgs("constant", 0.0, 1.0, 0.0, 1.0, 0.5),
    demb.InitializerArgs("normal", 1.0, 0.5, 0.0, 2.0, 0.0)
])
def test_different_initializer_args(init_args):
    """测试不同的初始化器参数"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        init_args,
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    # 验证初始化器参数正确设置
    table_init_args = table.get_initializer_args()
    assert table_init_args.mode_ == init_args.mode_
    assert table_init_args.mean_ == init_args.mean_
    assert table_init_args.std_dev_ == init_args.std_dev_
    assert table_init_args.lower_ == init_args.lower_
    assert table_init_args.upper_ == init_args.upper_
    assert table_init_args.value_ == init_args.value_

@pytest.mark.parametrize("init_capacity,max_capacity", [
    (1024, 2048),
    (512, 1024),
    (2048, 4096)
])
def test_different_capacities(init_capacity, max_capacity):
    """测试不同的容量设置"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        init_capacity,
        max_capacity,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        False,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    # 验证最大容量正确设置（注意：代码中会转换为2的幂）
    # 这里我们只检查是否创建成功
    assert table is not None

@pytest.mark.parametrize("io_by_cpu", [True, False])
def test_io_by_cpu_options(io_by_cpu):
    """测试不同的IO模式"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        io_by_cpu,
        False,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    assert table is not None

@pytest.mark.parametrize("use_constant_memory", [True, False])
def test_constant_memory_options(use_constant_memory):
    """测试是否使用常量内存"""
    table = demb.DynamicEmbTable(
        demb.DynamicEmbDataType.Int64,
        demb.DynamicEmbDataType.Float32,
        demb.EvictStrategy.kLru,
        64,
        1024,
        2048,
        0,
        128,
        0.5,
        128,
        1024,
        -1,
        False,
        use_constant_memory,
        0,
        1,
        demb.InitializerArgs(),
        demb.SafeCheckMode.IGNORE,
        demb.OptimizerType.Null
    )
    assert table is not None
