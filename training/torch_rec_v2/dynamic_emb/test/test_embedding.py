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

from typing import Dict, List, Optional
import pytest
import torch
import unittest
from unittest.mock import patch, MagicMock, Mock

from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
)

mock_dynamicemb = MagicMock()
import sys
sys.modules["dynamicemb_extensions"] = mock_dynamicemb
from dynamic_emb.distributed.embedding import (
    ShardedDynamicEmbeddingCollection,
)


class MockEmbeddingCollection:
    """模拟父类构造函数必填参数 `module`"""
    def __init__(self, tables=None):
        self.tables = tables or {}
        self._fused_params = {}

class MockParameterSharding:
    """模拟 `table_name_to_parameter_sharding` 的值类型"""
    def __init__(self, sharding_type="sequence"):
        self.sharding_type = sharding_type

class MockShardingEnv:
    """模拟父类构造函数必填参数 `env`"""
    def __init__(self, rank=0, world_size=1, device: torch.device = torch.device("cpu")):
        self.rank = rank
        self.world_size = world_size
        self.device = device

class MockQuantizedCommCodecs:
    """模拟可选参数 `qcomm_codecs_registry` 的值类型"""
    pass

class MockKeyedJaggedTensor:
    """模拟 KeyedJaggedTensor（适配测试接口）"""
    def __init__(self, keys, lengths, offsets, values, variable_stride=False):
        self._keys = keys
        self._lengths = lengths
        self._offsets = offsets
        self._values = values
        self._variable_stride = variable_stride

    def keys(self):
        return self._keys

    def lengths(self):
        return self._lengths

    def offsets(self):
        return self._offsets

    def values(self):
        return self._values

    def variable_stride_per_key(self):
        return self._variable_stride

    def permute(self, order, order_tensor):
        return self

    def split(self, splits):
        return [self for _ in splits]

class MockEmbeddingCollectionContext:
    """模拟 EmbeddingCollectionContext"""
    def __init__(self):
        self.input_features = []
        self.reverse_indices = []
        self.sharding_contexts = []

class MockInputDist:
    """模拟输入分发器"""
    def __init__(self, unbucketize_permute_tensor=None):
        self.unbucketize_permute_tensor = unbucketize_permute_tensor

    def __call__(self, features):
        return Mock()  # 模拟返回 Awaitable

def create_mock_buffer(shape, dtype=torch.int64, device="cpu"):
    """生成模拟缓冲区张量"""
    return torch.randint(0, 100, shape, dtype=dtype, device=device)

# ------------------------------ 测试类 ------------------------------
class TestShardedDynamicEmbeddingCollection(unittest.TestCase):
    """ShardedDynamicEmbeddingCollection 单元测试类"""

    def setUp(self):
        """测试前置准备：初始化通用依赖"""
        # 设备（自动适配 CPU/GPU）
        self.device = torch.device("cpu")

        # 父类构造函数必填参数
        self.mock_module = MockEmbeddingCollection(tables={"table1": Mock()})
        self.mock_table_sharding = {"table1": MockParameterSharding(sharding_type="sequence")}
        self.mock_sharding_env = MockShardingEnv(rank=0, world_size=1, device=self.device)

        # 分片模拟（用于 _create_lookups 测试）
        self.mock_sharding = Mock(RwSequenceDynamicEmbeddingSharding)
        self.mock_sharding._grouped_embedding_configs = [
            Mock(
                compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL,
                pooling="sum",
                fused_params={}
            ),
            Mock(
                compute_kernel=EmbeddingComputeKernel.DEFAULT,
                pooling=None,
                fused_params={}
            )
        ]
        self.mock_sharding.create_lookup = Mock(return_value=Mock())

    def _create_test_instance(self, **kwargs) -> ShardedDynamicEmbeddingCollection:
        """创建测试用实例（封装构造逻辑，支持自定义参数）"""
        default_kwargs = {
            "module": self.mock_module,
            "table_name_to_parameter_sharding": self.mock_table_sharding,
            "env": self.mock_sharding_env,
            "fused_params": {"use_fused": True},
            "device": self.device,
            "qcomm_codecs_registry": {"mock_codec": MockQuantizedCommCodecs()},
            "use_index_dedup": True,
            "module_fqn": "test.module.ec",
        }
        default_kwargs.update(kwargs)

        ec = ShardedDynamicEmbeddingCollection(** default_kwargs)

        # 补充测试所需属性
        ec._device = self.device
        ec._device_num_sms = 32
        ec._unique_op = Mock()
        ec._sharding_type_to_sharding = {"sequence": self.mock_sharding}
        ec._lookups = []
        ec._feature_splits = [1]
        ec._features_order = None
        ec._has_uninitialized_input_dist = False
        ec._input_dists = [MockInputDist()]

        # 模拟 get_buffer 方法
        ec.get_buffer = Mock(side_effect=lambda name: {
            "_hash_size_offset_tensor_0": create_mock_buffer((2,), device=self.device),
            "_nonfuse_table_feature_offsets_host_0": create_mock_buffer(
                (3,), dtype=torch.uint64, device="cpu"
            ),
            "_nonfuse_table_feature_offsets_device_0": create_mock_buffer(
                (3,), dtype=torch.uint64, device=self.device
            )
        }[name])

        return ec

    # ------------------------------ 构造函数测试 ------------------------------
    def test_constructor_required_params(self):
        """测试：缺少必填参数时抛出 TypeError"""
        # 缺少 env
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                module=self.mock_module,
                table_name_to_parameter_sharding=self.mock_table_sharding
            )

        # 缺少 table_name_to_parameter_sharding
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                module=self.mock_module,
                env=self.mock_sharding_env
            )

        # 缺少 module
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                table_name_to_parameter_sharding=self.mock_table_sharding,
                env=self.mock_sharding_env
            )

    def test_constructor_param_types(self):
        """测试：参数类型错误时抛出 TypeError"""
        # module 类型错误
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                module="not an EmbeddingCollection",
                table_name_to_parameter_sharding=self.mock_table_sharding,
                env=self.mock_sharding_env
            )

        # table_name_to_parameter_sharding 类型错误（非 Dict）
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                module=self.mock_module,
                table_name_to_parameter_sharding="not a Dict",
                env=self.mock_sharding_env
            )

        # env 类型错误
        with self.assertRaises(TypeError):
            ShardedDynamicEmbeddingCollection(
                module=self.mock_module,
                table_name_to_parameter_sharding=self.mock_table_sharding,
                env="not a ShardingEnv"
            )

    def test_create_lookups_no_pooling(self):

        self.mock_sharding._grouped_embedding_configs[0].pooling = None

        ec = self._create_test_instance()
        ec._create_lookups()

        config = self.mock_sharding._grouped_embedding_configs[0]
        self.assertNotIn("use_index_dedup", config.fused_params)

    # ------------------------------ _dedup_indices 测试 ------------------------------
    def test_dedup_indices_dtype_int32(self):
        self._run_dedup_indices_test(indices_dtype=torch.int32, expected_dtype=torch.int32)


    def _run_dedup_indices_test(self, indices_dtype: torch.dtype, expected_dtype: torch.dtype):
        """复用去重测试逻辑"""
        ec = self._create_test_instance()

        # 构造输入 KJT（含重复索引）
        input_kjt = MockKeyedJaggedTensor(
            keys=["feature1"],
            lengths=torch.tensor([3, 2], device=self.device),
            offsets=torch.tensor([0, 3, 5], device=self.device),
            values=torch.tensor([10, 20, 10, 30, 20], dtype=indices_dtype, device=self.device)
        )

        # 模拟 dedup_input_indices 算子输出
        with patch("your_module.dedup_input_indices") as mock_dedup_op:
            def side_effect(*args):
                # 解析参数（按真实 dedup_input_indices 签名顺序）
                (indices_input, offsets, h_table_offset, d_table_offset, table_num, local_batchsize,
                 reverse_idx, h_unique_nums, d_unique_nums, h_unique_offsets, d_unique_offsets,
                 unique_idx_list, new_offsets, new_lengths, device_num_sms, unique_op) = args

                # 模拟 CPU 端去重结果
                h_unique_offsets.copy_(torch.tensor([0, 2, 3], dtype=torch.uint64, device="cpu"))
                h_unique_nums.copy_(torch.tensor([2, 1], dtype=torch.uint64, device="cpu"))

                # 模拟每个 table 的去重索引
                unique_idx_list[0].copy_(torch.tensor([10, 20], dtype=torch.int64, device=self.device))
                unique_idx_list[1].copy_(torch.tensor([30], dtype=torch.int64, device=self.device))

                # 模拟新的 offsets 和 lengths
                new_offsets.copy_(input_kjt.offsets())
                new_lengths.copy_(input_kjt.lengths())

            mock_dedup_op.side_effect = side_effect

            # 执行去重
            ctx = MockEmbeddingCollectionContext()
            result = ec._dedup_indices(ctx, [input_kjt])

        # 验证输出
        self.assertEqual(len(result), 1)
        dedup_kjt = result[0]

        # 验证 dtype 正确
        self.assertEqual(dedup_kjt.values().dtype, expected_dtype)

        # 验证去重后 values 正确
        expected_values = torch.tensor([10, 20, 30], dtype=expected_dtype, device=self.device)
        torch.testing.assert_close(dedup_kjt.values(), expected_values)

        # 验证 offsets 和 lengths 不变
        torch.testing.assert_close(dedup_kjt.offsets(), input_kjt.offsets())
        torch.testing.assert_close(dedup_kjt.lengths(), input_kjt.lengths())

        # 验证上下文存储
        self.assertEqual(len(ctx.input_features), 1)
        self.assertEqual(len(ctx.reverse_indices), 1)


    def test_input_dist_without_dedup(self):
        """测试：禁用 use_index_dedup 时不调用 _dedup_indices"""
        ec = self._create_test_instance(use_index_dedup=False)

        input_kjt = MockKeyedJaggedTensor(
            keys=["feature1"],
            lengths=torch.tensor([2], device=self.device),
            offsets=torch.tensor([0, 2], device=self.device),
            values=torch.tensor([10, 20], dtype=torch.int64, device=self.device)
        )

        with patch.object(ec, "_dedup_indices") as mock_dedup:
            ctx = MockEmbeddingCollectionContext()
            ec.input_dist(ctx, input_kjt)

        mock_dedup.assert_not_called()
