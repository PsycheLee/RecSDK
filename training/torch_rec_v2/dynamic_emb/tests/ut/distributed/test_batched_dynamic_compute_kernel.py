#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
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

import enum
import unittest
from unittest.mock import Mock, patch, MagicMock

import torch
import torch.distributed as dist
from torchrec.distributed.embedding_types import GroupedEmbeddingConfig, ShardedEmbeddingTable
from torchrec.modules.embedding_configs import DataType

mock_dynamicemb = MagicMock()
import sys
sys.modules["dynamic_emb"] = mock_dynamicemb

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbTableOptions,
    DynamicEmbKernel,
)
from dynamic_emb.distributed.batched_dynamicemb_compute_kernel import (
    BatchedDynamicEmbedding,
)


class MockOptimizerType(enum.Enum):
    Adam = "adam"
    Null = "null"

def mock_dist_pg():
    pg = Mock()
    pg.size.return_value = 2
    pg.rank.return_value = 0
    return pg

class MockBatchedDynamicEmbeddingTablesV2:
    """模拟 BatchedDynamicEmbeddingTablesV2 的核心属性结构"""
    def __init__(self, embedding_dtype, _dynamicemb_options):
        self.embedding_dtype = embedding_dtype  # 真实类的属性名
        self._dynamicemb_options = _dynamicemb_options  # 核心属性
        # 补充其他必要属性（根据真实类的结构）
        self.table_names = []
        self.device = None

    # 模拟真实类的必要方法（如果有）
    def flush(self):
        pass

    def reset_c(self):
        pass

class TestBatchedDynamicEmbedding(unittest.TestCase):
    def setUp(self):
        """测试前置准备，创建基础配置"""
        # 模拟 ShardedEmbeddingTable
        self.mock_table1 = Mock(spec=ShardedEmbeddingTable)
        self.mock_table1.name = "table_0"
        self.mock_table1.fused_params = {"dynamicemb_options": DynamicEmbTableOptions()}
        self.mock_table1.global_metadata = Mock()
        self.mock_table1.global_metadata.tensor_properties = Mock()

        self.mock_table2 = Mock(spec=ShardedEmbeddingTable)
        self.mock_table2.name = "table_1"
        self.mock_table2.fused_params = {"dynamicemb_options": DynamicEmbTableOptions()}
        self.mock_table2.global_metadata = Mock()
        self.mock_table2.global_metadata.tensor_properties = Mock()

        # 模拟 GroupedEmbeddingConfig
        self.mock_config = Mock(spec=GroupedEmbeddingConfig)
        self.mock_config.embedding_tables = [self.mock_table1, self.mock_table2]
        self.mock_config.data_type = DataType.FP32

        self.mock_config.fused_params = {
            "optimizer": "sgd",
            "learning_rate": 0.01
        }
        self.mock_config.table_name_to_count = {"table_0": 1, "table_1": 1}

        # 模拟 ProcessGroup
        self.pg = mock_dist_pg()

        # 设备
        self.device = torch.device("cpu")

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.BatchedDynamicEmbeddingTablesV2")  # 替换为实际模块名
    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.DynamicEmbeddingFusedOptimizer")  # mock 优化器
    def test_initialization(self, mock_batched_emb_tables, mock_optimizer):
        """测试 BatchedDynamicEmbedding 初始化逻辑"""
        # 配置 mock 返回值
        mock_emb_module = MagicMock(spec_set=MockBatchedDynamicEmbeddingTablesV2)
        # 强制绑定属性，确保代码中能直接访问
        mock_emb_module.embedding_dtype = torch.float32
        mock_emb_module._dynamicemb_options = self.mock_dynamicemb_options  # 你的动态配置列表
        mock_emb_module._dynamicemb_options.__len__.return_value = len(self.mock_dynamicemb_options)  # 支持 len() 遍历
        mock_emb_module._dynamicemb_options.__iter__.return_value = iter(self.mock_dynamicemb_options)  # 支持遍历

        mock_batched_emb_tables.return_value = mock_emb_module

        # 初始化被测试类
        emb_layer = BatchedDynamicEmbedding(
            config=self.mock_config,
            pg=self.pg,
            device=self.device
        )

        # 验证 BatchedDynamicEmbeddingTablesV2 被正确初始化
        mock_batched_emb_tables.assert_called_once()
        call_kwargs = mock_batched_emb_tables.call_args[1]
        self.assertEqual(len(call_kwargs["table_options"]), 2)  # 两个表的配置
        self.assertEqual(call_kwargs["pooling_mode"].name, "NONE")
        self.assertEqual(call_kwargs["device"], self.device)

        # 验证优化器被初始化
        mock_optimizer.assert_called_once_with(mock_emb_module, 0.01)

        # 验证核心属性存在
        self.assertEqual(emb_layer.emb_module, mock_emb_module)
        self.assertEqual(emb_layer.fused_optimizer, mock_optimizer.return_value)
        self.assertEqual(len(emb_layer._param_per_table), 2)

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.BatchedDynamicEmbeddingTablesV2")
    def test_state_dict(self, mock_batched_emb_tables):
        """测试 state_dict 方法"""
        # 配置 mock
        mock_emb_module = Mock()
        mock_emb_module.embedding_dtype = torch.float32
        mock_batched_emb_tables.return_value = mock_emb_module

        # 初始化
        emb_layer = BatchedDynamicEmbedding(
            config=self.mock_config,
            pg=self.pg,
            device=self.device
        )

        # mock split_embedding_weights 返回值
        mock_weight1 = torch.tensor([[1.0]], device=self.device)
        mock_weight2 = torch.tensor([[2.0]], device=self.device)
        emb_layer.split_embedding_weights = Mock(return_value=[mock_weight1, mock_weight2])
        with patch(
            "torchrec.distributed.types.ShardedTensor._init_from_local_shards_and_global_metadata",
            return_value=MagicMock(name="mocked_sharded_tensor")  # 自定义返回值
        ) as mock_target_method:
            # 调用 state_dict
            state_dict = emb_layer.state_dict()

            # 验证返回的 state_dict 包含正确的键
            self.assertIn("table_0.weight", state_dict)
            self.assertIn("table_1.weight", state_dict)

            # 验证 ShardedTensor 被正确创建（如果 pg 不为 None）
            self.assertTrue(hasattr(state_dict["table_0.weight"], "_local_shards"))

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.BatchedDynamicEmbeddingTablesV2")
    def test_named_parameters(self, mock_batched_emb_tables):
        """测试 named_parameters 方法"""
        # 配置 mock
        mock_emb_module = Mock()
        mock_emb_module.embedding_dtype = torch.float32
        mock_batched_emb_tables.return_value = mock_emb_module

        # 初始化
        emb_layer = BatchedDynamicEmbedding(
            config=self.mock_config,
            pg=self.pg,
            device=self.device
        )

        # 获取命名参数
        named_params = list(emb_layer.named_parameters())

        # 验证参数数量和名称
        self.assertEqual(len(named_params), 2)
        param_names = [name for name, _ in named_params]
        self.assertIn("table_0", param_names[0])
        self.assertIn("table_1", param_names[1])

        # 验证参数类型为 nn.Parameter
        for _, param in named_params:
            self.assertIsInstance(param, nn.Parameter)

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.BatchedDynamicEmbeddingTablesV2")
    def test_flush_and_purge(self, mock_batched_emb_tables):
        """测试 flush 和 purge 方法"""
        # 配置 mock
        mock_emb_module = Mock()
        mock_emb_module.embedding_dtype = torch.float32
        mock_emb_module.flush = Mock()
        mock_emb_module.reset_c = Mock()  # 注意：原代码中 purge 调用的是 reset_c（可能是笔误）
        mock_batched_emb_tables.return_value = mock_emb_module

        # 初始化
        emb_layer = BatchedDynamicEmbedding(
            config=self.mock_config,
            pg=self.pg,
            device=self.device
        )

        # 调用方法并验证
        emb_layer.flush()
        mock_emb_module.flush.assert_called_once()

        emb_layer.purge()
        mock_emb_module.reset_c.assert_called_once()

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.BatchedDynamicEmbeddingTablesV2")
    def test_default_learning_rate(self, mock_batched_emb_tables):
        """测试默认学习率配置"""
        # 修改配置，移除 learning_rate
        self.mock_config.fused_params = {"optimizer": "sgd"}

        # 配置 mock
        mock_emb_module = Mock()
        mock_emb_module.embedding_dtype = torch.float32
        mock_batched_emb_tables.return_value = mock_emb_module

        # 初始化
        emb_layer = BatchedDynamicEmbedding(
            config=self.mock_config,
            pg=self.pg,
            device=self.device
        )

        # 验证默认学习率为 0.01
        self.assertEqual(emb_layer._optim.param_groups[0]["lr"], 0.01)
