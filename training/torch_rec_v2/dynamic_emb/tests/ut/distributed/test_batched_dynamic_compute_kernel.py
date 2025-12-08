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

import unittest
from unittest.mock import Mock, patch, MagicMock

import torch
import torch.distributed as dist
from torchrec.distributed.embedding_types import GroupedEmbeddingConfig, ShardedEmbeddingTable
from torchrec.modules.embedding_configs import DataType

mock_dynamicemb = MagicMock()
import sys
sys.modules["dynamic_emb"] = mock_dynamicemb

from dynamic_emb.distributed.dynamicemb_config import DynamicEmbTableOptions
from dynamic_emb.distributed.batched_dynamicemb_compute_kernel import (
    BatchedDynamicEmbedding,
)


class MockOptimizerType(Enum):
    Adam = "adam"
    Null = "null"

def init_distributed():
    if not dist.is_available():
        return None
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method="tcp://127.0.0.1:29500",
            rank=0,
            world_size=1
        )
    return dist.group.WORLD

class TestBatchedDynamicEmbedding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pg = init_distributed()
        cls.device = torch.device("cpu")  # CPU环境测试

    @classmethod
    def tearDownClass(cls):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _create_test_config(self) -> GroupedEmbeddingConfig:
        # 1. 定义嵌入表配置
        sharded_emb_tables = [
            ShardedEmbeddingTable(
                name="table_0",
                embedding_dim=16,
                num_embeddings=1024,
                global_metadata=None,
                is_weighted=False,
            ),
            ShardedEmbeddingTable(
                name="table_1",
                embedding_dim=32,
                num_embeddings=2048,
                global_metadata=None,
                is_weighted=False,
            )
        ]

        # 2. 定义融合参数（包含动态嵌入和优化器配置）
        fused_params = {
            "learning_rate": 0.01,
            "optimizer": MockOptimizerType.Adam,
            "output_dtype": torch.float32,
            "dynamicemb_options": [
                DynamicEmbTableOptions(
                    index_type="int64",
                    embedding_dtype=torch.float32,
                    training=True,
                    max_capacity=1024,
                    init_capacity=512,
                    num_aligned_embedding_per_rank=1024,
                    local_hbm_for_values=1024 * 16 * 4,  # 16维*4字节/浮点数
                ),
                DynamicEmbTableOptions(
                    index_type="int64",
                    embedding_dtype=torch.float32,
                    training=True,
                    max_capacity=2048,
                    init_capacity=1024,
                    num_aligned_embedding_per_rank=2048,
                    local_hbm_for_values=2048 * 32 * 4,
                )
            ]
        }

        config = GroupedEmbeddingConfig(
            embedding_tables=sharded_emb_tables,
            data_type=DataType.FP32,
            fused_params=fused_params,
            feature_table_map={0: 0, 1: 1},  # feature_idx -> table_idx映射
        )
        return config

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.OptimizerType", MockOptimizerType)
    def test_init(self):
        config = self._create_test_config()
        emb_module = BatchedDynamicEmbedding(
            config=config,
            pg=self.pg,
            device=self.device
        )

        self.assertEqual(len(emb_module.emb_module.table_options), 2)  # 2个嵌入表
        self.assertEqual(emb_module.emb_module.table_names, ["table_0", "table_1"])
        self.assertEqual(emb_module.fused_optimizer.param_groups[0]["lr"], 0.01)  # 学习率正确
        self.assertEqual(len(emb_module._param_per_table), 2)  # 参数映射正确

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.OptimizerType", MockOptimizerType)
    def test_state_dict(self):
        config = self._create_test_config()
        emb_module = BatchedDynamicEmbedding(
            config=config,
            pg=self.pg,
            device=self.device
        )

        state_dict = emb_module.state_dict()

        self.assertIn("table_0.weight", state_dict)
        self.assertIn("table_1.weight", state_dict)

        if self.pg is not None:
            self.assertTrue(isinstance(state_dict["table_0.weight"], torchrec.distributed.types.ShardedTensor))
            self.assertEqual(state_dict["table_0.weight"].metadata.size, torch.Size([1, 1]))  # 单rank

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.OptimizerType", MockOptimizerType)
    def test_optimizer_step(self):
        config = self._create_test_config()
        emb_module = BatchedDynamicEmbedding(
            config=config,
            pg=self.pg,
            device=self.device
        )
        optim = emb_module.fused_optimizer
        try:
            optim.zero_grad()
            optim.step()
        except Exception as e:
            self.fail(f"Optimizer step/zero_grad failed: {e}")

    @patch("dynamic_emb.distributed.batched_dynamicemb_compute_kernel.OptimizerType", MockOptimizerType)
    def test_named_parameters(self):
        config = self._create_test_config()
        emb_module = BatchedDynamicEmbedding(
            config=config,
            pg=self.pg,
            device=self.device
        )
        params = list(emb_module.named_parameters())
        param_names = [name for name, _ in params]
        self.assertEqual(len(params), 2)
        self.assertIn("table_0", param_names[0])
        self.assertIn("table_1", param_names[1])
        self.assertTrue(isinstance(params[0][1], nn.Parameter))
