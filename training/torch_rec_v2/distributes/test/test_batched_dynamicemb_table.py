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


import unittest
from unittest.mock import patch, Mock, MagicMock
import torch
from typing import List, Dict, Any

mock_dynamicemb = MagicMock()
import sys
sys.modules["dynamicemb_extensions"] = mock_dynamicemb

from torch_rec_v2.distributes.batched_dynamicemb_table import (
    BatchedDynamicEmbeddingTablesV2,
)
from torch_rec_v2.distributes.dynamicemb_config import (
    DynamicEmbTableOptions,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    EmbOptimType,
    WeightDecayMode
)

class TestBatchedDynamicEmbeddingTablesV2(unittest.TestCase):
    def setUp(self):
        # 初始化测试环境，替代pytest的fixture
        dynamicemb_options_list: List[Dict[str, Any]] = []
        dynamicemb_options_list.append(
            DynamicEmbTableOptions(
                index_type=torch.int64,
                embedding_dtype=torch.float32,
                optimizer_type=EmbOptimType.ADAM,  # 原代码中是OptimizerType.Adam，根据实际枚举调整
                dim=10,
            )
        )
        feature_table_map = [0]
        self.emb_module = BatchedDynamicEmbeddingTablesV2(
            table_options=dynamicemb_options_list,
            pooling_mode=DynamicEmbPoolingMode.NONE,
            feature_table_map=feature_table_map,
            table_names=["table1"],
            device="cpu",
        )

    def test_create_optimizer(self):
        optimizer_type = EmbOptimType.ADAM
        self.emb_module._create_optimizer(
            optimizer_type,
            stochastic_rounding=False,
            gradient_clipping=False,
            max_gradient=1.0,
            max_norm=0.0,
            learning_rate=0.001,
            eps=1.0e-8,
            initial_accumulator_value=0.0,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.0,
            eta=0.001,
            momentum=0.9,
            weight_decay_mode=WeightDecayMode.L2
        )

        self.assertIsNotNone(self.emb_module._optimizer)
        self.assertEqual(self.emb_module._optimizer_type, EmbOptimType.ADAM)
        self.assertEqual(self.emb_module._optimizer_args.learning_rate, 0.001)

    def test_forward(self):
        self.emb_module._storages = []
        self.emb_module._caches = []
        self.emb_module._dynamicemb_options = [
            DynamicEmbTableOptions(score_strategy=DynamicEmbScoreStrategy.LFU)
        ]
        self.emb_module.set_score({"table1": 0})
        self.emb_module.training = True
        self.emb_module.output_dtype = torch.float32

        mock_tensor = torch.ones(10, dtype=torch.float32)

        # 导入需要mock的类（根据实际模块路径调整）
        from torch_rec_v2.distributes.batched_dynamicemb_function import DynamicEmbeddingFunctionV2

        with patch("torch_rec_v2.distributes.batched_dynamicemb_table.DynamicEmbeddingFunctionV2.apply") as mock_apply:
            mock_apply.return_value = (mock_tensor)
            indices = torch.tensor([1, 2], dtype=torch.int64)
            offsets = torch.tensor([0, 2], dtype=torch.int64)

            result = self.emb_module.forward(indices, offsets)

            self.assertEqual(result.numel(), 10)
            self.assertEqual(result.dtype, torch.float32)
            mock_apply.assert_called_once()

    def test_update_score(self):
        self.emb_module.set_score({"table1": 0})

        # 测试TIMESTAMP策略
        self.emb_module._dynamicemb_options = [
            DynamicEmbTableOptions(score_strategy=DynamicEmbScoreStrategy.TIMESTAMP)
        ]
        mock_timestamp = 200
        with patch("dynamicemb_extensions.device_timestamp", return_value=mock_timestamp):
            self.emb_module._update_score()

        new_scores = self.emb_module.get_score()
        self.assertEqual(new_scores[0], mock_timestamp)

        # 测试STEP策略
        self.emb_module._dynamicemb_options = [
            DynamicEmbTableOptions(score_strategy=DynamicEmbScoreStrategy.STEP)
        ]
        self.emb_module._update_score()
        new_scores = self.emb_module.get_score()
        self.assertEqual(new_scores[0], mock_timestamp + 1)