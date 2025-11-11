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

import torch
import unittest
from unittest.mock import Mock, MagicMock
import dynamicemb_extensions

from torch_rec_v2.distributes.key_value_table import KeyValueTableFunction


class TestKeyValueTableFunction(unittest.TestCase):
    def setUp(self):
        # 创建存储模拟对象
        self.mock_storage = Mock()
        self.mock_storage.embedding_dim = MagicMock(return_value=64)
        self.mock_storage.embedding_dtype = MagicMock(return_value=torch.float32)
        self.mock_storage.value_dim = MagicMock(return_value=64)
        self.mock_storage.enable_update = MagicMock(return_value=False)

        self.mock_storage.find_embeddings = MagicMock(return_value=(
            torch.tensor(0),
            torch.empty((0,), dtype=torch.long),
            torch.empty((0,), dtype=torch.long)
        ))

        def find_side_effect(keys, values, founds):
            founds[:] = torch.rand(keys.numel()) < 0.6
            founds[:5] = True
            founds[5:keys.numel()] = False
            missing_keys = keys[~founds]
            return (torch.sum(founds), missing_keys, founds)

        self.mock_storage.find = MagicMock(side_effect=find_side_effect)
        self.mock_storage.insert = MagicMock()
        self.mock_storage.update = MagicMock()
        self.mock_storage.init_optimizer_state = MagicMock(return_value=torch.randn(1, 64))

        # 创建优化器模拟对象
        self.mock_optimizer = Mock()
        self.mock_optimizer.fused_update = MagicMock()

    def test_lookup_with_no_keys(self):
        unique_keys = torch.empty((0,), dtype=torch.long)
        unique_embs = torch.empty((0, 64))

        KeyValueTableFunction.lookup(
            storage=self.mock_storage,
            unique_keys=unique_keys,
            unique_embs=unique_embs,
            initializer=Mock(),
            training=True
        )

        self.mock_storage.find_embeddings.assert_not_called()

    def test_lookup_with_all_existing_keys(self):
        batch_size = 10
        unique_keys = torch.randint(0, 100, (batch_size,), dtype=torch.long)
        unique_embs = torch.randn(batch_size, 64)

        initializer = Mock()
        KeyValueTableFunction.lookup(
            storage=self.mock_storage,
            unique_keys=unique_keys,
            unique_embs=unique_embs,
            initializer=initializer,
            training=True
        )

        initializer.assert_not_called()
        self.mock_storage.insert.assert_not_called()

    def test_update_with_storage_disabled(self):
        batch_size = 10
        unique_keys = torch.randint(0, 100, (batch_size,), dtype=torch.long)
        unique_grads = torch.randn(batch_size, 64)

        KeyValueTableFunction.update(
            storage=self.mock_storage,
            unique_keys=unique_keys,
            unique_grads=unique_grads,
            optimizer=self.mock_optimizer
        )

        self.mock_optimizer.fused_update.assert_called_once()
        self.mock_storage.insert.assert_called_once()

        inserted_keys, inserted_values = self.mock_storage.insert.call_args[0]
        self.assertEqual(len(inserted_keys), 5)

    def test_update_with_storage_enabled(self):
        self.mock_storage.enable_update.return_value = True
        unique_keys = torch.randint(0, 100, (5,), dtype=torch.long)
        unique_grads = torch.randn(5, 64)

        KeyValueTableFunction.update(
            storage=self.mock_storage,
            unique_keys=unique_keys,
            unique_grads=unique_grads,
            optimizer=self.mock_optimizer
        )

        self.mock_storage.update.assert_called_once_with(
            unique_keys, unique_grads, return_missing=False
        )