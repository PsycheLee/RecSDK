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

from torchrec.types import DataType
from torchrec.modules.embedding_modules import EmbeddingConfig


class TestDynamicEmbeddingShardingPlanner:

    def test_ok(self):
        eb_configs = [
            EmbeddingConfig(
                name="user_id",
                embedding_dim=8,
                num_embeddings=8,
                feature_names=["user_id"],
                data_type=DataType.FP32,
            ),
            EmbeddingConfig(
                name="item_id",
                embedding_dim=16,
                num_embeddings=8,
                feature_names=["item_id"],
                data_type=DataType.FP32,
            ),
        ]
