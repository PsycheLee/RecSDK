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
from torchrec.distributed import ShardingEnv

from training.torch_rec_v2.dynamic_emb.distributed.planner.planners import DynamicEmbParameterSharding
from training.torch_rec_v2.dynamic_emb.distributed.sharding.rw_sequence_sharding import (
    RwSequenceDynamicEmbeddingSharding,
)
from torchrec.distributed.embedding_sharding import (
    EmbeddingShardingInfo,
    EmbeddingTableConfig,
)


class TestRwSequenceDynamicEmbeddingSharding:
    @staticmethod
    def test_fused_params_none_ok():
        eb_config = EmbeddingTableConfig(
            feature_names=["user_id"],
            num_embeddings=16,
            embedding_dim=8,
        )
        param_sharding = DynamicEmbParameterSharding(
            sharding_type="row_wise",
        )
        emb_sharding_info = EmbeddingShardingInfo(
            embedding_config=eb_config,
            param_sharding=param_sharding,
            param=torch.tensor([1, 2, 3]),
            fused_params=None,
        )
        rw_sequence_dynamic_emb_sharding = RwSequenceDynamicEmbeddingSharding(
            sharding_infos=[emb_sharding_info],
            env=ShardingEnv(world_size=1, rank=0),
        )
        assert rw_sequence_dynamic_emb_sharding is not None
