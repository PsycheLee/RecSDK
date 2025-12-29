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
from unittest.mock import MagicMock

import pytest
import torch
from dynamic_emb.distributed.sharding.rw_sharding import DynamicEmbRwSparseFeaturesDist
from torchrec import DataType, PoolingType
from torchrec.distributed import ParameterSharding
from torchrec.distributed.embedding_sharding import EmbeddingShardingInfo
from torchrec.distributed.embedding_types import GroupedEmbeddingConfig, EmbeddingComputeKernel, ShardedEmbeddingTable

from dynamic_emb.distributed.batched_dynamicemb_compute_kernel import BatchedDynamicEmbedding
from dynamic_emb.distributed.sharding.rw_sequence_sharding import (
    GroupedEmbeddingsLookup,
    RwSequenceDynamicEmbeddingSharding,
)
from torchrec.distributed.types import ShardingType, ShardingEnv
from torchrec.modules.embedding_configs import EmbeddingTableConfig


class TestGroupedEmbeddingsLookup(unittest.TestCase):
    def test_create_embedding_kernel(self):
        pg = MagicMock()
        pg.size.return_value = 1
        embedding_table = ShardedEmbeddingTable(
            num_embeddings=8,
            embedding_dim=16,
            name="user_table",
            data_type=DataType.FP32,
            pooling=PoolingType.NONE,
            compute_kernel=EmbeddingComputeKernel.CUSTOMIZED_KERNEL,
        )
        config = GroupedEmbeddingConfig(
            data_type=embedding_table.data_type,
            pooling=embedding_table.pooling,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=embedding_table.compute_kernel,
            embedding_tables=[embedding_table],
            fused_params={},
        )
        device = torch.device("cpu")

        grouped_embeddings_lookup = GroupedEmbeddingsLookup(
            grouped_configs=[config],
            pg=pg,
            device=device,
        )
        embedding_kernel = grouped_embeddings_lookup._emb_modules[0]
        assert isinstance(embedding_kernel, BatchedDynamicEmbedding)

    def test_create_embedding_kernel_err(self):
        pg = MagicMock()
        pg.size.return_value = 1
        embedding_table = ShardedEmbeddingTable(
            num_embeddings=8,
            embedding_dim=16,
            name="user_table",
            data_type=DataType.FP32,
            pooling=PoolingType.NONE,
            compute_kernel="xxx",
        )
        config = GroupedEmbeddingConfig(
            data_type=embedding_table.data_type,
            pooling=embedding_table.pooling,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=embedding_table.compute_kernel,
            embedding_tables=[embedding_table],
            fused_params={},
        )
        device = torch.device("cpu")

        with pytest.raises(ValueError):
            GroupedEmbeddingsLookup(
                grouped_configs=[config],
                pg=pg,
                device=device,
            )


class TestRwSequenceDynamicEmbeddingSharding:
    @staticmethod
    def test_init():
        sharding_info = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={},
        )
        env = ShardingEnv(
            world_size=2,
            rank=0,
        )
        device = torch.device("cpu")

        rw_seq_dynamic_emb_sharding = RwSequenceDynamicEmbeddingSharding(
            sharding_infos=[sharding_info],
            env=env,
            device=device,
        )
        assert rw_seq_dynamic_emb_sharding._dist_type_per_feature["item_ids"] == "continuous"

    @staticmethod
    def test_dist_type_is_roundrobin():
        sharding_info = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={"dist_type": "roundrobin"},
        )
        env = ShardingEnv(
            world_size=2,
            rank=0,
        )
        device = torch.device("cpu")

        rw_seq_dynamic_emb_sharding = RwSequenceDynamicEmbeddingSharding(
            sharding_infos=[sharding_info],
            env=env,
            device=device,
        )
        assert rw_seq_dynamic_emb_sharding._dist_type_per_feature["item_ids"] == "roundrobin"

    @staticmethod
    def test_dist_type_must_be_same():
        sharding_info1 = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={"dist_type": "roundrobin"},
        )
        sharding_info2 = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={"dist_type": "continuous"},
        )
        env = ShardingEnv(
            world_size=2,
            rank=0,
        )
        device = torch.device("cpu")

        with pytest.raises(ValueError):
            RwSequenceDynamicEmbeddingSharding(
                sharding_infos=[sharding_info1, sharding_info2],
                env=env,
                device=device,
            )

    @staticmethod
    def test_create_input_dist():
        sharding_info = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={"dist_type": "roundrobin"},
        )
        env = ShardingEnv(
            world_size=2,
            rank=0,
        )
        device = torch.device("cpu")

        rw_seq_dynamic_emb_sharding = RwSequenceDynamicEmbeddingSharding(
            sharding_infos=[sharding_info],
            env=env,
            device=device,
        )
        input_dist = rw_seq_dynamic_emb_sharding.create_input_dist(device=device)
        assert isinstance(input_dist, DynamicEmbRwSparseFeaturesDist)

    @staticmethod
    def test_create_lookup():
        sharding_info = EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                num_embeddings=8,
                embedding_dim=16,
                name="item_table",
                feature_names=["item_ids"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=ShardingType.ROW_WISE.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            ),
            param=torch.empty(size=(1, 8)),
            fused_params={"dist_type": "roundrobin"},
        )
        env = ShardingEnv(
            world_size=2,
            rank=0,
        )
        device = torch.device("cpu")

        rw_seq_dynamic_emb_sharding = RwSequenceDynamicEmbeddingSharding(
            sharding_infos=[sharding_info],
            env=env,
            device=device,
        )
        lookup = rw_seq_dynamic_emb_sharding.create_lookup(
            device=device,
            fused_params={"dist_type": "roundrobin"},
        )
        assert isinstance(lookup, GroupedEmbeddingsLookup)
