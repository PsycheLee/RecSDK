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

import math
import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import BoundsCheckMode
from torchrec import EmbeddingCollection, DataType, EmbeddingConfig
from torchrec.distributed.fbgemm_qcomm_codec import CommType, get_qcomm_codecs_registry, QCommsConfig
from torchrec.distributed.planner import Topology
from torchrec.distributed.planner.storage_reservations import HeuristicalStorageReservation
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import DATA_TYPE_NUM_BITS

from training.torch_rec_v2.dynamic_emb.dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbTableOptions,
    DynamicEmbInitializerMode,
    DynamicEmbInitializerArgs,
)
from training.torch_rec_v2.dynamic_emb.dynamic_emb.distributed.embedding import DynamicEmbeddingCollectionSharder
from training.torch_rec_v2.dynamic_emb.dynamic_emb.distributed.planner.enumerators import DynamicEmbeddingEnumerator
from training.torch_rec_v2.dynamic_emb.dynamic_emb.distributed.planner.planners import (
    DynamicEmbParameterSharding,
    DynamicEmbeddingShardingPlanner,
)
from training.torch_rec_v2.dynamic_emb.dynamic_emb.distributed.planner.types import DynamicEmbParameterConstraints


class TestDynamicEmbParameterSharding:
    @staticmethod
    def test_ok():
        de_param_sharding = DynamicEmbParameterSharding(
            sharding_type="row_wise",
            compute_kernel="fused",
        )
        assert de_param_sharding.sharding_type == "row_wise"
        assert de_param_sharding.compute_kernel == "fused"
        assert de_param_sharding.dist_type == "continuous"


class TestDynamicEmbeddingShardingPlanner:
    def setup_method(self):
        self.eb_configs = [
            EmbeddingConfig(
                name="user_id",
                embedding_dim=8,
                num_embeddings=8,
                feature_names=["user_id"],
                data_type=DataType.FP32,
            ),
            EmbeddingConfig(
                name="item_id",
                embedding_dim=8,
                num_embeddings=16,
                feature_names=["item_id"],
                data_type=DataType.FP32,
            ),
        ]
        self.ec = EmbeddingCollection(
            tables=self.eb_configs,
            device=torch.device("npu"),
        )

        # set optimizer args
        learning_rate = 0.001
        beta1 = 0.9
        beta2 = 0.999
        weight_decay = 0
        eps = 0.001

        # Put args into an optimizer kwargs , which is same usage of torchrec
        optimizer_kwargs = {
            "optimizer": "adam",
            "learning_rate": learning_rate,
            "beta1": beta1,
            "beta2": beta2,
            "weight_decay": weight_decay,
            "eps": eps,
        }

        fused_params = {"output_dtype": SparseType.FP32}
        fused_params.update(optimizer_kwargs)
        fused_params["prefetch_pipeline"] = False  # whether enable prefetch for embedding lookup module

        # precision of all-to-all
        qcomm_codecs_registry = get_qcomm_codecs_registry(
            qcomms_config=QCommsConfig(
                forward_precision=CommType.FP32,
                backward_precision=CommType.FP32,
            )
        )

        self.eb_sharder = DynamicEmbeddingCollectionSharder(
            qcomm_codecs_registry=qcomm_codecs_registry,
            fused_params=fused_params,
            use_index_dedup=False,
        )

        self.dict_const = {}
        for eb_config in self.eb_configs:
            dim = eb_config.embedding_dim
            tmp_type = eb_config.data_type

            embedding_type_bytes = DATA_TYPE_NUM_BITS[tmp_type] / 8
            eb_num_embeddings = eb_config.num_embeddings
            eb_num_embeddings_next_power_of_2 = 2 ** math.ceil(math.log2(eb_num_embeddings))
            total_hbm_need = embedding_type_bytes * dim * eb_num_embeddings_next_power_of_2

            const = DynamicEmbParameterConstraints(
                sharding_types=[
                    ShardingType.ROW_WISE.value,
                ],
                enforce_hbm=True,
                bounds_check_mode=BoundsCheckMode.NONE,
                use_dynamicemb=True,
                dynamicemb_options=DynamicEmbTableOptions(
                    global_hbm_for_values=total_hbm_need,
                    initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL),
                ),
            )
            self.dict_const[eb_config.name] = const

        device = torch.device("npu:0")
        self.topology = Topology(
            local_world_size=2,
            world_size=2,
            compute_device=device.type,
            hbm_cap=1 * 1024 * 1024 * 1024,
            ddr_cap=2 * 1024 * 1024 * 1024,
            intra_host_bw=256e9,
            inter_host_bw=50e9,
        )

        self.enumerator = DynamicEmbeddingEnumerator(
            topology=self.topology,
            constraints=self.dict_const,
        )
        self.batch_size = 32

    def test_rw_planner(self, monkeypatch):
        def _mock_get_world_size():
            return 2

        monkeypatch.setattr(
            "training.torch_rec_v2.dynamic_emb.distributed.planner.planners.dist.get_world_size", _mock_get_world_size
        )

        expected_ranks = [0, 1, 0, 1]
        ranks = []
        self.eb_planner = DynamicEmbeddingShardingPlanner(
            eb_configs=self.eb_configs,
            topology=self.topology,
            constraints=self.dict_const,
            batch_size=self.batch_size,
            enumerator=self.enumerator,
            storage_reservation=HeuristicalStorageReservation(percentage=0.05),
            debug=True,
        )
        for _, para_sharding in self.eb_planner._dyn_emb_plan.items():
            ranks.extend(para_sharding.ranks)
        assert sorted(expected_ranks) == sorted(ranks)
