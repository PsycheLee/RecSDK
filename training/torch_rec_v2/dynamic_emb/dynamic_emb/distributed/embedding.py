#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
from itertools import accumulate

import torch
from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
    EmbeddingCollectionSharder,
    ShardedEmbeddingCollection,
    pad_vbe_kjt_lengths,
)
from torchrec.distributed.embedding_sharding import (
    EmbeddingSharding,
    EmbeddingShardingInfo,
    KJTListSplitsAwaitable,
)
from torchrec.distributed.embedding_types import (
    KJTList,
    ShardingType,
    EmbeddingComputeKernel,
)
from torchrec.distributed.types import (
    Awaitable,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardingEnv,
)
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.distributed.sharding.sequence_sharding import SequenceShardingContext

from dynamic_emb.distributed.dynamicemb_config import DynamicEmbScoreStrategy
from dynamic_emb.distributed.sharding.rw_sequence_sharding import RwSequenceDynamicEmbeddingSharding
from dynamic_emb.distributed.planner.planners import DynamicEmbParameterSharding


def dedup_input_indices(
    indices_input: torch.Tensor,
    offsets: torch.Tensor,
    h_table_offset: torch.Tensor,
    d_table_offset: torch.Tensor,
    table_num: int,
    local_batchsize: int,
    reverse_idx: torch.Tensor,
    h_unique_nums: torch.Tensor,
    d_unique_nums: torch.Tensor,
    h_unique_offsets: torch.Tensor,
    d_unique_offsets: torch.Tensor,
    unique_idx_list: List[torch.Tensor],
    new_offsets: torch.Tensor,
    new_lengths: torch.Tensor,
) -> None:
    total_indices = indices_input.shape[0]
    unique_indices, inv_indices = torch.unique(
        indices_input, sorted=False, return_inverse=True, dim=0
    )
    global_unique_num = unique_indices.shape[0]
    unique_idx_list[0].resize_(global_unique_num)
    unique_idx_list[0].copy_(unique_indices, non_blocking=True)  # 单个表的唯一索引

    h_unique_nums[0] = global_unique_num
    d_unique_nums[0] = global_unique_num
    h_unique_offsets[0] = 0
    h_unique_offsets[1] = global_unique_num
    d_unique_offsets.copy_(h_unique_offsets.to(indices_input.device), non_blocking=True)
    reverse_idx.copy_(inv_indices, non_blocking=True)
    new_lengths.zero_()
    new_lengths[:global_unique_num] = 1

    new_offsets[0] = 0
    for i in range(total_indices):
        new_offsets[i + 1] = new_offsets[i] + new_lengths[i]
    h_unique_nums = h_unique_nums.to(torch.int64)
    h_unique_offsets = h_unique_offsets.to(torch.int64)


class DynamicEmbeddingCollectionSharder(EmbeddingCollectionSharder):
    """
    DynamicEmbeddingCollectionSharder extends the EmbeddingCollectionSharder class from the TorchREC repo.

    TorchREC performs deduplication in static embedding collections using fuse unique, but fuse unique is not
    suitable for dynamic embedding. Therefore, DynamicEmbeddingCollectionSharder inherits from the
    EmbeddingCollectionSharder class and overrides the shard method to create ShardedDynamicEmbeddingCollection
    and override its input_dist method.

    The usage is completely consistent with TorchREC's EmbeddingCollectionSharder.
    """

    def shard(
        self,
        module: EmbeddingCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> ShardedEmbeddingCollection:
        # Extract global score_strategy from params (only once, as it's a global configuration).
        # Strategy is expected to be consistent across all tables.
        global_score_strategy = None
        if global_score_strategy is None:
            for param_name, param_sharding in params.items():
                if (
                    isinstance(param_sharding, DynamicEmbParameterSharding)
                    and param_sharding.dynamicemb_options
                    and param_sharding.dynamicemb_options.score_strategy is not None
                ):
                    global_score_strategy = param_sharding.dynamicemb_options.score_strategy
                    break

        # Pass score_strategy directly as a parameter to ShardedDynamicEmbeddingCollection.
        return ShardedDynamicEmbeddingCollection(
            module,
            params,
            env,
            self.fused_params,
            device,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            use_index_dedup=self._use_index_dedup,
            score_strategy=global_score_strategy,  # Pass as direct parameter
        )


class DynamicEmbeddingCollectionContext(EmbeddingCollectionContext):
    """Extended EmbeddingCollectionContext that includes frequency_counters for LFU strategy."""

    def __init__(
        self,
        sharding_contexts: Optional[List[SequenceShardingContext]] = None,
        input_features: Optional[List[KeyedJaggedTensor]] = None,
        reverse_indices: Optional[List[torch.Tensor]] = None,
        seq_vbe_ctx: Optional[List] = None,
        frequency_counters: Optional[List[torch.Tensor]] = None,
    ) -> None:
        super().__init__(sharding_contexts, input_features, reverse_indices, seq_vbe_ctx)
        self.frequency_counters: List[torch.Tensor] = frequency_counters or []


class ShardedDynamicEmbeddingCollection(ShardedEmbeddingCollection):
    def __init__(self, *args, score_strategy: Optional[DynamicEmbScoreStrategy] = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Store the global score strategy.
        self._score_strategy = score_strategy
        self._is_lfu_enabled = (score_strategy == DynamicEmbScoreStrategy.LFU) if score_strategy else False

    @classmethod
    def create_embedding_sharding(
        cls,
        sharding_type: str,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> EmbeddingSharding[SequenceShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor]:
        """
        override this function to provide customized EmbeddingSharding.
        """
        if sharding_type != ShardingType.ROW_WISE.value:
            raise NotImplementedError("Currently only supports row wise sharding.")

        return RwSequenceDynamicEmbeddingSharding(
            sharding_infos=sharding_infos,
            env=env,
            device=device,
            qcomm_codecs_registry=qcomm_codecs_registry,
        )

    def input_dist(
        self,
        ctx: EmbeddingCollectionContext,
        features: KeyedJaggedTensor,
    ) -> Awaitable[Awaitable[KJTList]]:
        if self._has_uninitialized_input_dist:
            self._create_input_dist(input_feature_names=features.keys(), ctx=ctx)
            self._has_uninitialized_input_dist = False
        with torch.no_grad():
            unpadded_features = None
            if features.variable_stride_per_key():
                unpadded_features = features
                features = pad_vbe_kjt_lengths(unpadded_features)

            if self._features_order:
                features = features.permute(
                    self._features_order,
                    self._features_order_tensor,
                )
            features_by_shards = features.split(self._feature_splits)
            awaitables = []
            for input_dist, features in zip(self._input_dists, features_by_shards):
                awaitables.append(input_dist(features))
                ctx.sharding_contexts.append(
                    SequenceShardingContext(
                        features_before_input_dist=features,
                        unbucketize_permute_tensor=(
                            input_dist.unbucketize_permute_tensor
                            if hasattr(input_dist, "unbucketize_permute_tensor")
                            else None
                        ),
                    )
                )
            if unpadded_features is not None:
                self._compute_sequence_vbe_context(ctx, unpadded_features)
        return KJTListSplitsAwaitable(awaitables, ctx)

    def create_context(self) -> DynamicEmbeddingCollectionContext:
        # pre-allocate frequency_counters list, ensure all ranks have the same structure
        frequency_counters = [] if not self._is_lfu_enabled else None
        return DynamicEmbeddingCollectionContext(sharding_contexts=[], frequency_counters=frequency_counters)

    def _create_lookups(self) -> None:
        for sharding in self._sharding_type_to_sharding.values():
            if isinstance(sharding, RwSequenceDynamicEmbeddingSharding):
                for config in sharding._grouped_embedding_configs:
                    if (
                            config.compute_kernel
                            is EmbeddingComputeKernel.CUSTOMIZED_KERNEL
                            and config.pooling is not None
                    ):
                        config.fused_params["use_index_dedup"] = False
            self._lookups.append(sharding.create_lookup())

    def _create_hash_size_info(
        self,
        feature_names: List[str],
        ctx: Optional[EmbeddingCollectionContext] = None,
    ) -> None:
        super()._create_hash_size_info(feature_names)
        if self._use_index_dedup:
            reserve_keys = torch.tensor(2, dtype=torch.int64, device=self._device)
            reserve_vals = torch.tensor(2, dtype=torch.uint64, device=self._device)
            counter = torch.tensor(1, dtype=torch.uint64, device=self._device)

        for i, sharding in enumerate(self._sharding_type_to_sharding.values()):
            nonfuse_table_feature_offsets: List[int] = []
            for table in sharding.embedding_tables():
                nonfuse_table_feature_offsets.append(table.num_features())

            nonfuse_table_feature_offsets_cumsum: List[int] = [0] + list(
                accumulate(nonfuse_table_feature_offsets)
            )

            # Register buffers for this shard
            self.register_buffer(
                f"_nonfuse_table_feature_offsets_host_{i}",
                torch.tensor(
                    nonfuse_table_feature_offsets_cumsum,
                    device="cpu",
                    dtype=torch.int64,
                ),
                persistent=False,
            )

            self.register_buffer(
                f"_nonfuse_table_feature_offsets_device_{i}",
                torch.tensor(
                    nonfuse_table_feature_offsets_cumsum,
                    device=self._device,
                    dtype=torch.int64,
                ),
                persistent=False,
            )

    def _dedup_indices(
        self,
        ctx: DynamicEmbeddingCollectionContext,
        input_feature_splits: List[KeyedJaggedTensor],
    ) -> List[KeyedJaggedTensor]:
        with record_function("## dedup_ec_indices ##"):
            features_by_shards = []
            for i, input_feature in enumerate(input_feature_splits):
                hash_size_offset = self.get_buffer(f"_hash_size_offset_tensor_{i}")
                h_table_offset = self.get_buffer(
                    f"_nonfuse_table_feature_offsets_host_{i}"
                )
                d_table_offset = self.get_buffer(
                    f"_nonfuse_table_feature_offsets_device_{i}"
                )
                input_feature._values = input_feature._values.contiguous()
                table_num = h_table_offset.shape[0] - 1
                total_B = input_feature.offsets().shape[0] - 1
                features = hash_size_offset.shape[0] - 1
                local_batchsize = total_B // features

                indices = input_feature.values()
                offsets = input_feature.offsets()
                lengths = input_feature.lengths()
                dtype_convert = False
                if indices.dtype != torch.int64:
                    indices.dtype
                    indices_input = indices.to(torch.int64)
                    dtype_convert = True
                else:
                    indices_input = indices
                reverse_idx = torch.empty_like(
                    indices, dtype=torch.int64, device=self._device
                )
                unique_idx_list = [
                    torch.empty_like(indices, dtype=torch.int64, device=self._device)
                    for i in range(table_num)
                ]
                h_unique_nums = torch.empty(table_num, dtype=torch.int64, device="cpu")
                d_unique_nums = torch.empty(
                    table_num, dtype=torch.int64, device=self._device
                )

                h_unique_offsets = torch.empty(
                    table_num + 1, dtype=torch.int64, device="cpu"
                )
                d_unique_offsets = torch.zeros(
                    table_num + 1, dtype=torch.int64, device=self._device
                )

                new_offsets = torch.empty_like(offsets, device=self._device)
                new_lengths = torch.empty_like(lengths, device=self._device)
                dedup_input_indices(
                    indices_input,
                    offsets,
                    h_table_offset,
                    d_table_offset,
                    table_num,
                    local_batchsize,
                    reverse_idx,
                    h_unique_nums,
                    d_unique_nums,
                    h_unique_offsets,
                    d_unique_offsets,
                    unique_idx_list,
                    new_offsets,
                    new_lengths,
                )
                unique_num = h_unique_offsets[-1].item()
                unique_idx = torch.empty(
                    unique_num, dtype=torch.int64, device=indices.device
                )

                for i in range(table_num):
                    start_pos = h_unique_offsets[i].item()
                    end_pos = h_unique_offsets[i + 1].item()
                    length = end_pos - start_pos
                    unique_idx[start_pos:end_pos].copy_(
                        unique_idx_list[i][:length], non_blocking=True
                    )

                if dtype_convert:
                    unique_idx_out = torch.empty(
                        unique_num, dtype=indices.dtype, device=indices.device
                    )
                    unique_idx_out.copy_(unique_idx, non_blocking=True)
                else:
                    unique_idx_out = unique_idx

                dedup_features = KeyedJaggedTensor(
                    keys=input_feature.keys(),
                    lengths=new_lengths,
                    offsets=new_offsets,
                    values=unique_idx_out,
                )

                ctx.input_features.append(input_feature)
                ctx.reverse_indices.append(reverse_idx)
                features_by_shards.append(dedup_features)
        return features_by_shards
