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

from typing import List, Optional
import torch
from torch_rec_v2.distributes.initializers.dynamicemb_initializers import BaseDynamicEmbInitializer
from torch_rec_v2.distributes.optimizers.base_dynamicemb_optimizer import BaseDynamicEmbeddingOptimizerV2
from torch_rec_v2.distributes.key_value_table import (
    KeyValueTableFunction,
    KeyValueTableCachingFunction,
)
from torch_rec_v2.distributes.dynamicemb_extensions import (
    UniqueOp,
    get_table_range,
    segmented_unique,
    gather_embedding,
    reduce_grads,
)
from torch_rec_v2.distributes.types import Cache, Storage

def dynamicemb_prefetch(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    caches: List[Optional[Cache]],
    storages: List[Storage],
    feature_offsets: torch.Tensor,
    initializers: List[BaseDynamicEmbInitializer],
    unique_op,
    training: bool = True,
    forward_stream: Optional[torch.cuda.Stream] = None,
):
    table_num = len(storages)
    assert table_num != 0
    caching = caches[0] is not None

    indices_table_range = get_table_range(offsets, feature_offsets)
    if training or caching:
        (
            unique_indices,
            inverse,
            unique_indices_table_range,
            h_unique_indices_table_range,
        ) = segmented_unique(indices, indices_table_range, unique_op)
        # TODO: only return device unique_indices_table_range
        # h_unique_indices_table_range = unique_indices_table_range.cpu()
    else:
        h_unique_indices_table_range = indices_table_range.cpu()
        unique_indices = indices

    for i in range(table_num):
        begin = h_unique_indices_table_range[i]
        end = h_unique_indices_table_range[i + 1]
        unique_indices_per_table = unique_indices[begin:end]

        KeyValueTableCachingFunction.prefetch(
            caches[i],
            storages[i],
            unique_indices_per_table,
            initializers[i],
            training,
            forward_stream,
        )

class DynamicEmbeddingFunctionV2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        caches: List[Optional[Cache]],
        storages: List[Storage],
        feature_offsets: torch.Tensor,
        output_dtype: torch.dtype,
        initializers: List[BaseDynamicEmbInitializer],
        optimizer: BaseDynamicEmbeddingOptimizerV2,
        unique_op,
        enable_prefetch: bool = False,
        input_dist_dedup: bool = False,
        training: bool = True,
        *args,
    ):
        table_num = len(storages)
        assert table_num != 0
        emb_dtype = storages[0].embedding_dtype()
        emb_dim = storages[0].embedding_dim()
        caching = caches[0] is not None
        indices_table_range = get_table_range(offsets, feature_offsets)
        if training or caching:
            (
                unique_indices,
                inverse,
                unique_indices_table_range,
                h_unique_indices_table_range,
            ) = segmented_unique(indices, indices_table_range, unique_op)
            # TODO: only return device unique_indices_table_range
            # h_unique_indices_table_range = unique_indices_table_range.cpu()
        else:
            h_unique_indices_table_range = indices_table_range.cpu()
            unique_indices = indices

        unique_embs = torch.empty(
            unique_indices.shape[0], emb_dim, dtype=emb_dtype, device=indices.device
        )

        for i in range(table_num):
            begin = h_unique_indices_table_range[i]
            end = h_unique_indices_table_range[i + 1]
            unique_indices_per_table = unique_indices[begin:end]
            unique_embs_per_table = unique_embs[begin:end, :]
            KeyValueTableFunction.lookup(
                storages[i],
                unique_indices_per_table,
                unique_embs_per_table,
                initializers[i],
                training,
            )

        if training or caching:
            output_embs = torch.empty(
                indices.shape[0], emb_dim, dtype=output_dtype, device=indices.device
            )
            gather_embedding(unique_embs, output_embs, inverse)
        else:
            output_embs = unique_embs

        if training:
            # save context
            backward_tensors = [
                indices,
            ]
            ctx.save_for_backward(*backward_tensors)
            ctx.input_dist_dedup = input_dist_dedup
            if input_dist_dedup:
                ctx.unique_indices = unique_indices
                ctx.unique_embs = unique_embs
                ctx.inverse = inverse
            ctx.indices_table_range = indices_table_range
            ctx.h_indices_table_range = indices_table_range.cpu()
            ctx.h_unique_indices_table_range = h_unique_indices_table_range
            ctx.unique_indices_table_range = unique_indices_table_range
            ctx.caches = caches
            ctx.storages = storages
            ctx.optimizer = optimizer
            ctx.enable_prefetch = enable_prefetch
        return output_embs

    @staticmethod
    def backward(ctx, grads):
        # parse context
        (indices,) = ctx.saved_tensors
        indices_table_range = ctx.indices_table_range
        h_indices_table_range = ctx.h_indices_table_range
        h_unique_indices_table_range = ctx.h_unique_indices_table_range
        ctx.unique_indices_table_range
        caches = ctx.caches
        storages = ctx.storages
        optimizer = ctx.optimizer
        caching = caches[0] is not None

        input_dist_dedup = ctx.input_dist_dedup
        if input_dist_dedup:
            unique_indices = ctx.unique_indices
            unique_embs = ctx.unique_embs
            ctx.inverse

        unique_indices, unique_embs = reduce_grads(
            indices, grads, indices_table_range, h_indices_table_range
        )

        optimizer.step()
        table_num = len(storages)
        for i in range(table_num):
            begin = h_unique_indices_table_range[i]
            end = h_unique_indices_table_range[i + 1]
            unique_indices_per_table = unique_indices[begin:end]
            unique_embs_per_table = unique_embs[begin:end, :]

            KeyValueTableFunction.update(
                storages[i],
                unique_indices_per_table,
                unique_embs_per_table,
                optimizer,
            )
        return (None,) * 13
