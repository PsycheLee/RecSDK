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

import sysconfig

import torch

__version__ = "7.3+t50"

# 加载算子库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
from dynamic_emb_extensions import (
    InitializerArgs,
    DynamicEmbTable,
    DynamicEmbDataType,
    EvictStrategy,
    SafeCheckMode,
    OptimizerType,
    unique_op,
    get_table_range_op,
    segmented_unique_op,
    get_new_length_and_offsets_op,
    find_pointers,
    load_from_pointer,
    gather_embedding,
)

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbInitializerMode,
    DynamicEmbInitializerArgs,
    DynamicEmbCheckMode,
    DynamicEmbTableOptions,
    DynamicEmbScoreStrategy,
)
from dynamic_emb.distributed.embedding import DynamicEmbeddingCollectionSharder
from dynamic_emb.distributed.planner.types import DynamicEmbParameterConstraints
from dynamic_emb.distributed.planner.planners import DynamicEmbeddingShardingPlanner
from dynamic_emb.distributed.planner.enumerators import DynamicEmbeddingEnumerator
from dynamic_emb.distributed.dump_load import DynamicEmbDump, DynamicEmbLoad


# Finally, uniformly check the external interfaces.
__all__ = [
    DynamicEmbInitializerMode,
    DynamicEmbInitializerArgs,
    DynamicEmbCheckMode,
    DynamicEmbTableOptions,
    DynamicEmbScoreStrategy,
    DynamicEmbeddingCollectionSharder,
    DynamicEmbParameterConstraints,
    DynamicEmbeddingShardingPlanner,
    DynamicEmbeddingEnumerator,
    DynamicEmbDump,
    DynamicEmbLoad,
]
