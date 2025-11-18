/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file init_embedding_hash_table.cpp
 * \brief Ascendc InitEmbeddingHashTable kernel Interface
 */

#include "../inc/hashtable_tiling.h"
#include "./v35/init_embedding_hash_table.h"

extern "C" __global__ __aicore__ void init_embedding_hash_table(GM_ADDR tableHandle, GM_ADDR sampledValues,
                                                                GM_ADDR workspace, /*GM_ADDR tiling*/InitEmbeddingHashTableTilingData tilingData)
{
    // GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    InitEmbeddingHashTable::KernelInitEmbeddingHashTable<int64_t, float> op;
    op.Init(tableHandle, sampledValues, tilingData.bucketSize, tilingData.embeddingDim, tilingData.initializerMode,
            tilingData.constantValue, tilingData.bucketLength, tilingData.useThreadDim);
    op.Process();
}

void init_embedding_hash_table_do(uint32_t block_dim, void *stream, uint8_t *d_tableHandle,void *sampledValues,void* workspace, InitEmbeddingHashTableTilingData *init_tiling)
{
  init_embedding_hash_table<<<block_dim, nullptr, stream>>>(d_tableHandle, sampledValues, workspace, init_tiling);
}