/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUTHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#include "block_bucketize_sparse_features_kernel.h"

#define RUN_SIMT_KERNEL(TYPE)                                                                            \
    do {                                                                                                 \
        __gm__ TYPE* offsets = reinterpret_cast<__gm__ TYPE*>(GetUserWorkspace(workspace));              \
        __gm__ TYPE* newOffsets = offsets + (tilingData.lengthsSize + 1);                                \
        __gm__ TYPE* writeOffsets = newOffsets + (tilingData.newLengthsSize + 1);                        \
        BlockBucketizeSparseFeaturesKernel<TYPE>::KernelArgs args{                                                       \
            reinterpret_cast<__gm__ TYPE*>(lengths),                                                     \
            reinterpret_cast<__gm__ TYPE*>(indices),                                                     \
            reinterpret_cast<__gm__ TYPE*>(block_sizes),                                                 \
            reinterpret_cast<__gm__ TYPE*>(new_lengths),                                                 \
            reinterpret_cast<__gm__ TYPE*>(new_indices),                                                 \
            reinterpret_cast<__gm__ TYPE*>(unbucketize_permute),                                         \
            reinterpret_cast<__gm__ float*>(weights),                                                    \
            reinterpret_cast<__gm__ float*>(new_weights),                                                \
            reinterpret_cast<__gm__ TYPE*>(new_pos),                                                     \
            offsets,                                                                                     \
            newOffsets,                                                                                  \
            writeOffsets,                                                                                \
            tilingData.lengthsSize,                                                                      \
            tilingData.indicesSize,                                                                      \
            tilingData.batchSize,                                                                        \
            tilingData.mySize,                                                                           \
            tilingData.newLengthsSize,                                                                   \
            tilingData.enableSequence,                                                                   \
            tilingData.enableWeights,                                                                    \
            tilingData.enableBucketizePos};                                                              \
        BlockBucketizeSparseFeaturesKernel<TYPE> kernel(args);                                           \
        kernel.Process();                                                                                \
    } while (0)

extern "C" __global__ __aicore__ void block_bucketize_sparse_features(
    /* input */
    GM_ADDR lengths,
    GM_ADDR indices,
    GM_ADDR block_sizes,
    GM_ADDR weights,
    GM_ADDR batch_size_per_feature,
    GM_ADDR block_bucketize_pos,
    GM_ADDR total_num_blocks,
    /* output */
    GM_ADDR new_lengths,
    GM_ADDR new_indices,
    GM_ADDR new_weights,
    GM_ADDR new_pos,
    GM_ADDR unbucketize_permute,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)batch_size_per_feature;
    (void)block_bucketize_pos;
    (void)total_num_blocks;
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData.isInt32) {
        RUN_SIMT_KERNEL(int32_t);
    } else {
        RUN_SIMT_KERNEL(int64_t);
    }
}
