/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#ifndef JAGGED_TO_PADDED_DENSE_FUNC_H
#define JAGGED_TO_PADDED_DENSE_FUNC_H

namespace JaggedToPaddedDense {

__aicore__ inline void JaggedToPaddedDenseKernel::InitializeInt64Padding(
    const LocalTensor<uint8_t>& paddingFull)
{
    LocalTensor<uint32_t> dst32 = paddingBufLt.ReinterpretCast<uint32_t>();

    if (paddingValueInt64 == 0) {
        Duplicate<uint32_t>(dst32, 0, padChunkBytes / sizeof(uint32_t));
        return;
    }

    LocalTensor<int64_t> tile64 = paddingFull.ReinterpretCast<int64_t>();
    for (int32_t i = 0; i < (UB_BLOCK_SIZE / sizeof(int64_t)); i++) {
        tile64.SetValue(i, paddingValueInt64);
    }

    LocalTensor<uint32_t> tile32 = paddingFull.ReinterpretCast<uint32_t>();
    uint8_t reps = padChunkBytes / VECTOR_REG_WIDTH;
    if (reps != 0) {
        Copy<uint32_t>(dst32, tile32, VECTOR_REG_WIDTH / sizeof(uint32_t),
            reps, {1, 0, COPY_TILE_DST_REPEAT_SIZE, 0});
    }
}

} // namespace JaggedToPaddedDense
#endif
