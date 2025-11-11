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
    LocalTensor<int64_t> dstInt64 = paddingBufLt.ReinterpretCast<int64_t>();
    Duplicate<int64_t>(dstInt64, paddingValueInt64, padChunkBytes / sizeof(int64_t));
}

}  // namespace JaggedToPaddedDense
#endif