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

#ifndef MXREC_HSTU_COMMON_CONST_H
#define MXREC_HSTU_COMMON_CONST_H

#include <cstdint>
namespace HstuDenseBackward {
enum class MaskType { MASK_TRIL = 0, MASK_TRIU = 1, MASK_NONE = 2, MASK_CUSTOM = 3 };
constexpr uint32_t MAX_BATCH_SIZE = 2048;
constexpr int USE_QUEUE_NUM = 1;
constexpr int DATA_ALIGN_BYTES = 32;
constexpr int MAX_INDICS_ONE_BLOCK = 100;
constexpr int VCORE_NUM_IN_ONE_AIC = 2;
constexpr int INVALID_TASK_ID = -1;
constexpr int COMPUTE_PIPE_NUM = 3;
constexpr int ALIGN_16 = 16;
constexpr int UB_SIZE = 170 * 1024;

constexpr int MID_USE_TIMES = 2;
constexpr int USE_BUFFER_NUM = 2;
constexpr int TWO = 2;
}  // namespace HstuCommonConst

#endif  // MXREC_HSTU_COMMON_CONST_H
