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

namespace HstuDenseForward {

constexpr uint32_t MAX_BATCH_SIZE = 2048;
constexpr uint32_t MAX_HEAD_NUM = 8;
constexpr int USE_QUEUE_NUM = 1;
constexpr int DATA_ALIGN_BYTES = 32;
constexpr int MAX_INDICS_ONE_BLOCK = 100;

constexpr int INVALID_TASK_ID = -1;
constexpr int BLOCK_M = 256;
constexpr int BLOCK_MN = 256 * 256;

template <typename T>
__aicore__ inline T CeilDiv(T dividend, T divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

// (maskedType << 4) | (enableBias << 3) | (isQkUseUb << 2) | typeTilingKey
#define NORMAL_QK_WS_NO_BIAS_CAUSAL_MASK 0UL
#define JAGGED_QK_WS_NO_BIAS_CAUSAL_MASK 1UL
#define PAGED_QK_WS_NO_BIAS_CAUSAL_MASK 2UL
#define NORMAL_QK_UB_NO_BIAS_CAUSAL_MASK 4UL
#define JAGGED_QK_UB_NO_BIAS_CAUSAL_MASK 5UL
#define PAGED_QK_UB_NO_BIAS_CAUSAL_MASK 6UL
#define NORMAL_QK_WS_BIAS_CAUSAL_MASK 8UL
#define JAGGED_QK_WS_BIAS_CAUSAL_MASK 9UL
#define PAGED_QK_WS_BIAS_CAUSAL_MASK 10UL
#define NORMAL_QK_UB_BIAS_CAUSAL_MASK 12UL
#define JAGGED_QK_UB_BIAS_CAUSAL_MASK 13UL
#define PAGED_QK_UB_BIAS_CAUSAL_MASK 14UL

#define NORMAL_QK_WS_NO_BIAS_NO_MASK 32UL
#define JAGGED_QK_WS_NO_BIAS_NO_MASK 33UL
#define PAGED_QK_WS_NO_BIAS_NO_MASK 34UL
#define NORMAL_QK_UB_NO_BIAS_NO_MASK 36UL
#define JAGGED_QK_UB_NO_BIAS_NO_MASK 37UL
#define PAGED_QK_UB_NO_BIAS_NO_MASK 38UL
#define NORMAL_QK_WS_BIAS_NO_MASK 40UL
#define JAGGED_QK_WS_BIAS_NO_MASK 41UL
#define PAGED_QK_WS_BIAS_NO_MASK 42UL
#define NORMAL_QK_UB_BIAS_NO_MASK 44UL
#define JAGGED_QK_UB_BIAS_NO_MASK 45UL
#define PAGED_QK_UB_BIAS_NO_MASK 46UL

#define NORMAL_QK_WS_NO_BIAS_CUSTOM_MASK 48UL
#define JAGGED_QK_WS_NO_BIAS_CUSTOM_MASK 49UL
#define PAGED_QK_WS_NO_BIAS_CUSTOM_MASK 50UL
#define NORMAL_QK_UB_NO_BIAS_CUSTOM_MASK 52UL
#define JAGGED_QK_UB_NO_BIAS_CUSTOM_MASK 53UL
#define PAGED_QK_UB_NO_BIAS_CUSTOM_MASK 54UL
#define NORMAL_QK_WS_BIAS_CUSTOM_MASK 56UL
#define JAGGED_QK_WS_BIAS_CUSTOM_MASK 57UL
#define PAGED_QK_WS_BIAS_CUSTOM_MASK 58UL
#define NORMAL_QK_UB_BIAS_CUSTOM_MASK 60UL
#define JAGGED_QK_UB_BIAS_CUSTOM_MASK 61UL
#define PAGED_QK_UB_BIAS_CUSTOM_MASK 62UL

}  // namespace HstuDenseForward

#endif  // MXREC_HSTU_COMMON_CONST_H

