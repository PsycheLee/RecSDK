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
#ifndef MATMUL_CHECK_H
#define MATMUL_CHECK_H

#include <cstdint>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "ops_log.h"

namespace MatmulTilingCheck {
    const uint32_t TOTAL_BUFFER_SIZE0 = 64 * 1024;
    const uint32_t TOTAL_BUFFER_SIZE1 = 64 * 1024;
    const uint32_t TOTAL_BUFFER_SIZE2 = 128 * 1024;

    inline bool CheckBaseMNK(optiling::TCubeTiling& tiling, int inputDataType, int outputDataType)
    {
        int baseM = tiling.get_baseM();
        int baseN = tiling.get_baseN();
        int baseK = tiling.get_baseK();
        int dbL0A = tiling.get_dbL0A();
        int dbL0B = tiling.get_dbL0B();
        int dbL0C = tiling.get_dbL0C();
        OPS_CHECK(baseM * baseK * inputDataType * dbL0A > TOTAL_BUFFER_SIZE0,
                  OPS_LOG_E("", "BaseM * BaseK is out of L0A"), return false);
        OPS_CHECK(baseN * baseK * inputDataType * dbL0B > TOTAL_BUFFER_SIZE1,
                  OPS_LOG_E("", "BaseN * BaseK is out of L0B"), return false);
        OPS_CHECK(baseM * baseN * outputDataType * dbL0C > TOTAL_BUFFER_SIZE2,
                  OPS_LOG_E("", "BaseM * BaseN is out of L0C"), return false);
        return true;
    }
};

#endif // COMMON_HOST_H