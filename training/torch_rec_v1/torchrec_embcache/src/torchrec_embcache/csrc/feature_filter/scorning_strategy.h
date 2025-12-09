/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#ifndef SCORNING_STRATEGY_H
#define SCORNING_STRATEGY_H

#include <cstdint>
#include "common/common.h"

namespace Embcache {
    inline float ComputeScore(int64_t count, int64_t click, const ScoringParams& params = {})
    {
        return params.a * static_cast<float>(count) +
        static_cast<float>(click);
    }
}

#endif // SCORNING_STRATEGY_H