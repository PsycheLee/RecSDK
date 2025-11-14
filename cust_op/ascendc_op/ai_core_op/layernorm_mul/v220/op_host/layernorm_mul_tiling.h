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

#ifndef MXREC_LAYERNORM_MUL_TILING_H
#define MXREC_LAYERNORM_MUL_TILING_H

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(LayerNormMulTilingData)
TILING_DATA_FIELD_DEF(uint32_t, A);              // token 数
TILING_DATA_FIELD_DEF(uint32_t, R);              // hidden 大小
TILING_DATA_FIELD_DEF(uint32_t, Rp);             // 对齐后 hidden
TILING_DATA_FIELD_DEF(float,    epsilon);        // LN eps
TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);    // 每核行数
TILING_DATA_FIELD_DEF(uint32_t, tmpBufSize);     // UB 临时空间（字节）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LayerNormMul, LayerNormMulTilingData)

#endif  // MXREC_LAYERNORM_MUL_TILING_H
