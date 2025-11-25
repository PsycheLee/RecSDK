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

#include "ln_mul_kernel.h"

#include "kernel_operator.h"

extern "C" __global__ __aicore__ void ln_mul(GM_ADDR inputXGm, GM_ADDR inputUGm, GM_ADDR gammaGm, GM_ADDR betaGm, GM_ADDR outputGm,
                                             GM_ADDR outputMeanGm, GM_ADDR outputRstdGm, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    LnMulKernel::LnMulTilingData lnMulTiling = *reinterpret_cast<LnMulKernel::LnMulTilingData*>(&tilingData);
    if (TILING_KEY_IS(1)) {
        if (lnMulTiling.inputTypeSize == 4) {
            LnMulKernel::KernelLayernorm<float, false> op;
            op.Init(inputXGm, inputUGm, gammaGm, betaGm, outputGm, outputMeanGm, outputRstdGm, lnMulTiling);
            op.Process();
        } else {
            LnMulKernel::KernelLayernorm<uint16_t, false> op;
            op.Init(inputXGm, inputUGm, gammaGm, betaGm, outputGm, outputMeanGm, outputRstdGm, lnMulTiling);
            op.Process();
        }
    }
}