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

extern "C" __global__ __aicore__ void ln_mul(GM_ADDR x, GM_ADDR u, GM_ADDR weight, GM_ADDR bias, GM_ADDR y,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    LnMulKernel::Args args{x, u, weight, bias, y, workspace, tiling};
    if (TILING_KEY_IS(1)) {
        LnMulKernel::KernelLayernorm<float, false> op;
        op.Init(args);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        LnMulKernel::KernelLayernorm<half, false> op;
        op.Init(args);
        op.Process();
    } else {
        //
    }
}