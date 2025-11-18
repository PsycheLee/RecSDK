/* Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.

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

#include "kernel_operator.h"

// 定义cycle转时间的基准单位
constexpr int64_t CYCLE_TO_TIME_BASE = 50;

extern "C" __global__ __aicore__ void device_timestamp(GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取当前系统cycle数
    int64_t systemCycle = AscendC::GetSystemCycle();
   
    // 将结果写入输出缓冲区
    __gm__ int64_t* output_ptr = reinterpret_cast<__gm__ int64_t*>(output);
    *output_ptr = systemCycle;
}