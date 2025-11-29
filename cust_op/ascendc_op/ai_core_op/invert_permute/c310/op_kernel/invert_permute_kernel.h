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

#include "kernel_operator.h"

namespace InvertPermute {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;

template<typename T>
__aicore__ inline void InvertPermuteVersionA(__gm__ T* y, __gm__ T* x, int32_t totalLength, uint32_t threadsPerBlock)
{
    int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();   // 当前线程在获取Dim3 <0>维 当前的index
    int32_t blockNum = AscendC::Simt::GetBlockNum();    // 总的线程块数，在host侧通过SetBlockDim设置
    int32_t blockIdx = AscendC::Simt::GetBlockIdx();    // 当前线程块的索引
    int32_t globalThreadIdx = blockIdx * threadsPerBlock + threadIdx;         // 当前线程全局位置

    // 单线程内操作
    // 使用 #pragma unroll 展开循环 #pragma unroll 是一种用于提示编译器进行循环展开的编译指令，可以减少循环控制开销，提高代码执行效率。它适用于小循环和固定次数的循环场景，但在使用时需要注意编译器支持和性能影响。通过合理使用 #pragma unroll，可以显著提升代码的性能。
    // #pragma unroll
    for (int32_t i = globalThreadIdx; i < totalLength; i+=blockNum * threadsPerBlock) {
        int32_t src_val = static_cast<int32_t>(x[i]);
        if (src_val >= 0 && src_val < totalLength) {
            y[src_val] = static_cast<T>(i);
        }
    }
}

template<typename T>
__aicore__ inline void InvertPermuteVersionB(__gm__ T* y, __gm__ T* x,
                                                    int32_t totalLength, uint32_t threadsPerBlock, int32_t elementsPerThread, int32_t remainer)
{
    int32_t threadIdx = AscendC::Simt::GetThreadIdx<0>();   // 当前线程在获取Dim3 <0>维 当前的index
    int32_t blockIdx = AscendC::Simt::GetBlockIdx();    // 当前线程块的索引
    int32_t globalThreadIdx = blockIdx * threadsPerBlock + threadIdx;         // 当前线程全局位置

    int32_t currentThreadElements;
    int32_t startIdx;

    // 该实现存在的问题：内存合并访问问题
    if (globalThreadIdx < remainer) {
        currentThreadElements = elementsPerThread + 1;
        startIdx = globalThreadIdx * currentThreadElements;     // 当前线程的起始元素在全部元素中的位置
    } else {
        currentThreadElements = elementsPerThread;
        startIdx = globalThreadIdx * elementsPerThread + remainer;
    }

    if (startIdx >= totalLength) {
        return;
    }

    // 单线程内操作
    // 使用 #pragma unroll 展开循环 #pragma unroll 是一种用于提示编译器进行循环展开的编译指令，可以减少循环控制开销，提高代码执行效率。它适用于小循环和固定次数的循环场景，但在使用时需要注意编译器支持和性能影响。通过合理使用 #pragma unroll，可以显著提升代码的性能。
    #pragma unroll
    for (int32_t i = 0; i < currentThreadElements; i++ ) {
        int32_t gid = startIdx + i;
        if (gid < totalLength) {
            int32_t src_val = static_cast<int32_t>(x[gid]);
            if (src_val >= 0 && src_val < totalLength) {
                y[src_val] = static_cast<T>(gid);
            }
        }
    }    
}


template<typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtSmallDataCompute(__gm__ T* y, __gm__ T* x,
                                                    int32_t totalLength, uint32_t threadsPerBlock)
{
    InvertPermuteVersionA(y, x, totalLength, threadsPerBlock);
}


template<typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtLargeDataCompute(__gm__ T* y, __gm__ T* x,
                                                    int32_t totalLength, uint32_t threadsPerBlock)
{
    InvertPermuteVersionA(y, x, totalLength, threadsPerBlock);
}


template<typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtSmallDataComputeVersionB(__gm__ T* y, __gm__ T* x,
                                                    int32_t totalLength, uint32_t threadsPerBlock, int32_t elementsPerThread, int32_t remainer)
{
    InvertPermuteVersionB(y, x, totalLength, threadsPerBlock, elementsPerThread, remainer);
}


template<typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREADS_PER_BLOCK) inline void SimtLargeDataComputeVersionB(__gm__ T* y, __gm__ T* x,
                                                    int32_t totalLength, uint32_t threadsPerBlock, int32_t elementsPerThread, int32_t remainer)
{
    InvertPermuteVersionB(y, x, totalLength, threadsPerBlock, elementsPerThread, remainer);
}

}