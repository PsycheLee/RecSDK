/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file dump_kernel.cpp
 * \brief AscendC 核函数入口
 */
#include "./v22/dump_kernel_ascendc.h"
//#include "dump_kernel_tiling.h"   //  tiling 结构定义
#include "kernel_operator.h"

using namespace AscendC;
using namespace npu::hkv;

extern "C" __global__ __aicore__ void dump_kernel_simd(
    GM_ADDR table,      GM_ADDR buckets,
    GM_ADDR keys,       GM_ADDR vals,      GM_ADDR scores,
    GM_ADDR dump_counter,
    size_t offset, size_t n, uint32_t value_size_)          // 最后 1 个参数： tiling 首地址
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    uint32_t total_blocks = 64;
    //uint32_t total_threads = tilingData.thread_num * total_blocks;
    uint32_t items_per_thread = 128;
    uint32_t total_threads = (search_length + items_per_thread - 1) / items_per_thread;
    uint32_t threads_per_block = (total_threads + total_blocks - 1) / total_blocks;
    /* 1. 取 tiling 数据 --------------------------------------------------- */
    DumpKernelAscendcTilingData tiling{};
    tiling.offset        = static_cast<uint32_t>(offset);
    tiling.search_length = static_cast<uint32_t>(n);
    tiling.dim     = 8;       
    tiling.value_size = static_cast<uint32_t>(value_size_);
    tiling.thread_num = threads_per_block;

    /* 2. 实例化模板类并运行 ----------------------------------------------- */
    DumpKernelAscendc<uint64_t, float, uint64_t> op;
    op.Init(table, buckets, keys, vals, scores, tiling, dump_counter);
    op.Process();
}