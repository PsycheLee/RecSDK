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

#include "backward_codegen_adagrad_unweighted_exact_kernel.h"
#include "backward_codegen_adam_unweighted_exact_kernel.h"
#include "backward_codegen_sgd_unweighted_exact_kernel.h"
#include "backward_codegen_adagrad_unweighted_exact_kernel_unique.h"
#include "backward_codegen_adam_unweighted_exact_kernel_unique.h"
#include "backward_codegen_unweighted_exact_kernel.h"
#include "backward_codegen_unweighted_exact_kernel_unique.h"
#include "backward_codegen_rowwise_adagrad_unweighted_exact_kernel.h"
#include "kernel_operator.h"

// 自定义日志宏，用于Kernel层调试，只在GetBlockIdx()为0时打印日志
#define KERNEL_LOG_INFO(fmt, ...) do { \
    if (GetBlockIdx() == 0) { \
        printf("[KERNEL][INFO][%s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define KERNEL_LOG_ERROR(fmt, ...) do { \
    if (GetBlockIdx() == 0) { \
        printf("[KERNEL][ERROR][%s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

extern "C" __global__ __aicore__ void backward_codegen_adagrad_unweighted_exact(GM_ADDR gradOutput,
                                                                                GM_ADDR devWeights,
                                                                                GM_ADDR uvmWeights,
                                                                                GM_ADDR lxuCacheWeights,
                                                                                GM_ADDR weightsPlacements,
                                                                                GM_ADDR weightsOffsets,
                                                                                GM_ADDR dOffsets,
                                                                                GM_ADDR hashSizeCumsum,
                                                                                GM_ADDR indices, GM_ADDR offsets,
                                                                                GM_ADDR lxuCacheLocations,
                                                                                GM_ADDR momentum1Dev,
                                                                                GM_ADDR momentum1Uvm,
                                                                                GM_ADDR momentum1Placements,
                                                                                GM_ADDR momentum1Offsets,
                                                                                GM_ADDR momentum2Dev,
                                                                                GM_ADDR momentum2Uvm,
                                                                                GM_ADDR momentum2Placements,
                                                                                GM_ADDR momentum2Offsets,
                                                                                GM_ADDR hashIndices, GM_ADDR uniqueId,
                                                                                GM_ADDR uniqueHashSize,
                                                                                GM_ADDR uniqueInverse,
                                                                                GM_ADDR indiceSizeCumsum,
                                                                                GM_ADDR out,
                                                                                GM_ADDR momentum1DevOut,
                                                                                GM_ADDR momentum2DevOut,
                                                                                GM_ADDR weightsDevOut,
                                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_LOG_INFO("Kernel started: backward_codegen_adagrad_unweighted_exact");
    
    BackwardCodegenUnweightedExact::Args args{
        gradOutput, devWeights,      weightsPlacements, weightsOffsets, dOffsets,  hashSizeCumsum, indices,
        offsets,    momentum1Dev,    momentum2Dev,      hashIndices,    uniqueId,  uniqueHashSize, uniqueInverse,
        indiceSizeCumsum, out,       momentum1DevOut, momentum2DevOut,   weightsDevOut,  workspace, tiling};
    GET_TILING_DATA(tiling_data, tiling);
    
    KERNEL_LOG_INFO("Tiling data loaded");
    
    if (TILING_KEY_IS(1)) {  // NORMAL_ADAGRAD
        KERNEL_LOG_INFO("Executing NORMAL_ADAGRAD branch");
        BackwardCodegenAdagradUnweightedExact::BackwardCodegenAdagradUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized NORMAL_ADAGRAD");
            kernel.Compute(args);
            kernel.UpdateEmbedAda();
        } else {
            KERNEL_LOG_INFO("Running non-optimized NORMAL_ADAGRAD");
            kernel.Compute(args);
        }
    } else if (TILING_KEY_IS(2)) {  // NORMAL_ADAM
        KERNEL_LOG_INFO("Executing NORMAL_ADAM branch");
        BackwardCodegenAdamUnweightedExact::BackwardCodegenAdamUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized NORMAL_ADAM");
            kernel.Compute(args);
            kernel.UpdateEmbedAdam(args);
        } else {
            KERNEL_LOG_INFO("Running non-optimized NORMAL_ADAM");
            kernel.Compute(args);
        }
    } else if (TILING_KEY_IS(3)) {  // NORMAL_SGD
        KERNEL_LOG_INFO("Executing NORMAL_SGD branch");
        BackwardCodegenSgdUnweightedExact::BackwardCodegenSgdUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized NORMAL_SGD");
            kernel.Compute(args);
            kernel.UpdateEmbedSgd(args);
        } else {
            KERNEL_LOG_INFO("Running non-optimized NORMAL_SGD");
            kernel.Compute(args);
        }
    } else if (TILING_KEY_IS(4)) {
        KERNEL_LOG_INFO("Executing UNIQUE_ADAGRAD branch");
        BackwardCodegenUnweightedExactAdagradUnique::BackwardCodegenAdagradUnweightedExactKernelUnique kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized UNIQUE_ADAGRAD");
            kernel.Compute(args);
            kernel.AdagradScheduler();
        } else {
            KERNEL_LOG_INFO("Running non-optimized UNIQUE_ADAGRAD");
            kernel.Compute(args);
        }
    } else if (TILING_KEY_IS(5)) {
        KERNEL_LOG_INFO("Executing UNIQUE_ADAM branch");
        BackwardCodegenUnweightedAdamExactUnique::BackwardCodegenAdamUnweightedExactKernelUnique kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized UNIQUE_ADAM");
            kernel.Compute(args);
            kernel.AdamScheduler();
        } else {
            KERNEL_LOG_INFO("Running non-optimized UNIQUE_ADAM");
            kernel.Compute(args);
        }
    } else if (TILING_KEY_IS(6)) {  // ROWWISE_ADAGRAD
        KERNEL_LOG_INFO("Executing ROWWISE_ADAGRAD branch");
        BackwardCodegenRowwiseAdagradUnweightedExact::BackwardCodegenRowwiseAdagradUnweightedExactKernel kernel;
        if (tiling_data.useOptimize) {
            KERNEL_LOG_INFO("Running optimized ROWWISE_ADAGRAD");
            kernel.Compute(args);
            kernel.UpdateEmbedRowwiseAda();  // Rowwise Adagrad更新函数
        } else {
            KERNEL_LOG_INFO("Running non-optimized ROWWISE_ADAGRAD");
            kernel.Compute(args);
        }
    } else {
        KERNEL_LOG_ERROR("Unknown tiling key");
    }
    
    KERNEL_LOG_INFO("Kernel completed: backward_codegen_adagrad_unweighted_exact");
}