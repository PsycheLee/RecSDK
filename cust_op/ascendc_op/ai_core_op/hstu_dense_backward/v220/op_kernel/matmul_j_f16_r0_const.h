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

#ifndef MATMUL_CONSTEXPR_H
#define MATMUL_CONSTEXPR_H

#include <cstdint>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
/* fp16 rab 0的版本，qk和gv的shape是256x256x512,
 qgrad和kgrad的shape是256x512x128, vgrad的shape是256x512x128 */

using namespace AscendC;
using namespace matmul;

constexpr int BLOCK_HEIGHT_256 = 256;
constexpr int BLOCK_HEIGHT_128 = 128;
constexpr int BASIC_K_32 = 32;
constexpr int BASIC_K_64 = 64;
constexpr int MAX_BLOCK_DIM = 512;
constexpr int MATMUL_L1_SIZE = 524288;  // 512KB
constexpr int ALIGN_16 = 16;

constexpr MatmulConfigMode configMode = MatmulConfigMode::CONFIG_NORM;

// FTile Layout
constexpr MatmulShapeParams qkOrGvShapeFp16Params = {BLOCK_HEIGHT_256, BLOCK_HEIGHT_256, MAX_BLOCK_DIM,
                                                     BLOCK_HEIGHT_128, BLOCK_HEIGHT_256, BASIC_K_64};

constexpr MatmulShapeParams qGradShapeFp16Params = {BLOCK_HEIGHT_256, MAX_BLOCK_DIM, BLOCK_HEIGHT_256,
                                                    BLOCK_HEIGHT_128, BLOCK_HEIGHT_256, BASIC_K_64};

constexpr MatmulShapeParams kGradShapeFp16Params = {BLOCK_HEIGHT_256, MAX_BLOCK_DIM, BLOCK_HEIGHT_256,
                                                    BLOCK_HEIGHT_128, BLOCK_HEIGHT_256, BASIC_K_64};

constexpr MatmulShapeParams vGradShapeFp16Params = {BLOCK_HEIGHT_256, MAX_BLOCK_DIM, BLOCK_HEIGHT_256,
                                                    BLOCK_HEIGHT_128, BLOCK_HEIGHT_256, BASIC_K_64};

// MM Config
constexpr MatmulQuantParams quantParams = {false, false};
constexpr MatmulBatchParams batchParams = {false, BatchMode::NONE};
constexpr MatmulFuncParams qkFuncParams = {false, false};
constexpr MatmulFuncParams svFuncParams = {false, false};

constexpr MatmulConfig mmStaticConfigQKOrGVFp16 =
    GetMMConfig<configMode>(qkOrGvShapeFp16Params, quantParams, batchParams, qkFuncParams);
constexpr MatmulConfig mmStaticConfigQGradFp16 =
    GetMMConfig<configMode>(qGradShapeFp16Params, quantParams, batchParams, qkFuncParams);
constexpr MatmulConfig mmStaticConfigKGradFp16 =
    GetMMConfig<configMode>(kGradShapeFp16Params, quantParams, batchParams, qkFuncParams);
constexpr MatmulConfig mmStaticConfigVGradFp16 =
    GetMMConfig<configMode>(vGradShapeFp16Params, quantParams, batchParams, qkFuncParams);

template <typename qType, int64_t headNum, int64_t headDim>
__aicore__ inline void CopyQKA1_Strd(const LocalTensor<int8_t>& aMatrix, const __gm__ void* gm, int row, int col, int useM,
                                int useK, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)));

    uint16_t alignedUseM = AlignUp(useM, ALIGN_16);

    Nd2NzParams param{1, (uint16_t)useM, (uint16_t)useK, 0, (uint16_t)(headNum * headDim), alignedUseM, 1, 0};

    int64_t startIdx = row * qkOrGvShapeFp16Params.basicM * headNum * headDim + col * qkOrGvShapeFp16Params.basicK;
    DataCopy(aMatrix.ReinterpretCast<qType>(), globalGt[startIdx], param);
};

template <typename qType, int64_t headNum, int64_t headDim>
__aicore__ inline void CopyQKB1_Strd_Trans(const LocalTensor<int8_t>& bMatrix, const __gm__ void* gm, int row, int col, int useK,
                                int useN, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)));
    uint16_t alignedUseN = AlignUp(useN, ALIGN_16);

    Nd2NzParams param{1, (uint16_t)useN, (uint16_t)useK, 0, (uint16_t)(headNum * headDim), alignedUseN, 1, 0};

    int64_t startIdx = col * qkOrGvShapeFp16Params.basicN * headNum * headDim + row * qkOrGvShapeFp16Params.basicK;
    DataCopy(bMatrix.ReinterpretCast<qType>(), globalGt[startIdx], param);
};

// template <typename qType>
// __aicore__ inline void CopyQGradA1(const LocalTensor<int8_t>& aMatrix, const __gm__ void* gm, int row, int col,
//                                    int useM, int useK, const uint64_t tilingPtr, const uint64_t dataPtr)
// {
//     GlobalTensor<qType> globalGt;
//     globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)), useM * useK);
//     uint16_t alignedUseM = AlignUp(useM, ALIGN_16);

//     Nd2NzParams param{1, (uint16_t)useM, (uint16_t)useK, 0, (uint16_t)qGradShapeFp16Params.singleCoreM, alignedUseM, 1,
//                       0};

//     int64_t startIdx =
//         row * qGradShapeFp16Params.basicM * qGradShapeFp16Params.singleCoreM + col * qGradShapeFp16Params.basicK;
//     DataCopy(aMatrix.ReinterpretCast<qType>(), globalGt[startIdx], param);
// };

// template <typename qType>
// __aicore__ inline void CopyKGradA1(const LocalTensor<int8_t>& aMatrix, const __gm__ void* gm, int row, int col,
//                                    int useM, int useK, const uint64_t tilingPtr, const uint64_t dataPtr)
// {
//     GlobalTensor<qType> globalGt;
//     globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)), useK * useM);

//     int64_t copyBlockLen = kGradShapeFp16Params.singleCoreM;

//     uint16_t alignedUseK = AlignUp(useK, ALIGN_16);

//     Nd2NzParams param{1, (uint16_t)useK, (uint16_t)useM, 0, (uint16_t)kGradShapeFp16Params.singleCoreM, alignedUseK, 1,
//                       0};

//     int64_t startIdx =
//         col * kGradShapeFp16Params.basicK * kGradShapeFp16Params.singleCoreM + row * kGradShapeFp16Params.basicM;
//     DataCopy(aMatrix.ReinterpretCast<qType>(), globalGt[startIdx], param);
// };

template <typename qType, int64_t headNum, int64_t headDim>
__aicore__ inline void CopyVGradB1_Strd(const LocalTensor<int8_t>& bMatrix, const __gm__ void* gm, int row, int col,
                                   int useK, int useN, const uint64_t tilingPtr, const uint64_t dataPtr)
{
    GlobalTensor<qType> globalGt;
    globalGt.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(const_cast<__gm__ void*>(gm)));

    uint16_t alignedUseK = AlignUp(useK, ALIGN_16);

    Nd2NzParams param{1, (uint16_t)useK, (uint16_t)useN, 0, (uint16_t)(headNum * headDim), alignedUseK, 1, 0};

    int64_t startIdx = row * vGradShapeFp16Params.basicK * headNum * headDim + col * vGradShapeFp16Params.basicN;
    DataCopy(bMatrix.ReinterpretCast<qType>(), globalGt[startIdx], param);
};

#endif