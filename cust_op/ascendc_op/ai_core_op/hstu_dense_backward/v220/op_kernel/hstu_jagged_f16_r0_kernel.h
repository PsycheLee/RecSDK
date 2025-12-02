// /* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//         http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
//         limitations under the License.
// ==============================================================================*/


// #ifndef HSTU_JAGGED_F16_R0_KERNEL_H
// #define HSTU_JAGGED_F16_R0_KERNEL_H

// #include "hstu_dense_backward_kernel.h"
// #include "hstu_dense_backward_kernel_common.h"
// #include "hstu_mask.h"
// #include "hstu_split_core_policy.h"

// using HstuDenseBackward::BlockMaskParams;
// namespace HstuDenseBackward {

// template <typename oType>
// __aicore__ inline int64_t GetBatchSizeFromJaggedOffset(GlobalTensor<oType>& seqOffsetData, int32_t seqOffsetLens)
// {
//     if (seqOffsetLens <= 0) {
//         return 0;
//     }

//     // 二分法找出有效batch
//     int64_t maxValue = seqOffsetData.GetValue(seqOffsetLens - 1);
//     int64_t left = 0;
//     int64_t right = seqOffsetLens - 1;
//     int64_t firstMaxIdx = seqOffsetLens - 1;
//     while (left <= right) {
//         int64_t mid = left + (right - left) / 2;  // 二分法除以2找到剩余中间位置
//         if (seqOffsetData.GetValue(mid) == maxValue) {
//             firstMaxIdx = mid;
//             right = mid - 1;
//         } else if (seqOffsetData.GetValue(mid) < maxValue) {
//             left = mid + 1;
//         }
//     }

//     int64_t batchSize = static_cast<int64_t>(firstMaxIdx);
//     return batchSize;
// }

// struct JaggedTaskInfo {
//     int64_t taskId;        // 基本块任务id，参与临时存储块的偏移计算
//     int64_t batchId;       // 基本块batch id
//     int64_t headId;        // 基本块head id
//     int64_t rowId;         // 基本块在当前qk矩阵中的行id，基本单位为blockHeight
//     int64_t colId;         // 基本块在当前qk矩阵中的列id，基本单位为blockHeight
//     int64_t accumId;       // 基本块累加id，用来获取q/k/v梯度的累加位置
//     int64_t blockLimit;    // 基本块在当前batch_head下的最大block偏移，超过后需要切换block
//     int64_t curSeqLen;     // 当前计算块的序列长度
//     int64_t qkLeftOffset;  // 基本块qk/gv乘法的左矩阵内存偏移
//     int64_t qkRightOffset; // 基本块qk/gv乘法的右矩阵内存偏移
//     int64_t kGradLeftOffset; // 基本块q/k梯度计算的左矩阵内存偏移，v的左矩阵在缓存中，单独计算
//     int64_t vGradRightOffset; // 基本块q/k/v梯度计算的右矩阵内存偏移
//     int64_t qGradRightOffset; // 不带bias场景下基本块q梯度计算的右矩阵内存偏移
//     int64_t rowLine;          // 基本块需要计算的行数
//     int64_t colLine;          // 基本块需要计算的列数
// };

// template <typename qType, typename oType>
// class HstuDenseBackwardJaggedKernel{
// public:
//     __aicore__ inline HstuDenseBackwardJaggedKernel(Args& args) {
//         GET_TILING_DATA(tilingData, args.tiling);
//     }

//     __aicore__ inline void Compute(Args &args)
//     {
//         GET_TILING_DATA(tilingData, args.tiling);
//         backwardTilingData = &tilingData;
//         if (backwardTilingData == nullptr) {
//             return;
//         }
//         REGIST_MATMUL_OBJ(&this->pipe, GetSysWorkSpacePtr(), this->qkMatmul,
//                           &tilingData.qkMatmul, this->qGradMatmul,
//                           &tilingData.qGradMatmul, this->kGradMatmul,
//                           &tilingData.kGradMatmul, this->vGradMatmul,
//                           &tilingData.vGradMatmul);
//         uint64_t tilingPtr = reinterpret_cast<uint64_t>(args.tiling);
//         this->qkMatmul.SetUserDefInfo(tilingPtr);
//         this->qGradMatmul.SetUserDefInfo(tilingPtr);
//         this->kGradMatmul.SetUserDefInfo(tilingPtr);
//         this->vGradMatmul.SetUserDefInfo(tilingPtr);

//         this->Init(args);
//         this->PreInit(args);

//         this->ComputeJaggedFirst();
//         if (this->enableBias) {
//             this->ComputeJaggedSecond();
//         } else {
//             this->CopyQGradToOutput();
//         }
//     }

//     __aicore__ inline void Init(Args& args)
//     {
//         GET_TILING_DATA(tilingData, args.tiling);

//         GM_ADDR workspace = args.workspace;

//         batchSize = tilingData.batchSize;
//         seqLen = tilingData.seqLen;
//         headNum = tilingData.headNum;
//         headDim = tilingData.headDim;

//         maxSeqLen = tilingData.maxSeqLen;
//         biasGradSeqLen = tilingData.biasGradSeqLen;
//         siluScale = tilingData.siluScale;
//         targetGroupSize = tilingData.targetGroupSize;
//         alpha = tilingData.alpha;

//         blockHeight = tilingData.blockHeight;

//         maskType = tilingData.maskType;
//         enableBias = tilingData.enableBias;
//         enableContextMask = tilingData.enableContextMask;
//         enableTargetMask = tilingData.enableTargetMask;
//         isNormal = tilingData.isNormal;
//         aivNum = tilingData.aivNum;

//         rowBlockNum = (seqLen + blockHeight - 1) / blockHeight;
//         colBlockNum = (seqLen + blockHeight - 1) / blockHeight;
//         totalRowBlockNum = batchSize * headNum * rowBlockNum;
//         totalColBlockNum = batchSize * headNum * colBlockNum;
//         totalBlockNum = totalRowBlockNum * colBlockNum;

//         int64_t totalElementOfQ = batchSize * maxSeqLen * headNum * headDim;
//         int64_t totalElementOfAttnBias = batchSize * headNum * biasGradSeqLen * biasGradSeqLen;

//         grad.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.grad), totalElementOfQ);
//         q.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.q), totalElementOfQ);
//         k.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.k), totalElementOfQ);
//         v.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.v), totalElementOfQ);
//         if (enableBias) {
//             attnBias.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.attnBias), totalElementOfAttnBias);
//         }
//         if (enableContextMask) {
//             numContextGt.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.numContext), batchSize);
//         }
//         if (enableTargetMask) {
//             numTargetGt.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.numTarget), batchSize);
//         }
//         if (IfMask(maskType, MaskType::MASK_CUSTOM)) {
//             mask.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.mask), totalElementOfAttnBias);
//         }

//         qGrad.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.qGrad), totalElementOfQ);
//         kGrad.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.kGrad), totalElementOfQ);
//         vGrad.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.vGrad), totalElementOfQ);
//         if (isNormal || enableBias) {
//             attnBiasGrad.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(args.attnBiasGrad), totalElementOfAttnBias);
//         }

//         int64_t qkMatmulTempSpace = blockHeight * blockHeight;
//         int64_t gvMatmulTempSpace = blockHeight * blockHeight;
//         int64_t vGradAccumTempSpace = blockHeight * headDim;
//         int64_t kGradAccumTempSpace = blockHeight * headDim;
//         int64_t scoreTempSpace = blockHeight * blockHeight;
//         int64_t maskTempSpace = blockHeight * blockHeight;
//         int64_t biasGradTempSpace = blockHeight * blockHeight;
//         int64_t qGradAccumTempSpace = batchSize * headNum * maxSeqLen * headDim;

//         int64_t totalTempSpaceForOneVec =
//             MID_USE_TIMES * ((vGradAccumTempSpace + kGradAccumTempSpace) * sizeof(float) +
//                              (qkMatmulTempSpace + gvMatmulTempSpace + scoreTempSpace) * sizeof(qType)) +
//             maskTempSpace * sizeof(qType);

//         if (!isNormal && !enableBias) {
//             totalTempSpaceForOneVec += biasGradTempSpace * sizeof(qType) * MID_USE_TIMES;
//         }

//         curAICWorkspace = reinterpret_cast<__gm__ uint8_t*>(workspace) + GetBlockIdx() * totalTempSpaceForOneVec;

//         qkTemp.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), qkMatmulTempSpace * MID_USE_TIMES);
//         curAICWorkspace += qkMatmulTempSpace * sizeof(qType) * MID_USE_TIMES;

//         gvTemp.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), gvMatmulTempSpace * MID_USE_TIMES);
//         curAICWorkspace += gvMatmulTempSpace * sizeof(qType) * MID_USE_TIMES;

//         scoreTemp.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), scoreTempSpace * MID_USE_TIMES);
//         curAICWorkspace += scoreTempSpace * sizeof(qType) * MID_USE_TIMES;

//         vGradAccumTemp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(curAICWorkspace),
//                                        vGradAccumTempSpace * MID_USE_TIMES);
//         curAICWorkspace += vGradAccumTempSpace * sizeof(float) * MID_USE_TIMES;

//         kGradAccumTemp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(curAICWorkspace),
//                                        kGradAccumTempSpace * MID_USE_TIMES);
//         curAICWorkspace += kGradAccumTempSpace * sizeof(float) * MID_USE_TIMES;

//         maskTemp.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace), maskTempSpace);
//         curAICWorkspace += maskTempSpace * sizeof(qType);

//         if (!isNormal && !enableBias) {
//             biasGradTemp.SetGlobalBuffer(reinterpret_cast<__gm__ qType*>(curAICWorkspace),
//                                          biasGradTempSpace * MID_USE_TIMES);
//             curAICWorkspace += biasGradTempSpace * sizeof(qType) * MID_USE_TIMES;

//             qGradAccumTemp.SetGlobalBuffer(
//                 reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) +
//                                                 aivNum * totalTempSpaceForOneVec),
//                 qGradAccumTempSpace);

//             // 所有核共享一片globalMemory，且存在累加操作，每次执行需要清理内存防止上次执行结果残留数据影响本次结果
//             // 多核执行后需要调用SyncAll保证多核间同步正常
//             int64_t unitClear = qGradAccumTempSpace / aivNum;
//             int64_t leftClear = qGradAccumTempSpace % aivNum;
//             uint64_t globalOffset = GetBlockIdx() * unitClear;
//             uint64_t clearLen = unitClear;
//             if (GetBlockIdx() == aivNum - 1) {
//                 clearLen += leftClear;
//             }
//             GlobalTensor<float> thisBlockQGrad;
//             thisBlockQGrad.SetGlobalBuffer(
//                 reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) +
//                                                 aivNum * totalTempSpaceForOneVec + globalOffset * sizeof(float)),
//                 clearLen);
//             InitGlobalMemory(thisBlockQGrad, clearLen, static_cast<float>(0));
//             SyncAll();
//         }

//         vecOnceDataNum = DATA_ALIGN_BYTES / sizeof(float) * blockHeight;
//         pipe.InitBuffer(queueVecScoreQK, USE_BUFFER_NUM, vecOnceDataNum * sizeof(float));
//         pipe.InitBuffer(queueVecScoreGV, USE_BUFFER_NUM, vecOnceDataNum * sizeof(float));
//         pipe.InitBuffer(queueVecScoreMask, USE_BUFFER_NUM, vecOnceDataNum * sizeof(float));
//         pipe.InitBuffer(queueVecScoreBias, USE_BUFFER_NUM, vecOnceDataNum * sizeof(float));

//         pipe.InitBuffer(queueOutputScore, USE_BUFFER_NUM, vecOnceDataNum * sizeof(qType));
//         pipe.InitBuffer(queueOutputBias, USE_BUFFER_NUM, vecOnceDataNum * sizeof(qType));
//         pipe.InitBuffer(queueOutputTemp, USE_BUFFER_NUM, vecOnceDataNum * sizeof(qType));

//         CreateMask();
//     }
//     __aicore__ inline void PreInit(Args& args)
//     {
//         const int blockId = GetBlockIdx();
//         seqOffsetsGt.SetGlobalBuffer(reinterpret_cast<__gm__ oType*>(args.seqOffset), this->batchSize + 1);
//         this->batchSize = GetBatchSizeFromJaggedOffset(seqOffsetsGt, this->batchSize + 1);
//         ASCENDC_ASSERT((this->batchSize > 0 && this->batchSize <= MAX_BATCH_SIZE),
//                        "batchSize exceed limit of (0, 20480]\n");

//         int64_t bxn = this->batchSize * this->headNum;
//         auto coreNum = backwardTilingData->aivNum;

//         auto taskAssigner =
//             BlockTaskAssign(seqOffsetsGt, coreNum, this->blockHeight, this->batchSize, this->headNum);
//         int colBlock[2] = {0};
//         int rowBlock[2] = {0};
//         if (this->maskType == static_cast<int32_t>(MaskType::MASK_TRIL)) {
//             taskAssigner.ComputeCausal(colBlock, blockId, true);
//             taskAssigner.ComputeCausal(rowBlock, blockId, false);
//         } else {
//             taskAssigner.Compute(colBlock, blockId, true);
//             rowBlock[0] = colBlock[0];
//             rowBlock[1] = colBlock[1];
//         }

//         startColBlock = colBlock[0];
//         endColBlock = colBlock[1];
//         startRowBlock = rowBlock[0];
//         endRowBlock = rowBlock[1];
//     }

//     __aicore__ inline void GenerateFirstTask(bool isCol = true)
//     {
//         int64_t batchId = 0;
//         uint32_t curSeqLen = 0;
//         uint32_t curBatchStartBlock = 0;
//         int64_t startBlock = 0;
//         if (isCol) {
//             startBlock = startColBlock;
//         } else {
//             startBlock = startRowBlock;
//         }

//         while (batchId < MAX_BATCH_SIZE) {
//             curSeqLen = seqOffsetsGt.GetValue(batchId + 1) - seqOffsetsGt.GetValue(batchId);
//             auto curBatchBlock = this->headNum * ((curSeqLen + this->blockHeight - 1) / this->blockHeight);
//             if (curBatchStartBlock + curBatchBlock > startBlock) {
//                 break;
//             }
//             curBatchStartBlock += curBatchBlock;
//             batchId++;
//         }

//         int64_t curBlockIdInBatch = startBlock - curBatchStartBlock;
//         auto curHeadBlock = (curSeqLen + this->blockHeight - 1) / this->blockHeight;

//         int64_t headId = curBlockIdInBatch / curHeadBlock;

//         if (isCol) {
//             computeTaskInfo[0].rowId = 0;
//             computeTaskInfo[0].colId = curBlockIdInBatch % curHeadBlock;
//             computeTaskInfo[0].colLine = curSeqLen - computeTaskInfo[0].colId * this->blockHeight;
//             if (computeTaskInfo[0].colLine > this->blockHeight) {
//                 computeTaskInfo[0].colLine = this->blockHeight;
//             }
//         } else {
//             computeTaskInfo[0].rowId = curBlockIdInBatch % curHeadBlock;
//             computeTaskInfo[0].colId = 0;
//             computeTaskInfo[0].rowLine = curSeqLen - computeTaskInfo[0].rowId * this->blockHeight;
//             if (computeTaskInfo[0].rowLine > this->blockHeight) {
//                 computeTaskInfo[0].rowLine = this->blockHeight;
//             }
//         }

//         computeTaskInfo[0].taskId = 0;
//         computeTaskInfo[0].batchId = batchId;
//         computeTaskInfo[0].headId = headId;
//         computeTaskInfo[0].accumId = 0;
//         computeTaskInfo[0].blockLimit = curHeadBlock;
//         computeTaskInfo[0].curSeqLen = curSeqLen;
//     }

//     __aicore__ inline void UpdateNextBlock(int64_t taskId, bool isCol = true)
//     {
//         int64_t lastTask = (taskId - 1) % COMPUTE_PIPE_NUM;
//         int64_t curTask = taskId % COMPUTE_PIPE_NUM;

//         if (isCol) {
//             computeTaskInfo[curTask].colId += 1;
//             if (computeTaskInfo[curTask].colId == computeTaskInfo[lastTask].blockLimit) {
//                 computeTaskInfo[curTask].colId = 0;
//                 computeTaskInfo[curTask].headId += 1;
//             }
//             computeTaskInfo[curTask].rowId = 0;
//         } else {
//             computeTaskInfo[curTask].rowId += 1;
//             if (computeTaskInfo[curTask].rowId == computeTaskInfo[lastTask].blockLimit) {
//                 computeTaskInfo[curTask].rowId = 0;
//                 computeTaskInfo[curTask].headId += 1;
//             }
//             computeTaskInfo[curTask].colId = 0;
//         }

//         if (computeTaskInfo[curTask].headId == this->headNum) {
//             computeTaskInfo[curTask].headId = 0;
//             computeTaskInfo[curTask].batchId += 1;

//             uint32_t curSeqLen =
//                 seqOffsetsGt.GetValue(computeTaskInfo[curTask].batchId + 1) -
//                 seqOffsetsGt.GetValue(computeTaskInfo[curTask].batchId);
//             auto curHeadBlock = (curSeqLen + this->blockHeight - 1) / this->blockHeight;

//             computeTaskInfo[curTask].blockLimit = curHeadBlock;
//             computeTaskInfo[curTask].curSeqLen = curSeqLen;
//         }

//         if (isCol) {
//             computeTaskInfo[curTask].colLine =
//                 computeTaskInfo[curTask].curSeqLen - computeTaskInfo[curTask].colId * this->blockHeight;
//             if (computeTaskInfo[curTask].colLine > this->blockHeight) {
//                 computeTaskInfo[curTask].colLine = this->blockHeight;
//             }
//         } else {
//             computeTaskInfo[curTask].rowLine =
//                 computeTaskInfo[curTask].curSeqLen - computeTaskInfo[curTask].rowId * this->blockHeight;
//             if (computeTaskInfo[curTask].rowLine > this->blockHeight) {
//                 computeTaskInfo[curTask].rowLine = this->blockHeight;
//             }
//         }

//         computeTaskInfo[curTask].accumId += 1;
//     }

//     __aicore__ inline void CalcBaseOffsetsJagged(int64_t taskId, bool isCol = true)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         computeTaskInfo[curTaskId].qkLeftOffset =
//             seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//             computeTaskInfo[curTaskId].rowId * this->blockHeight * this->headNum * this->headDim +
//             computeTaskInfo[curTaskId].headId * this->headDim;

//         computeTaskInfo[curTaskId].qkRightOffset =
//             seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//             computeTaskInfo[curTaskId].colId * this->blockHeight * this->headNum * this->headDim +
//             computeTaskInfo[curTaskId].headId * this->headDim;

//         if (this->enableBias) {
//             computeTaskInfo[curTaskId].kGradLeftOffset =
//                 computeTaskInfo[curTaskId].batchId * this->headNum * this->biasGradSeqLen * this->biasGradSeqLen +
//                 computeTaskInfo[curTaskId].headId * this->biasGradSeqLen * this->biasGradSeqLen +
//                 computeTaskInfo[curTaskId].rowId * this->blockHeight * this->biasGradSeqLen +
//                 computeTaskInfo[curTaskId].colId * this->blockHeight;
//         } else {
//             computeTaskInfo[curTaskId].kGradLeftOffset =
//                 (taskId % MID_USE_TIMES) * this->blockHeight * this->blockHeight;
//         }

//         if (isCol) {
//             computeTaskInfo[curTaskId].vGradRightOffset =
//                 seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//                 computeTaskInfo[curTaskId].rowId * this->blockHeight * this->headNum * this->headDim +
//                 computeTaskInfo[curTaskId].headId * this->headDim;

//             if (!this->enableBias) {
//                 computeTaskInfo[curTaskId].qGradRightOffset =
//                     seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//                     computeTaskInfo[curTaskId].colId * this->blockHeight * this->headNum * this->headDim +
//                     computeTaskInfo[curTaskId].headId * this->headDim;
//             }

//             computeTaskInfo[curTaskId].rowLine =
//                 computeTaskInfo[curTaskId].curSeqLen - computeTaskInfo[curTaskId].rowId * this->blockHeight;
//             if (computeTaskInfo[curTaskId].rowLine > this->blockHeight) {
//                 computeTaskInfo[curTaskId].rowLine = this->blockHeight;
//             }
//         } else {
//             computeTaskInfo[curTaskId].vGradRightOffset =
//                 seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//                 computeTaskInfo[curTaskId].colId * this->blockHeight * this->headNum * this->headDim +
//                 computeTaskInfo[curTaskId].headId * this->headDim;

//             computeTaskInfo[curTaskId].colLine =
//                 computeTaskInfo[curTaskId].curSeqLen - computeTaskInfo[curTaskId].colId * this->blockHeight;
//             if (computeTaskInfo[curTaskId].colLine > this->blockHeight) {
//                 computeTaskInfo[curTaskId].colLine = this->blockHeight;
//             }
//         }
//     }

//     __aicore__ inline void DoJaggedQKMatmul(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midResultIdx = taskId % MID_USE_TIMES;
//         int64_t outOffset = midResultIdx * this->blockHeight * this->blockHeight;

//         this->qkMatmul.SetTail(computeTaskInfo[curTaskId].rowLine, computeTaskInfo[curTaskId].colLine, this->headDim);
//         this->DoQKMatmulImpl(computeTaskInfo[curTaskId].qkLeftOffset,
//                              computeTaskInfo[curTaskId].qkRightOffset,
//                              outOffset);
//     }

//     __aicore__ inline void DoJaggedGVMatmul(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midResultIdx = taskId % MID_USE_TIMES;
//         int64_t outOffset = midResultIdx * this->blockHeight * this->blockHeight;

//         this->qkMatmul.SetTail(computeTaskInfo[curTaskId].rowLine, computeTaskInfo[curTaskId].colLine, this->headDim);
//         this->DoGVMatmulImpl(computeTaskInfo[curTaskId].qkLeftOffset,
//                              computeTaskInfo[curTaskId].qkRightOffset,
//                              outOffset);
//     }

//     __aicore__ inline void DoJaggedQGradMatmul(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midAccumIdx = computeTaskInfo[curTaskId].accumId % MID_USE_TIMES;
//         int64_t outOffset = midAccumIdx * this->blockHeight * this->headDim;
//         int64_t qGradRightOffset = computeTaskInfo[curTaskId].vGradRightOffset;

//         if (!this->enableBias) {
//             outOffset =
//                 seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum * this->headDim +
//                 computeTaskInfo[curTaskId].headId * computeTaskInfo[curTaskId].curSeqLen * this->headDim +
//                 computeTaskInfo[curTaskId].rowId * this->blockHeight * this->headDim;
//             qGradRightOffset = computeTaskInfo[curTaskId].qGradRightOffset;
//         }

//         bool isNew = computeTaskInfo[curTaskId].colId == 0;

//         this->qGradMatmul.SetTail(
//             computeTaskInfo[curTaskId].rowLine, this->headDim, computeTaskInfo[curTaskId].colLine);
//         this->DoQGradMatmulImpl(computeTaskInfo[curTaskId].kGradLeftOffset, qGradRightOffset, outOffset, isNew);
//     }

//     __aicore__ inline void DoJaggedKGradMatmul(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midAccumIdx = computeTaskInfo[curTaskId].accumId % MID_USE_TIMES;
//         int64_t outOffset = midAccumIdx * this->blockHeight * this->headDim;

//         bool isNew = false;
//         if (IfMask(this->maskType, MaskType::MASK_TRIL)) {
//             isNew = this->blockMaskParams[curTaskId].IsFirstBlockNeedOverride();
//         } else {
//             isNew = computeTaskInfo[curTaskId].rowId == 0;
//         }

//         this->kGradMatmul.SetTail(
//             computeTaskInfo[curTaskId].colLine, this->headDim, computeTaskInfo[curTaskId].rowLine);
//         this->DoKGradMatmulImpl(computeTaskInfo[curTaskId].kGradLeftOffset,
//                                 computeTaskInfo[curTaskId].vGradRightOffset,
//                                 outOffset, isNew);
//     }

//     __aicore__ inline void DoJaggedVGradMatmul(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midResultIdx = taskId % MID_USE_TIMES;
//         int64_t midAccumIdx = computeTaskInfo[curTaskId].accumId % MID_USE_TIMES;

//         int64_t scoreTempOffset = midResultIdx * this->blockHeight * this->blockHeight;
//         int64_t outOffset = midAccumIdx * this->blockHeight * this->headDim;

//         bool isNew = false;
//         if (IfMask(this->maskType, MaskType::MASK_TRIL)) {
//             isNew = this->blockMaskParams[curTaskId].IsFirstBlockNeedOverride();
//         } else {
//             isNew = computeTaskInfo[curTaskId].rowId == 0;
//         }

//         this->vGradMatmul.SetTail(
//             computeTaskInfo[curTaskId].colLine, this->headDim, computeTaskInfo[curTaskId].rowLine);
//         this->DoVGradMatmulImpl(scoreTempOffset,
//                                 computeTaskInfo[curTaskId].vGradRightOffset,
//                                 outOffset, isNew);
//     }

//     __aicore__ inline void VecScoreJagged(int64_t taskId)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t attnBiasOffset =
//             computeTaskInfo[curTaskId].batchId * this->headNum * this->biasGradSeqLen * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].headId * this->biasGradSeqLen * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].rowId * this->blockHeight * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].colId * this->blockHeight;
//         int64_t attnBiasDiagonalOffset =
//             computeTaskInfo[curTaskId].batchId * this->headNum * this->biasGradSeqLen * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].headId * this->biasGradSeqLen * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].colId * this->blockHeight * this->biasGradSeqLen +
//             computeTaskInfo[curTaskId].rowId * this->blockHeight;

//         int64_t maskOffset = 0;
//         if (IfMask(this->maskType, MaskType::MASK_CUSTOM)) {
//             maskOffset = computeTaskInfo[curTaskId].batchId * this->headNum * this->maxSeqLen * this->maxSeqLen +
//                          computeTaskInfo[curTaskId].headId * this->maxSeqLen * this->maxSeqLen +
//                          computeTaskInfo[curTaskId].rowId * this->blockHeight * this->maxSeqLen +
//                          computeTaskInfo[curTaskId].colId * this->blockHeight;
//         }

//         bool useMask = false;
//         if (IfMask(this->maskType, MaskType::MASK_TRIL)) {
//             useMask = this->blockMaskParams[curTaskId].NeedMask();
//         } else if (IfMask(this->maskType, MaskType::MASK_CUSTOM)) {
//             useMask = true;
//         }

//         this->VecScoreImpl(taskId, attnBiasOffset, attnBiasDiagonalOffset, maskOffset,
//                            computeTaskInfo[curTaskId].rowLine, computeTaskInfo[curTaskId].colLine, useMask);
//     }

//     __aicore__ inline void DoTransJagged(
//         int64_t taskId, GlobalTensor<float> from, GlobalTensor<qType> to, bool isCol = true)
//     {
//         int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//         int64_t midResultIdx = computeTaskInfo[curTaskId].accumId % MID_USE_TIMES;
//         int64_t fromOffset = midResultIdx * this->blockHeight * this->headDim;
//         int64_t toOffset = 0;
//         int64_t total = 0;
//         if (isCol) {
//             toOffset = seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum *
//                        this->headDim + computeTaskInfo[curTaskId].colId * this->blockHeight * this->headNum *
//                        this->headDim + computeTaskInfo[curTaskId].headId * this->headDim;
//             total = computeTaskInfo[curTaskId].colLine * this->headDim;
//         } else {
//             toOffset = seqOffsetsGt.GetValue(computeTaskInfo[curTaskId].batchId) * this->headNum *
//                        this->headDim + computeTaskInfo[curTaskId].rowId * this->blockHeight * this->headNum *
//                        this->headDim + computeTaskInfo[curTaskId].headId * this->headDim;
//             total = computeTaskInfo[curTaskId].rowLine * this->headDim;
//         }

//         this->DoTransImpl(from, to, fromOffset, toOffset, total);
//     }

//     __aicore__ inline void FirstJaggedStagePipeline(int64_t taskId)
//     {
//         DoJaggedQKMatmul(taskId);
//         DoJaggedGVMatmul(taskId);
//         if (taskId > 1) {
//             DoJaggedVGradMatmul(taskId - TWO);
//             DoJaggedKGradMatmul(taskId - TWO);
//             if (!this->enableBias) {
//                 DoJaggedQGradMatmul(taskId - TWO);
//             }
//         }
//         if (taskId > 0) {
//             VecScoreJagged(taskId - 1);
//         }

//         this->qkMatmul.WaitIterateAll();
//         this->qkMatmul.End();
//         this->qkMatmul.WaitIterateAll();
//         this->qkMatmul.End();
//         if (taskId > 1) {
//             this->vGradMatmul.WaitIterateAll();
//             this->vGradMatmul.End();
//             this->kGradMatmul.WaitIterateAll();
//             this->kGradMatmul.End();
//             if (!this->enableBias) {
//                 this->qGradMatmul.WaitIterateAll();
//                 this->qGradMatmul.End();
//             }
//             if (computeTaskInfo[(taskId - TWO) % COMPUTE_PIPE_NUM].accumId !=
//                 computeTaskInfo[(taskId - 1) % COMPUTE_PIPE_NUM].accumId) {
//                 DoTransJagged(taskId - TWO, this->vGradAccumTemp, this->vGrad);
//                 DoTransJagged(taskId - TWO, this->kGradAccumTemp, this->kGrad);
//             }
//         }
//     }

//     __aicore__ inline void FirstJaggedStageEnding(int64_t taskId)
//     {
//         if (taskId > 1) {
//             DoJaggedVGradMatmul(taskId - TWO);
//             DoJaggedKGradMatmul(taskId - TWO);
//             if (!this->enableBias) {
//                 DoJaggedQGradMatmul(taskId - TWO);
//             }
//             VecScoreJagged(taskId - 1);
//             this->vGradMatmul.WaitIterateAll();
//             this->vGradMatmul.End();
//             this->kGradMatmul.WaitIterateAll();
//             this->kGradMatmul.End();
//             if (!this->enableBias) {
//                 this->qGradMatmul.WaitIterateAll();
//                 this->qGradMatmul.End();
//             }
//             if (computeTaskInfo[(taskId - TWO) % COMPUTE_PIPE_NUM].accumId !=
//                 computeTaskInfo[(taskId - 1) % COMPUTE_PIPE_NUM].accumId) {
//                 DoTransJagged(taskId - TWO, this->vGradAccumTemp, this->vGrad);
//                 DoTransJagged(taskId - TWO, this->kGradAccumTemp, this->kGrad);
//             }

//             DoJaggedVGradMatmul(taskId - 1);
//             DoJaggedKGradMatmul(taskId - 1);
//             if (!this->enableBias) {
//                 DoJaggedQGradMatmul(taskId - 1);
//             }
//             this->vGradMatmul.WaitIterateAll();
//             this->vGradMatmul.End();
//             this->kGradMatmul.WaitIterateAll();
//             this->kGradMatmul.End();
//             if (!this->enableBias) {
//                 this->qGradMatmul.WaitIterateAll();
//                 this->qGradMatmul.End();
//             }
//             DoTransJagged(taskId - 1, this->vGradAccumTemp, this->vGrad);
//             DoTransJagged(taskId - 1, this->kGradAccumTemp, this->kGrad);
//         }

//         if (taskId == 1) {
//             VecScoreJagged(taskId - 1);
//             DoJaggedVGradMatmul(taskId - 1);
//             DoJaggedKGradMatmul(taskId - 1);
//             if (!this->enableBias) {
//                 DoJaggedQGradMatmul(taskId - 1);
//             }
//             this->vGradMatmul.WaitIterateAll();
//             this->vGradMatmul.End();
//             this->kGradMatmul.WaitIterateAll();
//             this->kGradMatmul.End();
//             if (!this->enableBias) {
//                 this->qGradMatmul.WaitIterateAll();
//                 this->qGradMatmul.End();
//             }
//             DoTransJagged(taskId - 1, this->vGradAccumTemp, this->vGrad);
//             DoTransJagged(taskId - 1, this->kGradAccumTemp, this->kGrad);
//         }
//     }

//     __aicore__ inline void ComputeJaggedFirst()
//     {
//         int64_t taskId = 0;

//         if (startColBlock >= endColBlock) {
//             return;
//         }

//         GenerateFirstTask();
//         for (auto gColId = startColBlock; gColId < endColBlock; gColId += 1) {
//             int64_t colId = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].colId;
//             int64_t rowLimit = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].blockLimit;

//             for (int64_t rowId = 0; rowId < rowLimit; rowId++) {
//                 auto& args = this->computeTaskInfo[taskId % COMPUTE_PIPE_NUM];

//                 this->blockMaskParams[taskId % COMPUTE_PIPE_NUM] = {static_cast<uint32_t>(rowId),
//                                                                     static_cast<uint32_t>(colId),
//                                                                     static_cast<uint32_t>(args.curSeqLen),
//                                                                     this->blockHeight,
//                                                                     this->GetNumContext(args.batchId),
//                                                                     this->GetNumTarget(args.batchId),
//                                                                     this->targetGroupSize,
//                                                                     1};

//                 BlockMaskParams& maskinfo = this->blockMaskParams[taskId % COMPUTE_PIPE_NUM];
//                 if (IfMask(this->maskType, MaskType::MASK_TRIL) && maskinfo.NoComputation()) {
//                     continue;
//                 }

//                 int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//                 int64_t nextTaskId = (taskId + 1) % COMPUTE_PIPE_NUM;
//                 computeTaskInfo[curTaskId].rowId = rowId;
//                 CalcBaseOffsetsJagged(taskId);

//                 FirstJaggedStagePipeline(taskId);

//                 taskId += 1;
//                 computeTaskInfo[nextTaskId] = computeTaskInfo[curTaskId];
//                 computeTaskInfo[nextTaskId].taskId = taskId;
//             }

//             UpdateNextBlock(taskId);
//         }

//         FirstJaggedStageEnding(taskId);
//     }

//     __aicore__ inline void SecondJaggedStagePipeline(int64_t taskId)
//     {
//         DoJaggedQGradMatmul(taskId);
//         if (taskId > 0) {
//             if (computeTaskInfo[(taskId - 1) % COMPUTE_PIPE_NUM].accumId !=
//                 computeTaskInfo[taskId % COMPUTE_PIPE_NUM].accumId) {
//                 DoTransJagged(taskId - 1, this->kGradAccumTemp, this->qGrad, false);
//             }
//         }
//         this->qGradMatmul.WaitIterateAll();
//         this->qGradMatmul.End();
//     }

//     __aicore__ inline void ComputeJaggedSecond()
//     {
//         SyncAll();
//         if (startRowBlock >= endRowBlock) {
//             return;
//         }

//         int64_t taskId = 0;
//         GenerateFirstTask(false);
//         for (int64_t gRowId = startRowBlock; gRowId < endRowBlock; gRowId += 1) {
//             int64_t rowId = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].rowId;
//             int64_t colLimit = computeTaskInfo[taskId % COMPUTE_PIPE_NUM].blockLimit;

//             for (int64_t colId = 0; colId < colLimit; colId++) {
//                 auto args = this->computeTaskInfo[taskId % COMPUTE_PIPE_NUM];
//                 this->blockMaskParams[taskId % COMPUTE_PIPE_NUM] = {static_cast<uint32_t>(rowId),
//                                                                     static_cast<uint32_t>(colId),
//                                                                     static_cast<uint32_t>(args.curSeqLen),
//                                                                     this->blockHeight,
//                                                                     this->GetNumContext(args.batchId),
//                                                                     this->GetNumTarget(args.batchId),
//                                                                     this->targetGroupSize,
//                                                                     1};
//                 BlockMaskParams& maskinfo = this->blockMaskParams[taskId % COMPUTE_PIPE_NUM];
//                 if (IfMask(this->maskType, MaskType::MASK_TRIL) && maskinfo.NoComputation()) {
//                     continue;
//                 }

//                 int64_t curTaskId = taskId % COMPUTE_PIPE_NUM;
//                 int64_t nextTaskId = (taskId + 1) % COMPUTE_PIPE_NUM;
//                 computeTaskInfo[curTaskId].colId = colId;
//                 CalcBaseOffsetsJagged(curTaskId, false);

//                 SecondJaggedStagePipeline(taskId);

//                 taskId++;
//                 computeTaskInfo[nextTaskId] = computeTaskInfo[curTaskId];
//                 computeTaskInfo[nextTaskId].taskId = taskId;
//             }
//             UpdateNextBlock(taskId, false);
//         }

//         if (taskId > 0) {
//             DoTransJagged(taskId - 1, this->kGradAccumTemp, this->qGrad, false);
//         }
//     }

//     __aicore__ inline void CopyQGradToOutput()
//     {
//         SyncAll();
//         this->DoCopyQGrad(seqOffsetsGt);
//     }
    
//     GM_ADDR curAICWorkspace;

//     // Shape
//     int64_t batchSize;
//     int64_t seqLen;
//     int64_t headNum;
//     int64_t headDim;
//     int64_t maxSeqLen;
//     int64_t biasGradSeqLen;
//     int64_t blockHeight;

//     // Attr
//     int32_t maskType;
//     int32_t enableBias;
//     int32_t enableContextMask;
//     int32_t enableTargetMask;
//     float siluScale;

//     int32_t isNormal;
//     uint32_t aivNum;

//     // Tiling
//     int64_t rowBlockNum;
//     int64_t colBlockNum;
//     int64_t totalRowBlockNum;
//     int64_t totalColBlockNum;
//     int64_t totalBlockNum;

//     // task
//     BlockInfo taskInfo[COMPUTE_PIPE_NUM];

//     // MaskType
//     int64_t targetGroupSize;
//     float alpha;
//     BlockMaskParams blockMaskParams[COMPUTE_PIPE_NUM];

//     // Tpipe
//     TPipe pipe;

//     // vec score
//     int64_t vecOnceDataNum;
//     TQue<TPosition::VECIN, 1> queueVecScoreQK;
//     TQue<TPosition::VECIN, 1> queueVecScoreGV;
//     TQue<TPosition::VECIN, 1> queueVecScoreMask;
//     TQue<TPosition::VECIN, 1> queueVecScoreBias;

//     TQue<TPosition::VECOUT, 1> queueOutputScore;
//     TQue<TPosition::VECOUT, 1> queueOutputBias;
//     TQue<TPosition::VECOUT, 1> queueOutputTemp;

//     // Gt
//     GlobalTensor<qType> grad;
//     GlobalTensor<qType> q;
//     GlobalTensor<qType> k;
//     GlobalTensor<qType> v;
//     GlobalTensor<qType> attnBias;
//     GlobalTensor<qType> mask;
//     GlobalTensor<int64_t> numContextGt;
//     GlobalTensor<int64_t> numTargetGt;

//     GlobalTensor<qType> qGrad;
//     GlobalTensor<qType> kGrad;
//     GlobalTensor<qType> vGrad;
//     GlobalTensor<qType> attnBiasGrad;

//     GlobalTensor<qType> qkTemp;
//     GlobalTensor<qType> gvTemp;
//     GlobalTensor<qType> scoreTemp;
//     GlobalTensor<float> kGradAccumTemp;  // qGrad share temp space with kGrad
//     GlobalTensor<float> vGradAccumTemp;
//     GlobalTensor<qType> maskTemp;
//     GlobalTensor<float> qGradAccumTemp;
//     GlobalTensor<qType> biasGradTemp;

//     // Matmul
//     matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_NORM,
//                    matmul::MatmulCallBackFunc<nullptr, CopyQKA1<qType>, CopyQKB1<qType>>>
//         qkMatmul;

//     matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_NORM,
//                    matmul::MatmulCallBackFunc<nullptr, CopyQGradA1<qType>, CopyVGradB1<qType>>>
//         qGradMatmul;

//     matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_NORM,
//                    matmul::MatmulCallBackFunc<nullptr, CopyKGradA1<qType>, CopyVGradB1<qType>>>
//         kGradMatmul;

//     matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, true>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>,
//                    matmul::MatmulType<TPosition::GM, CubeFormat::ND, qType>, CFG_NORM,
//                    matmul::MatmulCallBackFunc<nullptr, nullptr, CopyVGradB1<qType>>>
//         vGradMatmul;

// protected:
//     uint32_t startColBlock;
//     uint32_t endColBlock;
//     uint32_t startRowBlock;
//     uint32_t endRowBlock;

//     JaggedTaskInfo computeTaskInfo[COMPUTE_PIPE_NUM];

//     HstuDenseBackwardTilingData* __restrict backwardTilingData {nullptr};
//     GlobalTensor<oType> seqOffsetsGt;
// };

// } // namespace HstuDenseBackward

// #endif