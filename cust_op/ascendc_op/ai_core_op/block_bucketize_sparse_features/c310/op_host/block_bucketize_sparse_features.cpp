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

#include <cstdint>
#include <limits>

#include "block_bucketize_sparse_features_tiling.h"
#include "register/op_def_registry.h"
#include "ops_log.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr int32_t LENGTHS_INPUT_INDEX = 0;
constexpr int32_t INDICES_INPUT_INDEX = 1;
constexpr int32_t BLOCK_SIZES_INPUT_INDEX = 2;
constexpr int32_t WEIGHTS_INPUT_INDEX = 3;
constexpr int32_t BATCH_SIZE_PER_FEATURE_INPUT_INDEX = 4;
constexpr int32_t BLOCK_BUCKETIZE_POS_INPUT_INDEX = 5;
constexpr int32_t TOTAL_NUM_BLOCKS_INPUT_INDEX = 6;

constexpr int32_t OUTPUT_NEW_LENGTHS_INDEX = 0;
constexpr int32_t OUTPUT_NEW_INDICES_INDEX = 1;
constexpr int32_t OUTPUT_NEW_WEIGHTS_INDEX = 2;
constexpr int32_t OUTPUT_NEW_POS_INDEX = 3;
constexpr int32_t OUTPUT_UNBUCKETIZE_PERMUTE_INDEX = 4;

enum AttrIndex : int32_t {
    MY_SIZE_INDEX = 0,
    BUCKETIZE_POS_INDEX = 1,
    SEQUENCE_INDEX = 2,
    KEEP_ORIG_IDX_INDEX = 3,
    MAX_B_INDEX = 4,
};

constexpr int32_t EXPECTED_RANK = 1;
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 4;
constexpr int32_t SMALL_DATA_THRESHOLD_INT32 = 24 * MAX_THREADS_PER_BLOCK;
constexpr int32_t SMALL_DATA_THRESHOLD_INT64 = 44 * MAX_THREADS_PER_BLOCK;
constexpr uint32_t CACHE_ALIGN = 64;

inline int64_t ComputeTotalBlocks(int64_t totalLength, bool isInt32)
{
    if (totalLength <= 0) {
        return 0;
    }
    const int64_t smallThreshold = isInt32 ? SMALL_DATA_THRESHOLD_INT32 : SMALL_DATA_THRESHOLD_INT64;
    const int64_t perBlockCapacity = (totalLength <= smallThreshold)
        ? static_cast<int64_t>(MAX_THREADS_PER_BLOCK)
        : static_cast<int64_t>(MAX_THREADS_PER_BLOCK) * MAX_ELEMENTS_PER_THREAD;
    return (totalLength + perBlockCapacity - 1) / perBlockCapacity;
}

inline uint64_t ComputeBlockSumsBytes(int64_t totalLength, bool isInt32)
{
    const int64_t totalBlocks = ComputeTotalBlocks(totalLength, isInt32);
    if (totalBlocks <= 0) {
        return 0;
    }
    return static_cast<uint64_t>(totalBlocks) * CACHE_ALIGN;
}

} // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("lengthsShape", context->GetInputShape(LENGTHS_INPUT_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("indicesShape", context->GetInputShape(INDICES_INPUT_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("blockSizesShape", context->GetInputShape(BLOCK_SIZES_INPUT_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("lengthsTensor", context->GetInputTensor(LENGTHS_INPUT_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("indicesTensor", context->GetInputTensor(INDICES_INPUT_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("blockSizesTensor", context->GetInputTensor(BLOCK_SIZES_INPUT_INDEX), return ge::GRAPH_FAILED);

    const auto* lengthsShape = context->GetInputShape(LENGTHS_INPUT_INDEX);
    const auto* indicesShape = context->GetInputShape(INDICES_INPUT_INDEX);
    const auto* blockSizesShape = context->GetInputShape(BLOCK_SIZES_INPUT_INDEX);
    const auto lengthsStorageShape = lengthsShape->GetStorageShape();
    const auto indicesStorageShape = indicesShape->GetStorageShape();
    const auto blockSizesStorageShape = blockSizesShape->GetStorageShape();

    OPS_CHECK(lengthsStorageShape.GetDimNum() != EXPECTED_RANK,
        OPS_LOG_E("[ERROR]", "lengths must be 1D"), return ge::GRAPH_FAILED);
    OPS_CHECK(indicesStorageShape.GetDimNum() != EXPECTED_RANK,
        OPS_LOG_E("[ERROR]", "indices must be 1D"), return ge::GRAPH_FAILED);
    OPS_CHECK(blockSizesStorageShape.GetDimNum() != EXPECTED_RANK,
        OPS_LOG_E("[ERROR]", "block_sizes must be 1D"), return ge::GRAPH_FAILED);

    const int64_t lengthsSize = lengthsStorageShape.GetShapeSize();
    const int64_t indicesSize = indicesStorageShape.GetShapeSize();
    const int64_t numFeatures = blockSizesStorageShape.GetShapeSize();
    OPS_CHECK(lengthsSize <= 0 || indicesSize < 0 || numFeatures <= 0,
        OPS_LOG_E("[ERROR]", "Invalid tensor shapes for block bucketize"), return ge::GRAPH_FAILED);
    OPS_CHECK(lengthsSize % numFeatures != 0,
        OPS_LOG_E("[ERROR]", "lengths size must be divisible by block_sizes size"), return ge::GRAPH_FAILED);

    auto* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL("attrs", attrs, return ge::GRAPH_FAILED);

    const int64_t* mySizePtr = attrs->GetAttrPointer<int64_t>(MY_SIZE_INDEX);
    OPS_LOG_E_IF_NULL("my_size attr", mySizePtr, return ge::GRAPH_FAILED);
    const int64_t mySize = *mySizePtr;
    OPS_CHECK(mySize <= 0,
        OPS_LOG_E("[ERROR]", "my_size must be positive"), return ge::GRAPH_FAILED);

    const bool* bucketizePosPtr = attrs->GetAttrPointer<bool>(BUCKETIZE_POS_INDEX);
    OPS_LOG_E_IF_NULL("bucketize_pos attr", bucketizePosPtr, return ge::GRAPH_FAILED);

    const bool* sequencePtr = attrs->GetAttrPointer<bool>(SEQUENCE_INDEX);
    OPS_LOG_E_IF_NULL("sequence attr", sequencePtr, return ge::GRAPH_FAILED);

    const bool* keepOrigIdxPtr = attrs->GetAttrPointer<bool>(KEEP_ORIG_IDX_INDEX);
    OPS_LOG_E_IF_NULL("keep_orig_idx attr", keepOrigIdxPtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*keepOrigIdxPtr != false,
        OPS_LOG_E("[ERROR]", "keep_orig_idx=true is not supported yet"), return ge::GRAPH_FAILED);

    const int64_t* maxBPtr = attrs->GetAttrPointer<int64_t>(MAX_B_INDEX);
    OPS_LOG_E_IF_NULL("max_B attr", maxBPtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*maxBPtr != -1,
        OPS_LOG_E("[ERROR]", "max_B must be -1 in current implementation"), return ge::GRAPH_FAILED);

    const auto lengthsType = context->GetInputTensor(LENGTHS_INPUT_INDEX)->GetDataType();
    const auto indicesType = context->GetInputTensor(INDICES_INPUT_INDEX)->GetDataType();
    const auto blockSizesType = context->GetInputTensor(BLOCK_SIZES_INPUT_INDEX)->GetDataType();
    OPS_CHECK(lengthsType != indicesType || lengthsType != blockSizesType,
        OPS_LOG_E("[ERROR]", "lengths/indices/block_sizes must share dtype"), return ge::GRAPH_FAILED);

    const int64_t batchSize = lengthsSize / numFeatures;
    const int64_t newLengthsSize = lengthsSize * mySize;

    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* workspace = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL("workspace", workspace, return ge::GRAPH_FAILED);
    size_t systemWorkspaceSize = ascendPlatform.GetLibApiWorkSpaceSize();
    const bool isInt32 = (lengthsType == ge::DT_INT32);
    const uint32_t elementSize = isInt32 ? sizeof(int32_t) : sizeof(int64_t);
    const uint64_t workspaceElements =
        static_cast<uint64_t>(lengthsSize + 1) + static_cast<uint64_t>(newLengthsSize + 1) +
        static_cast<uint64_t>(newLengthsSize);
    const uint64_t baseWorkspaceBytes = workspaceElements * elementSize;
    const uint64_t blockSumsBytesForLengths = ComputeBlockSumsBytes(lengthsSize, isInt32);
    const uint64_t blockSumsBytesForNewLengths = ComputeBlockSumsBytes(newLengthsSize, isInt32);
    const uint64_t blockSumsBytes = (blockSumsBytesForLengths > blockSumsBytesForNewLengths) ?
        blockSumsBytesForLengths : blockSumsBytesForNewLengths;
    const uint64_t userWorkspaceSize = baseWorkspaceBytes + blockSumsBytes;
    workspace[0] = systemWorkspaceSize + userWorkspaceSize;
    const int64_t totalBlocksForLengths = ComputeTotalBlocks(lengthsSize, isInt32);
    const int64_t totalBlocksForNewLengths = ComputeTotalBlocks(newLengthsSize, isInt32);
    const int64_t totalBlocks = (totalBlocksForLengths > totalBlocksForNewLengths) ?
        totalBlocksForLengths : totalBlocksForNewLengths;
    const size_t maxCores = ascendPlatform.GetCoreNumAiv();
    size_t coreNum = (totalBlocks <= 0) ? 1 : (totalBlocks < static_cast<int64_t>(maxCores) ?
        static_cast<size_t>(totalBlocks) : maxCores);
    coreNum = (coreNum == 0) ? 1 : coreNum;

    BlockBucketizeSparseFeaturesTilingData tiling;
    tiling.set_lengthsSize(lengthsSize);
    tiling.set_indicesSize(indicesSize);
    tiling.set_numFeatures(numFeatures);
    tiling.set_batchSize(batchSize);
    tiling.set_mySize(mySize);
    tiling.set_newLengthsSize(newLengthsSize);
    tiling.set_isInt32(lengthsType == ge::DT_INT32);
    tiling.set_enableSequence(*sequencePtr);
    const auto* weightsTensor = context->GetInputTensor(WEIGHTS_INPUT_INDEX);
    tiling.set_enableWeights(weightsTensor != nullptr);
    tiling.set_enableBucketizePos(*bucketizePosPtr);

    context->SetBlockDim(coreNum);
    OPS_LOG_E_IF_NULL("raw tilingData", context->GetRawTilingData(), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    const auto* lengthsShape = context->GetInputShape(LENGTHS_INPUT_INDEX);
    const auto* indicesShape = context->GetInputShape(INDICES_INPUT_INDEX);
    const auto* weightsShape = context->GetInputShape(WEIGHTS_INPUT_INDEX);
    const auto* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL("lengthsShape", lengthsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("indicesShape", indicesShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("attrs", attrs, return ge::GRAPH_FAILED);

    auto* newLengthsShape = context->GetOutputShape(OUTPUT_NEW_LENGTHS_INDEX);
    auto* newIndicesShape = context->GetOutputShape(OUTPUT_NEW_INDICES_INDEX);
    auto* newWeightsShape = context->GetOutputShape(OUTPUT_NEW_WEIGHTS_INDEX);
    auto* newPosShape = context->GetOutputShape(OUTPUT_NEW_POS_INDEX);
    auto* unbucketizeShape = context->GetOutputShape(OUTPUT_UNBUCKETIZE_PERMUTE_INDEX);
    OPS_LOG_E_IF_NULL("newLengthsShape", newLengthsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("newIndicesShape", newIndicesShape, return ge::GRAPH_FAILED);

    const int64_t* mySizePtr = attrs->GetAttrPointer<int64_t>(MY_SIZE_INDEX);
    OPS_LOG_E_IF_NULL("my_size attr NULL", mySizePtr, return ge::GRAPH_FAILED);
    const int64_t mySize = *mySizePtr;
    const bool* sequencePtr = attrs->GetAttrPointer<bool>(SEQUENCE_INDEX);
    OPS_LOG_E_IF_NULL("sequence attr NULL", sequencePtr, return ge::GRAPH_FAILED);
    const bool* bucketizePosPtr = attrs->GetAttrPointer<bool>(BUCKETIZE_POS_INDEX);
    OPS_LOG_E_IF_NULL("bucketize_pos attr NULL", bucketizePosPtr, return ge::GRAPH_FAILED);
    const bool hasWeights = (weightsShape != nullptr);

    const int64_t lengthsSize = lengthsShape->GetDim(0);
    const int64_t indicesSize = indicesShape->GetDim(0);

    newLengthsShape->SetDimNum(EXPECTED_RANK);
    newLengthsShape->SetDim(0, lengthsSize * mySize);

    newIndicesShape->SetDimNum(EXPECTED_RANK);
    newIndicesShape->SetDim(0, indicesSize);
    if (newWeightsShape != nullptr) {
        newWeightsShape->SetDimNum(EXPECTED_RANK);
        newWeightsShape->SetDim(0, hasWeights ? indicesSize : 0);
    }
    if (newPosShape != nullptr) {
        newPosShape->SetDimNum(EXPECTED_RANK);
        newPosShape->SetDim(0, (*bucketizePosPtr) ? indicesSize : 0);
    }
    if (unbucketizeShape != nullptr) {
        unbucketizeShape->SetDimNum(EXPECTED_RANK);
        unbucketizeShape->SetDim(0, (*sequencePtr) ? indicesSize : 0);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    auto lengthsDtype = context->GetInputDataType(LENGTHS_INPUT_INDEX);
    auto indicesDtype = context->GetInputDataType(INDICES_INPUT_INDEX);
    auto weightsDtype = context->GetInputDataType(WEIGHTS_INPUT_INDEX);

    context->SetOutputDataType(OUTPUT_NEW_LENGTHS_INDEX, lengthsDtype);
    context->SetOutputDataType(OUTPUT_NEW_INDICES_INDEX, indicesDtype);
    context->SetOutputDataType(OUTPUT_NEW_WEIGHTS_INDEX, weightsDtype);
    context->SetOutputDataType(OUTPUT_NEW_POS_INDEX, indicesDtype);
    context->SetOutputDataType(OUTPUT_UNBUCKETIZE_PERMUTE_INDEX, indicesDtype);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class BlockBucketizeSparseFeatures : public OpDef {
public:
    explicit BlockBucketizeSparseFeatures(const char* name) : OpDef(name)
    {
        this->Input("lengths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("block_sizes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weights")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("batch_size_per_feature")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("block_bucketize_pos")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("total_num_blocks")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("new_lengths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("new_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("new_weights")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("new_pos")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("unbucketize_permute")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("my_size").Int();
        this->Attr("bucketize_pos").AttrType(OPTIONAL).Bool(false);
        this->Attr("sequence").AttrType(OPTIONAL).Bool(false);
        this->Attr("keep_orig_idx").AttrType(OPTIONAL).Bool(false);
        this->Attr("max_B").AttrType(OPTIONAL).Int(-1);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(BlockBucketizeSparseFeatures);
} // namespace ops
