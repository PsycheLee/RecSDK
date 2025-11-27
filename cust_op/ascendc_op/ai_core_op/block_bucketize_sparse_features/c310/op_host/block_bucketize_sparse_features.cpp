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
#include "ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr int32_t LENGTHS_INPUT_INDEX = 0;
constexpr int32_t INDICES_INPUT_INDEX = 1;
constexpr int32_t BLOCK_SIZES_INPUT_INDEX = 2;

constexpr int32_t OUTPUT_NEW_LENGTHS_INDEX = 0;
constexpr int32_t OUTPUT_NEW_INDICES_INDEX = 1;

enum AttrIndex : int32_t {
    MY_SIZE_INDEX = 0,
    BUCKETIZE_POS_INDEX = 1,
    SEQUENCE_INDEX = 2,
    KEEP_ORIG_IDX_INDEX = 3,
    MAX_B_INDEX = 4,
};

constexpr int32_t EXPECTED_RANK = 1;

inline bool IsIntTypeSupported(ge::DataType dtype)
{
    return dtype == ge::DT_INT32 || dtype == ge::DT_INT64;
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

    const int32_t* bucketizePosPtr = attrs->GetAttrPointer<int32_t>(BUCKETIZE_POS_INDEX);
    OPS_LOG_E_IF_NULL("bucketize_pos attr", bucketizePosPtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*bucketizePosPtr != 0,
        OPS_LOG_E("[ERROR]", "bucketize_pos=true is not supported yet"), return ge::GRAPH_FAILED);

    const int32_t* sequencePtr = attrs->GetAttrPointer<int32_t>(SEQUENCE_INDEX);
    OPS_LOG_E_IF_NULL("sequence attr", sequencePtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*sequencePtr != 0,
        OPS_LOG_E("[ERROR]", "sequence=true is not supported yet"), return ge::GRAPH_FAILED);

    const int32_t* keepOrigIdxPtr = attrs->GetAttrPointer<int32_t>(KEEP_ORIG_IDX_INDEX);
    OPS_LOG_E_IF_NULL("keep_orig_idx attr", keepOrigIdxPtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*keepOrigIdxPtr != 0,
        OPS_LOG_E("[ERROR]", "keep_orig_idx=true is not supported yet"), return ge::GRAPH_FAILED);

    const int32_t* maxBPtr = attrs->GetAttrPointer<int32_t>(MAX_B_INDEX);
    OPS_LOG_E_IF_NULL("max_B attr", maxBPtr, return ge::GRAPH_FAILED);
    OPS_CHECK(*maxBPtr != -1,
        OPS_LOG_E("[ERROR]", "max_B must be -1 in current implementation"), return ge::GRAPH_FAILED);

    const auto lengthsType = context->GetInputTensor(LENGTHS_INPUT_INDEX)->GetDataType();
    const auto indicesType = context->GetInputTensor(INDICES_INPUT_INDEX)->GetDataType();
    const auto blockSizesType = context->GetInputTensor(BLOCK_SIZES_INPUT_INDEX)->GetDataType();
    OPS_CHECK(!IsIntTypeSupported(lengthsType) || !IsIntTypeSupported(indicesType) ||
                  !IsIntTypeSupported(blockSizesType),
        OPS_LOG_E("[ERROR]", "Only int32/int64 are supported for block bucketize"),
        return ge::GRAPH_FAILED);
    OPS_CHECK(lengthsType != indicesType || lengthsType != blockSizesType,
        OPS_LOG_E("[ERROR]", "lengths/indices/block_sizes must share dtype"), return ge::GRAPH_FAILED);

    const int64_t batchSize = lengthsSize / numFeatures;
    const int64_t newLengthsSize = lengthsSize * mySize;

    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* workspace = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL("workspace", workspace, return ge::GRAPH_FAILED);
    size_t systemWorkspaceSize = ascendPlatform.GetLibApiWorkSpaceSize();
    const uint32_t elementSize = (lengthsType == ge::DT_INT32) ? sizeof(int32_t) : sizeof(int64_t);
    const uint64_t workspaceElements =
        static_cast<uint64_t>(lengthsSize + 1) + static_cast<uint64_t>(newLengthsSize + 1) +
        static_cast<uint64_t>(newLengthsSize);
    const uint64_t userWorkspaceSize = workspaceElements * elementSize;
    workspace[0] = systemWorkspaceSize + userWorkspaceSize;

    BlockBucketizeSparseFeaturesTilingData tiling;
    tiling.set_lengthsSize(lengthsSize);
    tiling.set_indicesSize(indicesSize);
    tiling.set_numFeatures(numFeatures);
    tiling.set_batchSize(batchSize);
    tiling.set_mySize(mySize);
    tiling.set_newLengthsSize(newLengthsSize);
    tiling.set_isInt32(lengthsType == ge::DT_INT32);

    context->SetBlockDim(1);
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
    const auto* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL("lengthsShape", lengthsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("indicesShape", indicesShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("attrs", attrs, return ge::GRAPH_FAILED);

    auto* newLengthsShape = context->GetOutputShape(OUTPUT_NEW_LENGTHS_INDEX);
    auto* newIndicesShape = context->GetOutputShape(OUTPUT_NEW_INDICES_INDEX);
    OPS_LOG_E_IF_NULL("newLengthsShape", newLengthsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("newIndicesShape", newIndicesShape, return ge::GRAPH_FAILED);

    const int64_t* mySizePtr = attrs->GetAttrPointer<int64_t>(MY_SIZE_INDEX);
    OPS_LOG_E_IF_NULL("my_size attr", mySizePtr, return ge::GRAPH_FAILED);
    const int64_t mySize = *mySizePtr;

    gert::Shape lengthsStorage = lengthsShape->GetStorageShape();
    gert::Shape indicesStorage = indicesShape->GetStorageShape();

    const int64_t lengthsSize = lengthsStorage.GetShapeSize();
    const int64_t indicesSize = indicesStorage.GetShapeSize();

    newLengthsShape->SetDimNum(EXPECTED_RANK);
    newLengthsShape->SetDim(0, lengthsSize * mySize);

    newIndicesShape->SetDimNum(EXPECTED_RANK);
    newIndicesShape->SetDim(0, indicesSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    auto lengthsDtype = context->GetInputDataType(LENGTHS_INPUT_INDEX);
    auto indicesDtype = context->GetInputDataType(INDICES_INPUT_INDEX);

    OPS_CHECK(!IsIntTypeSupported(lengthsDtype) || !IsIntTypeSupported(indicesDtype),
        OPS_LOG_E("[ERROR]", "Only int32/int64 are supported"), return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_NEW_LENGTHS_INDEX, lengthsDtype);
    context->SetOutputDataType(OUTPUT_NEW_INDICES_INDEX, indicesDtype);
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
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("block_sizes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("new_lengths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("new_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("my_size").AttrType(REQUIRED).Int(0);
        this->Attr("bucketize_pos").AttrType(OPTIONAL).Bool(false);
        this->Attr("sequence").AttrType(OPTIONAL).Bool(false);
        this->Attr("keep_orig_idx").AttrType(OPTIONAL).Bool(false);
        this->Attr("max_B").AttrType(REQUIRED).Int(-1);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDtype);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(BlockBucketizeSparseFeatures);

} // namespace ops
