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

#include <cmath>
#include <cstdint>
#include <iostream>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "ops_log.h"
#include "get_table_range_op_tiling.h"

namespace {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 1;
constexpr int32_t MAX_WARPS = MAX_THREADS_PER_BLOCK / 32;
constexpr int32_t CACHE_ALIGN = 64;
}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    const gert::StorageShape* offsetsShape = context->GetInputShape(0);
    const gert::StorageShape* featureOffsetsShape = context->GetInputShape(1);
    const gert::Tensor* offsetsTensor = context->GetInputTensor(0);
    const gert::Tensor* featureOffsetsTensor = context->GetInputTensor(1);

    OPS_LOG_E_IF_NULL("offsetsShape", offsetsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("featureOffsetsShape", featureOffsetsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("offsetsTensor", offsetsTensor, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("featureOffsetsTensor", featureOffsetsTensor, return ge::GRAPH_FAILED);

    uint32_t offsetsDimNum = offsetsShape->GetOriginShape().GetDimNum();
    uint32_t featureOffsetsDimNum = featureOffsetsShape->GetOriginShape().GetDimNum();
    OPS_LOG_E_IF(offsetsDimNum != 1, context, return ge::GRAPH_FAILED,
                 "[ERROR]GetTableRange required input-0 (offsets) is 1D tensor");
    OPS_LOG_E_IF(featureOffsetsDimNum != 1, context, return ge::GRAPH_FAILED,
                 "[ERROR]GetTableRange required input-1 (featureOffsets) is 1D tensor");

    ge::DataType offsetsType = offsetsTensor->GetDataType();
    ge::DataType featureOffsetsType = featureOffsetsTensor->GetDataType();

    bool isInt32 = false;
    if (offsetsType == ge::DT_INT32 && featureOffsetsType == ge::DT_INT32) {
        isInt32 = true;
    } else if (offsetsType == ge::DT_INT64 && featureOffsetsType == ge::DT_INT64) {
        isInt32 = false;
    } else {
        OPS_LOG_E("GetTableRangeOp",
                  "[ERROR]GetTableRange only support int32/int64, and inputs must have same dtype. offsets type: %d, "
                  "featureOffsets type: %d",
                  static_cast<int>(offsetsType), static_cast<int>(featureOffsetsType));
        return ge::GRAPH_FAILED;
    }

    const int64_t tableNum = context->GetInputShape(1)->GetOriginShape().GetShapeSize() - 1;
    const int64_t featureNumXBatch = context->GetInputShape(0)->GetOriginShape().GetShapeSize() - 1;
    OPS_LOG_E_IF(tableNum < 0, context, return ge::GRAPH_FAILED, "[ERROR]tableNum must be >=0, but get %ld",
                 static_cast<long>(tableNum));
    OPS_LOG_E_IF(featureNumXBatch < 0, context, return ge::GRAPH_FAILED,
                 "[ERROR]featureNumXBatch must be >=0, but get %ld", static_cast<long>(featureNumXBatch));

    // 计算核心任务数：tableNum + 1
    size_t taskNum = static_cast<size_t>(tableNum + 1);
    OPS_LOG_E_IF(taskNum == 0, context, return ge::GRAPH_FAILED, "[ERROR]taskNum (tableNum+1) must be >=1");

    // 计算Block数
    size_t elementsPerBlock = MAX_THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREAD;
    size_t totalBlocks = (taskNum + elementsPerBlock - 1) / elementsPerBlock;

    platform_ascendc::PlatformAscendC ascendPlatform(context->GetPlatformInfo());
    size_t maxCores = ascendPlatform.GetCoreNumAiv();
    size_t coreNum = (totalBlocks < maxCores) ? totalBlocks : maxCores;

    OPS_LOG_E_IF(coreNum == 0, context, return ge::GRAPH_FAILED,
                 "[ERROR]no available AIV core (maxCores: %zu, totalBlocks: %zu)", maxCores, totalBlocks);
    int32_t blocksPerCore = static_cast<int32_t>(totalBlocks / coreNum);
    int32_t remainderBlocks = static_cast<int32_t>(totalBlocks % coreNum);

    // Workspace计算
    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL("workspaceSize", workspaceSize, return ge::GRAPH_FAILED);
    size_t systemWorkspacesSize = ascendPlatform.GetLibApiWorkSpaceSize();
    size_t userWorkspaceSize = 0;

    // Workspace总大小 = 系统工作空间 + 用户工作空间
    workspaceSize[0] = systemWorkspacesSize + ((userWorkspaceSize + CACHE_ALIGN - 1) / CACHE_ALIGN * CACHE_ALIGN);

    GetTableRangeTilingData tiling;
    tiling.set_totalLength(static_cast<int32_t>(taskNum));
    tiling.set_totalBlocks(static_cast<int32_t>(totalBlocks));
    tiling.set_blocksPerCore(blocksPerCore);
    tiling.set_remainderBlocks(remainderBlocks);
    tiling.set_tableNum(tableNum);
    tiling.set_featureNumXBatch(featureNumXBatch);
    tiling.set_isInt32(isInt32);

    OPS_LOG_E_IF_NULL("raw tilingData", context->GetRawTilingData(), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置Block维度（核心数）
    context->SetBlockDim(static_cast<int32_t>(coreNum));

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    const gert::Shape* offsetsShape = context->GetInputShape(0);
    const gert::Shape* featureOffsetsShape = context->GetInputShape(1);
    OPS_LOG_E_IF_NULL("offsetsShape", offsetsShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("featureOffsetsShape", featureOffsetsShape, return ge::GRAPH_FAILED);

    gert::Shape* tableRangeShape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL("tableRangeShape", tableRangeShape, return ge::GRAPH_FAILED);
    uint32_t featureOffsetsDimNum = featureOffsetsShape->GetDimNum();
    tableRangeShape->SetDimNum(featureOffsetsDimNum);
    for (uint32_t i = 0; i < featureOffsetsDimNum; ++i) {
        tableRangeShape->SetDim(i, featureOffsetsShape->GetDim(i));
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    ge::DataType offsetsType = context->GetInputDataType(0);
    ge::DataType featureOffsetsType = context->GetInputDataType(1);
    bool isSupportedType = (offsetsType == ge::DT_INT32 || offsetsType == ge::DT_INT64);

    OPS_LOG_E_IF(!isSupportedType, "GetTableRangeOp", return ge::GRAPH_FAILED,
                 "[ERROR]GetTableRangeOp only support input type int32/int64, but get offsets type %d",
                 static_cast<int>(offsetsType));

    OPS_LOG_E_IF(
        offsetsType != featureOffsetsType, "GetTableRangeOp", return ge::GRAPH_FAILED,
        "[ERROR]offsets and featureOffsets must have the same dtype, but get offsets type %d, featureOffsets type %d",
        static_cast<int>(offsetsType), static_cast<int>(featureOffsetsType));

    ge::graphStatus status = context->SetOutputDataType(0, offsetsType);

    OPS_LOG_E_IF(status != ge::GRAPH_SUCCESS, "GetTableRangeOp", return status,
                 "[ERROR]Set output tableRange data type failed");

    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GetTableRangeOp : public OpDef {
public:
    explicit GetTableRangeOp(const char* name) : OpDef(name)
    {
        this->Input("offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Input("featureOffsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("tableRange")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(GetTableRangeOp);
}  // namespace ops