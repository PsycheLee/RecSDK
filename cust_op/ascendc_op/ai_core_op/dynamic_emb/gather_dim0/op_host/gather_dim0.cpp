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

#include <cstdint>
#include <cmath>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "ops_log.h"
#include "gather_dim0_tiling.h"

namespace {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 4;
constexpr int32_t SMALL_DATA_THRESHOLD = 44 * MAX_THREADS_PER_BLOCK;
constexpr int32_t MAX_WARPS = MAX_THREADS_PER_BLOCK / 32;
constexpr int32_t CACHE_ALIGN = 64;
}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("inputShape", context->GetInputShape(0), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("inputTensor", context->GetInputTensor(0), return ge::GRAPH_FAILED);

    uint32_t inLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    uint32_t dataDim = context->GetInputShape(0)->GetStorageShape().GetDim(1);
    uint32_t indicesLength = context->GetInputShape(1)->GetOriginShape().GetShapeSize();
    uint32_t outLength = context->GetOutputShape(0)->GetOriginShape().GetShapeSize();

    auto inputTensor = context->GetInputTensor(1);
    ge::DataType inputDataType = inputTensor->GetDataType();

    uint32_t dimNum = context->GetInputShape(0)->GetOriginShape().GetDimNum();
    OPS_LOG_E_IF(dimNum != 2, context, return ge::GRAPH_FAILED, "[ERROR]GatherDim0 required the dim of input-0 is 2");

    dimNum = context->GetInputShape(1)->GetOriginShape().GetDimNum();
    OPS_LOG_E_IF(dimNum != 1, context, return ge::GRAPH_FAILED, "[ERROR]GatherDim0 required the dim of input-1 is 1");

    // 判断数据类型和数据量级
    bool isInt32 = true;
    if (inputDataType == ge::DT_INT64) {
        isInt32 = false;
    } else if (inputDataType == ge::DT_INT32) {
        isInt32 = true;
    } else {
        OPS_LOG_E("[ERROR]Invalid data type. GatherDim0 only support int64 and int32.", NULL);
        return ge::GRAPH_FAILED;
    }
    bool isSmall = (outLength <= SMALL_DATA_THRESHOLD);

    // 计算实际需要的线程块数量
    size_t elementsPerBlock = isSmall ? MAX_THREADS_PER_BLOCK : MAX_THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREAD;
    size_t totalBlocks = (outLength + elementsPerBlock - 1) / elementsPerBlock;

    // 获取可用核心数，但只使用实际需要的核心数
    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t maxCores = ascendPlatform.GetCoreNumAiv();
    size_t coreNum = (totalBlocks < maxCores) ? totalBlocks : maxCores;

    if (coreNum == 0) {
        OPS_LOG_E(context, "[ERROR] need more than 0 ai core");
        return ge::GRAPH_FAILED;
    }
    int32_t blocksPerCore = totalBlocks / coreNum;    // 每核基础块数k
    int32_t remainderBlocks = totalBlocks % coreNum;  // 余数块数l

    if (totalBlocks == 0) {
        OPS_LOG_E(context, "[ERROR] need more than 0 thread block");
        return ge::GRAPH_FAILED;
    }

    GatherDim0TilingData tiling;
    tiling.set_inLength(inLength);
    tiling.set_dataDim(dataDim);
    tiling.set_indicesLength(indicesLength);
    tiling.set_outLength(outLength);
    tiling.set_totalBlocks(totalBlocks);
    tiling.set_blocksPerCore(blocksPerCore);
    tiling.set_remainderBlocks(remainderBlocks);
    tiling.set_isSmall(isSmall);
    tiling.set_isInt32(isInt32);

    context->SetBlockDim(coreNum);
    OPS_LOG_E_IF_NULL("raw tilingData", context->GetRawTilingData(), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    const gert::Shape* inputDataShape = context->GetInputShape(0);
    OPS_LOG_E_IF_NULL("inputDataShape", inputDataShape, return ge::GRAPH_FAILED);

    const gert::Shape* rowIndicesShape = context->GetInputShape(1);
    OPS_LOG_E_IF_NULL("rowIndicesShape", rowIndicesShape, return ge::GRAPH_FAILED);

    gert::Shape* outputDataShape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL("outputDataShape", outputDataShape, return ge::GRAPH_FAILED);

    outputDataShape->SetDimNum(2);
    outputDataShape->SetDim(0, rowIndicesShape->GetDim(0));
    outputDataShape->SetDim(1, inputDataShape->GetDim(1));
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    auto inputDataType = context->GetInputDataType(0);
    if (ge::GRAPH_SUCCESS != context->SetOutputDataType(0, inputDataType)) {
        return ge::GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GatherDim0 : public OpDef {
public:
    explicit GatherDim0(const char* name) : OpDef(name)
    {
        this->Input("input_data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("row_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output_data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);

        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(GatherDim0);
}  // namespace ops
