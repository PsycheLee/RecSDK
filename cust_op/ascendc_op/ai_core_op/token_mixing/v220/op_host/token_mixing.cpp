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

#include "token_mixing_tiling.h"

#include <map>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ops_log.h"

namespace optiling {
constexpr int32_t INPUT_X_INDEX = 0;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t DIM3 = 3;
constexpr int32_t EPSILON_INDEX = 0;
constexpr int BLOCK_SIZE = 32;
constexpr int32_t RESERVERD_UB_SIZE = 20 * 1024;  // UB保留空间

static uint32_t AlignUp(uint32_t size, uint32_t alignment = 16)
{
    return (size + alignment - 1) / alignment * alignment;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("xShape", context->GetInputShape(INPUT_X_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("x", context->GetInputTensor(INPUT_X_INDEX), return ge::GRAPH_FAILED);

    auto inputTensor = context->GetInputTensor(0);
    ge::DataType inputDataType = inputTensor->GetDataType();
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    OPS_LOG_E_IF(xShape.GetDimNum() != 3, context, return ge::GRAPH_FAILED,
                 "[ERROR]TokenMixing required the dim of input-0 is 3");
    auto gammaShape = context->GetInputShape(2)->GetStorageShape();
    OPS_LOG_E_IF(gammaShape.GetDimNum() != 1, context, return ge::GRAPH_FAILED,
                 "[ERROR]TokenMixing required the dim of input-1 is 1");
    auto betaShape = context->GetInputShape(3)->GetStorageShape();
    OPS_LOG_E_IF(betaShape.GetDimNum() != 1, context, return ge::GRAPH_FAILED,
                 "[ERROR]TokenMixing required the dim of input-2 is 1");
    const std::map<ge::DataType, int> dtype2TilingKey = {{ge::DT_FLOAT, 0}, {ge::DT_FLOAT16, 1}, {ge::DT_BF16, 2}};
    if (dtype2TilingKey.find(inputDataType) != dtype2TilingKey.end()) {
        context->SetTilingKey(dtype2TilingKey.at(inputDataType));
    } else {
        OPS_LOG_E("[ERROR]Invalid data type. TokenMixing only support float, float16 and bf16.", NULL);
        return ge::GRAPH_FAILED;
    }
    uint32_t xDim2WithPadding = AlignUp(xShape.GetDim(DIM2), BLOCK_SIZE / sizeof(float));

    OPS_LOG_E_IF_NULL("attrs", context->GetAttrs(), return ge::GRAPH_FAILED);
    const float* epsilon = context->GetAttrs()->GetAttrPointer<float>(EPSILON_INDEX);
    OPS_LOG_E_IF_NULL("epsilon", epsilon, return ge::GRAPH_FAILED);

    // Platform configuration
    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    size_t systemWorkspacesSize = ascendPlatform.GetLibApiWorkSpaceSize();
    currentWorkspace[0] = systemWorkspacesSize;
    size_t coreNum = ascendPlatform.GetCoreNumAiv();
    // size_t coreNum = 1U;
    // ub
    uint64_t ubCanUsed;
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubCanUsed);
    ubCanUsed -= RESERVERD_UB_SIZE;

    // 计算每行结果需要的字节数, x(H) + transpose(H) + add(H) + gamma(H) + beta(H) + mean(1) + rstd(1) + output(H)
    // 后续修改sizeof(float)
    auto perRowMemory = (6 * xDim2WithPadding + 2) * sizeof(float);
    // 每个core每次可以处理的Row
    auto perCoreComputeRows = ubCanUsed / perRowMemory;
    // ub剩余的空间不足已执行一次循环
    OPS_LOG_E_IF(perCoreComputeRows == 0, context, return ge::GRAPH_FAILED,
                 "[ERROR]TokenMixing insufficient space in ub.");

    // 前n-1个core分配的行数
    uint64_t formerCoreRows = (xShape[DIM0] * xShape[DIM1] + coreNum - 1) / coreNum;
    uint64_t formerLoopCount = formerCoreRows / perCoreComputeRows;
    uint64_t formerRemainRows = formerCoreRows - perCoreComputeRows * formerLoopCount;
    // 重新调整最大核数
    //  printf("compare core num: %d, %d %d\n", xShape[DIM0] * xShape[DIM1], formerCoreRows * coreNum,
    //  perCoreComputeRows);
    if (xShape[DIM0] * xShape[DIM1] < formerCoreRows * (coreNum - 1)) {
        coreNum = (xShape[DIM0] * xShape[DIM1] + formerCoreRows - 1) / formerCoreRows;
    }
    // 最后一个核分配的数据
    uint64_t tailCoreRows = xShape[DIM0] * xShape[DIM1] - formerCoreRows * (coreNum - 1);
    uint64_t tailLoopCount = tailCoreRows / perCoreComputeRows;
    uint64_t tailRemainRows = tailCoreRows - perCoreComputeRows * tailLoopCount;
    // printf("core num: %d, %d\n", coreNum, xShape[DIM0] * xShape[DIM1]);
    // printf("data info: %d, %d, %d, %d, %d, %d, %d\n", perCoreComputeRows, formerCoreRows, formerLoopCount,
    // formerRemainRows, tailCoreRows, tailLoopCount, tailRemainRows);

    // 设置分片数据
    TokenMixingTilingData tilingData;
    tilingData.set_xDim0(xShape[DIM0]);
    tilingData.set_xDim1(xShape[DIM1]);
    tilingData.set_xDim2(xShape[DIM2]);
    tilingData.set_xDim2WithPadding(xDim2WithPadding);
    tilingData.set_epsilon(*epsilon);
    tilingData.set_coreNum(coreNum);
    tilingData.set_perCoreComputeRows(perCoreComputeRows);
    tilingData.set_formerCoreRows(formerCoreRows);
    tilingData.set_formerLoopCount(formerLoopCount);
    tilingData.set_formerRemainRows(formerRemainRows);
    tilingData.set_tailCoreRows(tailCoreRows);
    tilingData.set_tailLoopCount(tailLoopCount);
    tilingData.set_tailRemainRows(tailRemainRows);
    context->SetBlockDim(coreNum);
    // 将三维转乘两维处理
    std::vector<int64_t> shapeVec1 = {perCoreComputeRows, xShape[DIM2]};
    ge::Shape srcShape1(shapeVec1);
    // uint32_t reduceMaxSize = 0;
    // uint32_t reduceMinSize = 0;
    // AscendC::GetReduceSumMaxMinTmpSize(srcShape1, sizeof(float), Pattern::Reduce::Reduce::AR, false, false,
    // reduceMaxSize, reduceMinSize); tilingData.set_layernormTmpSize(reduceMinSize);
    uint32_t maxSize = 0;
    uint32_t minSize = 0;
    AscendC::GetLayerNormMaxMinTmpSize(srcShape1, sizeof(float), false, true, false, maxSize, minSize);
    AscendC::GetLayerNormNDTilingInfo(srcShape1, minSize, sizeof(float), false, true,
                                      tilingData.layernormSeparateTilingData);
    // 保存分片数据
    OPS_LOG_E_IF_NULL("raw tilingData", context->GetRawTilingData(), return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
using optiling::DIM0;
using optiling::DIM1;
using optiling::DIM2;
using optiling::DIM3;
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* meanShape = context->GetOutputShape(1);
    gert::Shape* rstdShape = context->GetOutputShape(2);

    OPS_LOG_E_IF_NULL("xShape", xShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("yShape", yShape, return ge::GRAPH_FAILED);

    yShape->SetDimNum(DIM3);
    yShape->SetDim(DIM0, xShape->GetDim(DIM0));
    yShape->SetDim(DIM1, xShape->GetDim(DIM2));
    yShape->SetDim(DIM2, xShape->GetDim(DIM1));
    meanShape->SetDimNum(DIM2);
    meanShape->SetDim(DIM0, xShape->GetDim(DIM0));
    meanShape->SetDim(DIM1, xShape->GetDim(DIM1));
    rstdShape->SetDimNum(DIM2);
    rstdShape->SetDim(DIM0, xShape->GetDim(DIM0));
    rstdShape->SetDim(DIM1, xShape->GetDim(DIM1));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(0));
    context->SetOutputDataType(2, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class TokenMixing : public OpDef {
public:
    explicit TokenMixing(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x_t")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("epsilon").Float();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDtype);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(TokenMixing);
}  // namespace ops