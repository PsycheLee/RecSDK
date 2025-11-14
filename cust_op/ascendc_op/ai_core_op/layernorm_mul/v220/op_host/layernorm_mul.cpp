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

#include "layernorm_mul_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ops_log.h"

namespace optiling {
constexpr int RESERVED_UB_SIZE = 24 * 1024;   // 保留 24 KB 给矢量队列等
constexpr int MAX_HIDDEN = 40960;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    LayerNormMulTilingData tiling;

    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("xShape", context->GetInputShape(0), return ge::GRAPH_FAILED);

    const auto* xShape = context->GetInputShape(0);
    uint32_t A = xShape->GetDim(0);
    uint32_t R = xShape->GetDim(1);
    uint32_t Rp = (R + 31) / 32 * 32;          // 32 对齐
    float epsilon = 1e-5f;                     // 与 Triton 对齐

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t coreNum = platform.GetCoreNumAiv();
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = platform.GetLibApiWorkSpaceSize();

    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ubSize = ubSize > RESERVED_UB_SIZE ? ubSize - RESERVED_UB_SIZE : 0;

    if (R > MAX_HIDDEN) {
        OPS_LOG_E("[ERROR] R(%u) exceed MAX_HIDDEN(%d)", R, MAX_HIDDEN);
        return ge::GRAPH_FAILED;
    }

    tiling.set_A(A);
    tiling.set_R(R);
    tiling.set_Rp(Rp);
    tiling.set_epsilon(epsilon);
    tiling.set_rowsPerCore((A + coreNum - 1) / coreNum);
    tiling.set_tmpBufSize(GetLayerNormMaxTmpSize<float, half>(Rp));

    context->SetTilingKey(static_cast<int>(context->GetInputTensor(0)->GetDataType()));
    context->SetBlockDim(coreNum);

    if (context->GetRawTilingData() == nullptr) {
        OPS_LOG_E("[ERROR] GetRawTilingData failed!");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL("xShape", xShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("yShape", yShape, return ge::GRAPH_FAILED);
    *yShape = *xShape;   // shape 不变
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    auto dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, dtype);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class LayerNormMul : public OpDef {
public:
    explicit LayerNormMul(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("u")   // Mul 右操作数
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gamma")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        OpAICoreConfig cfg;
        cfg.DynamicCompileStaticFlag(true)
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque");

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b",  cfg);
        this->AICore().AddConfig("ascend910_93",cfg);
        this->AICore().AddConfig("ascend310p",  cfg);
        this->AICore().AddConfig("ascend910_95",cfg);
    }
};

OP_ADD(LayerNormMul);
}  // namespace ops