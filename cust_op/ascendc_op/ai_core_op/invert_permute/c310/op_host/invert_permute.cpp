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
#include "invert_permute_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "ops_log.h"

// A2：ub为 192KB；A5：ub为 248KB
// A2: vector核数 48；A5： vector核数 56核

namespace {
    constexpr int32_t SMALL_DATA_LENGTH = 1024;
    constexpr int32_t CORE_NUM_LENGTH_SMALL = 1;
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    InvertPermuteTilingData tiling;

    // 对齐GPU的permute_size
    int32_t xDim0 = context->GetInputShape(0)->GetStorageShape().GetShapeSize();    // x是一维的，GetShapeSize()返回所有维度的乘积，即元素个数；GetDim(i)返回第i维的大小
    ge::DataType xType = context->GetInputTensor(0)->GetDataType(); // 获取x的数据类型   context->GetInputDataType(0);

    // 零元素防护，与gpu的用法对齐，（空tensor空跑，kernel侧直接返回）
    if (xDim0 == 0) {
        context->SetBlockDim(CORE_NUM_LENGTH_SMALL);          // 拉 1 核空跑
        return GRAPH_SUCCESS;
    }

    // 获取硬件相关参数
    auto ascendPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());    // GetPlatformInfo(), 获取PlatFormInfos指针。PlatformInfos类用于管理和查询硬件平台的相关信息，包括核数、内存带宽等。PlatformAscendC类提供获取这些平台信息的功能。
    int32_t coreNum = ascendPlatform.GetCoreNumAiv();    // 获取当前硬件平台AI Core中Vector核数。若AI Core的架构为Cube、Vector分离模式，返回Vector Core的核数；耦合模式返回AI Core的核数。
    // 创建尽可能多的线程，当数据量超过线程总数时，根据余数判断各自线程需处理的数据量
    // context->SetBlockDim(coreNum);    // 设置blockDim，即参与计算的Vector或者Cube核数。

    // 按元素数均匀分核
//    int32_t block_dim = (xDim0 <= 1024) ? 1
//                                    : std::min(coreNum, (xDim0 + 1023) / 1024);
//    context->SetBlockDim(block_dim);


    // 当permute中的值小于0时，处理逻辑怎样修改（验证下gpu上是否直接返回0）

    bool isSmall = (xDim0 <= (isInt32 ? SMALL_DATA_THRESHOLD_32 : SMALL_DATA_THRESHOLD_64));

    if (isSmall) {
        context->SetBlockDim(CORE_NUM_LENGTH_LESS_1024);
    } else {
        context->SetBlockDim(coreNum);
    }

    // 不同数据类型，kernel侧走不同分支
    if (xType == ge::DT_INT64) {
        context->SetTilingKey(0);
    } else if (xType == ge::DT_INT32) {
        context->SetTilingKey(1);
    } else {
        OPS_LOG_E("[ERROR]Invalid data type. InvertPermute only support int64 and int32.");
        return ge::GRAPH_FAILED;
    }

//    int32_t elementsPerThread = xDim0 / (coreNum * MAX_THREADS_PER_BLOCK);
//    int32_t remainer = xDim0 % (coreNum * MAX_THREADS_PER_BLOCK);

    // 设置tilingData
    tiling.set_xDim0(xDim0);
    tiling.set_isSmall(isSmall);
//    tiling.set_elementsPerThread(elementsPerThread);
//    tiling.set_remainer(remainer);


    // 调用TilingData类的SaveToBuffer接口完成序列化并保存至TilingContext上下文。SaveToBuffer的第一个参数为存储Buffer的首地址，第二个参数为Buffer的长度。通过调用GetRawTilingData获取无类型的TilingData的地址，再通过GetData获取数据指针，作为Buffer的首地址；通过调用GetRawTilingData获取无类型的TilingData的地址，再通过GetCapacity获取TilingData的长度，作为Buffer的长度。完成SaveToBuffer操作后需要通过SetDataSize设置TilingData的长度，该长度通过TilingData类的GetDataSize接口获取。
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) // 从输入shape推导出输出的shape
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED); // 检查context是否是空指针
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);

    OPS_LOG_E_IF_NULL("x_shape", x_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("y_shape", y_shape, return ge::GRAPH_FAILED);

    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class InvertPermute : public OpDef {
public:
    explicit InvertPermute(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(InvertPermute);
}