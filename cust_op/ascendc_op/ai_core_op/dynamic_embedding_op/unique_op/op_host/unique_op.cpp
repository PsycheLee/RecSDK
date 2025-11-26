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
#include "unique_op_tiling.h"

namespace {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 4;
constexpr int32_t SMALL_DATA_THRESHOLD_32 = 24 * MAX_THREADS_PER_BLOCK;
constexpr int32_t SMALL_DATA_THRESHOLD_64 = 44 * MAX_THREADS_PER_BLOCK;
constexpr int32_t MAX_WARPS = MAX_THREADS_PER_BLOCK / 32;
constexpr int32_t CACHE_ALIGN = 64;
constexpr float HASH_TABLE_FACTOR = 1.5f;
}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    const gert::StorageShape* keyShape = context->GetInputShape(0);
    const gert::Tensor* keyTensor = context->GetInputTensor(0);
    OPS_LOG_E_IF_NULL("keyShape", keyShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("keyTensor", keyTensor, return ge::GRAPH_FAILED);

    uint32_t keyDimNum = keyShape->GetOriginShape().GetDimNum();
    OPS_LOG_E_IF(keyDimNum != 1, context, return ge::GRAPH_FAILED,
                 "[HashUniqueOp] Input key must be 1D tensor, but get %dD", keyDimNum);

    ge::DataType keyType = keyTensor->GetDataType();
    bool isInt64 = false;
    if (keyType == ge::DT_INT64) {
        isInt64 = true;
    } else {
        OPS_LOG_E("HashUniqueOp", "[ERROR] Only support int64 key, but get type %d", static_cast<int>(keyType));
        return ge::GRAPH_FAILED;
    }

    int32_t totalLength = static_cast<int32_t>(keyShape->GetOriginShape().GetDim(0));
    OPS_LOG_E_IF(totalLength <= 0, context, return ge::GRAPH_FAILED,
                 "[HashUniqueOp] totalLength must be >0, but get %d", totalLength);

    // 哈希表容量：向上取整（totalLength * 1.5)
    int64_t hashTableCapacity = static_cast<int64_t>(ceil(totalLength * HASH_TABLE_FACTOR));
    const int64_t minHashTableCap = 64;
    hashTableCapacity = std::max(hashTableCapacity, minHashTableCap);
    // 计算工作空间大小（哈希表：key槽位 + count槽位 + 全局计数器）
    size_t keySlotSize = hashTableCapacity * sizeof(int64_t);
    keySlotSize = ((keySlotSize + CACHE_ALIGN - 1) / CACHE_ALIGN) * CACHE_ALIGN;
    size_t countSlotSize = hashTableCapacity * sizeof(int64_t);
    size_t globalCounterSize = sizeof(int64_t);
    size_t userWorkspaceSize = keySlotSize + countSlotSize + globalCounterSize;
    userWorkspaceSize = ((userWorkspaceSize + CACHE_ALIGN - 1) / CACHE_ALIGN) * CACHE_ALIGN;

    platform_ascendc::PlatformAscendC ascendPlatform(context->GetPlatformInfo());
    size_t systemWorkspacesSize = ascendPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL("workspaceSize", workspaceSize, return ge::GRAPH_FAILED);
    workspaceSize[0] = systemWorkspacesSize + userWorkspaceSize;

    // 6. 填充TilingData
    UniqueTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_isInt64(isInt64);
    tiling.set_hashTableCapacity(hashTableCapacity);

    OPS_LOG_E_IF_NULL("raw tilingData", context->GetRawTilingData(), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置Block维度（AICore核心数)
    size_t elementsPerBlock = (totalLength <= SMALL_DATA_THRESHOLD_64)
                                  ? MAX_THREADS_PER_BLOCK
                                  : MAX_THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREAD;
    size_t totalBlocks = (static_cast<size_t>(totalLength) + elementsPerBlock - 1) / elementsPerBlock;
    size_t maxCores = ascendPlatform.GetCoreNumAiv();
    size_t coreNum = std::min(totalBlocks, maxCores);
    coreNum = std::max(coreNum, static_cast<size_t>(1));
    context->SetBlockDim(static_cast<int32_t>(coreNum));

    OPS_LOG_I(context, "[HashUniqueOp] Tiling done: totalLength=%d, hashTableCapacity=%lld, coreNum=%zu", totalLength,
              static_cast<long long>(hashTableCapacity), coreNum);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    const gert::Shape* keyShape = context->GetInputShape(0);
    OPS_LOG_E_IF_NULL("keyShape", keyShape, return ge::GRAPH_FAILED);

    gert::Shape* uniqueKeyShape = context->GetOutputShape(0);
    gert::Shape* restoreIndexShape = context->GetOutputShape(1);
    gert::Shape* countShape = context->GetOutputShape(2);
    OPS_LOG_E_IF_NULL("uniqueKeyShape", uniqueKeyShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("restoreIndexShape", restoreIndexShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL("countShape", countShape, return ge::GRAPH_FAILED);

    uint32_t dimNum = keyShape->GetDimNum();
    OPS_LOG_E_IF(dimNum != 1, context, return ge::GRAPH_FAILED, "[ERROR]UniqueOp required input (key) is 1D tensor");

    int64_t inputLength = keyShape->GetDim(0);

    restoreIndexShape->SetDimNum(1);
    restoreIndexShape->SetDim(0, inputLength);

    uniqueKeyShape->SetDimNum(1);
    uniqueKeyShape->SetDim(0, inputLength);

    countShape->SetDimNum(1);
    countShape->SetDim(0, inputLength);  // 与 unique_key 长度一致

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);

    ge::DataType inputType = context->GetInputDataType(0);
    if (inputType != ge::DT_INT64) {
        OPS_LOG_E("[ERROR]UniqueOp only support input type int64", NULL);
        return ge::GRAPH_FAILED;
    }

    ge::graphStatus status = ge::GRAPH_SUCCESS;
    status = context->SetOutputDataType(0, inputType);
    if (status != ge::GRAPH_SUCCESS)
        return status;

    status = context->SetOutputDataType(1, ge::DT_INT64);
    if (status != ge::GRAPH_SUCCESS)
        return status;

    status = context->SetOutputDataType(2, ge::DT_INT64);
    if (status != ge::GRAPH_SUCCESS)
        return status;

    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class UniqueOp : public OpDef {
public:
    explicit UniqueOp(const char* name) : OpDef(name)
    {
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("unique_key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("restore_index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("count")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(UniqueOp);
}  // namespace ops
