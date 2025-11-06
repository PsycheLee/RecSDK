#include "dense_embedding_codegen_lookup_function_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
static const int64_t BLOCK_SIZE = 32;
static const int64_t TILING_CONSTANT_0 = 0;
static const int64_t INT64_BYTES = 8;
static const int64_t INT32_BYTES = 4;
static const int64_t FLOAT32_BYTES = 4;
static const int64_t FLOAT32_DIM = 8;
static const int32_t DATA_COPY_PAD_MAX_LEN = 4064;
// 魔鬼数字2048表示预留的UB空间大小，用于存储临时变量和对齐空间
static const int32_t RESERVED_UB_SIZE = 2048;
// 32字节是Ascend AI Core的基本处理单元大小
static const int32_t BASIC_PROCESS_UNIT_SIZE = 32;
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 添加空指针检查
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    DenseEmbeddingCodegenLookupFunctionGradTilingData tiling;
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 获取属性值前进行空指针检查
    const int64_t* max_D_ptr = attrs->GetInt(1);
    if (max_D_ptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    int32_t embed_dim_length = static_cast<int32_t>(*max_D_ptr);
    // 检查除零风险
    if (embed_dim_length == 0) {
        return ge::GRAPH_FAILED;
    }
    
    // 检查维度数量是否符合预期
    if (context->GetInputShape(0)->GetStorageShape().GetDimNum() <= 0) {
        return ge::GRAPH_FAILED;
    }
    
    int32_t dev_weights_length = context->GetInputShape(0)->GetStorageShape().GetDim(0) / embed_dim_length;
    int32_t weights_offsets_length = context->GetInputShape(2)->GetStorageShape().GetDim(0);
    int32_t indices_length = context->GetInputShape(5)->GetStorageShape().GetDim(0);
    auto indices_dataType = context->GetInputDesc(5)->GetDataType();
    int32_t offsets_length = context->GetInputShape(6)->GetStorageShape().GetDim(0);
    
    // 检查除零风险
    if (weights_offsets_length == 0) {
        return ge::GRAPH_FAILED;
    }
    
    int32_t batch_size = (offsets_length - 1) / weights_offsets_length;

    int32_t formerCoreNum = 0;
    int32_t formerCoreLength = 0;
    int32_t formerTileNum = 0;
    int32_t formerTileLength = 0;
    int32_t formerLastTileLength = 0;

    int32_t tailCoreNum = 0;
    int32_t tailCoreLength = 0;
    int32_t tailTileNum = 0;
    int32_t tailTileLength = 0;
    int32_t tailLastTileLength = 0;

    context->SetTilingKey(0);
    int32_t aligned_embed_dim_length = (embed_dim_length + FLOAT32_DIM - 1) / FLOAT32_DIM * FLOAT32_DIM;
    // 使用具名常量替换魔鬼数字
    int32_t tileLength = (ubSize - aligned_embed_dim_length * FLOAT32_BYTES - weights_offsets_length * INT64_BYTES -
        offsets_length * INT64_BYTES - RESERVED_UB_SIZE) /
        (aligned_embed_dim_length * FLOAT32_BYTES + INT64_BYTES);
    if (indices_dataType == ge::DT_INT32) {
        tileLength = (ubSize - aligned_embed_dim_length * FLOAT32_BYTES - weights_offsets_length * INT32_BYTES -
            offsets_length * INT32_BYTES - RESERVED_UB_SIZE) /
            (aligned_embed_dim_length * FLOAT32_BYTES + INT32_BYTES);
        context->SetTilingKey(1);
    }
    tileLength = std::min(tileLength, DATA_COPY_PAD_MAX_LEN);
    if (indices_length <= aivNum) {
        context->SetBlockDim(indices_length);
        formerCoreNum = indices_length;
        formerCoreLength = 1;
        formerTileNum = 1;
        formerTileLength = 1;
        formerLastTileLength = 1;
    } else {
        context->SetBlockDim(aivNum);
        formerCoreNum = indices_length % aivNum;
        if (formerCoreNum == 0) {
            formerCoreNum = aivNum;
            formerCoreLength = (indices_length + aivNum - 1) / aivNum;
            formerTileNum = (formerCoreLength + tileLength - 1) / tileLength;
            formerTileLength = tileLength;
            formerLastTileLength = formerCoreLength - (formerTileNum - 1) * tileLength;
        } else {
            formerCoreLength = (indices_length + aivNum - 1) / aivNum;
            formerTileNum = (formerCoreLength + tileLength - 1) / tileLength;
            formerTileLength = tileLength;
            formerLastTileLength = formerCoreLength - (formerTileNum - 1) * tileLength;
            tailCoreNum = aivNum - formerCoreNum;
            tailCoreLength = indices_length / aivNum;
            tailTileNum = (tailCoreLength + tileLength - 1) / tileLength;
            tailTileLength = tileLength;
            tailLastTileLength = tailCoreLength - (tailTileNum - 1) * tileLength;
        }
    }

    tiling.set_formerCoreNum(formerCoreNum);
    tiling.set_formerCoreLength(formerCoreLength);
    tiling.set_formerTileNum(formerTileNum);
    tiling.set_formerTileLength(formerTileLength);
    tiling.set_formerLastTileLength(formerLastTileLength);

    tiling.set_tailCoreNum(tailCoreNum);
    tiling.set_tailCoreLength(tailCoreLength);
    tiling.set_tailTileNum(tailTileNum);
    tiling.set_tailTileLength(tailTileLength);
    tiling.set_tailLastTileLength(tailLastTileLength);

    tiling.set_weightsOffsetsLength(weights_offsets_length);
    tiling.set_embedDimLength(embed_dim_length);
    tiling.set_batchSize(batch_size);
    tiling.set_indicesAllLength(indices_length);
    tiling.set_devWeightsLength(dev_weights_length);
    tiling.set_alignedEmbedDimLength(aligned_embed_dim_length);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);

    size_t usrSize = 0;
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    // 添加空指针检查
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    const gert::Shape *x1_shape = context->GetInputShape(0);
    if (x1_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    gert::Shape *y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    const int64_t* max_D_ptr = attrs->GetInt(1);
    if (max_D_ptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    auto data_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, data_type);
    return GRAPH_SUCCESS;
}
}


namespace ops {
class DenseEmbeddingCodegenLookupFunctionGrad : public OpDef {
public:
    explicit DenseEmbeddingCodegenLookupFunctionGrad(const char *name) : OpDef(name)
    {
        this->Input("dev_weights")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT, ge::DT_FLOAT })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("weights_grad")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT, ge::DT_FLOAT })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("weights_offsets")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("D_offsets")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("hash_size_cumsum")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("offsets")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("indice_weights")
            .ParamType(OPTIONAL)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("B_offset")
            .ParamType(OPTIONAL)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("vbe_output_offsets_feature_rank")
            .ParamType(OPTIONAL)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Input("vbe_B_offsets_rank_per_feature")
            .ParamType(OPTIONAL)
            .DataType({ ge::DT_INT32, ge::DT_INT64 })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT, ge::DT_FLOAT })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND });
        this->Attr("total_D").Int();
        this->Attr("max_D").Int();
        this->Attr("total_hash_size_bits").Int();
        this->Attr("pooling_mode").Int();
        this->Attr("feature_requires_grad").AttrType(OPTIONAL).Bool(true);
        this->Attr("output_dtype").AttrType(OPTIONAL).String("float32");
        this->Attr("max_B").AttrType(OPTIONAL).Int(0);
        this->Attr("max_B_feature_rank").AttrType(OPTIONAL).Int(0);
        this->Attr("vbe_output_size").AttrType(OPTIONAL).Int(0);

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        // 添加对ascend910_93的支持
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(DenseEmbeddingCodegenLookupFunctionGrad);
}