
#include "dense_embedding_codegen_lookup_function_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace
{
    static const int64_t BLOCK_SIZE = 32;
    static const int64_t TILING_CONSTANT_0 = 0;
    static const int64_t INT64_BYTES = 8;
    static const int64_t INT32_BYTES = 4;
    static const int64_t FLOAT32_BYTES = 4;
}


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    DenseEmbeddingCodegenLookupFunctionTilingData tiling;
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    int32_t embed_dim_length = *context->GetAttrs()->GetInt(1);
    int32_t dev_weights_length = context->GetInputShape(0)->GetStorageShape().GetDim(0) / embed_dim_length;
    int32_t weights_offsets_length = context->GetInputShape(1)->GetStorageShape().GetDim(0);
    int32_t indices_length = context->GetInputShape(4)->GetStorageShape().GetDim(0);
    int32_t offsets_length = context->GetInputShape(5)->GetStorageShape().GetDim(0);
    int32_t batch_size = (offsets_length - 1) / weights_offsets_length;
    auto indices_dataType = context->GetInputDesc(4)->GetDataType();
    int32_t alignedEmbedDimLength = (embed_dim_length + BLOCK_SIZE / FLOAT32_BYTES - 1) / (BLOCK_SIZE / FLOAT32_BYTES) * (BLOCK_SIZE / FLOAT32_BYTES);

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

    // 给devWeights输入分配80KB空间,32字节对齐
    int32_t weightsTileNum = 0;
    int32_t weightsTileLength = 81920 / (alignedEmbedDimLength * 4);
    int32_t weightsTileLastLength = 0;
    // int32_t dev_weights_copy_in_offset = 0;
    // if (dev_weights_length <= dev_weights_copy_in_length) {
    //     dev_weights_copy_in_length = dev_weights_length;
    // } else {
    //     dev_weights_copy_in_offset = (dev_weights_length - dev_weights_copy_in_length) / aivNum;
    // }
    if (dev_weights_length <= weightsTileLength) {
        weightsTileNum = 1;
        weightsTileLength = dev_weights_length;
        weightsTileLastLength = dev_weights_length;
    } else if (dev_weights_length % weightsTileLength == 0) {
        weightsTileNum = dev_weights_length / weightsTileLength;
        weightsTileLastLength = weightsTileLength;
    } else {
        weightsTileNum = dev_weights_length / weightsTileLength + 1;
        weightsTileLastLength = dev_weights_length %  weightsTileLength;
    }

    context->SetTilingKey(0);
    int32_t tileLength = (ubSize - weightsTileLength * embed_dim_length * FLOAT32_BYTES - weights_offsets_length * INT64_BYTES - offsets_length * INT64_BYTES - 2048) / (alignedEmbedDimLength * FLOAT32_BYTES + INT64_BYTES);
    if (indices_dataType == ge::DT_INT32) {
        tileLength = (ubSize - weightsTileLength * embed_dim_length * FLOAT32_BYTES - weights_offsets_length * INT32_BYTES - offsets_length * INT32_BYTES - 2048) / (alignedEmbedDimLength * FLOAT32_BYTES + INT32_BYTES);
        context->SetTilingKey(1);
    }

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
    tiling.set_weightsTileNum(weightsTileNum);
    tiling.set_weightsTileLength(weightsTileLength);
    tiling.set_weightsTileLastLength(weightsTileLastLength);
    // tiling.set_devWeightsCopyInLength(dev_weights_copy_in_length);
    // tiling.set_devWeightsCopyInOffset(dev_weights_copy_in_offset);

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
        const gert::Shape *input_shape_indices = context->GetInputShape(4);
        int32_t max_D = *context->GetAttrs()->GetInt(1);
        gert::Shape *output_shape = context->GetOutputShape(0);
        output_shape->SetDimNum(2);
        output_shape->SetDim(0, input_shape_indices->GetDim(0));
        output_shape->SetDim(1, max_D);
        return GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
    {
        auto data_type = context->GetInputDataType(0);
        context->SetOutputDataType(0, data_type);
        return GRAPH_SUCCESS;
    }
}


namespace ops {
class DenseEmbeddingCodegenLookupFunction : public OpDef {
public:
    explicit DenseEmbeddingCodegenLookupFunction(const char* name) : OpDef(name)
    {
        this->Input("dev_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weights_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("D_offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("hash_size_cumsum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indice_weights")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("B_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("vbe_output_offsets_feature_rank")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("vbe_B_offsets_rank_per_feature")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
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

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(DenseEmbeddingCodegenLookupFunction);
}
