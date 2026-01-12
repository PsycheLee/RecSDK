#include <unistd.h>
#include "default_gather_tiling.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
uint32_t SizeOf(ge::DataType type)
{
    if (type == ge::DT_INT64) {
        return 8;
    }

    if (type == ge::DT_FLOAT || type == ge::DT_INT32) {
        return 4;
    }

    return 0;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    //  pid_t pid = getpid();
    //  std::cout << "start to tiling oon pid: " << pid;
    DefaultGatherTilingData tiling;
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    const gert::Tensor* x1_tensor = context->GetInputTensor(0);
    ge::DataType idx_dtype = x1_tensor->GetDataType();
    uint32_t idx_size = SizeOf(idx_dtype);

    const gert::StorageShape* x2_shape = context->GetInputShape(1);
    const gert::Tensor* x2_tensor = context->GetInputTensor(1);
    ge::DataType table_dtype = x2_tensor->GetDataType();
    uint32_t table_size = SizeOf(table_dtype);

    const gert::StorageShape* y_shape = context->GetOutputShape(0);
    uint64_t ubSize;
    uint32_t Idcolumn, Tablerow, Tablecolumn;
    const gert::Shape x1_ori_shape = x1_shape->GetStorageShape();
    size_t index_dims = x1_ori_shape.GetDimNum();
    Idcolumn = 1;
    for (int i = 0; i < index_dims; i++) {
        Idcolumn *= x1_ori_shape.GetDim(i);
    }
    //  std::cout << "msy_debug---------------------------------------------------index dim0 is: " << Idcolumn << " pid:
    //  " << pid << std::endl;
    Tablecolumn = x2_shape->GetStorageShape().GetDim(0);
    //  std::cout << "msy_debug---------------------------------------------------table dim0 is: " << Tablecolumn << "
    //  pid: " << pid << std::endl;
    Tablerow = x2_shape->GetStorageShape().GetDim(1);
    //  std::cout << "msy_debug---------------------------------------------------table dim1 is: " << Tablerow << "
    //  pid:" << pid << std::endl;
    tiling.set_Idcolumn(Idcolumn);
    tiling.set_Tablerow(Tablerow);
    tiling.set_Tablecolumn(Tablecolumn);

    uint32_t ub_size = 192 * 1024;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ub_size = (uint32_t)((double)ub_size * 0.9);
    ub_size -= 1031 * 4;

    uint32_t BLOCK_SIZE = 32;
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    //  coreNum = 9;
    coreNum = (coreNum < Idcolumn) ? coreNum : Idcolumn;
    if (Idcolumn / coreNum <= 50) {
        coreNum = (Idcolumn / 50 == 0) ? 1 : (Idcolumn / 50);
    }

    uint32_t min_single_core_compute_part = Idcolumn / coreNum;
    uint32_t max_single_core_compute_part = min_single_core_compute_part + 1;
    uint32_t min_part_num = coreNum - (Idcolumn - (Idcolumn / coreNum) * coreNum);

    uint32_t id_column_copyin;
    if (min_part_num != coreNum) {
        id_column_copyin = ((max_single_core_compute_part * (idx_size)) % 32 != 0)
                               ? (((max_single_core_compute_part * idx_size) / 32 + 1) * 32 / idx_size)
                               : max_single_core_compute_part;
    } else {
        id_column_copyin = ((min_single_core_compute_part * (idx_size)) % 32 != 0)
                               ? (((min_single_core_compute_part * idx_size) / 32 + 1) * 32 / idx_size)
                               : min_single_core_compute_part;
    }
    uint32_t table_row_copyin =
        ((Tablerow * (table_size)) % 32 != 0) ? (((Tablerow * table_size) / 32 + 1) * 32 / table_size) : Tablerow;
    tiling.set_IdColumnCopyin(id_column_copyin);
    tiling.set_TableRowCopyin(table_row_copyin);

    uint32_t row_in_ub = (ub_size - id_column_copyin * idx_size - Tablerow * table_size) / 2 / (Tablerow * table_size);
    tiling.set_RowInUb(row_in_ub);

    if (coreNum == 0) {
        std::cout << "core num is 0" << std::endl;
        return ge::GRAPH_FAILED;
    }

    if (row_in_ub == 0) {
        std::cout << "row in ub is 0" << std::endl;
        return ge::GRAPH_FAILED;
    }
    uint32_t min_times_copy_out = (min_single_core_compute_part % row_in_ub == 0)
                                      ? (min_single_core_compute_part / row_in_ub)
                                      : (min_single_core_compute_part / row_in_ub + 1);
    uint32_t max_times_copy_out = (max_single_core_compute_part % row_in_ub == 0)
                                      ? (max_single_core_compute_part / row_in_ub)
                                      : (max_single_core_compute_part / row_in_ub + 1);
    tiling.set_MinSingleCoreComputePart(min_single_core_compute_part);
    tiling.set_MaxSingleCoreComputePart(max_single_core_compute_part);
    tiling.set_MinPartNum(min_part_num);
    tiling.set_MinTimesCopyOut(min_times_copy_out);
    tiling.set_MaxTimesCopyOut(max_times_copy_out);

    //  std::cout << "msy_debug---------------------------------------------------idx is: " << Idcolumn << " table
    //  column:  " << Tablecolumn << "  table row: "  << Tablerow << "   row_in_ub: " << row_in_ub << " id_column_copyin
    //  is: " << id_column_copyin << "  max_single_core_compute_part is: "<< max_single_core_compute_part << " idx_size:
    //  " << idx_size << std::endl;
    int32_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (Tablerow * table_size % 32 == 0 &&
        (Tablecolumn * Tablerow * table_size + id_column_copyin * idx_size + id_column_copyin * Tablerow * table_size <=
         ubSize)) {
        context->SetTilingKey(1);
        std::cout << "msy_debug---------------------------------------------------tiling key is: 1, core num is: "
                  << coreNum << std::endl;
    }
    if (Tablerow * table_size % 32 == 0 &&
        (Tablecolumn * Tablerow * table_size + id_column_copyin * idx_size + id_column_copyin * Tablerow * table_size >
         ubSize)) {
        context->SetTilingKey(2);
        std::cout << "msy_debug---------------------------------------------------tiling key is: 2, core num is: "
                  << coreNum << std::endl;
    }
    if (Tablerow * table_size % 32 != 0) {
        context->SetTilingKey(3);
        std::cout << "msy_debug---------------------------------------------------tiling key is: 3, core num is:"
                  << coreNum << std::endl;
    }
    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 1;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    size_t index_dims = x1_shape->GetDimNum();
    const gert::Shape* x2_shape = context->GetInputShape(1);
    auto row = x2_shape->GetDim(1);
    gert::Shape* y_shape = context->GetOutputShape(0);
    y_shape->SetDimNum(0);
    for (int i = 0; i < index_dims; i++) {
        y_shape->AppendDim(x1_shape->GetDim(i));
    }
    y_shape->AppendDim(row);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    std::cout << "msy_debug----------------------------start debug infer dtype" << std::endl;
    const auto inputDataType = context->GetInputDataType(1);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class DefaultGather : public OpDef {
public:
    explicit DefaultGather(const char* name) : OpDef(name)
    {
        this->Input("id")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_95");
    }
};

OP_ADD(DefaultGather);
}  // namespace ops
