#include "ascendc/host_api/tiling/template_argument.h"

// maskedType: { 0:mask_tril, 2:mask_none, 3:mask_custom }
// enableBias: { 0:no_bias, 1:bias }
// isQkUseUb: { 0:no_ub, 1:ub }
// typeTilingKey: { 0:normal, 1:jagged, 2:paged }
// deterministic: {0:False, 1:true}
ASCENDC_TPL_ARGS_DECL(HstuDenseForward, // 算子OpType
ASCENDC_TPL_DTYPE_DECL(maskedType, matmul_tiling::DataType::DT_INT8, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
ASCENDC_TPL_BOOL_DECL(enableBias, 0, 1),
ASCENDC_TPL_BOOL_DECL(isQkUseUb, 0, 1),
ASCENDC_TPL_DTYPE_DECL(typeTilingKey, matmul_tiling::DataType::DT_INT8, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
ASCENDC_TPL_BOOL_DECL(deterministic, 0, 1),
);

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DTYPE_SEL(maskedType, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
    ASCENDC_TPL_BOOL_SEL(enableBias, 0, 1),
    ASCENDC_TPL_BOOL_SEL(isQkUseUb, 0, 1),
    ASCENDC_TPL_DTYPE_SEL(typeTilingKey, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
    ASCENDC_TPL_BOOL_SEL(deterministic, 0, 1),
    ),
);
