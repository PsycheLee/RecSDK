#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DefaultGatherTilingData)
TILING_DATA_FIELD_DEF(uint32_t, Idcolumn);
TILING_DATA_FIELD_DEF(uint32_t, Tablecolumn);
TILING_DATA_FIELD_DEF(uint32_t, Tablerow);
TILING_DATA_FIELD_DEF(uint32_t, IdColumnCopyin);
TILING_DATA_FIELD_DEF(uint32_t, TableRowCopyin);
TILING_DATA_FIELD_DEF(uint32_t, RowInUb);
TILING_DATA_FIELD_DEF(uint32_t, MinSingleCoreComputePart);
TILING_DATA_FIELD_DEF(uint32_t, MaxSingleCoreComputePart);
TILING_DATA_FIELD_DEF(uint32_t, MinPartNum);
TILING_DATA_FIELD_DEF(uint32_t, MinTimesCopyOut);
TILING_DATA_FIELD_DEF(uint32_t, MaxTimesCopyOut);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DefaultGather, DefaultGatherTilingData)
}  // namespace optiling
