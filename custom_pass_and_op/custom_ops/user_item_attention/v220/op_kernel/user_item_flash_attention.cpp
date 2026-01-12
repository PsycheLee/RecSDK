#include "kernel_operator.h"
#include "user_item_flash_attention.h"

extern "C" __global__ __aicore__ void user_item_flash_attention(GM_ADDR query, GM_ADDR key_user, GM_ADDR value_user,
                                                                GM_ADDR mask_len, GM_ADDR key_item, GM_ADDR value_item,
                                                                GM_ADDR attn_out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data_in, tiling);
    // TODO: user kernel impl
    AscendC::TPipe pipe;
    using namespace matmul;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    kernels::UserItemFlashAttentionKernel<DTYPE_QUERY, float, DTYPE_QUERY> user_item_fa(&pipe);
    REGIST_MATMUL_OBJ(user_item_fa.pipe_, GetSysWorkSpacePtr(), user_item_fa.gemm_qk_, &tiling_data_in.gemm_qk_tiling,
                      user_item_fa.gemm_pv_, &tiling_data_in.gemm_pv_tiling);
    user_item_fa.init(query, key_user, value_user, mask_len, key_item, value_item, workspace, &tiling_data_in,
                      attn_out);
    user_item_fa.process();
}