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

#include <string>
#include <algorithm>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include "../common/pytorch_npu_helper.hpp"
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;
using namespace at;

constexpr size_t MIN_SEQ_LEN = 1;
constexpr size_t MAX_SEQ_LEN = 20480;
constexpr uint32_t MASK_TYPE_TRIL = 0;
constexpr uint32_t MASK_TYPE_TRIU = 1;
constexpr uint32_t MASK_TYPE_CUSTOM = 3;
constexpr uint32_t CONST_4 = 4;
constexpr uint32_t CONST_3 = 3;
constexpr uint32_t CONST_2 = 2;

namespace hstu {
inline bool MaskCheck(int64_t maskType, uint32_t maskIsDefine)
{
    if (maskType < MASK_TYPE_TRIL || maskType > MASK_TYPE_CUSTOM) {
        printf("maskType expect in [0, 3], but value is %d\n", maskType);
        return false;
    }

    if (maskType == MASK_TYPE_TRIU) {
        printf("maskType current not support triu now, pls use custome mask\n");
        return false;
    }

    if (maskType == MASK_TYPE_CUSTOM && !maskIsDefine) {
        printf("use custome mask must have valide mask tensor \n");
        return false;
    }
    return true;
}

at::Tensor hstu_paged_forward_impl_npu(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const c10::optional<at::Tensor>& kv_cache,
    const c10::optional<at::Tensor>& mask,
    const c10::optional<at::Tensor>& attnBias,
    const int64_t maskType,
    const int64_t maxSeqLen,
    const int64_t maxSeqLenK,
    const double siluScale,
    const std::string layout,
    const c10::optional<at::Tensor>& seqOffset,
    const c10::optional<at::Tensor>& seqOffsetK,
    const c10::optional<at::Tensor>& seqOffsetT,
    const c10::optional<at::Tensor>& Page_offsets,
    const c10::optional<at::Tensor>& Page_ids,
    const c10::optional<at::Tensor>& Last_page_len)
{
    TORCH_CHECK(q.dim() == CONST_3, "The q should be 3D in jagged layout");

    auto acSeqOffset = c10::value_or_else(seqOffset, [] { return at::Tensor(); });
    auto acSeqOffsetK = c10::value_or_else(seqOffsetK, [] { return at::Tensor(); });
    TORCH_CHECK(acSeqOffset.size(0) >= CONST_2, "acSeqOffset params error should have at least two element.");
    TORCH_CHECK(acSeqOffsetK.size(0) >= CONST_2, "acSeqOffsetK params error should have at least two element.");

    auto denseQ = q.contiguous();
    auto denseK = k.contiguous();
    auto denseV = v.contiguous();
    auto denseBias = c10::value_or_else(attnBias, [] { return at::Tensor(); });
    auto maskNpu = c10::value_or_else(mask, [] { return at::Tensor(); });
    auto acseqOffsetT = c10::value_or_else(seqOffsetT, [] { return at::Tensor(); });
    auto pageOffsets = c10::value_or_else(Page_offsets, [] { return at::Tensor(); });
    auto pageIds = c10::value_or_else(Page_ids, [] { return at::Tensor(); });
    auto lastPageLen = c10::value_or_else(Last_page_len, [] { return at::Tensor(); });
    auto kvCacheNpu = c10::value_or_else(kv_cache, [] { return at::Tensor(); });

    TORCH_CHECK(maxSeqLen >= MIN_SEQ_LEN && maxSeqLen <= MAX_SEQ_LEN, "maxSeqLen expect in [1, 20480], but value is ",
                maxSeqLen);
    TORCH_CHECK(MaskCheck(maskType, maskNpu.defined()), "maskType check failed");

    auto attnOutput = at::empty_like(denseQ);
    double realSiluScale = (siluScale == 0.0) ? 1.0f / maxSeqLen : siluScale;

    const auto _numContext = at::Tensor();
    const auto _numTarget = at::Tensor();
    const auto _target_group_size = int();

    EXEC_NPU_CMD(aclnnHstuDenseForward,
                 denseQ,
                 denseK,
                 denseV,
                 maskNpu,
                 denseBias,
                 acSeqOffset,
                 acSeqOffsetK,
                 acseqOffsetT,
                 kvCacheNpu,
                 pageOffsets,
                 pageIds,
                 lastPageLen,
                 _numContext,
                 _numTarget,
                 maskType,
                 maxSeqLen,
                 realSiluScale,
                 layout,
                 maxSeqLenK,
                 _target_group_size,
                 attnOutput);
    return attnOutput;
}

// 注册算子到mxrec
TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("hstu_paged(Tensor q, Tensor k, Tensor v, Tensor? kv_cahce=None, Tensor? mask=None, Tensor? attnBias=None, \
           int maskType=0, int maxSeqLen=0, int maxSeqLenK=0, float siluScale=0.0, str layout=\"jagged\", Tensor? seqOffset=None, \
           Tensor? seqOffsetK=None, Tensor? seqOffsetT=None, Tensor? Page_offsets=None, Tensor? Page_ids=None, \
           Tensor? Last_page_len=None) -> Tensor");
}
// 将算子名称映射到具体实现
TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("hstu_paged", &hstu_paged_forward_impl_npu);
}
}  // namespace hstu