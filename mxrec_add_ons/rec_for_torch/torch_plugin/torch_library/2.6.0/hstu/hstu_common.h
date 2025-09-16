//
// Created by m00939679 on 25-9-16.
//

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

#ifndef MXREC_MASKCHECK_H
#define MXREC_MASKCHECK_H
namespace hstu {
inline bool MaskCheck(int64_t maskType, uint32_t maskIsDefine)
{
    TORCH_CHECK(MASK_TYPE_TRIL <= maskType <= MASK_TYPE_CUSTOM, "maskType expect in [0, 3], but value is ", maskType);
    TORCH_CHECK(maskType != MASK_TYPE_TRIU, "maskType current not support triu now, pls use custome mask");
    TORCH_CHECK(!(maskType == MASK_TYPE_CUSTOM && !maskIsDefine), "use custome mask must have valide mask tensor");
    return true;
}
}
#endif  // MXREC_MASKCHECK_H
