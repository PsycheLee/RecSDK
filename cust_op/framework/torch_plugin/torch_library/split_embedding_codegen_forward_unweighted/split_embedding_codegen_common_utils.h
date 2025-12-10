/**
 * @file split_embedding_codegen_common_utils.h
 *
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef MXREC_ADD_ONS_SPLIT_EMBEDDING_CODEGEN_COMMON_UTILS_H
#define MXREC_ADD_ONS_SPLIT_EMBEDDING_CODEGEN_COMMON_UTILS_H
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "torch/extension.h"
#include "../common/pytorch_npu_helper.hpp"
#include "../common/common_utils.h"

const int ADAGRAD_OPTIM_NUM = 1;
const int ROWWISE_ADAGRAD_OPTIM_NUM = 1; // Rowwise Adagrad also requires 1 optimizer parameter (momentum)
const int ADAM_OPTIM_NUM = 2;

#ifndef ENABLE_TENSOR_SUMMARY_LOG
#define ENABLE_TENSOR_SUMMARY_LOG 0
#endif

#if ENABLE_TENSOR_SUMMARY_LOG
inline void print_tensor_summary(const at::Tensor& tensor, const std::string& name = "tensor") {
    if (!tensor.defined()) {
        std::cout << name << ": undefined" << std::endl;
        return;
    }

    // 转为 CPU、float、连续
    auto t = tensor.to(torch::kCPU).to(torch::kFloat).contiguous();
    auto sizes = t.sizes();
    int64_t numel = t.numel();
    const float* data = t.data_ptr<float>();

    std::cout << name << " (shape=" << sizes
            << ", dtype=float"
            << ", device=" << tensor.device()
            << ", numel=" << numel
            << ", data_ptr=" << static_cast<const void*>(data)  // 安全转换
            << "):\n";

    if (numel == 0) {
        std::cout << "  []\n";
        return;
    }
    constexpr int64_t k = 4; // 每行前后各打印 k 个

    if (sizes.size() == 1) {
        // 1D: 整体打印
        if (numel <= 2 * k) {
            std::cout << "  [";
            for (int64_t i = 0; i < numel; ++i) {
                std::cout << data[i];
                if (i != numel - 1) std::cout << ", ";
            }
            std::cout << "]\n";
        } else {
            std::cout << "  [";
            for (int64_t i = 0; i < k; ++i) {
                std::cout << data[i] << ", ";
            }
            std::cout << "..., ";
            for (int64_t i = numel - k; i < numel; ++i) {
                std::cout << data[i];
                if (i != numel - 1) std::cout << ", ";
            }
            std::cout << "]\n";
        }
    }
    else if (sizes.size() == 2) {
        // 2D: 按行打印
        int64_t rows = sizes[0];
        int64_t cols = sizes[1];

        for (int64_t r = 0; r < rows; ++r) {
            std::cout << "  ["; // 缩进表示行
            if (cols <= 2 * k) {
                // 列数少，全打
                for (int64_t c = 0; c < cols; ++c) {
                    std::cout << data[r * cols + c];
                    if (c != cols - 1) std::cout << ", ";
                }
            } else {
                // 打印前 k 个
                for (int64_t c = 0; c < k; ++c) {
                    std::cout << data[r * cols + c] << ", ";
                }
                std::cout << "..., ";
                // 打印后 k 个
                for (int64_t c = cols - k; c < cols; ++c) {
                    std::cout << data[r * cols + c];
                    if (c != cols - 1) std::cout << ", ";
                }
            }
            std::cout << "]\n";
        }
    }
    else {
        // >2D: 提示不支持，或 flatten 最后两维（可选）
        std::cout << "  [Skipping print for " << sizes.size() << "D tensor (only 1D/2D supported)]\n";
        // 可选：打印统计信息
        float mean = t.mean().item<float>();
        float max_val = t.max().item<float>();
        float min_val = t.min().item<float>();
        std::cout << "  Stats: mean=" << mean << ", min=" << min_val << ", max=" << max_val << "\n";
    }
}
#else
inline void print_tensor_summary(const at::Tensor& tensor, const std::string& name = "tensor") {
    // 空实现，不输出任何内容
}
#endif

namespace fbgemm_npu_lookups {
    inline at::Tensor compute_offset_per_key(
        const at::Tensor& offsets,
        const at::Tensor& weights_offsets,
        const at::Tensor& D_offsets)
    {
        // 计算每张表的indices个数
        int64_t batchs = (offsets.numel() - 1) / weights_offsets.numel();
        at::Tensor table_offsets = torch::arange(D_offsets.size(0), offsets.device()) * batchs;
        return offsets.index_select(0, table_offsets.to(at::kLong));
    }

    inline void validate_forward_data_inputs(
        const at::Tensor& dev_weights,
        const at::Tensor& weights_offsets,
        const at::Tensor& D_offsets,
        const at::Tensor& indices,
        const at::Tensor& offsets,
        const at::Tensor& hash_indices,
        const at::Tensor& offset_per_key,
        const at::Tensor& rows_per_table)
    {
        check_tensor_non_empty(dev_weights, "dev_weights");
        check_tensor_non_empty(weights_offsets, "weights_offsets");
        check_tensor_non_empty(D_offsets, "D_offsets");
        check_tensor_non_empty(indices, "indices");
        check_tensor_non_empty(offsets, "offsets");
        check_tensor_non_empty(offset_per_key, "offset_per_key");
        if (rows_per_table.defined()) {
            check_tensor_non_empty(rows_per_table, "rows_per_table");
        }
        if (hash_indices.defined()) {
            check_tensor_non_empty(hash_indices, "hash_indices");
        }
    }

    inline void validate_backward_data_inputs(
        const at::Tensor& grad_output,
        const at::Tensor& dev_weights,
        const at::Tensor& weights_offsets,
        const at::Tensor& D_offsets,
        const at::Tensor& hash_size_cumsum,
        const at::Tensor& indices,
        const at::Tensor& offsets,
        const at::Tensor& momentum1_dev,
        const at::Tensor& momentum2_dev,
        const at::Tensor& hash_indices,
        const at::Tensor& unique_ids,
        const at::Tensor& unique_offsets,
        const at::Tensor& unique_inverse,
        const at::Tensor& offset_per_key,
        int optim_num = 0)
    {
        check_tensor_non_empty(grad_output, "grad_output");
        check_tensor_non_empty(dev_weights, "dev_weights");
        check_tensor_non_empty(weights_offsets, "weights_offsets");
        check_tensor_non_empty(D_offsets, "D_offsets");
        check_tensor_non_empty(indices, "indices");
        check_tensor_non_empty(offsets, "offsets");
        check_tensor_non_empty(offset_per_key, "offset_per_key");

        if (hash_indices.defined()) {
            check_tensor_non_empty(hash_indices, "hash_indices");
        }
        if (unique_ids.defined()) {
            check_tensor_non_empty(unique_ids, "unique_ids");
            check_tensor_non_empty(unique_offsets, "unique_offsets");
            check_tensor_non_empty(unique_inverse, "unique_inverse");
        }
        if (optim_num >= ADAGRAD_OPTIM_NUM) {
            check_tensor_non_empty(momentum1_dev, "momentum1_dev");
        }
        if (optim_num >= ADAM_OPTIM_NUM) {
            check_tensor_non_empty(momentum2_dev, "momentum2_dev");
        }
    }
    
}; // namespace fbgemm_npu_lookups
#endif // MXREC_ADD_ONS_SPLIT_EMBEDDING_CODEGEN_COMMON_UTILS_H
 