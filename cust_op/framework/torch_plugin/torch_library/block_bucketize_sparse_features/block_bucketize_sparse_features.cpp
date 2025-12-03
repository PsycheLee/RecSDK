/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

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

#include <torch/library.h>

#include <ATen/DeviceGuard.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "../common/pytorch_npu_helper.hpp"
#include "../common/common_utils.h"

using tensor_list = std::vector<at::Tensor>;
using namespace at;

constexpr const char* kUnsupportedCombinationMsg =
    "Current NPU implementation only supports keep_orig_idx=False, "
    "max_B=-1, block_bucketize_pos=None, "
    "batch_size_per_feature=None, and total_num_blocks=None.";

void validate_supported_inputs(
    const at::Tensor& lengths,
    const at::Tensor& indices,
    const at::Tensor& block_sizes,
    const bool bucketize_pos,
    const bool sequence,
    const c10::optional<at::Tensor>& weights,
    const c10::optional<at::Tensor>& batch_size_per_feature,
    const int64_t max_B,
    const c10::optional<std::vector<at::Tensor>>& block_bucketize_pos,
    const bool keep_orig_idx,
    const c10::optional<at::Tensor>& total_num_blocks) {
    TORCH_CHECK(lengths.dim() == 1, "lengths must be 1D.");
    TORCH_CHECK(indices.dim() == 1, "indices must be 1D.");
    TORCH_CHECK(block_sizes.dim() == 1, "block_sizes must be 1D.");
    TORCH_CHECK(block_sizes.numel() > 0, "block_sizes must be non-empty.");
    TORCH_CHECK(
        lengths.scalar_type() == indices.scalar_type(),
        "lengths and indices must share dtype.");
    TORCH_CHECK(
        block_sizes.scalar_type() == lengths.scalar_type(),
        "block_sizes dtype must match lengths.");
    TORCH_CHECK(
        lengths.numel() % block_sizes.numel() == 0,
        "lengths.size(0) must be divisible by block_sizes.size(0).");

    if (weights.has_value()) {
        TORCH_CHECK(weights.value().dim() == 1, "weights must be 1D.");
        TORCH_CHECK(
            weights.value().numel() == indices.numel(),
            "weights must match indices length.");
        TORCH_CHECK(
            weights.value().scalar_type() == at::ScalarType::Float,
            "weights dtype must be float32.");
    }
    TORCH_CHECK(!batch_size_per_feature.has_value(), kUnsupportedCombinationMsg);
    TORCH_CHECK(max_B == -1, kUnsupportedCombinationMsg);
    TORCH_CHECK(
        !block_bucketize_pos.has_value() ||
            block_bucketize_pos.value().empty(),
        kUnsupportedCombinationMsg);
    TORCH_CHECK(!keep_orig_idx, kUnsupportedCombinationMsg);
    TORCH_CHECK(!total_num_blocks.has_value(), kUnsupportedCombinationMsg);
}

std::tuple<
    at::Tensor,
    at::Tensor,
    c10::optional<at::Tensor>,
    c10::optional<at::Tensor>,
    c10::optional<at::Tensor>>
block_bucketize_sparse_features_npu(
    const at::Tensor& lengths,
    const at::Tensor& indices,
    const bool bucketize_pos,
    const bool sequence,
    const at::Tensor& block_sizes,
    const int64_t my_size,
    const c10::optional<at::Tensor>& weights,
    const c10::optional<at::Tensor>& batch_size_per_feature,
    const int64_t max_B,
    const c10::optional<std::vector<at::Tensor>>& block_bucketize_pos,
    const bool keep_orig_idx,
    const c10::optional<at::Tensor>& total_num_blocks) {
    TORCH_CHECK(my_size > 0, "my_size must be positive.");
    if (lengths.scalar_type() == at::kInt) {
        TORCH_CHECK(
            my_size <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
            "my_size must fit into uint32 for int32 tensors.");
    }

    std::vector<at::Tensor> tensors = {lengths, indices, block_sizes};
    std::vector<std::string> names = {"lengths", "indices", "block_sizes"};
    if (weights.has_value()) {
        tensors.push_back(weights.value());
        names.push_back("weights");
    }
    check_tensor_npu_device(tensors, names);
    validate_supported_inputs(
        lengths,
        indices,
        block_sizes,
        bucketize_pos,
        sequence,
        weights,
        batch_size_per_feature,
        max_B,
        block_bucketize_pos,
        keep_orig_idx,
        total_num_blocks);

    const at::OptionalDeviceGuard guard(device_of(lengths));

    auto lengths_contig = lengths.contiguous();
    auto indices_contig = indices.contiguous();
    auto block_sizes_contig = block_sizes.contiguous();

    const auto lengths_size = lengths_contig.numel();
    const auto new_lengths_size = lengths_size * my_size;
    auto new_lengths =
        at::empty({new_lengths_size}, lengths_contig.options());
    auto new_indices =
        at::empty({indices_contig.numel()}, indices_contig.options());
    tensor_list block_bucketize_pos_storage;
    at::TensorList block_bucketize_pos_tensor_list;
    if (block_bucketize_pos.has_value()) {
        block_bucketize_pos_storage = block_bucketize_pos.value();
        block_bucketize_pos_tensor_list = at::TensorList(block_bucketize_pos_storage);
    } else {
        block_bucketize_pos_tensor_list = at::TensorList();
    }
    at::Tensor new_weights_tensor;
    at::Tensor weight_contig;
    if (weights.has_value()) {
        weight_contig = weights.value().contiguous();
        new_weights_tensor = at::empty({weight_contig.numel()}, weight_contig.options());
    }
    at::Tensor new_pos_tensor;
    at::Tensor unbucketize_permute_tensor;
    if (bucketize_pos) {
        new_pos_tensor = at::empty({indices_contig.numel()}, indices_contig.options());
    }
    if (sequence) {
        unbucketize_permute_tensor =
            at::empty({indices_contig.numel()}, indices_contig.options());
    }

    EXEC_NPU_CMD(
        aclnnBlockBucketizeSparseFeatures,
        lengths_contig,
        indices_contig,
        block_sizes_contig,
        weights,
        batch_size_per_feature,
        block_bucketize_pos_tensor_list,
        total_num_blocks,
        my_size,
        bucketize_pos,
        sequence,
        keep_orig_idx,
        max_B,
        new_lengths,
        new_indices,
        new_weights_tensor,
        new_pos_tensor,
        unbucketize_permute_tensor);

    c10::optional<at::Tensor> new_weights_opt = weights.has_value()
        ? c10::optional<at::Tensor>(new_weights_tensor)
        : c10::nullopt;
    c10::optional<at::Tensor> new_pos_opt = bucketize_pos
        ? c10::optional<at::Tensor>(new_pos_tensor)
        : c10::nullopt;
    c10::optional<at::Tensor> unbucketize_output = sequence
        ? c10::optional<at::Tensor>(unbucketize_permute_tensor)
        : c10::nullopt;

    return {
        new_lengths,
        new_indices,
        new_weights_opt,
        new_pos_opt,
        unbucketize_output};
}

TORCH_LIBRARY_FRAGMENT(mxrec, m) {
    m.def(
        "block_bucketize_sparse_features(Tensor lengths, Tensor indices, bool bucketize_pos, bool sequence, "
        "Tensor block_sizes, SymInt my_size, Tensor? weights=None, Tensor? batch_size_per_feature=None, "
        "SymInt max_B= -1, Tensor[]? block_bucketize_pos=None, bool keep_orig_idx=False, "
        "Tensor? total_num_blocks=None) -> (Tensor, Tensor, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m) {
    m.impl(
        "block_bucketize_sparse_features",
        &block_bucketize_sparse_features_npu);
}

TORCH_LIBRARY_IMPL(fbgemm, PrivateUse1, m) {
    m.impl(
        "block_bucketize_sparse_features",
        &block_bucketize_sparse_features_npu);
}
