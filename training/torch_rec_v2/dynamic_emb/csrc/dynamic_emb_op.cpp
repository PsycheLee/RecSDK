/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"

#include "aclrtlaunch_get_new_length_and_offsets_op.h"
#include "aclrtlaunch_unique_op.h"
#include "aclrtlaunch_get_table_range_op.h"
#include "aclrtlaunch_gather_dim0.h"
#include "aclrtlaunch_block_bucketsize_sparse_features.h"
#include "dynamic_variable_base.h"
#include "acl_singleton.h"
#include "utils.h"

namespace py = pybind11;
namespace dyn_emb {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 4;
constexpr int32_t SMALL_DATA_THRESHOLD = 44 * MAX_THREADS_PER_BLOCK;
constexpr int32_t SMALL_DATA_THRESHOLD_32 = 24 * MAX_THREADS_PER_BLOCK;
constexpr int32_t ELEMENTS_PER_BLOCK = MAX_THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREAD;
constexpr float HASH_TABLE_FACTOR = 1.5f;
constexpr int64_t MIN_HASH_TABLE_CAPACITY = 1;
constexpr int32_t CACHE_ALIGN = 64;
constexpr size_t MIN_CORE_NUM = 1;

torch::Tensor gather_embedding(const torch::Tensor& inputs, const torch::Tensor& indices)
{
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(true);
    // data info
    int32_t indicesLength = indices.size(0);
    int32_t dataDim = inputs.size(1);
    auto output = at::empty({indicesLength, dataDim}, inputs.options());
    if (indicesLength == 0) {
        return output;
    }

    int32_t inLength = inputs.numel();
    int32_t outLength = indicesLength * dataDim;

    auto inputs_contin = inputs.contiguous();
    auto indices_contin = indices.contiguous();

    float* input_data = inputs_contin.data_ptr<float>();
    void* row_indices = indices_contin.data_ptr();

    void* output_data = output.data_ptr();

    // tiling info
    bool isInt32 = indices.dtype() == torch::kInt32;
    bool isSmall = (outLength <= SMALL_DATA_THRESHOLD);
    int32_t totalBlocks = (outLength + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK;
    int32_t maxCores = AclSingleton::GetInstance().GetMaxCores();
    int32_t coreNum = (totalBlocks < maxCores) ? totalBlocks : maxCores;

    int32_t blocksPerCore = totalBlocks / coreNum;    // 每核基础块数
    int32_t remainderBlocks = totalBlocks % coreNum;  // 余数块数

    ACLRT_LAUNCH_KERNEL(gather_dim0)(coreNum, acl_stream, input_data, row_indices, output_data, inLength, dataDim,
                                     indicesLength, outLength, totalBlocks, blocksPerCore, remainderBlocks, isInt32,
                                     isSmall);
    return output;
}

std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
block_bucketsize_sparse_features_npu(const at::Tensor& lengths, const at::Tensor& indices, bool bucketizePos,
                                     bool sequence, const at::Tensor& distTypePerFeature, const at::Tensor& blockSizes,
                                     int32_t mySize, const c10::optional<at::Tensor>& weights)
{
    const at::OptionalDeviceGuard guard(device_of(lengths));
    at::ScalarType targetIntDtype = indices.scalar_type();
    auto lengthsContig = lengths.to(targetIntDtype).contiguous();
    auto indicesContig = indices.to(targetIntDtype).contiguous();
    auto blockSizesContig = blockSizes.to(targetIntDtype).contiguous();
    auto distTypeContig = distTypePerFeature.to(targetIntDtype).contiguous();

    int32_t lengthSize = lengths.size(0);
    int32_t indicesSize = indices.size(0);
    int32_t T = blockSizes.size(0);
    int32_t B = lengthSize / T;
    auto offsetsContig = at::cumsum(lengthsContig, 0).contiguous();
    auto intOptions = at::TensorOptions().dtype(targetIntDtype).device(lengthsContig.device());
    auto newLengths = at::zeros({lengthSize * mySize}, intOptions);
    auto newIndices = at::empty({indicesSize}, intOptions);

    // 权重
    c10::optional<at::Tensor> newWeights = c10::nullopt;
    at::Tensor weightsContig;
    if (weights.has_value()) {
        weightsContig = weights.value().contiguous();
        newWeights = at::empty_like(weightsContig);
    } else {
        weightsContig = at::Tensor();
    }

    // 分桶位置
    c10::optional<at::Tensor> newPos = c10::nullopt;
    at::Tensor newPosTensor;
    if (bucketizePos) {
        newPos = at::empty({indicesSize}, intOptions);
        newPosTensor = newPos.value();
    } else {
        newPosTensor = at::Tensor();
    }

    // 反桶化
    c10::optional<at::Tensor> unbucketizePermute = c10::nullopt;
    at::Tensor unbucketizePermuteTensor;
    if (sequence) {
        unbucketizePermute = at::empty({indicesSize}, intOptions);
        unbucketizePermuteTensor = unbucketizePermute.value();
    } else {
        unbucketizePermuteTensor = at::Tensor();
    }

    // 分配工作空间（current_offsets）
    bool isInt32 = (targetIntDtype == torch::kInt32);
    size_t elemSize = isInt32 ? sizeof(int32_t) : sizeof(int64_t);
    size_t currentOffsetsSize = lengthSize * mySize * elemSize;
    size_t alignedWorkSpaceSize = ((currentOffsetsSize + CACHE_ALIGN - 1) / CACHE_ALIGN) * CACHE_ALIGN;

    // blocksum的累加和的空间
    size_t newLengthsTotalSize = lengthSize * mySize;
    bool isSmall = (newLengthsTotalSize <= (isInt32 ? SMALL_DATA_THRESHOLD_32 : SMALL_DATA_THRESHOLD));
    size_t elementsPerBlock4NewLength = isSmall ? MAX_THREADS_PER_BLOCK : ELEMENTS_PER_BLOCK;
    size_t totalBlocksForCusum = (newLengthsTotalSize + elementsPerBlock4NewLength - 1) / elementsPerBlock4NewLength;
    int32_t stride = CACHE_ALIGN / (isInt32 ? sizeof(int32_t) : sizeof(int64_t));
    size_t blockSumsSize = totalBlocksForCusum * stride * elemSize;
    alignedWorkSpaceSize += ((blockSumsSize + CACHE_ALIGN - 1) / CACHE_ALIGN) * CACHE_ALIGN;
    at::Tensor workspace =
        at::empty({static_cast<int64_t>(alignedWorkSpaceSize)}, lengthsContig.options().dtype(torch::kUInt8));
    void* currentOffsetsPtr = workspace.data_ptr<uint8_t>();

    // 计算核心数
    int32_t maxCores = AclSingleton::GetInstance().GetMaxCores();
    size_t coreNum = std::min(totalBlocksForCusum, static_cast<size_t>(maxCores));
    coreNum = std::max(coreNum, static_cast<size_t>(MIN_CORE_NUM));

    void* lengthsPtr = lengthsContig.data_ptr();
    void* indicesPtr = indicesContig.data_ptr();
    void* weightsPtr = weightsContig.defined() ? weightsContig.data_ptr() : nullptr;
    void* offsetsPtr = offsetsContig.data_ptr();
    void* distTypePtr = distTypeContig.data_ptr();
    void* blockSizesPtr = blockSizesContig.data_ptr();
    void* newlengthsPtr = newLengths.data_ptr();
    void* newIndicesPtr = newIndices.data_ptr();
    void* newweightsPtr = newWeights.has_value() ? newWeights.value().data_ptr() : nullptr;
    void* newPosPtr = newPosTensor.defined() ? newPosTensor.data_ptr() : nullptr;
    void* unbucketizePermutePtr = unbucketizePermuteTensor.defined() ? unbucketizePermuteTensor.data_ptr() : nullptr;

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    ACLRT_LAUNCH_KERNEL(block_bucketsize_sparse_features)
    (coreNum, stream, lengthsPtr, indicesPtr, weightsPtr, offsetsPtr, distTypePtr, blockSizesPtr, newlengthsPtr,
     newIndicesPtr, newweightsPtr, newPosPtr, unbucketizePermutePtr, currentOffsetsPtr,
     static_cast<int32_t>(lengthSize), static_cast<int32_t>(indicesSize), static_cast<int32_t>(mySize),
     static_cast<int32_t>(B), static_cast<int32_t>(isInt32), static_cast<int32_t>(weights.has_value()),
     static_cast<int32_t>(sequence), static_cast<int32_t>(bucketizePos));

    return std::make_tuple(newLengths, newIndices, newWeights, newPos, unbucketizePermute);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> unique_op_npu(const at::Tensor& key)
{
    const at::OptionalDeviceGuard guard(device_of(key));
    TORCH_CHECK(key.dtype() == torch::kInt64, "unique_op only supports int64 dtype for key");

    auto input_key = key.contiguous();
    int64_t key_numel = input_key.numel();
    // 计算哈希表容量和分配workspace
    int64_t hashTableCapacity = static_cast<int64_t>(std::ceil(key_numel * HASH_TABLE_FACTOR));
    hashTableCapacity = std::max(hashTableCapacity, MIN_HASH_TABLE_CAPACITY);
    size_t keySlotSize = hashTableCapacity * sizeof(int64_t);
    size_t countSlotSize = hashTableCapacity * sizeof(int64_t);
    size_t globalCounterSize = sizeof(int64_t);
    size_t userWorkspaceSize = keySlotSize + countSlotSize + globalCounterSize;
    // 按64B对齐
    userWorkspaceSize = ((userWorkspaceSize + CACHE_ALIGN - 1) / CACHE_ALIGN) * CACHE_ALIGN;
    at::Tensor workspace =
        at::empty({static_cast<int64_t>(userWorkspaceSize)}, input_key.options().dtype(torch::kUInt8));

    // 计算corenum的实际要用到的核心数
    size_t elementsPerBlock = MAX_THREADS_PER_BLOCK;
    size_t totalBlocks = (key_numel + elementsPerBlock - 1) / elementsPerBlock;
    int32_t maxCores = AclSingleton::GetInstance().GetMaxCores();
    size_t coreNum = std::min(totalBlocks, static_cast<size_t>(maxCores));
    coreNum = std::max(coreNum, static_cast<size_t>(MIN_CORE_NUM));

    auto unique_key = at::empty_like(input_key);
    auto restore_index = at::empty(input_key.sizes(), input_key.options().dtype(torch::kLong));
    auto count = at::zeros_like(unique_key, input_key.options().dtype(torch::kLong));

    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    ACLRT_LAUNCH_KERNEL(unique_op)(coreNum, stream, input_key.data_ptr<int64_t>(), unique_key.data_ptr<int64_t>(),
                                   restore_index.data_ptr<int64_t>(), count.data_ptr<int64_t>(),
                                   workspace.data_ptr<uint8_t>(), hashTableCapacity, static_cast<int32_t>(key_numel));

    auto valid_count = at::nonzero(count > 0).numel();
    unique_key = unique_key.narrow(0, 0, valid_count);
    count = count.narrow(0, 0, valid_count);

    return std::make_tuple(unique_key, restore_index, count);
}

at::Tensor get_table_range_npu(const at::Tensor& offsets, const at::Tensor& featureOffsets)
{
    const at::OptionalDeviceGuard guard(device_of(offsets));
    TORCH_CHECK(offsets.dtype() == featureOffsets.dtype(), "offsets and featureOffsets must have the same dtype");
    TORCH_CHECK(offsets.dtype() == torch::kInt32 || offsets.dtype() == torch::kInt64,
                "get_table_range_op only supports int32/int64 dtype");
    TORCH_CHECK(offsets.dim() == 1 && featureOffsets.dim() == 1, "offsets and featureOffsets must be 1D tensor");

    auto inputOffsets = offsets.contiguous();
    auto inputFeatureOffsets = featureOffsets.contiguous();
    auto tableRange = at::zeros_like(inputFeatureOffsets);
    int64_t tableNum = inputFeatureOffsets.size(0) - 1;
    int64_t featureNumXBatch = inputOffsets.size(0) - 1;
    int32_t isInt32 = (inputOffsets.dtype() == torch::kInt32) ? 1 : 0;

    // 配置内核启动参数
    size_t totalTasks = tableNum + 1;
    size_t elementsPerBlock = MAX_THREADS_PER_BLOCK;
    size_t totalBlocks = (totalTasks + elementsPerBlock - 1) / elementsPerBlock;

    // 获取设备最大可用AIV核心数
    int32_t maxCores = AclSingleton::GetInstance().GetMaxCores();
    size_t coreNum = std::min(totalBlocks, static_cast<size_t>(maxCores));
    coreNum = std::max(coreNum, static_cast<size_t>(MIN_CORE_NUM));

    // 算子执行阶段
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    ACLRT_LAUNCH_KERNEL(get_table_range_op)(coreNum, stream, inputOffsets.data_ptr(), inputFeatureOffsets.data_ptr(),
                                            tableRange.data_ptr(), featureNumXBatch, tableNum, isInt32);

    return tableRange;
}

void get_new_length_and_offsets_npu(const at::Tensor& dUniqueOffsets, const at::Tensor& dTableOffsetsInFeature,
                                    at::Tensor& newOffsets, at::Tensor& newLengths, int localBatchSize)
{
    const at::OptionalDeviceGuard guard(device_of(dUniqueOffsets));

    TORCH_CHECK(newOffsets.dtype() == torch::kInt32 || newOffsets.dtype() == torch::kInt64,
                "newOffsets only supports int32/int64 dtype (got ", newOffsets.dtype().name(), ")");
    TORCH_CHECK(newLengths.dtype() == newOffsets.dtype(),
                "newLengths dtype must match newOffsets (newOffsets: ", newOffsets.dtype().name(),
                ", newLengths: ", newLengths.dtype().name(), ")");

    int64_t newLengthsSize = newLengths.size(0);
    int32_t isInt32 = (newOffsets.dtype() == torch::kInt32) ? 1 : 0;
    auto inputUniqueOffsets = dUniqueOffsets.contiguous();
    auto inputTableOffsets = dTableOffsetsInFeature.contiguous();

    int64_t tableNum = inputTableOffsets.size(0) - 1;
    TORCH_CHECK(tableNum >= 0, "dTableOffsetsInFeature must have at least 1 element (size >=1)");
    // 配置内核启动参数
    size_t totalTasks = static_cast<size_t>(newLengthsSize);
    size_t elementsPerBlock = MAX_THREADS_PER_BLOCK;
    size_t totalBlocks = (totalTasks + elementsPerBlock - 1) / elementsPerBlock;
    int32_t maxCores = AclSingleton::GetInstance().GetMaxCores();
    size_t coreNum = std::min(totalBlocks, static_cast<size_t>(maxCores));
    coreNum = std::max(coreNum, static_cast<size_t>(MIN_CORE_NUM));

    // 算子执行阶段
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    ACLRT_LAUNCH_KERNEL(get_new_length_and_offsets_op)(
        coreNum, stream, inputUniqueOffsets.data_ptr<uint64_t>(), inputTableOffsets.data_ptr<int64_t>(),
        newOffsets.data_ptr(), newLengths.data_ptr(), tableNum, newLengthsSize, localBatchSize, isInt32);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> segmented_unique_op_npu(const at::Tensor& keys,
                                                                                   const at::Tensor& segmentRange)
{
    TORCH_CHECK(keys.dtype() == torch::kInt64, "segmented_unique_op_npu only supports int64 dtype for keys");
    int64_t keysNum = keys.size(0);

    at::Tensor hSegmentRange =
        at::empty(segmentRange.sizes(), segmentRange.options().device(at::kCPU).pinned_memory(true));
    hSegmentRange.copy_(segmentRange);

    int tableNum = segmentRange.size(0) - 1;
    std::vector<at::Tensor> tmpUniqueIndices(tableNum);
    for (int i = 0; i < tableNum; ++i) {
        tmpUniqueIndices[i] = at::empty_like(keys);
    }

    at::Tensor dUniqueNums = at::empty(tableNum, segmentRange.options());
    at::Tensor inverseIdx = at::empty(keysNum, segmentRange.options());
    at::Tensor hUniqueIndicesTableRange =
        at::zeros(tableNum + 1, segmentRange.options().device(at::kCPU).pinned_memory(true));

    // 分段去重
    for (int i = 0; i < tableNum; ++i) {
        int64_t indicesBegin = hSegmentRange[i].item<int64_t>();
        int64_t indicesEnd = hSegmentRange[i + 1].item<int64_t>();
        int64_t indicesLength = indicesEnd - indicesBegin;

        if (indicesLength == 0) {
            dUniqueNums.slice(0, i, i + 1).fill_(0);
            hUniqueIndicesTableRange[i + 1] = hUniqueIndicesTableRange[i];
        } else {
            at::Tensor tmpIndices = keys.slice(0, indicesBegin, indicesEnd).contiguous();
            at::Tensor tmpInverseIdx = inverseIdx.slice(0, indicesBegin, indicesEnd);
            auto [tmpUnique, tmpRestoreIndex, tmpCount] = unique_op_npu(tmpIndices);
            tmpInverseIdx.copy_(tmpRestoreIndex);

            int64_t tmpUniqueNum = tmpUnique.size(0);
            tmpUniqueIndices[i].narrow(0, 0, tmpUniqueNum).copy_(tmpUnique);
            dUniqueNums.slice(0, i, i + 1).fill_(tmpUniqueNum);
            hUniqueIndicesTableRange[i + 1] = hUniqueIndicesTableRange[i] + tmpUniqueNum;
        }
    }

    at::Tensor dUniqueIndicesTableRange = at::zeros(tableNum + 1, segmentRange.options());
    dUniqueIndicesTableRange.copy_(hUniqueIndicesTableRange);

    // 合并所有分段的唯一 keys
    int64_t numUniqueTotal = hUniqueIndicesTableRange[tableNum].item<int64_t>();
    at::Tensor uniqueKeys = at::empty(numUniqueTotal, keys.options());
    int64_t uniqueEmbsOffset = 0;

    for (int i = 0; i < tableNum; ++i) {
        int64_t tmpUniqueNum =
            hUniqueIndicesTableRange[i + 1].item<int64_t>() - hUniqueIndicesTableRange[i].item<int64_t>();
        if (tmpUniqueNum != 0) {
            uniqueKeys.slice(0, uniqueEmbsOffset, uniqueEmbsOffset + tmpUniqueNum)
                .copy_(tmpUniqueIndices[i].slice(0, 0, tmpUniqueNum));
            uniqueEmbsOffset += tmpUniqueNum;
        }
    }

    return std::make_tuple(uniqueKeys, inverseIdx, dUniqueIndicesTableRange, hUniqueIndicesTableRange);
}

// PYTHON WARP
void bind_dyn_emb_op(py::module& m)
{
    py::class_<dyn_emb::InitializerArgs>(m, "InitializerArgs")
        .def(py::init<>())
        // 相等比较
        .def("__eq__",
             [](const dyn_emb::InitializerArgs& a, const dyn_emb::InitializerArgs& b) {
                 return a.mode_ == b.mode_ && a.mean_ == b.mean_ && a.std_dev_ == b.std_dev_ && a.lower_ == b.lower_ &&
                        a.upper_ == b.upper_ && a.value_ == b.value_;
             })
        .def(py::init([](const std::string& mode, float mean, float std_dev, float lower, float upper, float value) {
            return dyn_emb::InitializerArgs(mode, mean, std_dev, lower, upper, value);
        }))
        .def(py::pickle(
            [](const InitializerArgs& p) {  // __getstate__
                return py::make_tuple(p.mode_, p.mean_, p.std_dev_, p.lower_, p.upper_, p.value_);
            },
            [](py::tuple t) {  // __setstate__
                constexpr int num_of_args = 6;
                if (t.size() != num_of_args)
                    throw std::runtime_error("Invalid number args of InitializerArgs!");
                InitializerArgs p(t[0].cast<std::string>(), t[1].cast<float>(), t[2].cast<float>(), t[3].cast<float>(),
                                  t[4].cast<float>(), t[5].cast<float>());
                return p;
            }));

    py::class_<dyn_emb::DynamicVariableBase, std::shared_ptr<dyn_emb::DynamicVariableBase>>(m, "DynamicEmbTable")
        .def(py::init([](dyn_emb::DataType key_type, dyn_emb::DataType value_type, dyn_emb::EvictStrategy evict_type,
                         int64_t dim = 128, int64_t init_capaity = 1024, int64_t max_capaity = 2048,
                         size_t max_hbm_for_vectors = 0, size_t max_bucket_size = 128, float max_load_factor = 0.5,
                         int block_size = 128, int io_block_size = 1024, int device_id = -1, bool io_by_cpu = false,
                         bool use_constant_memory = false, int reserved_key_start_bit = 0,
                         size_t num_of_buckets_per_alloc = 1,
                         const dyn_emb::InitializerArgs& initializer_args = dyn_emb::InitializerArgs(),
                         const int safe_check_mode = static_cast<int>(SafeCheckMode::IGNORE),
                         const int optimizer_type = static_cast<int>(OptimizerType::Null)) {
            int64_t pow2init_capaity = next_power_of_two(init_capaity);
            int64_t pow2max_capaity = next_power_of_two(max_capaity);
            auto table = dyn_emb::VariableFactory::Create(
                key_type, value_type, evict_type, dim, pow2init_capaity, pow2max_capaity, max_hbm_for_vectors,
                max_bucket_size, max_load_factor, block_size, io_block_size, device_id, io_by_cpu, use_constant_memory,
                reserved_key_start_bit, num_of_buckets_per_alloc, initializer_args,
                static_cast<SafeCheckMode>(safe_check_mode), static_cast<OptimizerType>(optimizer_type));
            return table;
        }))
        .def("get_key_type", &dyn_emb::DynamicVariableBase::get_key_type, "Get Dynamic Emb Table key type")
        .def("get_value_type", &dyn_emb::DynamicVariableBase::get_value_type, "Get Dynamic Emb Table value type")
        .def("get_evict_strategy", &dyn_emb::DynamicVariableBase::get_evict_strategy,
             "Get evict strategy of Dynamic Emb Table.")
        .def("get_max_capacity", &dyn_emb::DynamicVariableBase::get_max_capacity,
             "Get max capacity of Dynamic Emb Table.")
        .def("get_initializer_args", &dyn_emb::DynamicVariableBase::get_initializer_args, "Get initializer arguments.");

    py::enum_<dyn_emb::DataType>(m, "DynamicEmbDataType")
        .value("Float32", dyn_emb::DataType::Float32)
        .value("BFloat16", dyn_emb::DataType::BFloat16)
        .value("Float16", dyn_emb::DataType::Float16)
        .value("Int64", dyn_emb::DataType::Int64)
        .value("UInt64", dyn_emb::DataType::UInt64)
        .value("Int32", dyn_emb::DataType::Int32)
        .value("UInt32", dyn_emb::DataType::UInt32)
        .value("Size_t", dyn_emb::DataType::Size_t)
        .export_values();

    py::enum_<dyn_emb::EvictStrategy>(m, "EvictStrategy")
        .value("kLru", dyn_emb::EvictStrategy::kLru)
        .value("kLfu", dyn_emb::EvictStrategy::kLfu)
        .value("kEpochLru", dyn_emb::EvictStrategy::kEpochLru)
        .value("kEpochLfu", dyn_emb::EvictStrategy::kEpochLfu)
        .value("kCustomized", dyn_emb::EvictStrategy::kCustomized)
        .export_values();

    py::enum_<dyn_emb::SafeCheckMode>(m, "SafeCheckMode")
        .value("ERROR", dyn_emb::SafeCheckMode::ERROR)
        .value("WARNING", dyn_emb::SafeCheckMode::WARNING)
        .value("IGNORE", dyn_emb::SafeCheckMode::IGNORE)
        .export_values();

    py::enum_<dyn_emb::OptimizerType>(m, "OptimizerType")
        .value("Null", dyn_emb::OptimizerType::Null)
        .value("SGD", dyn_emb::OptimizerType::SGD)
        .value("Adam", dyn_emb::OptimizerType::Adam)
        .value("AdaGrad", dyn_emb::OptimizerType::AdaGrad)
        .value("RowWiseAdaGrad", dyn_emb::OptimizerType::RowWiseAdaGrad)
        .export_values();

    m.def("get_table_range_op", &get_table_range_npu, "Calculate table range based on offsets and feature offsets",
          py::arg("offsets"), py::arg("featureOffsets"));
    m.def("unique_op", &unique_op_npu, "NPU-accelerated unique operation for int64 tensor", py::arg("key"));
    m.def("segmented_unique_op", &segmented_unique_op_npu,
          "NPU-accelerated segmented unique operation for int64 tensor", py::arg("keys"), py::arg("segmentRange"));

    m.def("get_new_length_and_offsets_op", &get_new_length_and_offsets_npu,
          "NPU-accelerated calculation of new offsets and lengths", py::arg("d_unique_offsets"),
          py::arg("d_table_offsets_in_feature"), py::arg("new_offsets"), py::arg("new_lengths"),
          py::arg("local_batch_size"));

    m.def("gather_embedding", &gather_embedding, "gather_embedding", py::arg("inputs"), py::arg("indices"));

    m.def("block_bucketsize_sparse_features", &block_bucketsize_sparse_features_npu,
          "NPU-accelerated bucketize operation for sparse features", py::arg("lengths"), py::arg("indices"),
          py::arg("bucketizePos"), py::arg("sequence"), py::arg("distTypePerFeature"), py::arg("blockSizes"),
          py::arg("mySize"), py::arg("weights") = c10::nullopt);
}
}  // namespace dyn_emb