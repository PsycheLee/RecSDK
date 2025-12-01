/*
 * Copyright (c) 2022, NVIDIA CORPORATION.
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

#include "aclrtlaunch_gather_dim0.h"
#include "aclrtlaunch_device_timestamp.h"
#include "dynamic_variable_base.h"
#include "acl_singleton.h"
#include "utils.h"

namespace py = pybind11;
namespace dyn_emb {
constexpr int32_t MAX_THREADS_PER_BLOCK = 1024;
constexpr int32_t MAX_ELEMENTS_PER_THREAD = 4;
constexpr int32_t SMALL_DATA_THRESHOLD = 44 * MAX_THREADS_PER_BLOCK;
constexpr int32_t ELEMENTS_PER_BLOCK = MAX_THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREAD;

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

int64_t device_timestamp()
{
    // 获取当前流
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(true);

    // 申请内存, d-device, h-host
    int64_t *d_timestamp = nullptr;
    int64_t h_timestamp = 0;
    aclrtMalloc((void**)&d_timestamp, sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);

    // 调用算子，参数顺序：（blockDim, acl_stream, d_timestamp）
    ACLRT_LAUNCH_KERNEL(device_timestamp)(1, acl_stream, d_timestamp);

    // 将调用结果从设备内存复制到主机内存
    aclrtMemcpy(&h_timestamp, sizeof(int64_t), d_timestamp, sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);

    // 等待流中的所有操作完成
    aclrtSynchronizeStream(acl_stream);
    aclrtFree(d_timestamp);
    return h_timestamp;
}

// PYTHON WARP
void bind_dyn_emb_op(py::module &m)
{
      py::class_<dyn_emb::InitializerArgs>(m, "InitializerArgs")
          .def(py::init<>())
          // 相等比较
          .def("__eq__", [](const dyn_emb::InitializerArgs &a,
            const dyn_emb::InitializerArgs &b) {
                return a.mode_ == b.mode_ &&
                       a.mean_ == b.mean_ &&
                       a.std_dev_ == b.std_dev_ &&
                       a.lower_ == b.lower_ &&
                       a.upper_ == b.upper_ &&
                       a.value_ == b.value_;
            })
          .def(py::init([](const std::string &mode, float mean, float std_dev,
                           float lower, float upper, float value)
                        { return dyn_emb::InitializerArgs(mode, mean, std_dev, lower, upper,
                                                          value); }))
          .def(py::pickle(
              [](const InitializerArgs &p) { // __getstate__
                    return py::make_tuple(p.mode_, p.mean_, p.std_dev_, p.lower_, p.upper_,
                                          p.value_);
              },
              [](py::tuple t) { // __setstate__
                    constexpr int num_of_args = 6;
                    if (t.size() != num_of_args)
                          throw std::runtime_error(
                              "Invalid number args of InitializerArgs!");
                    InitializerArgs p(t[0].cast<std::string>(), t[1].cast<float>(),
                                      t[2].cast<float>(), t[3].cast<float>(),
                                      t[4].cast<float>(), t[5].cast<float>());
                    return p;
              }));

      py::class_<dyn_emb::DynamicVariableBase,
                 std::shared_ptr<dyn_emb::DynamicVariableBase>>(m, "DynamicEmbTable")
          .def(py::init(
              [](dyn_emb::DataType key_type, dyn_emb::DataType value_type,
                 dyn_emb::EvictStrategy evict_type, int64_t dim = 128,
                 int64_t init_capaity = 1024, int64_t max_capaity = 2048,
                 size_t max_hbm_for_vectors = 0, size_t max_bucket_size = 128,
                 float max_load_factor = 0.5, int block_size = 128,
                 int io_block_size = 1024, int device_id = -1,
                 bool io_by_cpu = false, bool use_constant_memory = false,
                 int reserved_key_start_bit = 0,
                 size_t num_of_buckets_per_alloc = 1,
                 const dyn_emb::InitializerArgs &initializer_args =
                     dyn_emb::InitializerArgs(),
                 const int safe_check_mode =
                     static_cast<int>(SafeCheckMode::IGNORE),
                 const int optimizer_type = static_cast<int>(OptimizerType::Null))
              {
                    int64_t pow2init_capaity = next_power_of_two(init_capaity);
                    int64_t pow2max_capaity = next_power_of_two(max_capaity);
                    auto table = dyn_emb::VariableFactory::Create(
                        key_type, value_type, evict_type, dim, pow2init_capaity,
                        pow2max_capaity, max_hbm_for_vectors, max_bucket_size,
                        max_load_factor, block_size, io_block_size, device_id,
                        io_by_cpu, use_constant_memory, reserved_key_start_bit,
                        num_of_buckets_per_alloc, initializer_args,
                        static_cast<SafeCheckMode>(safe_check_mode),
                        static_cast<OptimizerType>(optimizer_type));
                    return table;
              }))
          .def("get_key_type", &dyn_emb::DynamicVariableBase::get_key_type,
               "Get Dynamic Emb Table key type")
          .def("get_value_type", &dyn_emb::DynamicVariableBase::get_value_type,
               "Get Dynamic Emb Table value type")
          .def("get_evict_strategy", &dyn_emb::DynamicVariableBase::get_evict_strategy,
               "Get evict strategy of Dynamic Emb Table.")
          .def("get_max_capacity", &dyn_emb::DynamicVariableBase::get_max_capacity,
               "Get max capacity of Dynamic Emb Table.")
          .def("get_initializer_args", &dyn_emb::DynamicVariableBase::get_initializer_args,
               "Get initializer arguments.");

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

    m.def("gather_embedding", &gather_embedding, "gather_embedding", py::arg("inputs"), py::arg("indices"));
    m.def("device_timestamp", &device_timestamp, "device_timestamp");
}
}