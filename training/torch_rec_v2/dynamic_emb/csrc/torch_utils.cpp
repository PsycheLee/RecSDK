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
#include <chrono>
#include <pybind11/pybind11.h>
// #include "kernel_operator.h"

namespace py = pybind11;

namespace dyn_emb {
int64_t get_device_timestamp() {
    // int64_t systemCycle = AscendC::GetSystemCycle();
    // int64_t CycleToTimeBase = 20; // frequency 50MHz，20ns per cycle
    // int64_t timestamp = systemCycle * CycleToTimeBase; // convert system cycle to timestamp in nanoseconds
    // return timestamp;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace dyn_emb

// PYTHON WRAP
void bind_torch_utils(py::module &m) {
    m.def("device_timestamp", &dyn_emb::get_device_timestamp, "Get device timestamp in nanoseconds");
}
