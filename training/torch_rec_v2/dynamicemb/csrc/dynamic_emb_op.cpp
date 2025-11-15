
#include <pybind11/pybind11.h>

#include "dynamic_variable_base.h"
#include "utils.h"

namespace py = pybind11;
using namespace dyn_emb;

// PYTHON WARP
void bind_dyn_emb_op(py::module &m)
{
      py::class_<dyn_emb::InitializerArgs>(m, "InitializerArgs")
          .def(py::init<>())
          // 关键：相等比较
          .def("__eq__", [](const dyn_emb::InitializerArgs &a,
            const dyn_emb::InitializerArgs &b) {
                return a.mode_ == b.mode_ &&
                       a.mean_ == b.mean_ &&
                       a.stdDev_ == b.stdDev_ &&
                       a.lower_ == b.lower_ &&
                       a.upper_ == b.upper_ &&
                       a.value_ == b.value_;
            })
          .def(py::init([](const std::string &mode, float mean, float stdDev,
                           float lower, float upper, float value)
                        { return dyn_emb::InitializerArgs(mode, mean, stdDev, lower, upper,
                                                          value); }))
          .def(py::pickle(
              [](const InitializerArgs &p) { // __getstate__
                    return py::make_tuple(p.mode_, p.mean_, p.stdDev_, p.lower_, p.upper_,
                                          p.value_);
              },
              [](py::tuple t) { // __setstate__
                    if (t.size() != 6)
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
              [](dyn_emb::DataType keyType, dyn_emb::DataType valueType,
                 dyn_emb::EvictStrategy evictType, int64_t dim = 128,
                 int64_t initCapaity = 1024, int64_t maxCapaity = 2048,
                 size_t maxHbmForVectors = 0, size_t maxBucketSize = 128,
                 float maxLoadFactor = 0.5, int blockSize = 128,
                 int ioBlockSize = 1024, int deviceId = -1,
                 bool ioByCpu = false, bool useConstantMemory = false,
                 int reservedKeyStartBit = 0,
                 size_t numOfBucketsPerAlloc = 1,
                 const dyn_emb::InitializerArgs &initializerArgs =
                     dyn_emb::InitializerArgs(),
                 const int safeCheckMode =
                     static_cast<int>(SafeCheckMode::IGNORE),
                 const int optimizerType = static_cast<int>(OptimizerType::Null))
              {
                    int64_t pow2InitCapaity = NextPowerOfTwo(initCapaity);
                    int64_t pow2MaxCapaity = NextPowerOfTwo(maxCapaity);
                    auto table = dyn_emb::VariableFactory::Create(
                        keyType, valueType, evictType, dim, pow2InitCapaity,
                        pow2MaxCapaity, maxHbmForVectors, maxBucketSize,
                        maxLoadFactor, blockSize, ioBlockSize, deviceId,
                        ioByCpu, useConstantMemory, reservedKeyStartBit,
                        numOfBucketsPerAlloc, initializerArgs,
                        static_cast<SafeCheckMode>(safeCheckMode),
                        static_cast<OptimizerType>(optimizerType));
                    return table;
              }))
          .def("GetKeyType", &dyn_emb::DynamicVariableBase::GetKeyType,
               "Get Dynamic Emb Table key type")
          .def("GetValueType", &dyn_emb::DynamicVariableBase::GetValueType,
               "Get Dynamic Emb Table value type")
          .def("GetEvictStrategy", &dyn_emb::DynamicVariableBase::GetEvictStrategy,
               "Get evict strategy of Dynamic Emb Table.")
          .def("GetMaxCapacity", &dyn_emb::DynamicVariableBase::GetMaxCapacity,
               "Get max capacity of Dynamic Emb Table.")
          .def("GetInitializerArgs", &dyn_emb::DynamicVariableBase::GetInitializerArgs,
               "Get initializer arguments.");

      py::enum_<dyn_emb::DataType>(m, "DataType")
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
}
