/**
 * @file pytorch_npu_helper.hpp
 *
 * Copyright (C) 2024-2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#pragma once

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <vector>
#include <utility>
#include <tuple>
#include "debug.h"

#ifdef TEST_MEM
#include <unordered_set>
namespace {
std::unordered_set<void*> g_mem_set;
#define CHECK_MEM_ALLOC(p)                                             \
  do {                                                                 \
    HKV_CHECK((g_mem_set.find(p) == g_mem_set.end()), "alloc error!"); \
    g_mem_set.insert(p);                                               \
  } while (false)

#define CHECK_MEM_RELEASE(p)                                             \
  do {                                                                   \
    HKV_CHECK((g_mem_set.find(p) != g_mem_set.end()), "release error!"); \
    g_mem_set.erase(p);                                                  \
  } while (false)
}  // namespace
#else
  #define CHECK_MEM_ALLOC(p) (void)(p)
  #define CHECK_MEM_RELEASE(p) (void)(p)
#endif


namespace npu {
namespace hkv {

class DeviceTensor {
 public:
  DeviceTensor() = default;

  void init(void* in_data, aclDataType in_d_type,
            std::vector<int64_t>&& in_shapes) {
    data = in_data;
    d_type = in_d_type;
    shapes = std::move(in_shapes);
    is_continuous_data = true;
    data_size = get_acl_data_type_size(d_type) * get_shape_size(shapes);
    clear_flag = false;
  }

  void init(aclDataType in_type, std::vector<int64_t>&& in_shapes) {
    if (data != nullptr) {
      return;
    }

    data_size = get_acl_data_type_size(in_type) * get_shape_size(in_shapes);
    auto ret = aclrtMalloc(&data, data_size, ACL_MEM_MALLOC_HUGE_FIRST);
    NPU_CHECK(ret);
    CHECK_MEM_ALLOC(data);
    d_type = in_type;
    shapes = in_shapes;
    is_continuous_data = true;
    clear_flag = true;
  }

  ~DeviceTensor() {
    if (clear_flag && (data != nullptr)) {
      (void)aclrtFree(data);
      CHECK_MEM_RELEASE(data);
    }
  }

  DeviceTensor(const DeviceTensor&) = delete;
  DeviceTensor& operator=(const DeviceTensor&) = delete;

  const int64_t* get_shapes_data() const { return shapes.data(); }

  size_t get_shapes_size() const { return shapes.size(); }

  bool is_continuous() const { return is_continuous_data; }

  aclDataType get_data_type() const { return d_type; }

  void* get_data() const { return data; }

  size_t get_data_size() const { return data_size; }

  // 满足可测性
  bool get_clear_flag() const { return clear_flag; }

 private:
  size_t get_acl_data_type_size(aclDataType d_type) {
    switch (d_type) {
      case aclDataType::ACL_INT32: {
        return sizeof(int32_t);
      }
      case aclDataType::ACL_INT64: {
        return sizeof(int64_t);
      }
      case aclDataType::ACL_FLOAT: {
        return sizeof(float);
      }
      default: {
        HKV_CHECK(false, log_format("d_type {} is not supported.", d_type));
      }
    }

    return 0;
  }

  size_t get_shape_size(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
      shape_size *= i;
    }
    return static_cast<size_t>(shape_size);
  }

 private:
  void* data = nullptr;
  aclDataType d_type = aclDataType::ACL_DT_UNDEFINED;
  std::vector<int64_t> shapes;
  bool is_continuous_data = true;
  size_t data_size = 0;
  // 默认不管理生命周期
  bool clear_flag = false;
};

inline aclTensor* convert_type(const DeviceTensor& tensor) {
  auto shape = tensor.get_shapes_data();
  auto shape_size = tensor.get_shapes_size();
  std::vector<int64_t> strides(shape_size, 1);
  for (int64_t i = static_cast<int64_t>(shape_size) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  auto target_tensor = aclCreateTensor(
      shape, shape_size, tensor.get_data_type(), strides.data(), 0,
      aclFormat::ACL_FORMAT_ND, shape, shape_size, tensor.get_data());
  HKV_CHECK((target_tensor != nullptr), "aclCreateTensor error.");
  CHECK_MEM_ALLOC(target_tensor);
  return target_tensor;
}

inline aclIntArray* convert_type(const std::vector<int64_t>& vec) {
  if (vec.empty()) {
    return nullptr;
  }

  auto array = aclCreateIntArray(vec.data(), vec.size());
  HKV_CHECK((array != nullptr), "aclCreateIntArray error.");
  CHECK_MEM_ALLOC(array);
  return array;
}

template <typename T>
T convert_type(T t) {
  return t;
}

inline void release(aclTensor* p) {
  if (p != nullptr) {
    (void)aclDestroyTensor(p);
    CHECK_MEM_RELEASE(p);
  }
}

inline void release(aclIntArray* p) {
  if (p != nullptr) {
    (void)aclDestroyIntArray(p);
    CHECK_MEM_RELEASE(p);
  }
}

template <typename T>
void release(T) {}

template <typename Tuple, size_t... I>
void call_release(Tuple t, std::index_sequence<I...>) {
  (void)std::initializer_list<int>{(release(std::get<I>(t)), 0)...};
}

template <typename Tuple>
void release_convert_types(Tuple& t) {
  static constexpr auto size = std::tuple_size<Tuple>::value;
  call_release(t, std::make_index_sequence<size>{});
}

template <typename... Ts>
constexpr auto convert_types(Ts&... args) {
  return std::make_tuple(convert_type(args)...);
}

template <typename Function, typename Tuple, size_t... I>
auto call(Function f, Tuple t, std::index_sequence<I...>) {
  return f(std::get<I>(t)...);
}

template <typename Function, typename Tuple>
auto call(Function f, Tuple t) {
  static constexpr auto size = std::tuple_size<Tuple>::value;
  return call(f, t, std::make_index_sequence<size>{});
}

template <typename... Args>
class TupleDeleter {
 public:
  explicit TupleDeleter(std::tuple<Args...>& t) : t(t) {};

  ~TupleDeleter() {
    release_convert_types(t);
  }

  TupleDeleter(const TupleDeleter&) = delete;
  TupleDeleter& operator=(const TupleDeleter&) = delete;

 private:
  std::tuple<Args...>& t;
};

class WorkspaceMng {
 public:
  WorkspaceMng() = default;

  ~WorkspaceMng() {
    if (workspace != nullptr) {
      (void)aclrtFree(workspace);
      CHECK_MEM_RELEASE(workspace);
    }
  }

  void set_workspace(void* workspace) { this->workspace = workspace; }

  WorkspaceMng(const WorkspaceMng&) = delete;
  WorkspaceMng& operator=(const WorkspaceMng&) = delete;

 private:
  void* workspace = nullptr;
};

#define GET_WORKSAPCE_SIZE_FUNC(aclnn_api) aclnn_api##GetWorkspaceSize

#define EXEC_ACLNN_OP(aclnn_api, ...)                                   \
  do {                                                                  \
    uint64_t workspace_size = 0;                                        \
    uint64_t* workspace_size_addr = &workspace_size;                    \
    aclOpExecutor* executor = nullptr;                                  \
    aclOpExecutor** executor_addr = &executor;                          \
    auto converted_params =                                             \
        convert_types(__VA_ARGS__, workspace_size_addr, executor_addr); \
    TupleDeleter tuple_deleter(converted_params);                       \
    auto workspace_status =                                             \
        call(GET_WORKSAPCE_SIZE_FUNC(aclnn_api), converted_params);     \
    NPU_CHECK(workspace_status);                                        \
    WorkspaceMng worksapceMng;                                          \
    void* workspace_addr = nullptr;                                     \
    if (workspace_size != 0) {                                          \
      auto aclnn_ret = aclrtMalloc(&workspace_addr, workspace_size,     \
                                   ACL_MEM_MALLOC_HUGE_FIRST);          \
      NPU_CHECK(aclnn_ret);                                             \
      CHECK_MEM_ALLOC(workspace_addr);                                  \
      worksapceMng.set_workspace(workspace_addr);                       \
    }                                                                   \
    auto api_ret =                                                      \
        aclnn_api(workspace_addr, workspace_size, executor, stream);    \
    NPU_CHECK(api_ret);                                                 \
  } while (false)

}  // namespace hkv
}  // namespace npu
