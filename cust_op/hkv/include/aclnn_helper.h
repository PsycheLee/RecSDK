/**
 * @file pytorch_npu_helper.hpp
 *
 * Copyright (C) 2024-2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef HKV_ACLNN_HELPER_H_
#define HKV_ACLNN_HELPER_H_

#include <acl/acl.h>
#include <vector>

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
      throw std::runtime_error("d_type [" + std::to_string(d_type) +
                               "] is not supported.");
    }
  }
}

size_t get_shape_size(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return static_cast<size_t>(shape_size);
}

class DeviceTensor {
 public:
  DeviceTensor(void* data, aclDataType d_type, std::vector<int64_t>&& shapes)
      : DeviceTensor(data, d_type, std::move(shapes),
                     get_shape_size(shapes) * get_acl_data_type_size(d_type)) {}

  DeviceTensor(void* data, aclDataType d_type, std::vector<int64_t>&& shapes,
               size_t data_size)
      : data(data),
        d_type(d_type),
        shapes(std::move(shapes)),
        is_continuous_data(true),
        data_size(data_size) {}

  static DeviceTensor create_device_tensor(aclDataType d_type,
                                           std::vector<int64_t>&& shapes) {
    void* data = nullptr;
    auto size = get_shape_size(shapes) * get_acl_data_type_size(d_type);
    auto ret = aclrtMalloc(&data, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
      throw std::runtime_error("aclrtMalloc error.");
    }
    DeviceTensor tensor(data, d_type, std::move(shapes), size);
    tensor.clear_flag = true;
    return tensor;
  }

  ~DeviceTensor() {
    if (clear_flag && (data != nullptr)) {
      (void)aclrtFree(data);
    }
  }

  const int64_t* get_shapes_data() const { return shapes.data(); }

  size_t get_shapes_size() const { return shapes.size(); }

  bool is_continuous() const { return is_continuous_data; }

  aclDataType get_data_type() const { return d_type; }

  void* get_data() const { return data; }

  size_t get_data_size() const { return data_size; }

 private:
  void* data = nullptr;
  aclDataType d_type;
  std::vector<int64_t> shapes;
  bool is_continuous_data = true;
  bool clear_flag = false;
  size_t data_size = 0;
};

inline aclTensor* ConvertType(const DeviceTensor& tensor) {
  // 当前仅支持连续内存
  if (!tensor.is_continuous()) {
    throw std::runtime_error(
        "tensor is not continuous, which is not supported now.");
  }

  auto shape = tensor.get_shapes_data();
  auto shape_size = tensor.get_shapes_size();
  std::vector<int64_t> strides(shape_size, 1);
  for (int64_t i = static_cast<int64_t>(shape_size) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  auto target_tensor = aclCreateTensor(
      shape, shape_size, tensor.get_data_type(), strides.data(), 0,
      aclFormat::ACL_FORMAT_ND, shape, shape_size, tensor.get_data());
  if (target_tensor == nullptr) {
    throw std::runtime_error("aclCreateTensor error.");
  }
  return target_tensor;
}

inline aclIntArray* ConvertType(const std::vector<int64_t>& vec) {
  if (vec.empty()) {
    return nullptr;
  }

  auto array = aclCreateIntArray(vec.data(), vec.size());
  if (array == nullptr) {
    throw std::runtime_error("aclCreateIntArray error.");
  }
  return array;
}

template <typename T>
T ConvertType(T t) {
  return t;
}

inline void Release(aclTensor* p) { aclDestroyTensor(p); }

inline void Release(aclIntArray* p) { aclDestroyIntArray(p); }

template <typename T>
void Release(T value) {
  (void)value;
}

template <typename Tuple, size_t... I>
void CallRelease(Tuple t, std::index_sequence<I...>) {
  (void)std::initializer_list<int>{(Release(std::get<I>(t)), 0)...};
}

template <typename Tuple>
void ReleaseConvertTypes(Tuple& t) {
  static constexpr auto size = std::tuple_size<Tuple>::value;
  CallRelease(t, std::make_index_sequence<size>{});
}

template <typename... Ts>
constexpr auto ConvertTypes(Ts&... args) {
  return std::make_tuple(ConvertType(args)...);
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

#define GET_WORKSAPCE_SIZE_FUNC(aclnn_api) aclnn_api##GetWorkspaceSize

#define EXEC_ACLNN_OP(aclnn_api, ...)                                  \
  do {                                                                 \
    uint64_t workspace_size = 0;                                       \
    uint64_t* workspace_size_addr = &workspace_size;                   \
    aclOpExecutor* executor = nullptr;                                 \
    aclOpExecutor** executor_addr = &executor;                         \
    auto converted_params =                                            \
        ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr); \
    auto workspace_status =                                            \
        call(GET_WORKSAPCE_SIZE_FUNC(aclnn_api), converted_params);    \
    void* workspace_addr = nullptr;                                    \
    if (workspace_size != 0) {                                         \
      auto ret = aclrtMalloc(&workspace_addr, workspace_size,          \
                             ACL_MEM_MALLOC_HUGE_FIRST);               \
    }                                                                  \
    auto api_ret =                                                     \
        aclnn_api(workspace_addr, workspace_size, executor, stream);   \
    ReleaseConvertTypes(converted_params);                             \
    if (workspace_size != 0) {                                         \
      aclrtFree(workspace_addr);                                       \
    }                                                                  \
  } while (false)

#endif  // HKV_ACLNN_HELPER_H_