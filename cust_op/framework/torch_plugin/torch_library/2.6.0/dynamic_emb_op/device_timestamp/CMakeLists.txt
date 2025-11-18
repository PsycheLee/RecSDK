cmake_minimum_required(VERSION 3.10)

project(device_timestamp)

include("${CMAKE_CURRENT_LIST_DIR}/../../common/CommonTorchOpConfig.cmake")

add_library(device_timestamp SHARED device_timestamp.cpp)

target_compile_features(device_timestamp PRIVATE cxx_std_17)
target_compile_options(device_timestamp PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${GLIBCXX_ABI})

target_link_libraries(device_timestamp PUBLIC c10 torch torch_cpu torch_npu c_sec)
