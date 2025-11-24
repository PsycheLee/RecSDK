cmake_minimum_required(VERSION 3.10)

project(segmented_unique_op)

include("${CMAKE_CURRENT_LIST_DIR}/../../common/CommonTorchOpConfig.cmake")

add_library(segmented_unique_op SHARED segmented_unique_op.cpp)

target_compile_features(segmented_unique_op PRIVATE cxx_std_17)
target_compile_options(segmented_unique_op PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${GLIBCXX_ABI})

target_link_libraries(segmented_unique_op PUBLIC c10 torch torch_cpu torch_npu c_sec)
