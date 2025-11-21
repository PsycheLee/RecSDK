cmake_minimum_required(VERSION 3.16)

project(HKV_UT)

# 设置module搜索路径
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/../cmake)
set(GTEST_HOME ${CMAKE_CURRENT_LIST_DIR}/../3rdparty/googletest CACHE STRING "path to googletest installed")
find_package(GTest REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -ggdb -Wl,-rpath=${GTEST_HOME}/lib:${CMAKE_CURRENT_LIST_DIR}/../build/lib")

# 所有用例都依赖gtest
link_libraries(gtest_module)

file(GLOB TEST_SRC_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

add_executable(test_main ${TEST_SRC_FILES})
target_link_libraries(test_main PRIVATE
  $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
  $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
  ascendc_kernels_${RUN_MODE}
  hkv_includes
  tiling_api
  platform
)
add_test(NAME test_main COMMAND test_main)
