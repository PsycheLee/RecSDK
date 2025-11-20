cmake_minimum_required(VERSION 3.16)

project(HKV_UT)

# 设置module搜索路径
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/../cmake)
set(GTEST_HOME ${CMAKE_CURRENT_LIST_DIR}/../3rdparty/googletest CACHE STRING "path to googletest installed")
find_package(GTest REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -ggdb -Wl,-rpath=${GTEST_HOME}/lib:${CMAKE_CURRENT_LIST_DIR}/../build/lib")

# 所有用例都依赖gtest
link_libraries(gtest_module)

add_executable(test_static_hashtable test_static_hashtable.cpp)
target_link_libraries(test_static_hashtable PRIVATE
  $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
  $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
  ascendc_kernels_${RUN_MODE}
  hkv_includes
  tiling_api
  platform
)
add_test(NAME test_static_hashtable COMMAND test_static_hashtable)

add_executable(test_find_or_insert test_find_or_insert.cpp)
target_link_libraries(test_find_or_insert PRIVATE
  $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
  $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
  ascendc_kernels_${RUN_MODE}
  hkv_includes
  tiling_api
  platform
)
add_test(NAME test_find_or_insert COMMAND test_find_or_insert)

add_executable(test_insert_or_assign test_insert_or_assign.cpp)
target_link_libraries(test_insert_or_assign PRIVATE
  $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
  $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
  ascendc_kernels_${RUN_MODE}
  hkv_includes
  tiling_api
  platform
)
add_test(NAME test_insert_or_assign COMMAND test_insert_or_assign)

add_executable(test_find_and_update test_find_and_update.cpp)
target_link_libraries(test_find_and_update PRIVATE
  $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
  $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
  ascendc_kernels_${RUN_MODE}
  hkv_includes
  tiling_api
  platform
)
add_test(NAME test_find_and_update COMMAND test_find_and_update)