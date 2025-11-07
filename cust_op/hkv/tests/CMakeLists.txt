cmake_minimum_required(VERSION 3.16)

project(HKV_UT)

# 设置module搜索路径
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/../cmake)
set(GTEST_HOME ${CMAKE_CURRENT_LIST_DIR}/../3rdparty/googletest CACHE STRING "path to googletest installed")
find_package(GTest REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -ggdb -Wl,-rpath=${GTEST_HOME}/lib:${CMAKE_CURRENT_LIST_DIR}/../build/lib")

# 所有用例都依赖gtest
link_libraries(gtest_module)

add_executable(test_demo test_demo.cpp)
target_link_libraries(test_demo PRIVATE
    hkv_includes
)
add_test(NAME test_demo COMMAND test_demo)

add_executable(test_hkv test_hkv.cpp)
target_link_libraries(test_hkv PRIVATE
    $<BUILD_INTERFACE:$<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>>
    $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},cpu>:ascendcl>>
    ascendc_kernels_${RUN_MODE}
    hkv_includes
)
add_test(NAME test_hkv COMMAND test_hkv)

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
