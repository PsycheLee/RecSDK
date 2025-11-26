# Python3
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Torch REQUIRED)

set(pybind11_DIR "${Torch_INCLUDE_DIR}/pybind11" CACHE PATH "")


message("pybind11_DIR:  ${pybind11_DIR}")
find_package(pybind11 REQUIRED)

find_package(Threads REQUIRED)

add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=0)

file(GLOB_RECURSE SOURCES
        ./common/*.cpp
        ./emb_table/*.cpp
        ./embedding_cache/*.cpp
        ./hash_table/*.cpp
        ./feature_filter/*.cpp
        ./ops/*.cpp
        ./utils/*.cpp
        ./file_system/*.cpp
        ./bind.cpp
)

pybind11_add_module(embcache_pybind ${SOURCES})

# 链接 PyTorch 库
find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

target_link_libraries(embcache_pybind PRIVATE
        pybind11::module
        ${TORCH_LIBRARIES}
        ${TORCH_PYTHON_LIBRARY}
        securec
)

find_package(OpenMP REQUIRED)
target_link_libraries(embcache_pybind PRIVATE OpenMP::OpenMP_CXX)

target_include_directories(embcache_pybind PRIVATE
        .
)

message("CMAKE_INSTALL_PREFIX:${CMAKE_INSTALL_PREFIX}")
set_target_properties(embcache_pybind PROPERTIES PREFIX "" SUFFIX ".so")
install(TARGETS embcache_pybind
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}
        RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}
)

if (${CMAKE_BUILD_TYPE} MATCHES "UT")
    message(STATUS "CMAKE_BUILD_TYPE:UT")
    add_subdirectory(ut)
endif ()
