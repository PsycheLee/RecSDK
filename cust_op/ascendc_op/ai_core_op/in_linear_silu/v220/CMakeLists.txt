cmake_minimum_required(VERSION 3.22)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_VERBOSE_MAKEFILE ON)

######## Catlass
set(CATLASS_INCLUDE_DIR ${CATLASS_HOME}/include)
set(ASCEND_CMAKE_PATH ${CATLASS_HOME}/cmake/modules)
list(APPEND CMAKE_MODULE_PATH ${ASCEND_CMAKE_PATH})

######## Project Information
project(${PROJECT_NAME} LANGUAGES ASCEND CXX)

set(MSOPGEN_PROJECT_SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/msopgen)
set(MSOPGEN_CMAKE_CURRENT_BINARY_DIR ${MSOPGEN_PROJECT_SOURCE_DIR}/build_out)

if(DEFINED CATLASS_BISHENG_ARCH AND (${CATLASS_BISHENG_ARCH} STREQUAL "a5"))
    set(IS_A5 1)
else()
    set(IS_A5 0)
endif()

if(NOT EXISTS ${MSOPGEN_PROJECT_SOURCE_DIR})
    # create tmp directory
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tmp)
    # msopgen can only generate to a directory with 755 persmission
    execute_process(
        COMMAND chmod 755 ${CMAKE_CURRENT_BINARY_DIR}/tmp
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    # copy json configuration file (use file(COPY ...) instead of file(COPY_FILE ...) for CMake <3.21)
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/${op_name}.json DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/tmp)
    # msopgen cann only generate from a 644 json configuration file
    execute_process(
        COMMAND chmod 644 ${CMAKE_CURRENT_BINARY_DIR}/tmp/${op_name}.json
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    find_program(MSOPGEN NAMES msopgen HINTS ${ASCEND_HOME_PATH})
    add_custom_target(generated_msopgen_project
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MSOPGEN_PROJECT_SOURCE_DIR}
        COMMAND ${MSOPGEN} gen -i tmp/${op_name}.json -c ${NPU_MODEL} -lan cpp -out msopgen
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/op_host/${op_name}.cpp ${MSOPGEN_PROJECT_SOURCE_DIR}/op_host}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/op_host/${op_name}_tiling.h ${MSOPGEN_PROJECT_SOURCE_DIR}/op_host}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_name}.cpp ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_name}*.h ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel}
        COMMAND ${CMAKE_COMMAND} -E echo "add_ops_compile_options\\(ALL OPTIONS -DCATLASS_BISHENG_ARCH=${CATLASS_BISHENG_ARCH} -I${CATLASS_INCLUDE_DIR} -DIS_A5=${IS_A5}" > ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel/CMakeLists.txt
        COMMAND ${CMAKE_COMMAND} -E echo $<IF:$<EQUAL:${IS_A5},1>, " -DENABLE_CV_COMM_VIA_SSBUF=true", ""> >> ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel/CMakeLists.txt
        COMMAND ${CMAKE_COMMAND} -E echo ")" >> ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel/CMakeLists.txt
        # uncomment this line to change the vendor name to "catlass" to avoid conflict
        COMMAND set -i "s/customize/${op_name}/g" ${MSOPGEN_PROJECT_SOURCE_DIR}/CMakePresets.json
        BYPRODUCTS ${MSOPGEN_PROJECT_SOURCE_DIR}
    )
    if(DEFINED ENABLE_ASCENDC_DUMP AND ENABLE_ASCENDC_DUMP)
        execute_process(COMMAND ${CMAKE_COMMAND} -E echo -e "    add_compile_definitions(ENABLE_ASCENDC_DUMP)\n    add_compile_definitions(ASCENDC_DUMP=1)\n    add_compile_definitions(ASCENDC_DEBUG)\n    add_compile_definitions(ascend_dump)" >> ${MSOPGEN_PROJECT_SOURCE_DIR}/op_kernel/CMakeLists.txt)
    endif()

else()
    add_custom_target(generated_msopgen_projext
        COMMENT "msOpGen project directory already exists"
    )
endif()

execute_process(COMMAND grep -i ^id= /etc/os-release OUTPUT_VARIABLE TEMP)
string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
set(SYSTEM_INFO "${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR}")
set(PACKAGE_NAME "custom_opp_${SYSTEM_INFO}.run")

add_custom_target(${op_name}_run_package
    COMMAND bash -c "${MSOPGEN_PROJECT_SOURCE_DIR}/build.sh"
    WORKING_DIRECTORY ${MSOPGEN_PROJECT_SOURCE_DIR}
    BYPRODUCTS
    "${MSOPGEN_CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}"
)
add_dependencies(${op_name}_run_package generated_msopgen_project)

install(
    FILES "${MSOPGEN_CMAKE_CURRENT_BINARY_DIR}/${PACKAGE_NAME}"
    DESTINATION run
    COMPONENT ${op_name}
)

install(CODE "message(STATUS \"Before executing example for aclnn interfaces, \")" COMPONENT ${op_name})
install(CODE "message(STATUS \"1. Install ${CMAKE_INSTALL_PREFIX}/run/${PACKAGE_NAME}. \")" COMPONENT ${op_name})
install(CODE "message(STATUS \"2. Follow installation logs to set environment variables. \")" COMPONENT ${op_name})