#!/bin/bash
# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

set -e

if [ "$#" -ne 1 ]; then
    echo "ERROR: Please specify the version to compile. e.g. 'bash $0 v220'"
    exit 1
fi

BUILD_VER=${1,,} # To lowercase

if [ "${BUILD_VER}" == "v220" ]; then
    echo "BUILD_VER: ${BUILD_VER}"
elif [ "${BUILD_VER}" == "A5" ]; then
    echo "BUILD_VER: ${BUILD_VER}"
else
    echo "ERROR: Unknown BUILD_VER:${BUILD_VER}"
    exit 1
fi

ARCH="$(uname -m)"
CUR_DIR=$(dirname "$(readlink -f "$0")")
ASCENDC_OP_DIR=$(dirname "${CUR_DIR}")
torch_plugin_path="${ASCENDC_OP_DIR}"/../framework/torch_plugin
ops_path="${ASCENDC_OP_DIR}"/ai_core_op

source /etc/profile


test_list="asynchronous_complete_cumsum
dense_to_jagged
jagged_to_padded_dense
split_embedding_codegen_forward_unweighted
backward_codegen_adagrad_unweighted_exact
permute2d_sparse_data
hstu_dense_forward_fuxi
hstu_dense_backward_fuxi
"

cd "${ASCENDC_OP_DIR}"

function make_output_dir() {
    mxrec_output_path="${ASCENDC_OP_DIR}"/output
    output_path="${CUR_DIR}"/output
    opp_output_path="${CUR_DIR}"/output/recsdk_ops
    mkdir -p "${mxrec_output_path}"
    mkdir -p "${output_path}"
    mkdir -p "${opp_output_path}"
}

function compile_ops_A2() {
    echo "OP Path: $ops_path"
    for dir in "$ops_path"/*; do
        cd "$ops_path"
        if [ -d "$dir" ]; then
            dir_name=$(basename "$dir")
            if [[ "$dir_name" == "cmake" || "$dir_name" == "common" ]]; then
                continue
            fi
            cur_ver_op_dir=${dir_name}/${BUILD_VER}
            echo "Entering directory: $dir_name, DIR: $dir"
            cd "$cur_ver_op_dir"
            for item in $test_list; do
                if [ "$item" == "$dir_name" ]; then
                    bash ./run.sh ai_core-Ascend910B1
                    new_op_name=mxrec_opp_"${dir_name}_A2".run
                    cd "$dir_name"
                    cp ./build_out/custom_opp*.run  "${new_op_name}"
                    mv "${new_op_name}" "${opp_output_path}"
                fi
            done

        fi
    done
}

function compile_ops_A5() {
    echo "OP Path: $ops_path"
    for dir in "$ops_path"/*; do
        cd "$ops_path"
        if [ -d "$dir" ]; then
            dir_name=$(basename "$dir")
            if [[ "$dir_name" == "cmake" || "$dir_name" == "common" ]]; then
                continue
            fi
            cur_ver_op_dir=${dir_name}/${BUILD_VER}
            echo "Entering directory: $dir_name, DIR: $dir"
            cd "$cur_ver_op_dir"
            for item in $test_list; do
                if [ "$item" == "$dir_name" ]; then
                    bash ./run.sh ai_core-Ascend910_95
                    new_op_name=mxrec_opp_"${dir_name}_A5".run
                    cd "$dir_name"
                    cp ./build_out/custom_opp*.run  "${new_op_name}"
                    mv "${new_op_name}" "${opp_output_path}"
                fi
            done

        fi
    done
}



# start to build mxrec-add-ons
make_output_dir
echo "----------------          compile  custom ops for torchrec             ----------------"

if [ "${BUILD_VER}" == "v220" ]; then
    compile_ops_A2
elif [ "${BUILD_VER}" == "A5" ]; then
    compile_ops_A5
else
    echo "ERROR: Unknown BUILD_VER:${BUILD_VER}"
    exit 1
fi

echo "----------------        compile success!!!!       ----------------"
