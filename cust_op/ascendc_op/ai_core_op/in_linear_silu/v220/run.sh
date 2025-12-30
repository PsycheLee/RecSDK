#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

set -x

SCRIPT_DIR="$(dirname "$(realpath "$0")")"
OUTPUT_DIR=$SCRIPT_DIR/output
BUILD_DIR=$SCRIPT_DIR/build
CMAKE_BUILD_TYPE=Release
TARGET=in_linear_silu_run_package
CMAKE_SOURCE_DIR=$SCRIPT_DIR

op_name="in_linear_silu"
OpName="$(echo "$op_name" | sed -r 's/(^|_)([a-z])/\U\2/g')"

if [[ "x${CATLASS_HOME}x" == "xx" ]]; then
  if [[ -d ${CMAKE_SOURCE_DIR}/third_party/catlass ]]; then
    CATLASS_HOME=${CMAKE_SOURCE_DIR}/third_party/catlass
  else
    if [[ -d ${CMAKE_SOURCE_DIR}/catlass ]]; then
      CATLASS_HOME=${CMAKE_SOURCE_DIR}/catlass
    fi
  fi
fi

if [[ "x${CATLASS_HOME}x" == "xx" ]]; then
  echo "[ERROR] CATLASS_HOME not specified" >&2
  echo "Pls download CATLASS_HOME v1.3.0 from https://raw.gitcode.com/cann/catlass/archive/refs/heads/v1.3.0.zip"
fi

CMAKE_OPTIONS+=("-DCATLASS_HOME=${CATLASS_HOME}")
CMAKE_OPTIONS+=("-DCATLASS_BISHENG_ARCH=a2")

VALID_AI_CORES=(
    "ai_core-Ascend910B1"
    "ai_core-Ascend910B2"
    "ai_core-Ascend910B3"
    "ai_core-Ascend910B4"
    "ai_core-Ascend910_93"
)
validate_ai_core() {
    local input_core="$1"
    for valid_core in "${VALID_AI_CORES[@]}"; do
        if [ "$input_core" = "$valid_core" ]; then
            echo "ai_core $input_core"
            return 0
        fi
    done
    echo "ai core must in : [${VALID_AI_CORES[*]}]" >&2
    exit 1
}

ai_core="ai_core-Ascend910B1"
if [ "$#" -eq 1 ]; then
  ai_core="$1"
  validate_ai_core $ai_core
fi

CMAKE_OPTIONS+=("-DNPU_MODEL=${ai_core}")


rm -rf $BUILD_DIR $OUTPUT_DIR
mkdir -p $OUTPUT_DIR

cmake -S "$CMAKE_SOURCE_DIR" -B "$BUILD_DIR" \
                    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
                    -DCMAKE_INSTALL_PREFIX="$OUTPUT_DIR" \
                    "${CMAKE_OPTIONS[@]}" -Dop_name=${op_name}

if [ $? -ne 0 ]
then
  exit 1
fi

cmake --build "$BUILD_DIR" --target "$TARGET" -j
        cmake --install "$BUILD_DIR" --component "$TARGET"
if [ $? -ne 0 ]
then
  exit 1
fi

bash ./build/in_linear_silu/build_out/custom_opp_*_*.run
if [ $? -ne 0 ]
then
  exit 1
fi

if test -f ./build/in_linear_silu/build_out/custom_opp_*_*.run
then
  exit 0
fi

exit 1