#!/bin/bash
CURRENT_DIR=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
)

BUILD_TYPE="Release"
INSTALL_PREFIX="${CURRENT_DIR}/out"

SHORT=r:,v:,i:,b:,p:,d:,c,t:
LONG=run-mode:,soc-version:,install-path:,build-type:,install-prefix:,device:,compile-only,enable-test:
OPTS=$(getopt -a --options $SHORT --longoptions $LONG -- "$@")
eval set -- "$OPTS"
SOC_VERSION="Ascend910_9589"
COMPILE_ONLY=0
ENABLE_TEST=1

while :; do
    case "$1" in
    -r | --run-mode)
        RUN_MODE="$2"
        shift 2
        ;;
    -v | --soc-version)
        SOC_VERSION="$2"
        shift 2
        ;;
    -i | --install-path)
        ASCEND_INSTALL_PATH="$2"
        shift 2
        ;;
    -b | --build-type)
        BUILD_TYPE="$2"
        shift 2
        ;;
    -p | --install-prefix)
        INSTALL_PREFIX="$2"
        shift 2
        ;;
    -d | --device)
        export HKV_TEST_DEVICE="$2"
        shift 2
        ;;
    -c | --compile-only)
        COMPILE_ONLY=1
        shift
        ;;
    -t | --enable-test)
        ENABLE_TEST="$2"
        if ! [[ "$ENABLE_TEST" =~ ^[01]$ ]]; then
            echo "[ERROR]: ENABLE_TEST must be 0 or 1"
            exit 1
        fi
        shift 2
        ;;
    --)
        shift
        break
        ;;
    *)
        echo "[ERROR]: Unexpected option: $1"
        break
        ;;
    esac
done

RUN_MODE_LIST="cpu sim npu"
if [[ " $RUN_MODE_LIST " != *" $RUN_MODE "* ]]; then
    echo "[ERROR]: RUN_MODE error, This sample only support specify cpu, sim or npu!"
    exit -1
fi

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi

echo "ASCEND_HOME_PATH [$ASCEND_HOME_PATH]"
echo "_ASCEND_INSTALL_PATH [$_ASCEND_INSTALL_PATH]"

export ASCEND_TOOLKIT_HOME=${_ASCEND_INSTALL_PATH}
export ASCEND_HOME_PATH=${_ASCEND_INSTALL_PATH}
echo "[INFO]: Current compile soc version is ${SOC_VERSION}"
source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash
if [ "${RUN_MODE}" = "sim" ]; then
    # in case of running op in simulator, use stub .so instead
    export LD_LIBRARY_PATH=${_ASCEND_INSTALL_PATH}/tools/simulator/${SOC_VERSION}/lib:$LD_LIBRARY_PATH
elif [ "${RUN_MODE}" = "cpu" ]; then
    export LD_LIBRARY_PATH=${_ASCEND_INSTALL_PATH}/tools/tikicpulib/lib:${_ASCEND_INSTALL_PATH}/tools/tikicpulib/lib/${SOC_VERSION}:${_ASCEND_INSTALL_PATH}/tools/simulator/${SOC_VERSION}/lib:$LD_LIBRARY_PATH
fi

set -e
rm -rf build out
mkdir -p build
cmake -B build \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=1 \
    -DRUN_MODE=${RUN_MODE} \
    -DSOC_VERSION=${SOC_VERSION} \
    -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
    -DCMAKE_INSTALL_PREFIX=${INSTALL_PREFIX} \
    -DASCEND_CANN_PACKAGE_PATH=${_ASCEND_INSTALL_PATH} \
    -DENABLE_TEST=${ENABLE_TEST}
cmake --build build -j --verbose
cmake --install build

if [ $COMPILE_ONLY -eq 1 ]; then
    exit 0
fi

echo "======================ctest======================"
if [ $ENABLE_TEST -eq 1 ]; then
    export LD_LIBRARY_PATH=$(pwd)/3rdparty/googletest/lib:$LD_LIBRARY_PATH
    pushd build && ctest -V
    popd
fi

rm -f hkv_demo hkv_benchmark
cp ./out/bin/* ./

(
    export LD_LIBRARY_PATH=$(pwd)/out/lib:$(pwd)/out/lib64:${_ASCEND_INSTALL_PATH}/lib64:$LD_LIBRARY_PATH
    if [[ "$RUN_WITH_TOOLCHAIN" -eq 1 ]]; then
        if [ "${RUN_MODE}" = "npu" ]; then
            msprof op --application=./hkv_demo
        elif [ "${RUN_MODE}" = "sim" ]; then
            msprof op simulator --application=./hkv_demo
        elif [ "${RUN_MODE}" = "cpu" ]; then
            ./hkv_demo
        fi
    else
        ./hkv_benchmark > hkv_benchmark_run.log
        ./hkv_demo > hkv_demo_run.log
    fi
)
# tidy folder by delete log files
if [ "${RUN_MODE}" = "sim" ]; then
    rm -f *.log *.dump *.vcd *.toml *_log
fi
