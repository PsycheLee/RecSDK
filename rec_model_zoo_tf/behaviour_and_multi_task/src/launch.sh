#!/bin/bash

cur_path=$(dirname "$(readlink -f "$0")")
project_root=$(cd "$cur_path/../../../.." &&pwd)

export PYTHONPATH=${TFPLUGIN_INSTALL_PATH}:$PYTHONPATH
export PYTHONPATH=$PYTHONPATH:${project_root}
export JOB_ID=10088

PREPROCESSED_DATASET= #xxx/aliccp_out 数据集路径
DEVICE=cuda
DEVICE_ID=1
export CUDA_VISIBLE_DEVICES=${DEVICE_ID}
OPEN_PROFILING=true
PROFILING_PATH=${cur_path}/profiling
MODE=train

models=("eta")

if [ ${DEVICE} == "npu" ]; then
    source /usr/local/Ascend/driver/bin/setenv.bash
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/tfplugin/set_env.sh
    export ASCEND_DEVICE_ID=${DEVICE_ID}
    export RANK_ID=${DEVICE_ID}
    export DEVICE_ID=${DEVICE_ID}
    if [ ${OPEN_PROFILING} ]; then
        export PROFILING_MODE=true
        export PROFILING_OPTIONS='{"output":"'${PROFILING_PATH}'","training_trace":"on","task_trace":"on",
        "aicpu":"on","fp_point":"","bp_point":"","aic_metrics":"PipeUtilization"}'
        echo ${PROFILING_OPTIONS}
    fi
    echo "set npu"
fi

for model in ${models[@]}; do
python3 -u ./models/${model}.py --data_dir=$PREPROCESSED_DATASET \
                                --model_dir=../checkpoint/aliccp/${model}/ \
                                --task_type=${MODE} \
                                --device ${DEVICE} \
                                --device_id=${DEVICE_ID} \
                                --profiling_mode=${OPEN_PROFILING} \
                                --profiling_path=${PROFILING_PATH}/${model}/${MODE} \
                                --num_epochs=1 \
                                --batch_size=4096 \
                                --learning_rate=0.001 \
                                --embedding_size=16 \
                                --max_seq_len=50
done
