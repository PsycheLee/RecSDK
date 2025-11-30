# EffBench

该文档介绍如何在NPU进行EffBench的profiling。

## 主要依赖

**TensorFlow:** 1.15.0

## 数据集准备

1. 对于 [Criteo](https://www.kaggle.com/c/criteo-display-ad-challenge) 数据集, 我们采用 [AFN](https://ojs.aaai.org/index.php/AAAI/article/view/5768) 的预处理，根据其提供的链接下载libsvm格式的数据集，进一步将其转换为tfrecord格式。
2. download url 'https://worksheets.codalab.org/rest/bundles/0x8dca5e7bac42470aa445f9a205d177c6/contents/blob/', 替换到download_criteo.py中的url。
   注：请保障url的可靠性，避免url不可信、返回超大结构体、OOM等问题。
    ```shell
    cd feature_interaction/data/
    python download_criteo.py
    python libsvm2tfrecord.py
    ```

2. 对于 [Ali-CCP](https://tianchi.aliyun.com/dataset/408) 数据集, 我们提供了一套完整的 [预处理流程](behaviour_and_multi_task/data/aliccp/README.md) :
    ```shell
    cd behaviour_and_multi_task/data/aliccp/
    bash run.sh
    ```

## 模型训推
首先需要在`launch.sh`中设置参数:
| 参数名称 | 参数说明 |
|-|-|
| JOB_ID | 任务id ｜
| PREPROCESSED_DATASET | 数据集路径 |
| DEVICE | 运行设备名称，目前支持cpu/cuda/npu |
| DEVICE_ID | 设备id序号 |
| OPEN_PROFILING | 打开profiling记录设备运行情况 |
| PROFILING_PATH | 设置profiling文件输出路径 |
| MODE | train/infer/eval 设置训练、推理、验证模式 |
| models | 设置需要运行的模型，支持模型见下方列表 |

| 类型 | 模型 |
| - | - |
| feature interaction | DLRM |
| feature interaction | AutoInt |
| feature interaction | DCN_v2 |
| feature interaction | DLRM |
| behaviour and multi-task | ETA |
| behaviour and multi-task | MMOE |
| behaviour and multi-task | DIEN |
| behaviour and multi-task | ESMM |
| behaviour and multi-task | SASRec |

1. 对于**feature interaction learning**模型:
    ```shell
    cd feature_interaction/src/
    bash launch.sh
    ```

2. 对于 **behaviour sequence modeling** 和 **multi-task learning** 模型:
    ```shell
    cd behaviour_and_multi_task/src/
    bash launch.sh
    ```

## Profiling

Profiling方法参考自[CANN官网](https://www.hiascend.com/document/detail/zh/canncommercial/80RC22/devaids/auxiliarydevtool/atlasprofiling_16_0029.html)。

### NPU设备

1. 在launch.sh中启用Profiling:
    ```shell
    OPEN_PROFILING=true
    ```
2. 运行`launch.sh`脚本，以特征交互模型为例:
    ```shell
    cd feature_interaction/src/
    bash launch.sh
    ```
3. 使用msprof工具解析:
    ```shell
    export MSPORF_TOOL=/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/profiler_tool/analysis/msprof/msprof.py
    
    python $MSPORF_TOOL import -dir <profile的output路径> (比如：/home/ma-user/work/EffBench/feature_interaction/profiling/train/PROF_000001_20241116222226387_LMAKGCJJFNJORPKC)
    ```

4. 查询性能数据信息，找到最大的`Iteration Number`对应的`Model ID`：
    ```shell
    python $MSPORF_TOOL query -dir <profile的output路径>
    ```

5. 使用msprof工具导出profiling文件:
    ```shell
    python $MSPORF_TOOL export timeline -dir <profile的output路径> --iteration-id 100 --model-id <上一步找到的Model ID>

    python $MSPORF_TOOL export summary -dir <profile的output路径> --iteration-id 100 --model-id <上一步找到的Model ID>
    ```

