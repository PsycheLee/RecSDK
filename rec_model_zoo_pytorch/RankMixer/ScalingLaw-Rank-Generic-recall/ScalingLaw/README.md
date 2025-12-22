# 论文
https://www.arxiv.org/pdf/2507.15551

# 运行实例
跑NPU：
```shell
bash amazon_run.sh npu
```
跑GPU:
```shell
bash amazon_run.sh gpu
```
默认采集profiling，如果需要采集，需要配置环境变量：
```shell
export PROFILING_FLAG=True
```

# 参数配置
当前提供0.2B、0.5B、1B的配置文件，详见sample_configs目录，使用时需要在amazong_run.sh文件中修改config_file，选择不同的配置文件
