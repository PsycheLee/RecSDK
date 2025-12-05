# Ascend Rec SDK

## 最新消息

* [20251205] 资料结构整改。
* [20251129] HSTU算子优化。
* [20251113] 合入TensorFlow全下沉框架代码（POC）。

## 简介

Rec SDK作为面向互联网市场搜索推荐广告的应用使能SDK产品，对于搜索推荐广告模型训练的应用场景需求，提供基于昇腾平台的搜索推荐广告框架，支撑大规模搜推广场景，助力完成搜推广模型的高效训练。Rec
SDK的功能涉及：

1. 模型训练基础功能。支持单机单卡训练、多机多卡分布式训练。
2. 推荐场景特有功能。基于Rec SDK的稀疏表方案，Rec SDK提供必备功能，如特征保存和加载、特征准入、特征淘汰等。
3. 大规模稀疏表特有功能。支持加速卡内存、主机内存、主机磁盘多级存储、支持多机存储、支持动态扩容。规模可超10TB。

## 目录结构

```
mxrec/											# 项目根目录
|-- build/										# 构建脚本、生成的wheel包等
|
|-- cust_op/
|    |-- ascendc_op								# Ascend C编写，编译后在AI Core执行的算子和其编译脚本
|    |-- framework								# 算子适配层
|    |-- test								    # 算子测试用例
|    |-- tf_cpu_op								# CPU算子
|
|-- docs/								        # 项目镜像构建脚本、公网和邮箱地址及通信矩阵文档
|
|-- training
     |-- common									# 公共组件
     |-- tf_rec_v1								# 基于TensorFlow，适配NPU设备的非全下沉稀疏推荐框架
     |-- tf_rec_v2								# 基于TensorFlow，适配NPU设备的全下沉稀疏推荐框架（POC状态）
     |-- torch_rec_v1					        # 基于PyTorch、torchrec开源软件，适配NPU设备的稀疏推荐框架
          |-- hybrid_torchrec					# 适配NPU纯显存模式（Device Memory）的推荐训练框架
          |-- torchrec_embcache					# 适配NPU多级缓存模式（Device Memory + Host DDR）的推荐训练框架
          |-- torchrec_npu						# 基于torchrec开源组件的NPU适配pacth
```

## 版本说明
通常，RecSDK一年会有4个正式release版本。

具体版本更新内容，参见：

* [tf_rec_v1]()
* [torch_rec_v1]()

## 环境部署

支持的产品型号如下：
* Atlas 200T A2 Box16
* Atlas 800T A2 训练服务器
* Atlas 900 A3 SuperPoD 超节点

具体组件部署方式，参见：

* [tf_rec_v1]()
* [torch_rec_v1]()

## 快速入门

参见具体组件：

* [tf_rec_v1]()
* [torch_rec_v1]()

## 功能介绍&特性介绍

参见具体组件：

* [tf_rec_v1]()
* [torch_rec_v1]()

## API参考

参见具体组件：

* [tf_rec_v1]()
* [torch_rec_v1]()

## FAQ

参见具体组件：

* [tf_rec_v1]()
* [torch_rec_v1]()

## 安全声明

用户应根据自身业务，重新审视整个系统的网络安全加固措施，必要时可参考业界优秀加固方案和安全专家的建议。

具体安全加固措施，参见具体组件：

* [tf_rec_v1]()
* [torch_rec_v1]()

## 免责声明

本代码仓库中包含多个开发分支，这些分支可能包含未完成、实验性或未测试的功能。在正式发布之前，这些分支不应被用于任何生产环境或依赖关键业务的项目中。请务必仅使用我们的正式发行版本，以确保代码的稳定性和安全性。

使用开发分支所导致的任何问题、损失或数据损坏，本项目及其贡献者概不负责。 正式版本请参考Rec SDK正式release版本 https://gitcode.com/Ascend/RecSDK/releases

## License

Apache License Version 2.0，详见[LICENSE文件](https://gitcode.com/Ascend/RecSDK/blob/develop/LICENSE)

# Roadmap（2025Q4）

## TensorFlow

1. 例行镜像、配套表更新。

## TorchRec

1. 算子性能优化，涉及：
    1. asynchronous_complete_cumsum
    2. jagged_to_padded_dense
    3. dense_to_jagged
    4. permute2d_sparse_data
2. 支持梯度累积，涉及优化器：
    1. adagrad
    2. adam
    3. sgd
3. 适配PyTorch 2.7的版本配套，涉及TorchRec 1.2、FBGEMM 1.2。
4. HSTU算子优化：
    1. 支持Q、KV不等长。
    2. head num扩展到16。
    3. 支持自定义mask。
    4. 支持pagedHSTU。
5. 支持DataParallel训练。
6. 适配Python 3.12

## 建议与交流

贡献代码前，请先签署[开放项目贡献者许可协议（CLA）](https://clasign.osinfra.cn/sign/gitee_ascend-1611222220829317930)。

1. 如果您遇到bug，请[提交issue](https://gitcode.com/Ascend/RecSDK/issues)。
2. 如果您计划贡献bug-fixes，请提交Pull Requests，参见[具体要求](https://gitcode.com/Ascend/RecSDK/blob/develop/contributing.md#PullRequest)。
3. 如果您计划贡献新特性、功能，请先创建issue与我们讨论。写明需求背景/目的，如何设计，对现有API等的影响。未经讨论提交PR可能会导致请求被拒绝，因为项目演进方向可能与您的想法存在偏差。

更详细的交流、贡献方式，请参考[贡献指南](https://gitcode.com/Ascend/RecSDK/blob/develop/contributing.md)。
