# dense_embedding_codegen_lookup_function_grad算子及样例说明

## dense_embedding_codegen_lookup_function_grad算子文件结构

```shell
├── dense_embedding_codegen_lookup_function_grad.json    # 算子原型配置
├── op_host    # dense_embedding_codegen_lookup_function_grad算子Host侧实现
├── op_kernel  # dense_embedding_codegen_lookup_function_grad算子Kernel侧实现
├── README.md  # dense_embedding_codegen_lookup_function_grad算子说明文档
└── run.sh     # dense_embedding_codegen_lookup_function_grad算子安装脚本
```

## Ascend C参考设计

更多详情可以参考CANN官方的Ascend
C算子开发手册[Ascend C算子开发](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0001.html)。

## dense_embedding_codegen_lookup_function_grad算子使用

1. 上传dense_embedding_codegen_lookup_function_grad文件夹到目标环境，并进入当前目录，执行指令对dense_embedding_codegen_lookup_function_grad算子进行编译和部署

```shell
bash run.sh
```

注：需先在环境中设置CANN相关环境变量，再执行算子编译和安装指令。使用默认路径安装CANN时设置环境变量指令如下：

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## dense_embedding_codegen_lookup_function_grad算子介绍

1. 算子分析

a) 算子的主要功能是实现fbgemm的dense_embedding_codegen_lookup_function_grad, 实现DP切分的查询功能
b) 算子参数说明：
输入:
* dev_weights: 表的weights；
* weights_grad: weights梯度;
* weights_offsets: 每张表的偏移量;
* D_offsets: 预留参数不支持配置;
* hash_size_cumsum: 预留参数不支持配置;
* indices: 查询表的indics;
* offsets: indices对应的偏移;
* indice_weights: 预留参数不支持配置;
* B_offset: 预留参数不支持配置;
* vbe_output_offsets_feature_rank: 预留参数不支持配置;
* vbe_B_offsets_rank_per_feature: 预留参数不支持配置;
输出:
* out: 输出抽取结果
* total_D: 输出的dim之和;
* max_D: 表中最大的Embedding Dim;;
* pooling_mode: 预留参数不支持配置;
* total_hash_size_bits: 预留参数不支持配置;
* feature_requires_grad: 预留参数不支持配置;
* output_dtype: 预留参数不支持配置;
* max_B: 预留参数不支持配置;
* max_B_feature_rank: 预留参数不支持配置;
* vbe_output_size: 预留参数不支持配置;

c) 算子约束说明：

* 支持的型号：Atlas A2系列产品;
* 支持的CANN版本：8.0.RC2及之后版本；
* 支持的输入数据类型：dev_weights为float32类型，weights_offsets、indices、offsets为int64，D_offsets为int32/int64；
* dev_weights表最大个数是1024，dims为所有表的[embed_dim * embed_size]，weights_offsets为表的个数[ num_embed ], indices的dim0为offset最后一位的值。offsets为[batchsize * num_embed + 1]。

## 算子逻辑
```
def dense_embedding_codegen_lookup_function_grad(weights_grad, weights_offsets, indices, c, max_D):
    result = []
    offset = 0
    batch_size = (offsets - 1) / weights_offsets
    for i in range(weights_offsets):
        for j in range(indices[i * batch_size], indices[(i + 1) * batch_size + 1]):
            for k in range(max_D):
                result[(indices[j] + weights_offsets[i] / max_D) * max_D + k] = result[(indices[j] + weights_offsets[i] / max_D) * max_D + k] + weights_grad[j * max_D + k]
                offset++
```