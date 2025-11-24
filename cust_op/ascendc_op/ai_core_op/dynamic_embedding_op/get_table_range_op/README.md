# GetTableRangeOp算子及样例说明
本算子仅支持NPU调用

## GetTableRangeOp算子文件结构

```shell
├── get_table_range_op.json    # 算子原型配置
├── op_host    # GetTableRangeOp算子Host侧实现
├── op_kernel  # GetTableRangeOp算子Kernel侧实现
├── README.md  # GetTableRangeOp算子说明文档
└── run.sh     # GetTableRangeOp算子安装脚本
```

## get_table_range_op算子介绍

1. 算子分析

a) 算子的主要功能是实现获取各个表的偏移量；  
b) 算子输入说明：
输入：每个特征偏移：offsets [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]
     每个表特征数偏移：featureOffsets [0, 2, 5, 7]

c) 算子输出说明：
* tableRange：batch内每个表数据偏移, eg: [0, 4, 10, 14]


d) 算子约束说明：
* 支持的型号：Atlas A5系列产品;
* 支持的输入数据类型：int32, int64
* 输入的数据只支持1维。
* 算子参数均会在NPU显存中存放，请根据显存大小合理设置参数长度。


2. Host侧算子实现

Host侧算子实现在目录 op_host下

a) Tiling实现

namespace optiling域中的Tiling函数，主要实现从context中获取外部入参信息（输入参数指针、shape信息），及校验有效性；  
设置BlockDim，最后通过TilingData传递属性信息。

b) Shape推导

推导输出的rShape和DataType函数体。

c) 原型注册

定义了算子原型，并将算子注册到GE。

3. Kernel侧算子实现

Kernel侧算子实现在目录op_kernel下，其中包括：get_table_range_op.cpp。

a) 核函数的入口：`extern "C" __global__ __aicore__ void get_table_range_op`

b) 解析tiling参数：`GET_TILING_DATA(tilingData, tiling)`从TilingData中获取host侧传入的数据

c) 实现获取batch内表数据的偏移

## 算子使用说明
请参考:[RecSDK-Torch 自定义算子说明](https://gitcode.com/Ascend/RecSDK/blob/develop/cust_op/README.md)
