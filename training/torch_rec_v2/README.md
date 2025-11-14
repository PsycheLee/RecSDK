# dynamicemb适配npu基础版本说明

## 代码结构
```shell
.
├── benchmark                   # 基于开源的recsys-example适配的npu版本的benchmark，用于验证基本的建表，查表，反向更新功能
├── distributes                 # 基于开源的recsys-example适配的npu版本的框架代码，对所有涉及pybind的C++代码和CUDA代码进行python简单实现
  ├── initializers              # 初始化器，目前只适配了NormalInitializer
  ├── optimizers                # 优化器，包括优化器抽象类和派生的adam优化器
  ├── planner                   # 分片计划相关
  ├── sharding                  # 分片器，只实现了EC场景
  ├── dynamicemb_extensions.py  # 封装了所有涉及pybind的C++代码和CUDA代码，使用python的简单实现
  ├── ...                       # 其余文件的实现内容对标开源的recsys-example
└── README.md                   # 适配说明
```
## 编译安装
```shell
由于不涉及C++代码，该项目目前不需要编译，可以直接运行。依赖的包如下
# python == 3.11
# torch == 2,7,1
# torch_npu == 2.7.1
# torchrec == 1.2.0+npu
# fhgemm算子包的npu实现版本和torch框架适配安装
```

## 说明
1. 由于目前内部未实现fbgemm.invert_permute的npu版本，需要手动注释掉/torchrec/distributed/dist_data.py文件中的以下代码，否则output_dist将失败
```shell
if sparse_features_recat is not None:
    forward_recat_tensor = torch.ops.fbgemm.invert_permute(
        sparse_features_recat
    )
    backward_recat_tensor = sparse_features_recat
```
2.dynamic_emb_adam_with_pointer函数和load_from_pointers函数需要额外传入一个DynamicEmbTable参数，这是由于使用的数组位置来模拟指针，
不能像C++那样直接内存取址，只能通过数组位置来获取emb和优化器向量。后续替换为C++实现时，可以去掉该入参

3、当前的benchmark_embedding_collection.py为了保证调试效率，只设置了6个特征（原始26个），取消了multi_hot（设置hot_size=1），
并且调整了num_embeddings_per_feature的量级，这导致调试的时候num_iterations不要设置太大，不然会溢出，后期正在调试的时候需要恢复为原本值，

4、benchmark_embedding_collection.py文件需要预先加载libfbgemm_npu_api.so的路径，也就是fbgemm的pta适配层
```shell 
torch.ops.load_library(f"libfbgemm_npu_api.so")
```
5、分桶，去重，查表、all2all、梯度更新这些功能和精度使用替换的python实现已经简单验证过正常

6、模型训练的步骤，在benchmark目录执行以下命令，可以自己调整使用哪些卡训练，默认使用6、7两卡训练，覆盖all2all功能
```shell 

bash benchmark_embedding_collection.sh True True 32   #第一个True表示去重，第二个True表示开启dynamicemb  第三个16表示total_batch_size

```

7、整个训练流程已经在A2的机器上跑过，由于使用的都是通用的算子，fbgemm算子也有npu适配，步涉及其他自定义算子，所以预期A5应该也是可以的，这个还需要A5的环境搭建了再试试

8、本代码只做最基本的功能验证，不保证多步训练的性能和精度，由于训练数据都是仿真的最小集，训练多步会出现loss为nan的情况。