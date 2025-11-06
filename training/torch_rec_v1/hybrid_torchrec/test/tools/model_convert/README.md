# NPU稀疏表保存数据转换工具说明
作用：将Rec SDK Torch框架NPU训练时保存的稀疏表数据加载到指定模型中，实现模型数据转换功能。

# 文件说明
```shell
model_convert_2_gpu.py
   |-- model_convert_2_gpu.py  # 转换脚本
   |-- test.py                 # 转换功能测试脚本
   |-- README.md               # 说明文档
```

# 使用示例

伪代码如下：

```python
import torch
import torchrec
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig

from model_convert_2_gpu import ModelConverter

# == 创建模型 ==
ebc_configs = [EmbeddingBagConfig(num_embeddings=10000, embedding_dim=16, name="table0")]
ebc_model = EmbeddingBagCollection(ebc_configs)
optimizer_class = torch.optim.Adam
dmp_model = torchrec.distributed.DistributedModelParallel(ebc_model, xxx)

# == 模型转换 ==
rank = 0  # 需获取到实际的rank id
path = "xxx"  # NPU 稀疏表数据保存路径，相对路径和绝对路径均可
model_converter = ModelConverter(rank)
# 调用load接口，会直接将NPU保存的稀疏表数据（embedding, optimizer）加载到dmp_model中
model_converter.load(dmp_model, path, optimizer_class)
```
