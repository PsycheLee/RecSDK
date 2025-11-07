# 使用PyTorch框架调用dense_embedding_codegen_lookup_function算子

该样例基于 PyTorch 2.6.0 和 Python 3.11.0 运行。

**注意：该算子为内部查表接口，不建议直接调用，推荐通过hybrid_torchrec/torchrec_embcache框架进行调用**

### 算子调用示例

```python
import sysconfig
import torch

# 加载NPU算子库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def test_dense_embedding_lookup():
    # 设备ID
    DEVICE_ID = "npu:0"
    
    # 创建测试数据
    dev_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32).to(DEVICE_ID)
    weights_offsets = torch.tensor([0, 3, 6], dtype=torch.int64).to(DEVICE_ID)
    d_offsets = torch.tensor([0, 2, 4], dtype=torch.int32).to(DEVICE_ID)
    hash_size_cumsum = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int64).to(DEVICE_ID)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    
    # 调用算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function(
        devWeights=dev_weights,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=4,
        maxD=2,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=2,
        indices=indices,
        offsets=offsets,
        poolingMode=0,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=0,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
    )
    
    print("Result:", result)

if __name__ == "__main__":
    test_dense_embedding_lookup()
```

### 反向传播算子调用示例

```python
import sysconfig
import torch

# 加载NPU算子库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def test_dense_embedding_lookup_grad():
    # 设备ID
    DEVICE_ID = "npu:0"
    
    # 创建测试数据
    dev_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32).to(DEVICE_ID)
    weights_grad = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float32).to(DEVICE_ID)
    weights_offsets = torch.tensor([0, 3, 6], dtype=torch.int64).to(DEVICE_ID)
    d_offsets = torch.tensor([0, 2, 4], dtype=torch.int32).to(DEVICE_ID)
    hash_size_cumsum = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    indices = torch.tensor([0, 1, 1, 0], dtype=torch.int64).to(DEVICE_ID)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64).to(DEVICE_ID)
    
    # 调用反向传播算子
    result = torch.ops.mxrec.dense_embedding_codegen_lookup_function_grad(
        devWeights=dev_weights,
        grad=weights_grad,
        weightsOffsets=weights_offsets,
        dOffsets=d_offsets,
        totalD=4,
        maxD=2,
        hashSizeCumsum=hash_size_cumsum,
        totalHashSizeBits=2,
        indices=indices,
        offsets=offsets,
        poolingMode=0,
        indiceWeightsOptional=None,
        featureRequiresGrad=None,
        outputDtypeOptional=0,
        bOffsetOptional=None,
        vbeOutputOffsetsFeatureRankOptional=None,
        vbeBOffsetsRankPerFeatureOptional=None,
        maxB=0,
        maxBFeatureRank=0,
        vbeOutputSize=0
    )
    
    print("Grad Result:", result[0])

if __name__ == "__main__":
    test_dense_embedding_lookup_grad()
```