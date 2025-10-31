# 使用pytorch框架调用方式调用gather_for_rank1算子

该样例基于Pytorch2.6.0、python3.11.0运行。

## Pytorch框架对外接口原型

```python
torch.ops.mxrec.gather_for_rank1(Tensor x, Tensor index) -> Tensor
```

### 参数说明

| 名称 | 输入/输出 | 参数类型 | 数据类型 | 数据格式 | 范围 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| x | 输入 | Tensor | float16/float32 | [embed_dim] | [1,20480] | 仅支持一维 |
| index | 输入 | Tensor | int32/int64 | [index_num] | [1,] | 仅支持一维<br>index内元素值不得超过x的长度，否则可能导致算子执行失败 |
| y | 输出 | Tensor | float16/float32 | [index_num] | NA | NA |

## 运行算子样例

### 算子编译与部署

算子编译部署请参考[RecSDK\cust_op\README.md](../../../../../README.md)中"单算子使用说明"-"算子编译"章节。

### Pytorch框架适配层编译

Pytorch框架适配层编译请参考[RecSDK\cust_op\README.md](../../../../../README.md)中"单算子使用说明"-"算子适配层编译"。

### 算子调用示例

以下以pytest方式调用为例：

```python
import sysconfig
import pytest
import torch
import torch_npu
import numpy as np

torch.npu.config.allow_internal_format = False
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def get_loss(index: np.ndarray, weight: np.ndarray):
    weight_tensor = torch.nn.Parameter(torch.from_numpy(weight)).to(torch.float64)
    weight_tensor.retain_grad()

    index_tensor = torch.from_numpy(index).to(torch.int64)

    result = torch.index_select(weight_tensor, dim=0, index=index_tensor.view(-1))

    loss = torch.mean(result)
    loss.backward()

    grad = weight_tensor.grad.cpu().clone()
    return result.cpu().detach().numpy(), grad


def get_loss_op(index: np.ndarray, weight: np.ndarray, device: str):
    torch.npu.set_device(device)

    weight_tensor = torch.nn.Parameter(torch.from_numpy(weight)).to(device)
    weight_tensor.retain_grad()

    index_tensor = torch.from_numpy(index).to(device)

    result = torch.ops.mxrec.gather_for_rank1(weight_tensor, index_tensor.view(-1))

    loss = torch.mean(result)
    loss.backward()

    grad = weight_tensor.grad.cpu().clone()
    return result.cpu().detach().numpy(), grad


@pytest.mark.parametrize("embedding_dim", [1, 7, 8, 16, 32, 64, 128, 129, 256, 512])
@pytest.mark.parametrize("index_shape", [1, 63, 64, 70, 128, 256, 512])
@pytest.mark.parametrize("device", ["npu:0", "npu:5"])
def test_gather_for_rank1(embedding_dim, index_shape, device):
    weight = np.random.randn(embedding_dim).astype(dtype=np.float32)
    index = np.random.randint(embedding_dim, size=index_shape).astype(np.int64)

    result, grad = get_loss(index, weight)
    result_op, grad_op = get_loss_op(index, weight, device)

    assert np.allclose(result, result_op, atol=1e-6)
    assert np.allclose(grad, grad_op, atol=1e-5)
```

> **注意**
>
> 上述用例为通用场景执行，更详细精度、多场景测试用例请参考用例 [`RecSDK/cust_op/test/gather_for_rank1_test/torch/test_gather_for_rank1.py`](../../../../../test/gather_for_rank1_test/torch/test_gather_for_rank1.py)。