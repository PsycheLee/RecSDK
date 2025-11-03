# 使用PyTorch框架调用gather_for_rank1算子

该样例基于 PyTorch 2.6.0 和 Python 3.11.0 运行。

## PyTorch框架对外接口原型

```
torch.ops.mxrec.gather_for_rank1(Tensor x, Tensor index) -> Tensor
```

### 参数说明

| 名称      | 输入/输出 | 参数类型 | 数据类型         | 数据格式       | 范围         | 说明                                     |
|---------|--------|------|--------------|------------|------------|----------------------------------------|
| x       | 输入     | Tensor | float16/float32 | `[embed_dim]` | `[1, 20480]` | 仅支持一维张量                                |
| index   | 输入     | Tensor | int32/int64    | `[index_num]` | `[1, ]`      | 仅支持一维张量；<br>index 中每个元素值不得超过 `x.size(0)`，否则会导致越界错误 |
| y (返回值) | 输出     | Tensor | float16/float32 | `[index_num]` | NA         | 返回从 `x` 中按 `index` 索引选取的元素组成的张量           |

## 运行算子样例

### 算子编译与部署

算子编译与部署请参考 [RecSDK\cust_op\README.md](../../../../../README.md) 中 “单算子使用说明” → “算子编译” 章节。

### PyTorch编译

PyTorch 框架适配层编译请参考 [RecSDK\cust_op\README.md](../../../../../README.md) 中 “单算子使用说明” → “算子适配层编译” 章节。

### 算子调用示例

以下以 `pytest` 测试方式调用为例，展示如何在训练流程中验证算子功能与梯度计算：

```
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sysconfig
import pytest
import torch
import torch_npu
import numpy as np

# 禁用NPU内部格式，确保数据布局一致
torch.npu.config.allow_internal_format = False
# 加载自定义算子库
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")


def get_loss(index: np.ndarray, weight: np.ndarray):
    """CPU参考实现：使用torch.index_select模拟gather_for_rank1行为"""
    weight_tensor = torch.nn.Parameter(torch.from_numpy(weight)).to(torch.float64)
    weight_tensor.retain_grad()

    index_tensor = torch.from_numpy(index).to(torch.int64)

    result = torch.index_select(weight_tensor, dim=0, index=index_tensor.view(-1))
    loss = torch.mean(result)
    loss.backward()

    grad = weight_tensor.grad.cpu().clone()
    return result.cpu().detach().numpy(), grad


def get_loss_op(index: np.ndarray, weight: np.ndarray, device: str):
    """NPU实现：调用自定义gather_for_rank1算子"""
    torch.npu.set_device(device)

    weight_tensor = torch.nn.Parameter(torch.from_numpy(weight)).to(device)
    weight_tensor.retain_grad()

    index_tensor = torch.from_numpy(index).to(device)

    # 调用自定义算子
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

    # 精度比对
    assert np.allclose(result, result_op, atol=1e-6), "前向输出不匹配"
    assert np.allclose(grad, grad_op, atol=1e-5), "梯度反向传播不匹配"


# --------------------------
# 直接调用示例（可用于推理或调试）
# --------------------------
"""
>>> import torch
>>> import torch_npu
>>>
>>> torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")
>>>
>>> # 准备输入
>>> weight = np.random.randn(129).astype(np.float32)
>>> index = np.random.randint(129, size=(128 * 211 * 211,)).astype(np.int64)
>>>
>>> weight_tensor = torch.from_numpy(weight).to("npu:0")
>>> index_tensor = torch.from_numpy(index).to("npu:0")
>>>
>>> # 执行算子
>>> output = torch.ops.mxrec.gather_for_rank1(weight_tensor, index_tensor)
>>> print(output.shape)  # torch.Size([5690624])
"""
```

> **提示**  
> 以上测试用例覆盖了常见维度组合与设备场景。如需更全面的精度测试与边界用例，请参考完整测试文件：  
> [`RecSDK/cust_op/test/gather_for_rank1_test/torch/test_gather_for_rank1.py`](../../../../../test/gather_for_rank1_test/torch/test_gather_for_rank1.py)
```

> **提示**  
> 以上测试用例覆盖了常见维度组合与设备场景。如需更全面的精度测试与边界用例，请参考完整测试文件：  
> [`RecSDK/cust_op/test/gather_for_rank1_test/torch/test_gather_for_rank1.py`](../../../../../test/gather_for_rank1_test/torch/test_gather_for_rank1.py)