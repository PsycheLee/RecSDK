**使用pytorch框架调用方式调用index_select_for_rank1_backward算子**

该样例基于Pytorch2.6.0、python3.11.0运行

### Pytorch框架对外接口原型

```python
torch.ops.mxrec.index_select_for_rank1_backward(Tensor grad_y, Tensor x, Tensor index) -> (Tensor, Tensor)
```

#### 参数说明
|  名称  |  输入/输出  | 参数类型 |  数据类型  |  数据格式  |  范围  |  说明  |
|  ---- |  ---- |  ----  |  ----  |  ----  |  ----  |  ----  |
|  grad_y | 输入 | Tensor | float32 | [index_num, ...] | NA | index select的反向grad |
|  x | 输入 | Tensor | float32 | [embed_dim] | NA | index select查询的tensor |
|  index | 输入 | Tensor | int32/int64 | [index_num, ...] | NA | index select查询的index<br>index内的值不得超过x第0维长度 |
|  grad_x | 输出 | Tensor | float32 | [embed_dim] | NA | x的梯度 |
|  grad_index | 输出 | Tensor | int32/int64 | [index_num, ...] | NA | index的梯度 |

### 运行算子样例

#### 算子编译与部署

算子编译部署请参考[RecSDK\cust_op\README.md](../../../../../README.md)中"单算子使用说明"-"算子编译"章节。

#### Pytorch编译

Pytorch框架适配层编译请参考[RecSDK\cust_op\README.md](../../../../../README.md)中"单算子使用说明"-"算子适配层编译"。

#### 算子调用示例,以下以pytest方式调用为例
```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sysconfig

import pytest
import torch
import torch_npu

DEVICE = "npu:7"
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")


def get_result_golden(grad: torch.Tensor, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    grad_x = torch.zeros_like(x, device=grad.device, dtype=grad.dtype)
    grad_x.scatter_add_(0, index, grad)
    return grad_x


def get_result_op(grad: torch.Tensor, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    grad_x, _ = torch.ops.mxrec.index_select_for_rank1_backward(grad, x, index)
    return grad_x


@pytest.mark.parametrize("embedding_dim", [129])
@pytest.mark.parametrize("index_shape", [2 ** i for i in range(15)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_gather_for_rank1(embedding_dim, index_shape, dtype):
    torch_npu.npu.set_device(DEVICE)
    grad_input = torch.randn(index_shape, dtype=torch.float32, device=DEVICE)
    x = torch.empty(embedding_dim, device=DEVICE)
    index = torch.randint(embedding_dim, size=(index_shape,), dtype=dtype, device=DEVICE)

    grad = get_result_golden(grad_input, x, index)
    grad_op = get_result_op(grad_input, x, index)
    assert torch.allclose(grad, grad_op, atol=1e-5)
    
    # 示例调用方式
    # grad = torch.randn(128*211*211, dtype=torch.float32, device="npu:7")
    # x = torch.empty(129, device="npu:7")
    # index = torch.randint(129, size=(128*211*211,), dtype=torch.int64, device="npu:7")
    # 
    # grad_x, _ = torch.ops.mxrec.index_select_for_rank1_backward(grad, x, index)
```

注：上述用例为通用场景执行，更详细精度、多场景测试用例请参考用例[`RecSDK/cust_op/test/gather_for_rank1_test/torch/test_index_select_for_rank1_backward.py`](../../../../../test/gather_for_rank1_test/torch/test_index_select_for_rank1_backward.py)。