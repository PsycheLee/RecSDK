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
import sysconfig
import torch
import torch_npu
import numpy as np

DEVICE = "npu:0"
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def test_index_select_for_rank1_backward():
    # 生成随机输入数据
    grad = np.ones([128, 211, 211]).astype(np.float32)
    x = np.ones([129]).astype(np.float32)
    index = np.arange(128)[:, np.newaxis, np.newaxis].repeat(211, axis=1).repeat(211, axis=2) 
    
    grad_torch = torch.from_numpy(grad).to(torch.float32).to(DEVICE)
    x_torch = torch.from_numpy(x).to(torch.float32).to(DEVICE)
    index_torch = torch.from_numpy(index).to(torch.int64).to(DEVICE)
    
    # 执行index_select_for_rank1_backward操作
    grad_x, grad_index = torch.ops.mxrec.index_select_for_rank1_backward(grad_torch, x_torch, index_torch)
    
    # 验证结果维度
    assert grad_x.shape == x_torch.shape
    assert grad_index.shape == index_torch.shape
```

注：上述用例为通用场景执行，更详细精度、多场景测试用例请参考相关测试文件。