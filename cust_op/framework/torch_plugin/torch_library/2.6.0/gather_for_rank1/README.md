**使用pytorch框架调用方式调用gather_for_rank1算子**

该样例基于Pytorch2.6.0、python3.11.0运行

### Pytorch框架对外接口原型

```python
torch.ops.mxrec.gather_for_rank1(Tensor x, Tensor index) -> Tensor
```

#### 参数说明
|  名称  |  输入/输出  | 参数类型 |  数据类型  |  数据格式  |  范围  |  说明  |
|  ---- |  ---- |  ----  |  ----  |  ----  |  ----  |  ----  |
|  x | 输入 | Tensor | float16/float32 | [embed_dim] | [1,20480] | 仅支持一维 |
|  index | 输入 | Tensor | int32/int64 | [index_num] | [1,] | 仅支持一维<br>index内元素值不得超过x的长度，否则可能导致算子执行失败 |
|  y | 输出 | Tensor | float16/float32 | [index_num] | NA | NA |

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

DEVICE = "npu:0"
torch.ops.load_library(f"{sysconfig.get_path('purelib')}/libfbgemm_npu_api.so")

def test_gather_for_rank1():
    # 生成随机输入数据
    x_dim = 129
    index_dim = 128 * 211 * 211
    
    x = torch.randn(x_dim).to(torch.float32).to(DEVICE)
    index = torch.randint(0, x_dim, (index_dim, )).to(torch.int64).to(DEVICE)
    
    # 执行gather_for_rank1操作
    y = torch.ops.mxrec.gather_for_rank1(x, index)
    
    # 验证结果
    expected_y = torch.index_select(x, dim=0, index=index)
    assert torch.allclose(y, expected_y, atol=1e-5)
```

注：上述用例为通用场景执行，更详细精度、多场景测试用例请参考用例[`RecSDK/cust_op/test/gather_for_rank1_test/torch/test_gather_for_rank1.py`](../../../../../test/gather_for_rank1_test/torch/test_gather_for_rank1.py)。