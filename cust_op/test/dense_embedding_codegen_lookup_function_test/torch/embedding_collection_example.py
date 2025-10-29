# 启动训练（假设进程 PID 是 12345）
python -m deepspeed train.py

# 另开终端，安装 py-spy
pip install py-spy

# 实时查看调用栈
py-spy top --pid 12345

# 生成火焰图（包含完整调用路径）
py-spy record -o ds_profile.svg --pid 12345 --duration 30

import torch
import torch.nn as nn
try:
    from torchrec.modules.embedding_modules import EmbeddingCollection
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
    TORCHREC_AVAILABLE = True
except ImportError:
    print("警告: 未找到torchrec库，将使用模拟实现")
    TORCHREC_AVAILABLE = False

# 设置随机种子以确保可重现性
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

class SimpleEmbeddingCollection(nn.Module):
    """
    简化版EmbeddingCollection实现，用于在没有torchrec时进行测试
    """
    def __init__(self, num_embeddings, embedding_dim, device='cpu'):
        super(SimpleEmbeddingCollection, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.to(device)
        
    def forward(self, kjt):
        # 简化实现，只处理单个键的情况
        values = kjt.values()
        embeddings = self.embedding(values)
        return embeddings

def create_embedding_collection_cpu(num_embeddings, embedding_dim, device='cpu'):
    """
    创建CPU版本的EmbeddingCollection
    """
    if TORCHREC_AVAILABLE:
        # 创建EmbeddingCollection
        embedding_collection = EmbeddingCollection(
            tables=[
                {
                    "name": "table_0",
                    "num_embeddings": num_embeddings,
                    "embedding_dim": embedding_dim,
                    "data_type": torch.float32,
                }
            ],
            device=device
        )
    else:
        embedding_collection = SimpleEmbeddingCollection(num_embeddings, embedding_dim, device)
    
    return embedding_collection

def create_embedding_collection_device(num_embeddings, embedding_dim, device):
    """
    创建设备端版本的EmbeddingCollection
    """
    if TORCHREC_AVAILABLE:
        # 创建EmbeddingCollection
        embedding_collection = EmbeddingCollection(
            tables=[
                {
                    "name": "table_0",
                    "num_embeddings": num_embeddings,
                    "embedding_dim": embedding_dim,
                    "data_type": torch.float32,
                }
            ],
            device=device
        )
    else:
        embedding_collection = SimpleEmbeddingCollection(num_embeddings, embedding_dim, device)
    
    return embedding_collection

class MockKeyedJaggedTensor:
    """
    模拟KeyedJaggedTensor类
    """
    def __init__(self, values, lengths=None):
        self._values = values
        self._lengths = lengths if lengths is not None else torch.tensor([len(values)])
        
    def values(self):
        return self._values
        
    def lengths(self):
        return self._lengths

def create_sample_data(batch_size, max_seq_len, num_embeddings):
    """
    创建示例数据
    """
    if TORCHREC_AVAILABLE:
        # 创建KeyedJaggedTensor作为输入
        keys = ["table_0"]
        
        # 为每个批次生成随机索引
        values_list = []
        lengths_list = []
        
        total_values = 0
        for i in range(batch_size):
            # 随机序列长度
            seq_len = torch.randint(1, max_seq_len + 1, (1,)).item()
            # 生成随机索引（在num_embeddings范围内）
            values = torch.randint(0, num_embeddings, (seq_len,), dtype=torch.long)
            values_list.append(values)
            lengths_list.append(seq_len)
            total_values += seq_len
        
        # 合并所有批次的值
        values = torch.cat(values_list) if values_list else torch.tensor([], dtype=torch.long)
        lengths = torch.tensor(lengths_list, dtype=torch.long)
        
        # 创建KeyedJaggedTensor
        kjt = KeyedJaggedTensor(
            keys=keys,
            values=values,
            lengths=lengths
        )
    else:
        # 使用模拟实现
        seq_len = torch.randint(1, max_seq_len + 1, (1,)).item()
        values = torch.randint(0, num_embeddings, (seq_len,), dtype=torch.long)
        kjt = MockKeyedJaggedTensor(values)
    
    return kjt

def compare_tensors(tensor1, tensor2, name, atol=1e-6, rtol=1e-5):
    """
    对比两个张量是否相等
    """
    if tensor1.shape != tensor2.shape:
        print(f"{name}形状不匹配: {tensor1.shape} vs {tensor2.shape}")
        return False
    
    if tensor1.dtype != tensor2.dtype:
        print(f"{name}数据类型不匹配: {tensor1.dtype} vs {tensor2.dtype}")
        return False
    
    # 计算差异
    diff = torch.abs(tensor1 - tensor2)
    max_diff = torch.max(diff)
    mean_diff = torch.mean(diff)
    
    # 检查是否在容差范围内
    if torch.allclose(tensor1, tensor2, atol=atol, rtol=rtol):
        print(f"{name}验证通过 - 最大差异: {max_diff:.2e}, 平均差异: {mean_diff:.2e}")
        return True
    else:
        print(f"{name}验证失败 - 最大差异: {max_diff:.2e}, 平均差异: {mean_diff:.2e}")
        return False

def test_embedding_collection_forward():
    """
    测试EmbeddingCollection的前向传播
    """
    print("=== EmbeddingCollection前向传播测试 ===")
    
    # 参数设置
    num_embeddings = 1000
    embedding_dim = 64
    batch_size = 4
    max_seq_len = 10
    
    print(f"测试参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}")
    
    # 创建示例数据
    kjt = create_sample_data(batch_size, max_seq_len, num_embeddings)
    if TORCHREC_AVAILABLE:
        print(f"输入数据: keys={getattr(kjt, 'keys', lambda: ['table_0'])()}, "
              f"values.shape={kjt.values().shape}, lengths={kjt.lengths()}")
    else:
        print(f"输入数据: values.shape={kjt.values().shape}")
    
    # 创建CPU模型
    cpu_model = create_embedding_collection_cpu(num_embeddings, embedding_dim, device='cpu')
    
    # 创建设备模型（如果CUDA可用）
    if torch.cuda.is_available():
        device = 'cuda'
        device_model = create_embedding_collection_device(num_embeddings, embedding_dim, device)
        # 将模型参数复制到设备
        if TORCHREC_AVAILABLE:
            device_model.load_state_dict(cpu_model.state_dict())
        else:
            device_model.embedding.load_state_dict(cpu_model.embedding.state_dict())
    else:
        device = 'cpu'
        device_model = cpu_model
    
    print(f"使用设备: {device}")
    
    # CPU前向传播
    cpu_model.eval()
    with torch.no_grad():
        if TORCHREC_AVAILABLE:
            cpu_output = cpu_model(kjt.to('cpu'))
        else:
            cpu_output = cpu_model(kjt)
    
    if TORCHREC_AVAILABLE:
        print(f"CPU输出: {list(cpu_output.keys())}")
        for key, value in cpu_output.items():
            print(f"  {key}: values.shape={value.values().shape}, lengths={value.lengths()}")
    else:
        print(f"CPU输出: shape={cpu_output.shape}")
    
    # 设备前向传播
    device_model.eval()
    with torch.no_grad():
        if TORCHREC_AVAILABLE:
            device_output = device_model(kjt.to(device))
        else:
            device_output = device_model(kjt)
    
    if TORCHREC_AVAILABLE:
        print(f"设备输出: {list(device_output.keys())}")
        for key, value in device_output.items():
            print(f"  {key}: values.shape={value.values().shape}, lengths={value.lengths()}")
    else:
        print(f"设备输出: shape={device_output.shape}")
    
    # 对比结果
    print("\n=== 结果对比 ===")
    if TORCHREC_AVAILABLE:
        for key in cpu_output.keys():
            cpu_values = cpu_output[key].values()
            device_values = device_output[key].values().cpu()
            compare_tensors(cpu_values, device_values, f"输出 {key}")
    else:
        compare_tensors(cpu_output, device_output.cpu(), "输出")

def test_embedding_collection_backward():
    """
    测试EmbeddingCollection的反向传播
    """
    print("\n=== EmbeddingCollection反向传播测试 ===")
    
    # 参数设置
    num_embeddings = 1000
    embedding_dim = 64
    batch_size = 4
    max_seq_len = 10
    
    print(f"测试参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}")
    
    # 创建示例数据
    kjt = create_sample_data(batch_size, max_seq_len, num_embeddings)
    
    # 创建CPU模型
    cpu_model = create_embedding_collection_cpu(num_embeddings, embedding_dim, device='cpu')
    cpu_model.train()
    
    # 创建设备模型（如果CUDA可用）
    if torch.cuda.is_available():
        device = 'cuda'
        device_model = create_embedding_collection_device(num_embeddings, embedding_dim, device)
        # 将模型参数复制到设备
        if TORCHREC_AVAILABLE:
            device_model.load_state_dict(cpu_model.state_dict())
        else:
            device_model.embedding.load_state_dict(cpu_model.embedding.state_dict())
        device_model.train()
    else:
        device = 'cpu'
        device_model = cpu_model
        device_model.train()
    
    print(f"使用设备: {device}")
    
    # CPU反向传播
    if TORCHREC_AVAILABLE:
        cpu_output = cpu_model(kjt.to('cpu'))
    else:
        cpu_output = cpu_model(kjt)
    
    # 计算损失（均方误差）
    if TORCHREC_AVAILABLE:
        # 创建目标张量
        target = torch.randn_like(cpu_output["table_0"].values())
        # 计算损失
        cpu_loss = torch.mean((cpu_output["table_0"].values() - target) ** 2)
    else:
        target = torch.randn_like(cpu_output)
        cpu_loss = torch.mean((cpu_output - target) ** 2)
    
    # 反向传播
    cpu_loss.backward()
    
    # 获取CPU梯度
    cpu_embeddings_grad = {}
    if TORCHREC_AVAILABLE:
        for name, param in cpu_model.named_parameters():
            if param.grad is not None:
                cpu_embeddings_grad[name] = param.grad.clone()
                print(f"CPU梯度 {name}: shape={param.grad.shape}, "
                      f"mean={torch.mean(param.grad).item():.6f}")
    else:
        param = cpu_model.embedding.weight
        if param.grad is not None:
            cpu_embeddings_grad["embedding.weight"] = param.grad.clone()
            print(f"CPU梯度 embedding.weight: shape={param.grad.shape}, "
                  f"mean={torch.mean(param.grad).item():.6f}")
    
    # 设备反向传播
    if TORCHREC_AVAILABLE:
        device_kjt = kjt.to(device)
        device_output = device_model(device_kjt)
    else:
        device_kjt = kjt
        device_output = device_model(device_kjt)
    
    # 使用相同的损失计算方式
    if TORCHREC_AVAILABLE:
        # 使用CPU端的目标张量
        target_device = target.to(device)
        # 计算损失
        device_loss = torch.mean((device_output["table_0"].values() - target_device) ** 2)
    else:
        target_device = target.to(device)
        device_loss = torch.mean((device_output - target_device) ** 2)
    
    # 反向传播
    device_loss.backward()
    
    # 获取设备梯度
    device_embeddings_grad = {}
    if TORCHREC_AVAILABLE:
        for name, param in device_model.named_parameters():
            if param.grad is not None:
                device_embeddings_grad[name] = param.grad.clone().cpu()
                print(f"设备梯度 {name}: shape={param.grad.shape}, "
                      f"mean={torch.mean(param.grad).item():.6f}")
    else:
        param = device_model.embedding.weight
        if param.grad is not None:
            device_embeddings_grad["embedding.weight"] = param.grad.clone().cpu()
            print(f"设备梯度 embedding.weight: shape={param.grad.shape}, "
                  f"mean={torch.mean(param.grad).item():.6f}")
    
    # 对比梯度
    print("\n=== 梯度对比 ===")
    for name in cpu_embeddings_grad.keys():
        if name in device_embeddings_grad:
            compare_tensors(
                cpu_embeddings_grad[name], 
                device_embeddings_grad[name], 
                f"梯度 {name}",
                atol=1e-4,
                rtol=1e-3
            )

def main():
    """
    主函数
    """
    print("EmbeddingCollection对比测试")
    print("=" * 50)
    
    if not TORCHREC_AVAILABLE:
        print("注意: 未检测到torchrec库，将使用简化实现进行测试")
    
    try:
        # 测试前向传播
        test_embedding_collection_forward()
        
        # 测试反向传播
        test_embedding_collection_backward()
        
        print("\n=== 测试完成 ===")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()