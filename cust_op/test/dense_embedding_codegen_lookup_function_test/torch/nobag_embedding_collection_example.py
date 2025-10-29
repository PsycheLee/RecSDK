import torch
import torch.nn as nn
import numpy as np
import json
import os
from typing import Dict, Any

# 设置随机种子以确保可重现性
torch.manual_seed(42)
np.random.seed(42)

try:
    from torch.profiler import profile, record_function, ProfilerActivity
    PROFILER_AVAILABLE = True
except ImportError:
    print("警告: 未找到torch.profiler，将不进行profiling")
    PROFILER_AVAILABLE = False

def create_nobag_embedding_model(num_embeddings, embedding_dim, device='cpu'):
    """
    创建NoBag版本的嵌入模型
    """
    class NoBagEmbeddingModel(nn.Module):
        def __init__(self, num_embeddings, embedding_dim, device):
            super(NoBagEmbeddingModel, self).__init__()
            self.device = device
            # 创建嵌入表
            self.embedding_table = nn.Embedding(num_embeddings, embedding_dim)
            self.embedding_table.to(device)
            
        def forward(self, indices):
            """
            前向传播
            Args:
                indices: 索引张量
            """
            # 确保输入在正确的设备上
            indices = indices.to(self.device)
            
            # 执行嵌入查找
            embeddings = self.embedding_table(indices)
            
            return embeddings
    
    return NoBagEmbeddingModel(num_embeddings, embedding_dim, device)

def create_sample_data(batch_size, max_seq_len, num_embeddings):
    """
    创建示例数据
    """
    # 为每个批次生成随机索引
    indices_list = []
    total_indices = 0
    
    for i in range(batch_size):
        # 随机序列长度
        seq_len = np.random.randint(1, max_seq_len + 1)
        # 生成随机索引（在num_embeddings范围内）
        indices = torch.randint(0, num_embeddings, (seq_len,), dtype=torch.long)
        indices_list.append(indices)
        total_indices += seq_len
    
    # 合并所有批次的索引
    indices = torch.cat(indices_list) if indices_list else torch.tensor([], dtype=torch.long)
    
    return indices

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

def parse_profile_results(profile_result_file: str) -> Dict[str, Any]:
    """
    解析profile结果文件
    """
    if not os.path.exists(profile_result_file):
        print(f"Profile结果文件不存在: {profile_result_file}")
        return {}
    
    try:
        # 读取profile结果
        with open(profile_result_file, 'r') as f:
            data = json.load(f)
        
        # 解析关键信息
        result = {
            "events": [],
            "total_time": 0,
            "kernel_calls": {}
        }
        
        # 查找与dense_embedding_codegen_lookup_function相关的调用
        if "traceEvents" in data:
            for event in data["traceEvents"]:
                if "name" in event:
                    # 查找算子调用
                    if "dense_embedding_codegen_lookup_function" in event["name"]:
                        result["events"].append(event)
                        
                        # 统计调用次数和时间
                        kernel_name = event["name"]
                        if kernel_name not in result["kernel_calls"]:
                            result["kernel_calls"][kernel_name] = {
                                "count": 0,
                                "total_duration": 0
                            }
                        
                        result["kernel_calls"][kernel_name]["count"] += 1
                        if "dur" in event:
                            result["kernel_calls"][kernel_name]["total_duration"] += event["dur"]
        
        return result
    except Exception as e:
        print(f"解析profile文件时出错: {e}")
        return {}

def test_nobag_embedding_forward_with_profiling():
    """
    测试NoBag版本嵌入模型的前向传播并进行profiling
    """
    print("=== NoBag嵌入模型前向传播测试(带Profiling) ===")
    
    # 参数设置
    num_embeddings = 1000
    embedding_dim = 64
    batch_size = 4
    max_seq_len = 10
    
    print(f"测试参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}")
    
    # 创建示例数据
    indices = create_sample_data(batch_size, max_seq_len, num_embeddings)
    print(f"输入数据: indices.shape={indices.shape}, indices.dtype={indices.dtype}")
    
    # 创建CPU模型
    cpu_model = create_nobag_embedding_model(num_embeddings, embedding_dim, device='cpu')
    
    # 创建设备模型（如果CUDA可用）
    if torch.cuda.is_available():
        device = 'cuda'
        device_model = create_nobag_embedding_model(num_embeddings, embedding_dim, device)
        # 将模型参数复制到设备
        device_model.load_state_dict(cpu_model.state_dict())
    else:
        device = 'cpu'
        device_model = cpu_model
    
    print(f"使用设备: {device}")
    
    # CPU前向传播（带profiling）
    cpu_model.eval()
    cpu_output = None
    
    if PROFILER_AVAILABLE:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            with record_function("cpu_forward"):
                with torch.no_grad():
                    cpu_output = cpu_model(indices.to('cpu'))
        
        # 保存profile结果
        prof.export_chrome_trace("nobag_cpu_forward_profile.json")
        print("CPU前向传播profile结果已保存到: nobag_cpu_forward_profile.json")
    else:
        with torch.no_grad():
            cpu_output = cpu_model(indices.to('cpu'))
    
    print(f"CPU输出: shape={cpu_output.shape}, dtype={cpu_output.dtype}")
    
    # 设备前向传播（带profiling）
    device_model.eval()
    device_output = None
    
    if PROFILER_AVAILABLE and device != 'cpu':
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            with record_function("device_forward"):
                with torch.no_grad():
                    device_output = device_model(indices.to(device))
        
        # 保存profile结果
        prof.export_chrome_trace("nobag_device_forward_profile.json")
        print("设备前向传播profile结果已保存到: nobag_device_forward_profile.json")
    else:
        with torch.no_grad():
            device_output = device_model(indices.to(device))
    
    print(f"设备输出: shape={device_output.shape}, dtype={device_output.dtype}")
    
    # 对比结果
    print("\n=== 结果对比 ===")
    compare_tensors(cpu_output, device_output.cpu(), "前向传播输出")

def test_nobag_embedding_backward_with_profiling():
    """
    测试NoBag版本嵌入模型的反向传播并进行profiling
    """
    print("\n=== NoBag嵌入模型反向传播测试(带Profiling) ===")
    
    # 参数设置
    num_embeddings = 1000
    embedding_dim = 64
    batch_size = 4
    max_seq_len = 10
    
    print(f"测试参数: num_embeddings={num_embeddings}, embedding_dim={embedding_dim}, "
          f"batch_size={batch_size}, max_seq_len={max_seq_len}")
    
    # 创建示例数据
    indices = create_sample_data(batch_size, max_seq_len, num_embeddings)
    
    # 创建CPU模型
    cpu_model = create_nobag_embedding_model(num_embeddings, embedding_dim, device='cpu')
    cpu_model.train()
    
    # 创建设备模型（如果CUDA可用）
    if torch.cuda.is_available():
        device = 'cuda'
        device_model = create_nobag_embedding_model(num_embeddings, embedding_dim, device)
        # 将模型参数复制到设备
        device_model.load_state_dict(cpu_model.state_dict())
        device_model.train()
    else:
        device = 'cpu'
        device_model = cpu_model
        device_model.train()
    
    print(f"使用设备: {device}")
    
    # CPU反向传播（带profiling）
    cpu_indices = indices.to('cpu')
    cpu_output = None
    cpu_loss = None
    
    if PROFILER_AVAILABLE:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            with record_function("cpu_backward"):
                cpu_output = cpu_model(cpu_indices)
                
                # 计算损失（均方误差）
                target = torch.randn_like(cpu_output)
                cpu_loss = torch.mean((cpu_output - target) ** 2)
                
                # 反向传播
                cpu_loss.backward()
        
        # 保存profile结果
        prof.export_chrome_trace("nobag_cpu_backward_profile.json")
        print("CPU反向传播profile结果已保存到: nobag_cpu_backward_profile.json")
    else:
        cpu_output = cpu_model(cpu_indices)
        
        # 计算损失（均方误差）
        target = torch.randn_like(cpu_output)
        cpu_loss = torch.mean((cpu_output - target) ** 2)
        
        # 反向传播
        cpu_loss.backward()
    
    # 获取CPU梯度
    cpu_embeddings_grad = None
    for name, param in cpu_model.named_parameters():
        if param.grad is not None:
            cpu_embeddings_grad = param.grad.clone()
            print(f"CPU梯度 {name}: shape={param.grad.shape}, "
                  f"mean={torch.mean(param.grad).item():.6f}")
    
    # 设备反向传播（带profiling）
    device_indices = indices.to(device)
    device_output = None
    device_loss = None
    
    if PROFILER_AVAILABLE and device != 'cpu':
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            with record_function("device_backward"):
                device_output = device_model(device_indices)
                
                # 使用相同的损失计算方式
                target_device = target.to(device)
                device_loss = torch.mean((device_output - target_device) ** 2)
                
                # 反向传播
                device_loss.backward()
        
        # 保存profile结果
        prof.export_chrome_trace("nobag_device_backward_profile.json")
        print("设备反向传播profile结果已保存到: nobag_device_backward_profile.json")
    else:
        device_output = device_model(device_indices)
        
        # 使用相同的损失计算方式
        target_device = target.to(device)
        device_loss = torch.mean((device_output - target_device) ** 2)
        
        # 反向传播
        device_loss.backward()
    
    # 获取设备梯度
    device_embeddings_grad = None
    for name, param in device_model.named_parameters():
        if param.grad is not None:
            device_embeddings_grad = param.grad.clone().cpu()
            print(f"设备梯度 {name}: shape={param.grad.shape}, "
                  f"mean={torch.mean(param.grad).item():.6f}")
    
    # 对比梯度
    print("\n=== 梯度对比 ===")
    if cpu_embeddings_grad is not None and device_embeddings_grad is not None:
        compare_tensors(
            cpu_embeddings_grad, 
            device_embeddings_grad, 
            "嵌入表梯度",
            atol=1e-4,
            rtol=1e-3
        )

def analyze_profile_files():
    """
    分析profile文件并检查算子调用情况
    """
    print("\n=== Profile文件分析 ===")
    
    profile_files = [
        "nobag_cpu_forward_profile.json",
        "nobag_device_forward_profile.json", 
        "nobag_cpu_backward_profile.json",
        "nobag_device_backward_profile.json"
    ]
    
    for profile_file in profile_files:
        if os.path.exists(profile_file):
            print(f"\n分析 {profile_file}:")
            result = parse_profile_results(profile_file)
            
            if result.get("events"):
                print(f"  发现 {len(result['events'])} 个相关事件")
                for event in result["events"]:
                    print(f"    事件: {event.get('name', 'Unknown')}")
                    if "dur" in event:
                        print(f"      持续时间: {event['dur']} 微秒")
                    if "ts" in event:
                        print(f"      时间戳: {event['ts']}")
            else:
                print(f"  未发现与dense_embedding_codegen_lookup_function相关的事件")
            
            if result.get("kernel_calls"):
                print("  算子调用统计:")
                for kernel_name, stats in result["kernel_calls"].items():
                    print(f"    {kernel_name}:")
                    print(f"      调用次数: {stats['count']}")
                    print(f"      总耗时: {stats['total_duration']} 微秒")
                    if stats['count'] > 0:
                        avg_time = stats['total_duration'] / stats['count']
                        print(f"      平均耗时: {avg_time:.2f} 微秒")
        else:
            print(f"\nProfile文件不存在: {profile_file}")

def main():
    """
    主函数
    """
    print("NoBag版本EmbeddingCollection对比测试(带Profiling)")
    print("=" * 60)
    
    try:
        # 测试前向传播
        test_nobag_embedding_forward_with_profiling()
        
        # 测试反向传播
        test_nobag_embedding_backward_with_profiling()
        
        # 分析profile文件
        analyze_profile_files()
        
        print("\n=== 测试完成 ===")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()