# embedding_nobag_comparison.py

import torch
import torch.nn as nn
from torchrec import EmbeddingCollection, EmbeddingConfig
from torchrec.modules.embedding_configs import PoolingType
from typing import List, Dict, Tuple

# ----------------------------
# 1. GPU 版本：使用 TorchRec EmbeddingCollection (nobag)
# ----------------------------
class GPUModel(nn.Module):
    def __init__(self, tables: List[EmbeddingConfig], device: torch.device):
        super().__init__()
        self.ec = EmbeddingCollection(tables=tables, device=device)
        self.device = device

    def forward(self, sparse_features: Dict[str, Tuple[torch.Tensor, torch.Tensor]]):
        # sparse_features: { "feat1": (indices, offsets), ... }
        # For nobag, offsets is still required by TorchRec API
        return self.ec(sparse_features)

# ----------------------------
# 2. CPU 参考版本：手动用 nn.Embedding 实现 nobag
# ----------------------------
class CPUReferenceModel(nn.Module):
    def __init__(self, tables: List[EmbeddingConfig]):
        super().__init__()
        self.embeddings = nn.ModuleDict()
        for table in tables:
            self.embeddings[table.name] = nn.Embedding(
                num_embeddings=table.num_embeddings,
                embedding_dim=table.embedding_dim,
                _weight=torch.randn(table.num_embeddings, table.embedding_dim),  # same init style
            )

    def forward(self, indices_dict: Dict[str, torch.Tensor]):
        # indices_dict: { "feat1": indices_1d_or_2d, ... }
        outputs = {}
        for name, indices in indices_dict.items():
            # Support 2D [B, L] or 1D [N]
            if indices.dim() == 2:
                B, L = indices.shape
                flat_indices = indices.reshape(-1)
                flat_embs = self.embeddings[name](flat_indices)  # [B*L, D]
                outputs[name] = flat_embs.view(B, L, -1)  # [B, L, D] → nobag
            else:
                outputs[name] = self.embeddings[name](indices)  # [N, D]
        return outputs

# ----------------------------
# 3. 工具函数：构建输入（兼容 GPU/CPU）
# ----------------------------
def build_inputs(tables: List[EmbeddingConfig], batch_size: int = 4, max_length: int = 8, device="cpu"):
    sparse_features = {}  # for GPU
    cpu_indices = {}      # for CPU

    for table in tables:
        vocab = table.num_embeddings
        # Generate random indices with padding (simulate dense sequence)
        indices_2d = torch.randint(0, vocab, (batch_size, max_length), device=device)
        offsets = torch.arange(0, batch_size * max_length + 1, max_length, device=device)

        # For TorchRec: (indices_1d, offsets)
        sparse_features[table.name] = (indices_2d.reshape(-1), offsets)

        # For CPU ref: just 2D indices
        cpu_indices[table.name] = indices_2d.cpu()

    return sparse_features, cpu_indices

# ----------------------------
# 4. 主函数：对比精度
# ----------------------------
def main():
    torch.manual_seed(42)

    # Define embedding tables
    tables = [
        EmbeddingConfig(
            name="user_id",
            embedding_dim=16,
            num_embeddings=1000,
            pooling=PoolingType.NONE,  # ← nobag!
        ),
        EmbeddingConfig(
            name="item_id",
            embedding_dim=32,
            num_embeddings=5000,
            pooling=PoolingType.NONE,
        ),
    ]

    batch_size = 4
    max_length = 8

    # ------------------
    # CPU Reference
    # ------------------
    cpu_model = CPUReferenceModel(tables)
    _, cpu_indices = build_inputs(tables, batch_size, max_length, device="cpu")
    cpu_output = cpu_model(cpu_indices)

    # Compute loss and backward on CPU
    cpu_loss = sum(v.sum() for v in cpu_output.values())
    cpu_loss.backward()

    # Save CPU gradients
    cpu_grads = {}
    for name, emb in cpu_model.embeddings.items():
        cpu_grads[name] = emb.weight.grad.clone()

    # ------------------
    # GPU Version (if available)
    # ------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")

    gpu_model = GPUModel(tables, device=device)
    gpu_inputs, _ = build_inputs(tables, batch_size, max_length, device=device)

    # Copy CPU weights to GPU model for fair comparison
    with torch.no_grad():
        for name, emb in cpu_model.embeddings.items():
            gpu_model.ec._emb_modules[name].embedding.weight.copy_(emb.weight.to(device))

    gpu_output = gpu_model(gpu_inputs)

    # Compute loss and backward on GPU
    gpu_loss = sum(v.sum() for v in gpu_output.values())
    gpu_loss.backward()

    # ------------------
    # Compare outputs
    # ------------------
    print("\n=== Output Comparison (Forward) ===")
    for name in cpu_output:
        cpu_out = cpu_output[name]
        gpu_out = gpu_output[name].values().cpu()  # KeyedTensor → values()
        # Reshape: TorchRec returns [total_indices, D]; CPU is [B, L, D]
        gpu_out = gpu_out.view(batch_size, max_length, -1)
        match = torch.allclose(cpu_out, gpu_out, atol=1e-6)
        print(f"{name}: {'✅ PASS' if match else '❌ FAIL'} (max diff: {(cpu_out - gpu_out).abs().max().item():.2e})")

    # ------------------
    # Compare gradients
    # ------------------
    print("\n=== Gradient Comparison (Backward) ===")
    for name in cpu_grads:
        cpu_g = cpu_grads[name]
        gpu_g = gpu_model.ec._emb_modules[name].embedding.weight.grad.cpu()
        match = torch.allclose(cpu_g, gpu_g, atol=1e-6)
        print(f"{name}.weight.grad: {'✅ PASS' if match else '❌ FAIL'} (max diff: {(cpu_g - gpu_g).abs().max().item():.2e})")

if __name__ == "__main__":
    main()