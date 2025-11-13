import enum
import torch
import torch_npu
import threading
from typing import Optional, List, Tuple, Dict
import time


def device_timestamp() -> int:
    return int(time.perf_counter() * 1e9)

class CurandStateContext:
    """
    管理CUDA随机数状态的上下文类，支持多线程安全的随机数生成
    模拟NVIDIA CURAND库的状态管理机制
    """

    def __init__(self):
        self._thread_local = threading.local()
        self._seed = 0
        self._init_state()

    def _init_state(self) -> None:
        """初始化当前线程的随机数状态"""
        if not hasattr(self._thread_local, 'state'):
            self._thread_local.state = torch_npu.npu.get_rng_state()
            torch_npu.npu.manual_seed(self._seed)

    def set_seed(self, seed: int) -> None:
        """设置随机种子并重置状态"""
        self._seed = seed
        torch_npu.npu.manual_seed(seed)
        self._thread_local.state = torch_npu.npu.get_rng_state()

    def get_state(self) -> torch.Tensor:
        """获取当前线程的随机数状态"""
        self._init_state()
        return self._thread_local.state

    def set_state(self, state: torch.Tensor) -> None:
        """恢复随机数状态"""
        self._thread_local.state = state
        torch_npu.npu.set_rng_state(state)

    def __enter__(self) -> 'CurandStateContext':
        """上下文管理器进入时保存当前状态"""
        self._prev_state = torch_npu.npu.get_rng_state()
        self.set_state(self.get_state())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器退出时恢复之前的状态"""
        self._thread_local.state = torch_npu.npu.get_rng_state()
        torch_npu.npu.set_rng_state(self._prev_state)

class InitializerArgs:
    def __init__(self, mode_value, mean, std_dev,lower,upper,value ):
        self._mode_value = mode_value
        self._mean = mean
        self._std_dev=std_dev
        self._lower =lower
        self._upper =upper
        self._value =value

def normal_init(
        buffer: torch.Tensor,
        indices: torch.Tensor,
        curand_context: CurandStateContext,
        mean: float = 0.0,
        std: float = 1.0
) -> None:
    """
    对缓冲区中指定索引位置进行正态分布初始化

    参数:
        buffer: 待初始化的缓冲区张量，形状为 [num_embeddings, embedding_dim]
        indices: 需要初始化的索引，形状为 [num_indices]
        curand_context: CUDA随机数状态上下文
        mean: 正态分布均值
        std: 正态分布标准差
    """
    # 检查输入设备一致性
    if buffer.device != indices.device:
        raise ValueError("buffer和indices必须在同一设备上")
    if buffer.device.type != 'npu':
        raise RuntimeError("normal_init仅支持CUDA设备")

    # 获取需要初始化的元素数量和嵌入维度
    num_indices = indices.numel()
    embedding_dim = buffer.size(1)

    # 使用上下文管理器确保随机数状态一致性
    with curand_context:
        # 生成符合正态分布的随机数
        rand_vals = torch.normal(
            mean=torch.tensor(mean, device=buffer.device),
            std=torch.tensor(std, device=buffer.device),
            size=(num_indices, embedding_dim),
            device=buffer.device
        )

        # 将生成的随机数写入缓冲区指定位置
        buffer.index_put_(indices=[indices], values=rand_vals, accumulate=False)

@enum.unique
class OptimizerType(enum.Enum):
    Adam = "adam"
    Null = "null"

    def __str__(self) -> str:
        return self.value

@enum.unique
class DynamicEmbDataType(enum.Enum):
    """
    C++ 端 dyn_emb::DataType 的 Python 移植版本
    直接关联对应的 PyTorch 数据类型，方便在 Python 中直接使用
    """
    Float32 = 0    # 对应 C++: Float32
    Float16 = 1    # 对应 C++: Float16
    BFloat16 = 2  # 对应 C++: BFloat16
    Int64 = 3        # 对应 C++: Int64
    Int32 = 4        # 对应 C++: Int32

@enum.unique
class EvictStrategy(enum.Enum):
    KLru = "KLru"
    KLfu = "KLfu"
    KEpochLru = "KEpochLru"
    KEpochLfu = "KEpochLfu"
    KCustomized = "KCustomized"


def prefix_sum(length: int, array: torch.Tensor, pre_sum: torch.Tensor) -> None:
    """计算前缀和，pre_sum长度为length+1，pre_sum[0]=0"""
    pre_sum[0] = 0
    for i in range(length):
        pre_sum[i + 1] = array[i] + pre_sum[i]

# 对应C++的ComputeNewLengths函数
def compute_new_lengths(
    offsets_data: torch.Tensor,
    indices_data: torch.Tensor,
    new_lengths_data: torch.Tensor,
    num_features: int,
    batch_size: int,
    my_size: int,
    lengths_size: int,
) -> None:
    """统计每个（特征+桶）组合的元素数量，填充new_lengths_data"""
    new_lengths_data.zero_()  # 初始化置零
    block_size = my_size

    for feature_idx in range(num_features):
        for batch_idx in range(batch_size):
            linear_index = feature_idx * batch_size + batch_idx
            start = offsets_data[linear_index].item()
            end = offsets_data[linear_index + 1].item()

            # 遍历当前特征+批次的所有索引
            for i in range(start, end):
                idx = indices_data[i].item()
                bucket = idx % block_size  # 计算桶ID
                # 更新对应位置的计数
                new_lengths_data[bucket * lengths_size + linear_index] += 1

# 对应C++的FillNewIndices函数
def fill_new_indices(
    offsets_data: torch.Tensor,
    indices_data: torch.Tensor,
    new_offsets_data: torch.Tensor,
    new_indices_data: torch.Tensor,
    unbucketize_permute_data: Optional[torch.Tensor],
    num_features: int,
    batch_size: int,
    my_size: int,
    lengths_size: int,
) -> None:
    """填充分桶后的索引和置换映射"""
    block_size = my_size
    # 复制new_offsets_data作为写入位置指针（避免修改原始偏移量）
    write_pos = new_offsets_data.clone()

    for feature_idx in range(num_features):
        for batch_idx in range(batch_size):
            linear_index = feature_idx * batch_size + batch_idx
            start = offsets_data[linear_index].item()
            end = offsets_data[linear_index + 1].item()

            for i in range(start, end):
                idx = indices_data[i].item()
                bucket = idx % block_size
                pos_idx = bucket * lengths_size + linear_index
                pos = write_pos[pos_idx].item()

                # 填充新索引
                new_indices_data[pos] = idx
                # 填充置换映射（Sequence模式）
                if unbucketize_permute_data is not None:
                    unbucketize_permute_data[i] = pos

                # 更新写入位置
                write_pos[pos_idx] += 1

def mock_block_bucketize_sparse_features(
        lengths: torch.Tensor,
        indices: torch.Tensor,
        block_sizes: torch.Tensor,
        my_size: int,
        dist_type_per_feature: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        batch_size_per_feature: Optional[torch.Tensor] = None,
        max_B: Optional[torch.Tensor] = None,
        block_bucketize_pos: Optional[torch.Tensor] = None,
        bucketize_pos: bool = False,
        sequence: bool = False,
) -> Tuple[torch.Tensor, ...]:
    print("###lengths",lengths)
    print("###indices", indices)
    print("###block_sizes", block_sizes)
    print("###my_size", my_size)

    lengths_size = lengths.numel()
    num_features = block_sizes.numel()
    unbucketize_permute = None,
    if num_features == 0:
        return lengths, indices, weights, None, unbucketize_permute
    batch_size = lengths_size // num_features  # 每个特征的批次大小
    print("###lengths_size", lengths_size)
    print("###num_features",num_features)
    print("###batch_size",batch_size)
    # 校验长度匹配
    offsets = torch.empty(lengths_size + 1, dtype=lengths.dtype, device=lengths.device)
    prefix_sum(lengths_size, lengths, offsets)
    print("###offsets",offsets)
    assert offsets[-1].item() == indices.numel(), "Offset validation failed: offsets[-1] != indices.numel()"

    # 初始化输出张量
    new_lengths_size = lengths_size * my_size  # 每个特征×每个桶对应一个长度
    print("###new_lengths_size",new_lengths_size)
    new_lengths = torch.zeros(new_lengths_size, dtype=lengths.dtype, device=lengths.device)
    new_indices = torch.empty(indices.numel(), dtype=indices.dtype, device=indices.device)  # 预分配最大长度

    # 可选参数处理
    unbucketize_permute_data = unbucketize_permute
    if sequence and unbucketize_permute_data is None:
        unbucketize_permute_data = torch.empty(indices.numel(), dtype=torch.long, device=indices.device)
    new_pos = torch.empty(indices.numel(), dtype=torch.long, device=indices.device) if bucketize_pos else None
    new_weights = weights.clone() if weights is not None else None  # 权重暂不处理分桶（可按需扩展）

    # 步骤1：计算新长度（每个特征+桶的元素数量）
    compute_new_lengths(
        offsets_data=offsets,
        indices_data=indices,
        new_lengths_data=new_lengths,
        num_features=num_features,
        batch_size=batch_size,
        my_size=my_size,
        lengths_size=lengths_size,
    )
    print("###new_lengths_data",new_lengths)
    print("###num_features",num_features)

    # 步骤2：计算新偏移量
    new_offsets = torch.empty(new_lengths_size + 1, dtype=lengths.dtype, device=lengths.device)
    prefix_sum(new_lengths_size, new_lengths, new_offsets)
    print("###new_offsets",new_offsets)
    # 步骤3：填充新索引和置换映射
    fill_new_indices(
        offsets_data=offsets,
        indices_data=indices,
        new_offsets_data=new_offsets,
        new_indices_data=new_indices,
        unbucketize_permute_data=unbucketize_permute_data,
        num_features=num_features,
        batch_size=batch_size,
        my_size=my_size,
        lengths_size=lengths_size,
    )
    print("###unbucketize_permute_data", unbucketize_permute_data)
    # 整理返回值
    return (
        new_lengths,
        new_indices,
        new_weights,
        new_pos,
        unbucketize_permute_data
    )


def block_bucketize_sparse_features(
    lengths: torch.Tensor,
    values: torch.Tensor,
    bucketize_pos: bool = False,
    sequence: bool = False,
    block_sizes: torch.Tensor = 0,
    my_size: int = 0,
    weights: Optional[torch.Tensor] = None,
    batch_size_per_feature: Optional[torch.Tensor] = None,
    max_B: Optional[torch.Tensor] = None,
    block_bucketize_pos: Optional[List[torch.Tensor]] = None,
    dist_type_per_feature: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    基于FBGEMM的block_bucketize_sparse_features实现，对稀疏特征进行分块分桶处理。
    封装torch.ops.fbgemm.block_bucketize_sparse_features，适配输入输出参数。

    参数:
        lengths: 每个样本的特征长度张量，形状为 [total_samples]
        values: 特征值张量，形状为 [total_values]
        bucketize_pos: 是否返回分桶后的位置信息
        sequence: 是否返回原始值到分桶值的映射（permute）
        block_sizes: 每个特征的分块大小，形状为 [num_features]
        my_size: 分桶总数（num_buckets）
        weights: 特征权重（可选），形状与values一致
        batch_size_per_feature: 每个特征的批次大小（可选），形状为 [num_features]
        max_B: 每个特征的最大序列长度（可选），形状为 [num_features]
        block_bucketize_pos: 每个特征的分块偏移量（可选），列表中每个张量对应一个特征
        dist_type_per_feature: 每个特征的分布类型（0: continuous, 1: roundrobin），形状为 [num_features]

    返回:
        bucketized_lengths: 分桶后的长度张量
        bucketized_indices: 分桶后的特征索引
        bucketized_weights: 分桶后的权重（若输入有weights）
        pos: 分桶后的位置信息（若bucketize_pos=True）
        unbucketize_permute: 原始值到分桶值的映射（若sequence=True）
    """
    block_bucketize_pos_tensor = None
    if block_bucketize_pos is not None:
        # 确保所有张量设备和 dtype 一致
        device = lengths.device
        dtype = lengths.dtype
        for tensor in block_bucketize_pos:
            if tensor.device != device:
                raise ValueError("block_bucketize_pos 张量必须与lengths在同一设备")
            if tensor.dtype != dtype:
                raise ValueError("block_bucketize_pos 张量必须与lengths dtype一致")
        # 堆叠为二维张量（假设每个特征的偏移量长度相同，否则可能需要填充）
        block_bucketize_pos_tensor = torch.stack(block_bucketize_pos, dim=0)

    outputs = mock_block_bucketize_sparse_features(
        lengths,
        values,
        block_sizes,
        my_size,
        dist_type_per_feature,
        weights=weights,
        batch_size_per_feature=batch_size_per_feature,
        max_B=max_B,
        block_bucketize_pos=block_bucketize_pos_tensor,
        bucketize_pos=bucketize_pos,
        sequence=sequence,
    )

    # 解析输出（根据FBGEMM算子的返回顺序适配）
    # 典型返回顺序：(bucketized_lengths, bucketized_indices, bucketized_weights, pos, unbucketize_permute)
    # 注意：不同版本可能有差异，需根据实际返回调整索引
    bucketized_lengths = outputs[0]
    bucketized_indices = outputs[1]
    bucketized_weights = outputs[2] if weights is not None else None
    pos = outputs[3] if bucketize_pos else None
    unbucketize_permute = outputs[4] if sequence else None

    return (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        unbucketize_permute,
    )


def dynamic_emb_adam_fused(
        grads: torch.Tensor,
        values: torch.Tensor,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        iterations: int
) -> None:
    """
    融合执行Adam优化器的参数更新，适用于动态嵌入场景

    参数说明：
        grads: 梯度张量，形状为 [num_embeddings, embedding_dim]
        values: 包含嵌入参数及优化器状态的张量，形状为 [num_embeddings, embedding_dim * 3]
                其中：
                - values[:, :embedding_dim] 表示当前嵌入参数 (theta)
                - values[:, embedding_dim:2*embedding_dim] 表示一阶矩估计 (m)
                - values[:, 2*embedding_dim:] 表示二阶矩估计 (v)
        lr: 学习率
        beta1: 一阶矩指数衰减率
        beta2: 二阶矩指数衰减率
        eps: 数值稳定性epsilon
        weight_decay: 权重衰减系数
        iterations: 当前迭代次数（从1开始）
    """
    # 解析嵌入参数和优化器状态
    embedding_dim = grads.size(1)
    theta = values[:, :embedding_dim]  # 当前嵌入参数
    m = values[:, embedding_dim:2 * embedding_dim]  # 一阶矩估计
    v = values[:, 2 * embedding_dim:]  # 二阶矩估计

    # 计算偏差修正系数
    bias_correction1 = 1 - beta1 ** iterations
    bias_correction2 = 1 - beta2 ** iterations
    lr_t = lr * torch.sqrt(bias_correction2) / bias_correction1

    # 1. 应用权重衰减（L2正则化）
    if weight_decay > 0:
        theta.sub_(weight_decay * lr, alpha=1.0)  # theta = theta - weight_decay * lr * theta

    # 2. 更新一阶矩估计 (m_t = beta1 * m_{t-1} + (1 - beta1) * g_t)
    m.mul_(beta1).add_(grads, alpha=1 - beta1)

    # 3. 更新二阶矩估计 (v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2)
    v.mul_(beta2).addcmul_(grads, grads, value=1 - beta2)

    # 4. 参数更新 (theta_t = theta_t - lr_t * m_t / (sqrt(v_t) + eps))
    theta.sub_(lr_t * m / (torch.sqrt(v) + eps))

def dynamic_emb_adam_with_pointer(
        grads: torch.Tensor,
        value_ptr: torch.Tensor,
        value_type,
        state_dim: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        iterations: int
) -> None:
    """
    通过指针访问嵌入参数及状态，执行Adam优化器的融合更新

    参数说明：
        grads: 梯度张量，形状为 [num_embeddings, embedding_dim]
        value_ptr: 指向存储嵌入参数和优化器状态的指针张量，形状通常为 [num_embeddings]
                   每个元素是指向对应嵌入向量的状态块（含参数+优化器状态）的内存指针
        value_type: 数据类型描述符，用于解析指针指向的内存块数据格式
        state_dim: 单个嵌入向量对应的状态总维度（embedding_dim + 2*embedding_dim，即参数+一阶矩+二阶矩）
        lr: 学习率
        beta1: 一阶矩指数衰减率
        beta2: 二阶矩指数衰减率
        eps: 数值稳定性epsilon
        weight_decay: 权重衰减系数
        iterations: 当前迭代次数（从1开始）
    """
    # 获取嵌入维度和批量大小
    num_embeddings, embedding_dim = grads.shape
    assert state_dim == 3 * embedding_dim, f"state_dim 应为 3*embedding_dim，实际为 {state_dim}"

    bias_correction1 = 1.0 - (beta1 ** iterations)
    bias_correction2 = 1.0 - (beta2 ** iterations)
    lr_t = lr * torch.sqrt(bias_correction2) / bias_correction1

    for i in range(num_embeddings):
        ptr = value_ptr[i].item()
        state_block = torch.frombuffer(
            buffer=ptr,
            dtype=value_type.dtype,
            count=state_dim,
            offset=0
        ).view(-1)  # 形状为 [state_dim]

        # 解析状态块中的参数和优化器状态
        theta = state_block[:embedding_dim]  # 嵌入参数
        m = state_block[embedding_dim:2 * embedding_dim]  # 一阶矩估计
        v = state_block[2 * embedding_dim:]  # 二阶矩估计

        # 1. 应用权重衰减（L2正则化）
        if weight_decay > 0.0:
            theta.sub_(weight_decay * lr, alpha=1.0)  # theta = theta - weight_decay * lr * theta

        # 2. 更新一阶矩估计 (m_t = beta1 * m_{t-1} + (1 - beta1) * g_t)
        grad_i = grads[i]  # 当前嵌入向量的梯度
        m.mul_(beta1).add_(grad_i, alpha=1.0 - beta1)

        # 3. 更新二阶矩估计 (v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2)
        v.mul_(beta2).addcmul_(grad_i, grad_i, value=1.0 - beta2)

        # 4. 参数更新 (theta_t = theta_t - lr_t * m_t / (sqrt(v_t) + eps))
        theta.sub_(lr_t * m / (torch.sqrt(v) + eps))


DYN_EMB_DTYPE_MAP = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.int64: 3,
    torch.int32: 4,
}
TORCH_DTYPE_MAP = {v: k for k, v in DYN_EMB_DTYPE_MAP.items()}

class DynamicEmbTable:
    """
    动态嵌入表核心类，封装索引管理、存储分配、驱逐策略和优化器状态管理
    适配GPU/CPU存储，支持动态插入/查询/驱逐操作，兼容多种优化器类型
    """
    def __init__(
        self,
        index_type: int,  # 索引类型（对应torch dtype的内部编码）
        embedding_dtype: DynamicEmbDataType,  # 嵌入向量数据类型（内部编码）
        evict_strategy: int,  # 驱逐策略枚举值（EvictStrategy.value）
        emb_dim: int,  # 嵌入向量维度
        init_capacity: int,  # 初始容量（初始可存储的key数量）
        max_capacity: int,  # 最大容量（触发驱逐的阈值）
        local_hbm_for_values: bool,  # 是否使用本地HBM存储value
        bucket_capacity: int,  # 每个bucket的容量（哈希表分桶大小）
        max_load_factor: float,  # 哈希表最大负载因子（触发扩容阈值）
        block_size: int,  # 内存分配块大小（按块分配提高效率）
        io_block_size: int,  # IO操作块大小（读写存储时的批次大小）
        device_id: int,  # 设备ID（GPU卡号，CPU为-1）
        io_by_cpu: bool,  # 是否通过CPU执行IO操作
        use_constant_memory: bool,  # 是否使用固定大小的内存池
        reserved_key_start_bit: int,  # 保留的key起始位（用于key编码扩展）
        num_of_buckets_per_alloc: int,  # 每次分配的bucket数量
        initializer_args: InitializerArgs,  # 初始化器参数（C类型指针）
        safe_check_mode: int,  # 安全检查模式（SafeCheckMode.value）
        optimizer_type: OptimizerType,  # 优化器类型
    ):
        # 基础配置参数
        self._index_type = index_type
        self._embedding_dtype = embedding_dtype
        self._evict_strategy = EvictStrategy(evict_strategy)
        self._emb_dim = emb_dim
        self._init_capacity = init_capacity
        self._max_capacity = max_capacity
        self._local_hbm = local_hbm_for_values
        self._bucket_capacity = bucket_capacity
        self._max_load_factor = max_load_factor
        self._block_size = block_size
        self._io_block_size = io_block_size
        self._device_id = device_id
        self._io_by_cpu = io_by_cpu
        self._use_constant_mem = use_constant_memory
        self._reserved_key_bit = reserved_key_start_bit
        self._buckets_per_alloc = num_of_buckets_per_alloc
        self._init_args = initializer_args
        self._safe_check_mode = safe_check_mode
        self._optimizer_type = optimizer_type

        # 设备初始化（GPU/CPU）
        self._device = torch.device(f"npu:{device_id}" if device_id >= 0 else "cpu")
        self._is_npu = device_id >= 0 and torch_npu.npu.is_available()

        # 哈希表核心结构（模拟底层存储，实际为C++实现，此处用PyTorch tensor模拟）
        self._hash_table = self._init_hash_table()  # 哈希表：key -> 存储位置指针
        self._value_storage = self._init_value_storage()  # value存储：(embedding + 优化器状态)
        self._score_storage = self._init_score_storage()  # 分数存储（用于驱逐策略，如LRU）

        # 运行时状态
        self._current_size = 0  # 当前已存储的key数量
        self._current_load_factor = 0.0  # 当前负载因子
        self._next_block_idx = 0  # 下一个可分配的内存块索引
        self._free_blocks = []  # 空闲内存块列表（回收复用）

    def _init_hash_table(self) -> Dict[int, int]:
        """初始化哈希表（模拟底层哈希索引，实际为分布式哈希结构）"""
        # 实际场景中为GPU/CPU优化的哈希表（如cudaHashTable），此处用字典模拟
        return {}

    def _init_value_storage(self) -> torch.Tensor:
        """初始化value存储（embedding + 优化器状态）"""
        # 计算单个value的总长度：emb_dim + 优化器状态维度
        opt_state_dim = self._get_optimizer_state_dim()
        value_dim = self._emb_dim + opt_state_dim

        # 初始化存储tensor（根据设备和存储类型分配内存）
        device = self._device if self._local_hbm and self._is_npu else torch.device("cpu")
        dtype = TORCH_DTYPE_MAP[self._embedding_dtype.value]

        if self._use_constant_mem:
            # 固定内存模式：直接分配最大容量的存储
            total_size = self._max_capacity * value_dim
            storage = torch.empty(total_size, dtype=dtype, device=device)
        else:
            # 动态内存模式：按初始容量分配，后续按需扩容
            total_size = self._init_capacity * value_dim
            storage = torch.empty(total_size, dtype=dtype, device=device)

        # 初始化器应用（通过initializer_args调用对应的初始化逻辑）
        self._apply_initializer(storage)
        return storage

    def _init_score_storage(self) -> Optional[torch.Tensor]:
        """初始化驱逐策略所需的分数存储（如LRU的访问时间戳、KLru的计数）"""
        if self._evict_strategy == EvictStrategy.KLru:
            dtype = torch.int32 if self._evict_strategy == EvictStrategy.KLru else torch.int64
            storage = torch.zeros(self._max_capacity, dtype=dtype, device=self._device)
            return storage
        return None

    def _get_optimizer_state_dim(self) -> int:
        """根据优化器类型计算优化器状态维度"""
        if self._optimizer_type == OptimizerType.Null:
            return 0
        elif self._optimizer_type == OptimizerType.Adam:
            return 2 * self._emb_dim  # Adam/Adagrad需存储一阶矩、二阶矩
        else:
            raise ValueError(f"Unsupported optimizer type: {self._optimizer_type}")

    def _apply_initializer(self, storage: torch.Tensor) -> None:
        """应用初始化器（通过initializer_args调用C++底层初始化逻辑）"""
        # 实际场景中通过ctypes调用底层C函数，传入initializer_args和storage指针
        # 此处模拟：默认用正态分布初始化embedding部分，优化器状态初始化为0
        value_dim = self._emb_dim + self._get_optimizer_state_dim()
        emb_part = storage.view(-1, value_dim)[:, :self._emb_dim]
        emb_part.normal_(mean=0.0, std=1.0 / self._emb_dim**0.5)  # 标准初始化

    def key_type(self) -> int:
        """获取key的数据类型（内部编码，对应torch dtype）"""
        return self._index_type

    def value_type(self) -> DynamicEmbDataType:
        """获取value的数据类型（内部编码，对应torch dtype）"""
        return self._embedding_dtype

    def evict_strategy(self) -> EvictStrategy:
        """获取驱逐策略枚举"""
        return self._evict_strategy

    def current_size(self) -> int:
        """获取当前已存储的key数量（对应原代码中的dyn_emb_rows）"""
        return self._current_size

    def try_insert(self, key: torch.Tensor, value: torch.Tensor, score: Optional[torch.Tensor] = None) -> bool:
        """
        尝试插入key-value对，超过最大容量时触发驱逐
        返回：是否插入成功（未触发驱逐时为True）
        """
        if self._current_size >= self._max_capacity:
            self._evict()  # 触发驱逐策略，释放空间

        # 实际插入逻辑（哈希表映射key到存储位置，value写入存储）
        key_cpu = key.cpu().item() if key.dim() == 0 else key.cpu().tolist()
        self._hash_table[key_cpu] = self._get_next_storage_pos()
        self._write_value(self._hash_table[key_cpu], value)

        # 写入驱逐分数（如LRU的时间戳、KLru的计数）
        if score is not None and self._score_storage is not None:
            self._score_storage[self._hash_table[key_cpu]] = score

        self._current_size += 1
        self._update_load_factor()
        return True

    def _get_next_storage_pos(self) -> int:
        """获取下一个可用的value存储位置索引"""
        if self._free_blocks:
            # 复用回收的空闲块
            return self._free_blocks.pop(0)
        # 分配新块（按block_size对齐）
        pos = self._next_block_idx * self._block_size
        self._next_block_idx += 1
        return pos

    def _write_value(self, pos: int, value: torch.Tensor) -> None:
        """将value写入指定位置（处理设备迁移和内存对齐）"""
        value = value.to(self._value_storage.device, non_blocking=True)
        value_dim = self._emb_dim + self._get_optimizer_state_dim()
        self._value_storage[pos:pos+value_dim] = value.contiguous().view(-1)

    def _evict(self) -> None:
        """执行驱逐策略，释放部分key-value对"""
        if self._current_size == 0:
            return

        # 根据驱逐策略选择要驱逐的key（此处模拟核心逻辑）
        evict_count = max(1, int(self._current_size * 0.1))  # 驱逐10%的key
        evict_keys = list(self._hash_table.keys())[:evict_count]

        # 释放key对应的存储位置
        for key in evict_keys:
            pos = self._hash_table.pop(key)
            self._free_blocks.append(pos)
            self._current_size -= 1

        self._update_load_factor()

    def _update_load_factor(self) -> None:
        """更新哈希表负载因子"""
        total_buckets = len(self._hash_table) // self._bucket_capacity + 1
        self._current_load_factor = self._current_size / (total_buckets * self._bucket_capacity)

    def lookup(self, key: torch.Tensor) -> Tuple[Optional[int], Optional[torch.Tensor]]:
        """查询key对应的存储位置和value，未找到返回(None, None)"""
        key_cpu = key.cpu().item() if key.dim() == 0 else key.cpu().tolist()
        pos = self._hash_table.get(key_cpu, None)
        if pos is None:
            return None, None

        # 读取value（embedding + 优化器状态）
        value_dim = self._emb_dim + self._get_optimizer_state_dim()
        value = self._value_storage[pos:pos+value_dim].view(1, -1)
        return pos, value

    def update_value(self, pos: int, delta: torch.Tensor) -> None:
        """根据优化器梯度更新指定位置的value"""
        delta = delta.to(self._value_storage.device, non_blocking=True)
        value_dim = self._emb_dim + self._get_optimizer_state_dim()
        self._value_storage[pos:pos+value_dim] += delta.contiguous().view(-1)

    def update_score(self, pos: int, new_score: torch.Tensor) -> None:
        """更新驱逐策略所需的分数（如LRU访问时间戳刷新）"""
        if self._score_storage is not None:
            self._score_storage[pos] = new_score.to(self._score_storage.device)


def clear(table: DynamicEmbTable) -> None:
    """
    清空动态嵌入表的所有数据，包括哈希表、值存储和分数存储
    保留初始配置（容量、维度等），仅重置运行时状态

    Args:
        table: 动态嵌入表实例
    """
    # 重置哈希表（清空所有键值映射）
    table._hash_table.clear()

    # 重置值存储（重新初始化内存块）
    table._value_storage = table._init_value_storage()

    # 重置分数存储（若使用驱逐策略）
    if table._score_storage is not None:
        table._score_storage.zero_()

    # 重置运行时状态
    table._current_size = 0
    table._current_load_factor = 0.0
    table._next_block_idx = 0
    table._free_blocks = []


def find_pointers(
        table: DynamicEmbTable,
        batch_size: int,
        keys: torch.Tensor,
        pointers: torch.Tensor,
        founds: torch.Tensor,
        score: Optional[int] = None
) -> None:
    """
    批量查询键对应的存储位置指针，记录找到的键，并更新驱逐策略分数（如需要）

    Args:
        table: 动态嵌入表实例
        batch_size: 批量大小（keys的长度）
        keys: 待查询的键，shape [batch_size]，dtype与table.key_type()一致
        pointers: 输出参数，存储找到的键的位置指针，shape [batch_size]
        founds: 输出参数，标记键是否找到，shape [batch_size]，dtype=torch.bool
        score: 可选，若指定则更新找到的键的驱逐分数（如LRU的访问时间戳）
    """
    # 确保输入张量设备与表一致
    keys = keys.to(table._device)
    pointers = pointers.to(table._device)
    founds = founds.to(table._device)

    # 初始化输出（默认未找到）
    pointers.fill_(-1)  # -1表示未找到
    founds.fill_(False)

    # 逐键查询（实际场景中为GPU并行实现）
    for i in range(batch_size):
        key = keys[i]
        pos, _ = table.lookup(key)  # 调用表的查询接口
        if pos is not None:
            pointers[i] = pos
            founds[i] = True

            # 若需要更新分数（如LRU访问时刷新时间戳）
            if score is not None and table._score_storage is not None:
                table._score_storage[pos] = score

    if table._is_npu:
        torch_npu.npu.synchronize(table._device)


def insert_or_assign(
        table: DynamicEmbTable,
        batch_size: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        scores: Optional[torch.Tensor] = None
) -> None:
    """
    批量插入或覆盖键值对，支持驱逐策略，可选设置驱逐分数

    Args:
        table: 动态嵌入表实例
        batch_size: 批量大小（keys和values的长度）
        keys: 待插入的键，shape [batch_size]，dtype与table.key_type()一致
        values: 待插入的值（嵌入向量+优化器状态），shape [batch_size, value_dim]
        scores: 可选，键的驱逐策略分数，shape [batch_size]
    """
    # 确保输入张量设备与表一致
    keys = keys.to(table._device)
    values = values.to(table._device)
    if scores is not None:
        scores = scores.to(table._device)

    # 检查值维度是否匹配
    value_dim = table._emb_dim + table._get_optimizer_state_dim()
    assert values.shape[1] == value_dim, f"Value dim mismatch: {values.shape[1]} vs {value_dim}"

    # 逐键插入或覆盖（实际场景中为GPU并行实现）
    for i in range(batch_size):
        key = keys[i]
        value = values[i]
        score = scores[i] if scores is not None else None

        # 检查键是否已存在
        key_cpu = key.cpu().item()
        if key_cpu in table._hash_table:
            # 覆盖已有键的值
            pos = table._hash_table[key_cpu]
            table._write_value(pos, value)
            if score is not None and table._score_storage is not None:
                table._score_storage[pos] = score
        else:
            # 插入新键（可能触发驱逐）
            table.try_insert(key, value, score)

    if table._is_npu:
        torch_npu.npu.synchronize(table._device)


def load_from_pointers(
        pointers: torch.Tensor,
        output: torch.Tensor,
        table: Optional[DynamicEmbTable] = None  # 实际场景中通过指针隐式关联表，此处显式传入便于模拟
) -> None:
    """
    从动态嵌入表中，根据指针批量加载值到输出张量

    Args:
        pointers: 存储位置指针，shape [batch_size]，-1表示无效指针（未找到对应键）
        output: 输出张量，用于存储加载的值，shape [batch_size, value_dim]
        table: 动态嵌入表实例（实际底层实现通过指针关联，此处显式传入）
    """
    if table is None:
        raise ValueError("table must be provided for value loading")

    batch_size = pointers.size(0)
    value_dim = output.size(1)
    expected_value_dim = table._emb_dim + table._get_optimizer_state_dim()
    assert value_dim == expected_value_dim, \
        f"Output dim mismatch: {value_dim} vs expected {expected_value_dim}"

    # 确保设备一致性
    pointers = pointers.to(table._device)
    output = output.to(table._device)

    # 批量加载：遍历指针，有效指针（!=-1）对应的值写入output
    for i in range(batch_size):
        pos = pointers[i].item()
        if pos != -1:  # 跳过无效指针
            # 从表的value存储中读取对应位置的值
            value = table._value_storage[pos:pos + value_dim].view(1, -1)
            output[i:i + 1, :] = value

    if table._is_npu:
        torch_npu.npu.synchronize(table._device)


def select(
        mask: torch.Tensor,
        input: torch.Tensor,
        output: torch.Tensor,
        num_selected: torch.Tensor
) -> None:
    """
    根据掩码筛选输入张量中的元素，存储到输出张量，并记录有效元素数量

    Args:
        mask: 筛选掩码，shape [N]，dtype=torch.bool，True表示选中
        input: 输入张量，shape [N, ...]（通常为键或值）
        output: 输出张量，存储选中的元素，shape [M, ...]（M <= N）
        num_selected: 输出张量，存储选中的元素数量，shape [1]
    """
    # 确保设备一致性
    device = mask.device
    input = input.to(device)
    output = output.to(device)
    num_selected = num_selected.to(device)

    # 找到掩码为True的索引
    selected_indices = torch.nonzero(mask, as_tuple=False).squeeze(dim=1)
    count = selected_indices.numel()

    # 限制输出长度不超过output的容量
    count = min(count, output.size(0))
    if count > 0:
        # 筛选输入元素并写入输出
        output[:count] = input[selected_indices[:count]]

    # 记录选中的数量
    num_selected[0] = count

    if device.type == "npu":
        torch_npu.npu.synchronize(device)


def select_index(
        mask: torch.Tensor,
        output: torch.Tensor,
        num_selected: torch.Tensor
) -> None:
    """
    根据掩码筛选出为True的位置索引，存储到输出张量，并记录有效索引数量

    Args:
        mask: 筛选掩码，shape [N]，dtype=torch.bool，True表示选中
        output: 输出张量，存储选中的索引，shape [M]（M <= N）
        num_selected: 输出张量，存储选中的索引数量，shape [1]
    """
    # 确保设备一致性
    device = mask.device
    output = output.to(device)
    num_selected = num_selected.to(device)

    # 生成原始索引（0到N-1）
    indices = torch.arange(mask.numel(), device=device)

    # 筛选掩码为True的索引
    selected_indices = indices[mask]
    count = selected_indices.numel()

    # 限制输出长度不超过output的容量
    count = min(count, output.size(0))
    if count > 0:
        output[:count] = selected_indices[:count]

    # 记录选中的数量
    num_selected[0] = count

    if device.type == "npu":
        torch_npu.npu.synchronize(device)


class UniqueOp:
    def __init__(self, reserve_keys: torch.Tensor, reserve_vals: torch.Tensor, counter: torch.Tensor, max_num: int):
        """
        初始化去重操作的状态容器

        Args:
            reserve_keys: 预留的键缓存（用于存储去重后的索引）
            reserve_vals: 预留的值缓存（用于存储计数或映射关系）
            counter: 计数器（用于跟踪有效元素数量）
            max_num: 最大可存储的元素数量
        """
        self.reserve_keys = reserve_keys  # 存储去重后的索引
        self.reserve_vals = reserve_vals  # 存储索引对应的原始位置映射或计数
        self.counter = counter  # 当前有效元素数量（如去重后的索引数）
        self.max_num = max_num  # 缓存的最大容量

    def reset(self):
        """重置计数器（保留缓存内存，清空内容）"""
        self.counter.zero_()


def segmented_unique(
        indices: torch.Tensor,
        indices_table_range: torch.Tensor,
        unique_op: UniqueOp  # 仅作为内存缓存，不参与核心逻辑
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    按表格区间对索引进行分段去重，返回去重后的key、还原映射及各表去重后的key数量区间。

    参数:
        indices: 原始索引（key），形状为 [N]
        indices_table_range: 表格索引区间划分，形状为 [T+1]，表示表格t的索引范围 [start_t, end_t)
        unique_op: 预分配的内存缓存容器（不影响核心逻辑）

    返回:
        unique_indices: 全局去重后的key，形状为 [M]（M为总唯一key数）
        inverse: 原始indices到unique_indices的映射（用于还原原始位置），形状为 [N]
        unique_indices_table_range: 各表去重后的key数量区间（设备端），形状为 [T+1]，
                                    其中 unique_indices_table_range[t] 表示前t个表的累计唯一key数
        h_unique_indices_table_range: 各表去重后的key数量区间（CPU端），形状为 [T+1]
    """
    T = len(indices_table_range) - 1  # 表格数量
    device = indices.device
    dtype = indices.dtype

    # 存储每个表格的去重结果
    unique_keys_per_table = []  # 每个表格去重后的key
    inverse_maps = []  # 每个表格的原始索引到该表唯一key的映射
    cumulative_counts = [0]  # 累计唯一key数量（用于区间划分）

    for t in range(T):
        # 1. 获取当前表格的索引范围 [start, end)
        start = indices_table_range[t]
        end = indices_table_range[t + 1]

        # 2. 筛选属于当前表格的原始索引
        mask = (indices >= start) & (indices < end)
        table_indices = indices[mask]

        if table_indices.numel() == 0:
            # 空表格：无唯一key，映射为空
            unique_keys = torch.empty(0, dtype=dtype, device=device)
            inv_map = torch.empty(0, dtype=torch.int64, device=device)
        else:
            # 3. 对当前表格的索引去重，获取唯一key和映射
            unique_keys, inv_map = torch.unique(table_indices, return_inverse=True)

        # 4. 记录当前表格的结果
        unique_keys_per_table.append(unique_keys)
        inverse_maps.append((inv_map, mask))  # 映射+原始位置掩码
        cumulative_counts.append(cumulative_counts[-1] + len(unique_keys))  # 累计唯一key数

    # 5. 拼接所有表格的唯一key，得到全局去重后的key
    unique_indices = torch.cat(unique_keys_per_table, dim=0)

    # 6. 构建全局还原映射（将各表的映射转换为全局唯一key的索引）
    inverse = torch.empty_like(indices, dtype=torch.int64)
    for t in range(T):
        inv_map, mask = inverse_maps[t]
        # 当前表格的唯一key在全局中的起始索引
        global_start = cumulative_counts[t]
        # 原始索引通过映射+起始索引，指向全局唯一key的位置
        inverse[mask] = inv_map + global_start

    # 7. 构建各表去重后的key数量区间（设备端和CPU端）
    unique_indices_table_range = torch.tensor(
        cumulative_counts, dtype=torch.int64, device=device
    )
    h_unique_indices_table_range = unique_indices_table_range.cpu()

    return (
        unique_indices,
        inverse,
        unique_indices_table_range,
        h_unique_indices_table_range
    )

def get_table_range(offsets: torch.Tensor, feature_offsets: torch.Tensor) -> torch.Tensor:
    """
    计算每个表格对应的索引区间（左闭右开），返回划分点。

    参数:
        offsets: 样本偏移量，最后一个元素为总索引数（如[0,3,7,...,15]中的15）
        feature_offsets: 表格数量的划分依据，形状为[num_tables+1]

    返回:
        indices_table_range: 表格区间划分点，形状为[num_tables+1]
    """
    total_indices = offsets[-1]  # 总索引数（如15）
    num_tables = len(feature_offsets) - 1  # 表格数量（如3）

    # 按feature_offsets的比例划分总索引范围
    # 例如feature_offsets=[0,1,2,3]，总比例为3，每段比例为1:1:1
    ratios = feature_offsets[1:] - feature_offsets[:-1]  # 每段比例[1,1,1]
    total_ratio = ratios.sum()  # 总比例3

    # 计算每个表格的结束索引（四舍五入确保总和为total_indices）
    ranges = []
    current = 0
    ranges.append(current)
    for ratio in ratios:
        current += int(total_indices * ratio / total_ratio)
        ranges.append(current)
    # 确保最后一个值等于总索引数（处理四舍五入误差）
    ranges[-1] = total_indices

    return torch.tensor(ranges, device=offsets.device, dtype=offsets.dtype)


def gather_embedding(
        unique_embs: torch.Tensor,
        output_embs: torch.Tensor,
        inverse: torch.Tensor
) -> None:
    """
    根据inverse映射，将去重后的嵌入向量还原为原始索引对应的嵌入向量。

    参数:
        unique_embs: 去重后的嵌入向量，形状为 [M, D]（M为唯一key数量，D为嵌入维度）
        output_embs: 输出的原始索引对应的嵌入向量，形状为 [N, D]（N为原始索引数量）
        inverse: 原始索引到unique_embs的映射，形状为 [N]，其中inverse[i]表示output_embs[i] = unique_embs[inverse[i]]
    """
    # 确保输入形状匹配
    assert unique_embs.ndim == 2, "unique_embs必须是2D张量 [M, D]"
    assert output_embs.ndim == 2, "output_embs必须是2D张量 [N, D]"
    assert inverse.ndim == 1, "inverse必须是1D张量 [N]"
    assert unique_embs.shape[1] == output_embs.shape[1], "嵌入维度必须一致"
    assert inverse.shape[0] == output_embs.shape[0], "inverse长度必须与output_embs的第一维度一致"

    # 使用torch.gather根据inverse映射收集嵌入向量
    # inverse需要扩展为 [N, 1] 以匹配嵌入维度的索引
    inverse_expanded = inverse.unsqueeze(1).expand(-1, unique_embs.shape[1])
    output_embs.copy_(torch.gather(unique_embs, dim=0, index=inverse_expanded))


def reduce_grads(
        indices: torch.Tensor,
        grads: torch.Tensor,
        indices_table_range: torch.Tensor,
        h_indices_table_range: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    按表格分段，对相同key的梯度进行累加归约，返回排序去重后的key及对应累加梯度。

    参数:
        indices: 原始查表索引（去重前的key），形状 [N]
        grads: 去重前的嵌入梯度，形状 [N, D]（D为嵌入维度）
        indices_table_range: 设备端表格索引区间，形状 [T+1]（T为表格数）
        h_indices_table_range: CPU端表格索引区间，形状 [T+1]

    返回:
        unique_indices: 全局排序去重后的key，形状 [M]（M为总唯一key数）
        unique_embs: 相同key梯度累加后的结果，形状 [M, D]
    """
    T = len(indices_table_range) - 1  # 表格数量
    device = indices.device
    emb_dim = grads.shape[1]

    # 存储每个表格的归约结果（排序去重key + 累加梯度）
    table_unique_indices = []
    table_reduced_grads = []

    for t in range(T):
        # 1. 获取当前表格的索引范围（CPU端区间转设备端，确保类型匹配）
        start = h_indices_table_range[t].item()
        end = h_indices_table_range[t + 1].item()

        # 2. 筛选当前表格的key和对应的梯度
        table_indices = indices[start:end].contiguous()  # 当前表格的原始key
        table_grads = grads[start:end].contiguous()  # 当前表格的原始梯度

        if table_indices.numel() == 0:
            # 空表格，跳过
            continue

        # 3. 对当前表格的key排序去重，获取唯一key和逆映射
        # 排序确保结果一致性，逆映射用于分组累加
        sorted_indices, sorted_idx = torch.sort(table_indices)
        unique_keys, inverse = torch.unique(sorted_indices, return_inverse=True)
        m = unique_keys.numel()  # 当前表格的唯一key数量

        # 4. 按逆映射分组，累加相同key的梯度
        # 使用scatter_add_实现高效分组累加
        reduced_grads = torch.zeros(
            (m, emb_dim), dtype=grads.dtype, device=device
        )
        # inverse扩展为 [num_elements, 1] 以匹配梯度维度
        inverse_expanded = inverse.unsqueeze(1).expand(-1, emb_dim)
        # 先按排序索引筛选梯度，再累加
        sorted_grads = table_grads[sorted_idx]
        reduced_grads.scatter_add_(dim=0, index=inverse_expanded, src=sorted_grads)

        # 5. 保存当前表格的结果
        table_unique_indices.append(unique_keys)
        table_reduced_grads.append(reduced_grads)

    # 6. 拼接所有表格的结果，得到全局唯一key和累加梯度
    unique_indices = torch.cat(table_unique_indices, dim=0)
    unique_embs = torch.cat(table_reduced_grads, dim=0)

    return unique_indices, unique_embs