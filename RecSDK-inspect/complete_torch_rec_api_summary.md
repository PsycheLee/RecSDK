其他备份： 

c5a7077 提交（引入mixed_D参数）
这个提交是在2025年1月8日进行的，标题为"Optimzed backward pass for ROCm devices (pt 2)"。它引入了mixed_D参数，主要变更包括：
1.在SplitTableBatchedEmbeddingBagsCodegen和DenseTableBatchedEmbeddingBagsCodegen类中添加了self.mixed_D属性
2.在调用底层操作时传递mixed_D参数
3.在代码生成模板中添加了mixed_D参数
8b02cbe 提交（移除mixed_D参数）
这个提交是在2025年1月21日进行的，标题为"Back out Optimzed backward pass for ROCm devices (pt 2)"。正如标题所示，这是对之前提交的回退操作，移除了mixed_D参数。主要变更包括：
1.移除了SplitTableBatchedEmbeddingBagsCodegen和DenseTableBatchedEmbeddingBagsCodegen类中的self.mixed_D属性
2.在调用底层操作时不再传递mixed_D参数
3.从代码生成模板中移除了mixed_D参数




# Complete TorchRec API Summary

This document provides a comprehensive overview of all public APIs exposed by the torch_rec_v1 modules.

## Table of Contents
1. [Hybrid TorchRec](#hybrid-torchrec)
   - [Root Package](#root-package)
   - [Sparse Module](#sparse-module)
   - [Distributed Module](#distributed-module)
   - [Distributed Sharding Module](#distributed-sharding-module)
   - [Hybrid Lookup Invoke Module](#hybrid-lookup-invoke-module)
   - [Modules](#modules)
2. [TorchRec EmbCache](#torchrec-embcache)
   - [Root Package](#embcache-root-package)
   - [Sparse Module](#embcache-sparse-module)
   - [Distributed Module](#embcache-distributed-module)
   - [Distributed Embedding Module](#embcache-distributed-embedding-module)
   - [Distributed Embedding Bag Module](#embcache-distributed-embedding-bag-module)
   - [Distributed Sharding Module](#embcache-distributed-sharding-module)
   - [Utils Module](#embcache-utils-module)
   - [Saver Module](#embcache-saver-module)
   - [Pybind Module](#embcache-pybind-module)
3. [TorchRec NPU](#torchrec-npu)

## Hybrid TorchRec

### Root Package

Exposed classes and functions from `hybrid_torchrec/__init__.py`:

```python
from hybrid_torchrec.modules.hash_embeddingbag import (
    HashEmbeddingBagCollection,
    HashEmbeddingBagConfig,
    HybridHashTable,
)

__all__ = ["HashEmbeddingBagCollection", "HashEmbeddingBagConfig"]
```

### Sparse Module

Exposed classes and functions from `hybrid_torchrec/sparse/__init__.py`:

```python
from hybrid_torchrec.sparse.jagged_tensor_with_count import JaggedTensorWithCount, KeyedJaggedTensorWithCount
from hybrid_torchrec.sparse.extended_jagged_tensor import ExtendedJaggedTensor, KeyedExtendedJaggedTensor

__all__ = [
    "JaggedTensorWithCount",
    "KeyedJaggedTensorWithCount",
    "ExtendedJaggedTensor",
    "KeyedExtendedJaggedTensor",
]
```

#### JaggedTensorWithCount

```python
class JaggedTensorWithCount(ExtendedJaggedTensor):
    """带有计数信息的JaggedTensor"""
    
    _fields = "_counts"

    def __init__(
        self,
        values: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        counts: Optional[torch.Tensor] = None,
    ) -> None
```

#### KeyedJaggedTensorWithCount

```python
class KeyedJaggedTensorWithCount(KeyedExtendedJaggedTensor[JaggedTensorWithCount]):
    """带有计数信息的KeyedJaggedTensor"""
    
    _fields = "_counts"

    def __init__(
        self,
        keys: List[str],
        values: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
        stride_per_key_per_rank: Optional[List[List[int]]] = None,
        # Below exposed to ensure torch.script-able
        stride_per_key: Optional[List[int]] = None,
        length_per_key: Optional[List[int]] = None,
        lengths_offset_per_key: Optional[List[int]] = None,
        offset_per_key: Optional[List[int]] = None,
        index_per_key: Optional[Dict[str, int]] = None,
        jt_dict: Optional[Dict[str, JaggedTensor]] = None,
        inverse_indices: Optional[Tuple[List[str], torch.Tensor]] = None,
    ) -> None
```

#### ExtendedJaggedTensor

```python
class ExtendedJaggedTensor:
    def __init__(
        self,
        values: torch.Tensor,
        extra: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> None
```

#### KeyedExtendedJaggedTensor

```python
class KeyedExtendedJaggedTensor:
    def __init__(
        self,
        keys: List[str],
        values: torch.Tensor,
        extra: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
        stride_per_key_per_rank: Optional[List[List[int]]] = None,
        # Below exposed to ensure torch.script-able
        stride_per_key: Optional[List[int]] = None,
        length_per_key: Optional[List[int]] = None,
        lengths_offset_per_key: Optional[List[int]] = None,
        offset_per_key: Optional[List[int]] = None,
        index_per_key: Optional[Dict[str, int]] = None,
        jt_dict: Optional[Dict[str, JaggedTensor]] = None,
        inverse_indices: Optional[Tuple[List[str], torch.Tensor]] = None,
        field_tensors: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None
```

### Distributed Module

Exposed classes and functions from `hybrid_torchrec/distributed/__init__.py`:

```python
from hybrid_torchrec.distributed.hybrid_train_pipeline import HybridTrainPipelineSparseDist
from hybrid_torchrec.distributed.sharding_plan import get_default_hybrid_sharders

__all__ = ["HybridTrainPipelineSparseDist", "get_default_hybrid_sharders"]
```

#### HybridTrainPipelineSparseDist

```python
class HybridTrainPipelineSparseDist(TrainPipelineSparseDist[In, Out]):
    """
    This pipeline overlaps device transfer, and `ShardedModule.input_dist()` with
    forward and backward. This helps hide the all2all latency while preserving the
    training forward / backward ordering.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        return_loss: bool = False,
        pipe_n_batch: int = 6,
    ) -> None
```

### Distributed Sharding Module

Exposed classes and functions from `hybrid_torchrec/distributed/sharding/__init__.py`:
(None explicitly exported)

### Hybrid Lookup Invoke Module

Exposed modules from `hybrid_torchrec/hybrid_lookup_invoke/__init__.py`:

```python
import hybrid_torchrec.hybrid_lookup_invoke.hybrid_lookup_adagrad as lookup_adagrad  # noqa: F401
import hybrid_torchrec.hybrid_lookup_invoke.hybrid_lookup_adam as lookup_adam  # noqa: F401
import hybrid_torchrec.hybrid_lookup_invoke.hybrid_lookup_sgd as lookup_sgd  # noqa: F401
import hybrid_torchrec.hybrid_lookup_invoke.hybrid_lookup_args as lookup_args  # noqa: F401
```

### Modules

No public APIs explicitly exported from `hybrid_torchrec/modules/__init__.py`.

#### HashEmbeddingBagConfig

```python
class HashEmbeddingBagConfig(EmbeddingBagConfig):
    def __init__(
        self,
        name: str,
        embedding_dim: int,
        num_embeddings: int,
        feature_names: Optional[List[str]] = None,
        weight_init_max: Optional[float] = None,
        weight_init_min: Optional[float] = None,
        num_embeddings_post_pruning: Optional[int] = None,
        init_fn: Optional[Callable[[torch.Tensor], None]] = None,
        data_type: DataType = DataType.FP32,
        pooling: PoolingType = PoolingType.SUM,
    ) -> None
```

#### HybridHashTable

```python
class HybridHashTable(torch.nn.Module):
    def __init__(self, config: HashEmbeddingBagConfig, device: torch.device) -> None
```

#### HashEmbeddingBagCollection

```python
class HashEmbeddingBagCollection(EmbeddingBagCollectionInterface):
    def __init__(
        self,
        tables: List[HashEmbeddingBagConfig],
        is_weighted: bool = False,
        device: Optional[torch.device] = None,
    ) -> None
```

### Functions

#### get_default_hybrid_sharders

```python
def get_default_hybrid_sharders() -> List[ModuleSharder[nn.Module]]
```

## TorchRec EmbCache

### EmbCache Root Package

No public APIs explicitly exported from `torchrec_embcache/__init__.py`.

### EmbCache Sparse Module

Exposed classes and functions from `torchrec_embcache/sparse/__init__.py`:

```python
from torchrec_embcache.sparse.jagged_tensor_with_timestamp import (
    JaggedTensorWithTimestamp,
    KeyedJaggedTensorWithTimestamp,
)

__all__ = [
    JaggedTensorWithTimestamp,
    KeyedJaggedTensorWithTimestamp,
]
```

#### JaggedTensorWithTimestamp

```python
class JaggedTensorWithTimestamp(ExtendedJaggedTensor):
    """带有时间戳信息的JaggedTensor"""
    
    _fields = "_timestamps"

    def __init__(
        self,
        values: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        timestamps: Optional[torch.Tensor] = None,
    ) -> None
```

#### KeyedJaggedTensorWithTimestamp

```python
class KeyedJaggedTensorWithTimestamp(KeyedExtendedJaggedTensor[JaggedTensorWithTimestamp]):
    """带有时间戳信息的KeyedJaggedTensor"""
    
    _fields = "_timestamps"

    def __init__(
        self,
        keys: List[str],
        values: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
        stride_per_key_per_rank: Optional[List[List[int]]] = None,
        # Below exposed to ensure torch.script-able
        stride_per_key: Optional[List[int]] = None,
        length_per_key: Optional[List[int]] = None,
        lengths_offset_per_key: Optional[List[int]] = None,
        offset_per_key: Optional[List[int]] = None,
        index_per_key: Optional[Dict[str, int]] = None,
        jt_dict: Optional[Dict[str, JaggedTensor]] = None,
        inverse_indices: Optional[Tuple[List[str], torch.Tensor]] = None,
        # 为兼容重构后的基类添加extra参数
        extra: Optional[torch.Tensor] = None,
    ) -> None
```

### EmbCache Distributed Module

Exposed classes and functions from `torchrec_embcache/distributed/__init__.py`:
(None explicitly exported)

#### Distributed Configs

```python
@dataclass
class AdmitAndEvictConfig:
    """
    AdmitAndEvictConfig is a dataclass that represents an admit and evict config of a single embedding table.
    """
    admit_threshold: Optional[int] = _DEFAULT_ADMIT_THRESHOLD
    not_admitted_default_value: Optional[float] = 0.0
    evict_threshold: Optional[int] = _DEFAULT_EVICT_THRESHOLD  # unit: seconds
    evict_step_interval: Optional[int] = 0

    def is_feature_admit_enabled(self) -> bool
    def is_feature_evict_enabled(self) -> bool
    def is_feature_filter_enabled(self) -> bool
```

### EmbCache Distributed Embedding Module

Classes from `torchrec_embcache/distributed/embedding.py`:

#### EmbCacheHashTable

```python
class EmbCacheHashTable(torch.nn.Module):
    def __init__(self, config: EmbeddingConfig, device: torch.device) -> None
```

#### EmbCacheEmbeddingCollection

```python
class EmbCacheEmbeddingCollection(EmbeddingCollection):
    def __init__(
        self,
        tables: List[EmbCacheEmbeddingConfig | EmbeddingConfig],
        world_size: int,
        batch_size: int,
        multi_hot_sizes: List[int],
        need_indices: bool = False,
        need_accumulate_offset: bool = True,
        device: Optional[torch.device] = None,
        embedding_optimizer_cls: Type[torch.optim.Optimizer] = torch.optim.Adagrad,
    ) -> None
```

### EmbCache Distributed Embedding Bag Module

Classes from `torchrec_embcache/distributed/embedding_bag.py`:

#### EmbCacheHashTable

```python
class EmbCacheHashTable(torch.nn.Module):
    def __init__(self, config: EmbeddingBagConfig, device: torch.device) -> None
```

#### EmbCacheEmbeddingBagCollection

```python
class EmbCacheEmbeddingBagCollection(EmbeddingBagCollection):
    """
    EmbeddingBagCollection represents a collection of pooled embeddings (`EmbeddingBags`).
    """
    def __init__(
        self,
        tables: List[EmbCacheEmbeddingBagConfig | EmbeddingBagConfig],
        is_weighted: bool = False,
        device: Optional[torch.device] = None,
        need_indices: bool = False,
    ) -> None
```

### EmbCache Distributed Sharding Module

No public APIs explicitly exported from `torchrec_embcache/distributed/sharding/__init__.py`.

### EmbCache Utils Module

Utility functions from `torchrec_embcache/utils.py`:

```python
def check_str_type(string_value: str) -> None
def check_str_type_and_len(string_value: str, min_length: int, max_length: int) -> None
def check_path(value: str, need_exist: bool = False, is_dir: bool = False, **kwargs) -> None
```

### EmbCache Saver Module

Classes from `torchrec_embcache/saver.py`:

```python
class Saver:
    def __init__(self, rank: int = None)
    @staticmethod
    def is_timestamp_format(dir_name: str) -> bool
```

### EmbCache Pybind Module

Classes from `torchrec_embcache/embcache_pybind.pyi`:

```python
class InitializerType(Enum):
    LINEAR = 0
    TRUNCATED_NORMAL = 1
    UNIFORM = 2

class AdmitAndEvictConfig:
    admit_threshold: Optional[int]
    not_admitted_default_value: Optional[float]
    evict_threshold: Optional[int]
    evict_step_interval: Optional[int]

class EmbConfig:
    table_name: str
    initializer_type: InitializerType  # LINEAR TRUNCATED_NORMAL UNIFORM
    emb_dim: int
    optim_num: int
    cache_size: int
    weight_init_min: float = 0.0
    weight_init_max: float = 1.0
    weight_init_mean: float = 0.5
    weight_init_stddev: float = 0.5
    admit_and_evict_config: AdmitAndEvictConfig

class SwapInfo:
    swapout_keys: List[List[int]]
    swapout_offs: torch.Tensor
    swapin_keys: List[List[int]]
    swapin_offs: torch.Tensor
    batch_offs: torch.Tensor

class SwapinTensor:
    swapout_keys: List[List[int]]
    swapin_optims: List[torch.Tensor]
    jagged_offs: torch.Tensor
```

## TorchRec NPU

The torchrec_npu directory contains patch files and build scripts but does not expose Python APIs directly.

## Environment Variables

Based on the analysis of the build scripts and setup files, here are the environment variables used in the torch_rec_v1 modules:

### Build System Environment Variables

1. **BUILD_VERSION** - Used in both hybrid_torchrec and torchrec_embcache setup.py files to override the version specified in version.txt
   ```python
   if "BUILD_VERSION" in os.environ:
       version = os.environ["BUILD_VERSION"]
   ```

### Shell Script Variables

These variables are used in the build shell scripts:

1. **SCRIPT_PATH** - Stores the path of the current script
   ```bash
   SCRIPT_PATH=$(cd $(dirname $0); pwd)
   ```

2. **TORCHREC_EMBCACHE_PATH** - Points to the torchrec_embcache directory
   ```bash
   TORCHREC_EMBCACHE_PATH="${SCRIPT_PATH}/../torchrec_embcache"
   ```

3. **VERSION** - Extracted from version.txt file
   ```bash
   if [ ! -f "${version_file}" ]; then
     VERSION="1.0.0"
   else
     VERSION=$(head -n 1 "${version_file}")
   fi
   ```

4. **ARCH** - System architecture, obtained using uname
   ```bash
   ARCH=$(uname -m)
   ```

### Python Runtime Environment Variables With Value Range Validation

These environment variables are used at runtime in Python code and have specific value range validation:

1. **POST_INPUT_THREADS** - Controls the number of threads in the ThreadPoolExecutorSingleton for post-input processing
   - Default value: 6
   - Valid range: [1, 12]
   - Error handling: Raises ValueError for out-of-range values or non-integer values
   ```python
   DEFAULT_POST_INPUT_THREADS = 6
   MAX_POST_INPUT_THREADS = 12
   
   max_threads = int(os.environ.get("POST_INPUT_THREADS", DEFAULT_POST_INPUT_THREADS))
   if max_threads <= 0 or max_threads > MAX_POST_INPUT_THREADS:
       raise ValueError(f"POST_INPUT_THREADS expected in range [1, {MAX_POST_INPUT_THREADS}],"
                        f"but got {max_threads}.") 
   ```

2. **INPUT_DIST_THREADS** - Controls the number of threads for input distribution processing
   - Default value: 6
   - Valid range: [1, 12]
   - Error handling: Raises ValueError for out-of-range values or non-integer values
   ```python
   DEFAULT_INPUT_DIST_THREADS = 6
   MAX_INPUT_DIST_THREADS = 12
   
   max_threads = int(os.environ.get("INPUT_DIST_THREADS", DEFAULT_INPUT_DIST_THREADS))
   if max_threads <= 0 or max_threads > MAX_INPUT_DIST_THREADS:
       raise ValueError(f"INPUT_DIST_THREADS expected in range [1, {MAX_INPUT_DIST_THREADS}],"
                        f"but got {max_threads}.") 
   ```

3. **EMBCACHE_SIZE_ON_DEVICE_MEM** - Controls the size of embedding cache on device memory
   - Default value: 17179869184 (16GB)
   - Valid values: Any positive integer
   - Error handling: Raises ValueError for non-integer values
   ```python
   try:
       embcache_size_on_device_mem = int(os.getenv("EMBCACHE_SIZE_ON_DEVICE_MEM", "17179869184"))
   except ValueError as err:
       logger.error("environ EMBCACHE_SIZE_ON_DEVICE_MEM must be int: %s", err)
       raise err
   ```

4. **LOCAL_UNIQUE_PARALLEL_BATCH_NUM** - Controls the number of parallel batches for local unique processing
   - Default value: 2 (in code), 4 (in test scripts)
   - Valid values: Any positive integer
   - Error handling: Raises ValueError for non-numeric values
   ```python
   local_unique_parallel_batch_num = os.environ.get("LOCAL_UNIQUE_PARALLEL_BATCH_NUM", "2")
   if not local_unique_parallel_batch_num.isdigit():
       raise ValueError(
           f"Param error, LOCAL_UNIQUE_PARALLEL_BATCH_NUM must be a number"
           f"but got {local_unique_parallel_batch_num}."
       )
   ```

5. **WORLD_SIZE** - Controls the number of processes in distributed training
   - Default value: 2
   - Valid values: Any positive integer
   - Used in test_feature_filter.py:
   ```python
   WORLD_SIZE_STR = str(os.environ.get("WORLD_SIZE", "2"))
   WORLD_SIZE = int(WORLD_SIZE_STR) if WORLD_SIZE_STR.isalnum() else 2
   ```

### Python Runtime Environment Variables Without Validation

These environment variables are used at runtime in Python code but do not have explicit validation:

1. **ENABLE_PARALLEL_GLOBAL_UNIQUE** - Enables parallel global unique processing
   ```python
   use_parallel = os.getenv("ENABLE_PARALLEL_GLOBAL_UNIQUE", "0") == "1"
   ```

2. **MASTER_ADDR** - Used in distributed training to specify the master address
   ```python
   os.environ["MASTER_ADDR"] = "127.0.0.1"
   ```

3. **MASTER_PORT** - Used in distributed training to specify the master port
   ```python
   os.environ["MASTER_PORT"] = "6001"
   ```

4. **GLOO_SOCKET_IFNAME** - Used in distributed training to specify the network interface
   ```python
   os.environ["GLOO_SOCKET_IFNAME"] = "lo"
   ```

5. **LOCAL_RANK** - Used in distributed training to specify the local rank
   ```python
   os.environ["LOCAL_RANK"] = "0"
   ```

6. **DO_EC_LOCAL_UNIQUE** - Controls local unique processing for embedding cache
   ```python
   self._do_unique = os.environ.get("DO_EC_LOCAL_UNIQUE", "False").lower() in yes_str and is_ec
   ```

### Test Script Environment Variables

These environment variables are used in test scripts with their default values:

1. **LD_PRELOAD** - Preloads libraries before running tests
   ```bash
   export LD_PRELOAD=/usr/lib64/libgomp.so.1
   ```

2. **LD_LIBRARY_PATH** - Specifies library search paths
   ```bash
   export LD_LIBRARY_PATH="$SITE_PACKAGES:$TORCH_LIB_PATH:$CUSTOM_LIB_PATH:$LD_LIBRARY_PATH"
   ```

3. **OMP_NUM_THREADS** - Controls the number of OpenMP threads
   - Default value: 12
   ```bash
   export OMP_NUM_THREADS=12
   ```

4. **PYTORCH_NPU_ALLOC_CONF** - Configures PyTorch NPU memory allocation
   - Default value: expandable_segments:True
   ```bash
   export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
   ```

5. **WITH_EMBCACHE** - Enables embedding cache functionality
   - Default value: 1
   ```bash
   export WITH_EMBCACHE=1
   ```

6. **EMBCACHE_SIZE_ON_DEVICE_MEM** - Controls the size of embedding cache on device memory
   - Default value: 1048576 (1MB)
   ```bash
   export EMBCACHE_SIZE_ON_DEVICE_MEM=$((1*1024*1024))
   ```

7. **ENABLE_FAST_HASHMAP** - Enables fast hashmap implementation
   - Default value: false
   ```bash
   export ENABLE_FAST_HASHMAP=false
   ```

8. **FAST_HASHMAP_RESERVE_BUCKET_NUM** - Controls the number of buckets reserved for fast hashmap
   - Default value: 2097152
   ```bash
   export FAST_HASHMAP_RESERVE_BUCKET_NUM=2097152
   ```

9. **WORLD_SIZE** - Controls the number of processes in distributed training
   - Default value: 2
   ```bash
   export WORLD_SIZE=2
   ```

10. **ASCEND_RT_VISIBLE_DEVICES** - Specifies visible Ascend devices
    - Default value: 6,7
    ```bash
    export ASCEND_RT_VISIBLE_DEVICES=6,7
    ```

11. **ENABLE_PARALLEL_GLOBAL_UNIQUE** - Enables parallel global unique processing
    - Default value: 1 (when enabled)
    ```bash
    export ENABLE_PARALLEL_GLOBAL_UNIQUE=1
    ```

12. **DO_EC_LOCAL_UNIQUE** - Controls local unique processing for embedding cache
    - Default value: 1 (when enabled)
    ```bash
    export DO_EC_LOCAL_UNIQUE=1
    ```

13. **LOCAL_UNIQUE_PARALLEL_BATCH_NUM** - Controls the number of parallel batches for local unique processing
    - Default value: 4 (in test scripts)
    ```bash
    export LOCAL_UNIQUE_PARALLEL_BATCH_NUM=4
    ```

### Python Environment

The modules also depend on standard Python environment variables such as:
- **PYTHONPATH** - To locate Python modules
- **LD_LIBRARY_PATH** - To find shared libraries at runtime
