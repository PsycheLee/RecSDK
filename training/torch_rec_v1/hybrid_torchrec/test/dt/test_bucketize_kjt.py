import sys
from unittest.mock import MagicMock
sys.modules['torch_npu'] = MagicMock

import pytest
import torch
from hybrid_torchrec.distributed.sharding.hybrid_rw_sharding import bucketize_kjt_before_all2all
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def stat_kjt_values(self, kjt: KeyedJaggedTensor, label: torch.Tensor) -> dict:
        """
        统计 kjt.values() 中每个唯一值的出现次数，以及对应 label 的总和
        Args:
            kjt: 输入的 KeyedJaggedTensor
            label: 样本标签（长度 = 样本数 num_lengths）
        Returns:
            字典，key 为 values 中的唯一值，value 为 (出现次数, 对应 label 和)
        """
        values = kjt.values()  # 所有样本的 value 拼接（形状：(总长度,)）
        lengths = kjt.lengths()  # 每个「特征-样本」对的 value 长度（形状：(num_features * num_samples,)）
        num_samples = len(label)  # 样本总数（= create_kjt 的 num_lengths）
        num_features = len(kjt.keys())

        # 1. 生成「样本索引序列」：每个 value 对应其所属的样本索引
        # - 第一步：生成每个「特征-样本」对的样本索引（所有特征的第 i 个样本，都对应索引 i）
        #   例：num_features=2, num_samples=3 → [0,1,2, 0,1,2]
        per_feat_sample_indices = torch.arange(num_samples).repeat(num_features)
        # - 第二步：按 lengths 重复样本索引（每个「特征-样本」对的 value 都标注该样本索引）
        #   例：lengths=[2,3,1,4,2,5] → 样本索引序列为 [0,0,1,1,1,2, 0,0,0,0,1,1,2,2,2,2,2]
        sample_indices = per_feat_sample_indices.repeat_interleave(lengths)

        # 验证：样本索引序列长度必须与 values 长度一致（均为 lengths.sum()）
        assert len(sample_indices) == len(values), \
            f"样本索引序列长度 {len(sample_indices)} 需与 values 长度 {len(values)} 一致"

        # 2. 统计每个唯一值的出现次数和 label 和
        unique_values = torch.unique(values).tolist()  # 获取 values 中所有唯一值
        value_stats = {}

        for v in unique_values:
            # 找到当前值 v 在 values 中的所有位置掩码
            v_mask = (values == v)
            # 统计出现次数
            count = v_mask.sum().item()
            # 找到 v 对应的所有样本索引，求和对应的 label
            v_sample_ids = sample_indices[v_mask]
            label_sum = label[v_sample_ids].sum().item()
            
            value_stats[v] = {
                "count": count,
                "label": label_sum
            }

class TestBucketizeKJTBeforeAll2All:
    @staticmethod
    def create_kjt(num_features: int = 2,
                   num_lengths: int = 10,
                   max_lengths: int = 10):
        keys = [f'feature_{i}' for i in range(num_features)]
        lengths = torch.randint(0, max_lengths, (num_features * num_lengths,))
        values = torch.randint(0, 10, size=(lengths.sum().tolist(),))
        kjt = KeyedJaggedTensor(keys=keys, values=values, lengths=lengths)
        return kjt

    @pytest.mark.parametrize("world_size", [1, 2, 3])
    def test_basic_bucketize(self, world_size):
        kjt = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length: i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)
        bucketize_kjt_before_all2all(kjt, world_size, block_sizes)

    @pytest.mark.parametrize("world_size", [1, 2])
    def test_do_unique_without_admit(self, world_size):
        kjt = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length: i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)

        bucketized, _ = bucketize_kjt_before_all2all(
            kjt, world_size, block_sizes, output_permute=True, do_unique=True,
        )

        assert isinstance(bucketized, KeyedJaggedTensor)
        # keys 应在分桶后按 bucket 重复
        assert len(bucketized.keys()) == len(kjt.keys()) * world_size

        # 校验：分桶且去重后，每个 key 段内不应存在重复值
        b_vals = bucketized.values()
        b_lens = bucketized.lengths().view(-1).tolist()
        pos = 0
        for length in b_lens:
            if length == 0:
                continue
            seg = b_vals[pos:pos + length]
            assert torch.unique(seg).numel() == seg.numel()
            pos += length

    @pytest.mark.parametrize("world_size", [2])
    def test_do_unique_without_admit(self, world_size):
        kjt, labels = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length: i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)

        bucketized, _ = bucketize_kjt_before_all2all(
            kjt, world_size, block_sizes, output_permute=True, do_unique=True,
        )

        assert isinstance(bucketized, KeyedJaggedTensor)
        # keys 应在分桶后按 bucket 重复
        assert len(bucketized.keys()) == len(kjt.keys()) * world_size

        # 校验：分桶且去重后，每个 key 段内不应存在重复值
        b_vals = bucketized.values()
        b_lens = bucketized.lengths().view(-1).tolist()
        pos = 0
        for length in b_lens:
            if length == 0:
                continue
            seg = b_vals[pos:pos + length]
            assert torch.unique(seg).numel() == seg.numel()
            pos += length
        
        values_stats = stat_kjt_values(kjt, labels)

        tmp = bucketized.keys().copy()
        for i in range(len(bucketized.values())):
            if i>0 and i%5==0:
                tmp.pop(0)

        assert values_stats[tmp[0]][int(bucketized.values()[i])]["count"] == bucketized.counts[i][0]
        assert values_stats[tmp[0]][int(bucketized.values()[i])]["count"] == bucketized.counts[i][1]