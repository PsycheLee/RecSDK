import sys
from unittest.mock import MagicMock
sys.modules['torch_npu'] = MagicMock
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest
import torch
from hybrid_torchrec.distributed.sharding.hybrid_rw_sharding import bucketize_kjt_before_all2all
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def stat_kjt_by_table( kjt: KeyedJaggedTensor, label: torch.Tensor) -> dict:
        """
        按特征（表）分开统计：每个表独立统计 values 的出现次数和对应 label 和
        Args:
            kjt: 输入的 KeyedJaggedTensor（每个 key 对应一个表）
            label: 样本标签（长度 = 样本数 num_lengths）
        Returns:
            字典，key 为表名（特征名），value 为该表的统计结果（每个值的出现次数 + label 和）
        """
        keys = kjt.keys()  # 每个 key 是一个表名
        all_values = kjt.values()  # 所有表的 values 拼接（形状：(总长度,)）
        all_lengths = kjt.lengths()  # 所有表的「样本长度」拼接（形状：(num_features * num_samples,)）
        num_samples = len(label)  # 样本总数（= create_kjt 的 num_lengths）
        num_tables = len(keys)  # 表的数量（= 特征数）
        num_samples_per_table = len(all_lengths) // num_tables  # 每个表的样本数

        # 验证 label 长度与每个表的样本数匹配
        assert len(label) == num_samples_per_table, \
            f"label 长度 {len(label)} 需与每个表的样本数 {num_samples_per_table} 一致"

        # 计算每个表的 values 切片范围（因为 all_values 是所有表的拼接，需按长度拆分）
        table_lengths_sum = all_lengths.view(num_tables, num_samples_per_table).sum(dim=1)  # 每个表的 values 总长度
        table_values_cumsum = torch.cat([torch.tensor([0]), table_lengths_sum.cumsum(dim=0)])  # 累积和（用于切片）

        # 生成每个「表-样本」对的样本索引（所有表的第 i 个样本，都对应 label[i]）
        per_table_sample_indices = torch.arange(num_samples).repeat(num_tables)  # 形状：(num_tables * num_samples,)

        table_stats = {}
        for table_idx, table_name in enumerate(keys):
            # -------------------------- 1. 提取当前表的专属数据 --------------------------
            # ① 提取当前表的所有「样本长度」（每个样本的 values 个数）
            table_sample_lengths = all_lengths[table_idx * num_samples_per_table : (table_idx + 1) * num_samples_per_table]
            # ② 提取当前表的专属 values（按累积和切片）
            table_values_start = table_values_cumsum[table_idx].item()
            table_values_end = table_values_cumsum[table_idx + 1].item()
            table_values = all_values[table_values_start:table_values_end]
            # ③ 提取当前表的专属样本索引（每个 value 对应所属的样本）
            table_sample_ids = per_table_sample_indices[table_idx * num_samples_per_table : (table_idx + 1) * num_samples_per_table]
            table_value_sample_indices = table_sample_ids.repeat_interleave(table_sample_lengths)  # 每个 value 对应的样本索引

            # 验证：当前表的 values 长度需与样本索引长度一致
            assert len(table_values) == len(table_value_sample_indices), \
                f"表 {table_name} 的 values 长度 {len(table_values)} 需与样本索引长度 {len(table_value_sample_indices)} 一致"

            # -------------------------- 2. 统计当前表的 values 信息 --------------------------
            unique_values = torch.unique(table_values).tolist()  # 当前表的所有唯一值
            table_inner_stats = {}

            for v in unique_values:
                # 找到当前值 v 在当前表中的位置掩码
                v_mask = (table_values == v)
                # 统计出现次数
                count = v_mask.sum().item()
                # 求和 v 对应的 label（通过样本索引关联）
                v_sample_ids = table_value_sample_indices[v_mask]
                label_sum = label[v_sample_ids].sum().item()

                table_inner_stats[v] = {
                    "count": count,
                    "label": label_sum
                }

            # 存储当前表的统计结果
            table_stats[table_name] = table_inner_stats

        return table_stats


class TestBucketizeKJTBeforeAll2All:
    @staticmethod
    def create_kjt(num_features: int = 2,
                   num_lengths: int = 10,
                   max_lengths: int = 10):
        keys = [f'feature_{i}' for i in range(num_features)]
        lengths = torch.randint(0, max_lengths, (num_features * num_lengths,))
        values = torch.randint(0, 10, size=(lengths.sum().tolist(),))
        kjt = KeyedJaggedTensor(keys=keys, values=values, lengths=lengths)
        label = torch.randint(0, 2, (num_lengths,))
        return kjt, label

    @pytest.mark.parametrize("world_size", [1, 2, 3])
    def test_basic_bucketize(self, world_size):
        kjt, label = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length: i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)
        bucketize_kjt_before_all2all(kjt, world_size, block_sizes)

    @pytest.mark.parametrize("world_size", [1, 2])
    def test_do_unique_without_admit(self, world_size):
        kjt, label = self.create_kjt()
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
            kjt, world_size, block_sizes, output_permute=True, do_unique=True, enable_admit=True, labels=labels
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
        
        values_stats = stat_kjt_by_table(kjt, labels)

        tmp = bucketized.keys().copy()
        for i in range(len(bucketized.values())):
            if i>0 and i%5==0:
                tmp.pop(0)
            assert values_stats[tmp[0]][int(bucketized.values()[i])]["count"] == bucketized.counts[i][0]
            assert values_stats[tmp[0]][int(bucketized.values()[i])]["label"] == bucketized.counts[i][1]