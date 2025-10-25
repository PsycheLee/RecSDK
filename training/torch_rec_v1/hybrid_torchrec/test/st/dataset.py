#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
from dataclasses import dataclass
from typing import Iterator, Union, List, Optional

import numpy as np
import torch
import torch_npu
from torch.utils.data.dataset import IterableDataset

from torchrec import KeyedJaggedTensor, JaggedTensor
from torchrec.streamable import Pipelineable


@dataclass
class Batch(Pipelineable):
    sparse_features: KeyedJaggedTensor
    labels: torch.Tensor

    def __init__(self, sparse_features, labels) -> None:
        self.sparse_features = sparse_features
        self.labels = labels

    def to(self, device: torch.device, non_blocking: bool = False) -> "Batch":
        return Batch(
            sparse_features=self.sparse_features.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
        )

    def record_stream(self, stream: torch_npu.npu.streams.Stream) -> None:
        self.sparse_features.record_stream(stream)
        self.labels.record_stream(stream)

    def pin_memory(self) -> "Batch":
        return Batch(
            sparse_features=self.sparse_features.pin_memory(),
            labels=self.labels.pin_memory(),
        )


class RandomRecDataset(IterableDataset[Batch]):
    """
    generate an RandomRecDataset with parameters.
    Args:
        batch_num: int, the number of Batch in dataset.
        lookup_lens: Union[int, List[int]], ids number with every table in 1 Batch if param is List, if value is int,
            every table has same ids number in 1 Batch.
        num_embeddings: List[int], embedding number with every table.
        table_num: int, number of table.
        permute_features: bool, generate the different order(inverse order) between collection table names
            and feature keys in KJT if True. Else generate the same order.
        id_repeat_rate: Optional[float], ids repeat rate for each table in 1 Batch if param is not None.
            Example, id_repeat_rate = 0.2, indicates 80% ids is unique and 20% ids is repeat in unique ids if not None.
            When value is None, generate ids by torch.randint() function.
    """
    def __init__(self, batch_num, lookup_lens: Union[int, List[int]], num_embeddings, table_num,
                 permute_features: bool = True, id_repeat_rate: Optional[float] = None) -> None:
        super().__init__()
        self.index = 0
        if isinstance(lookup_lens, List) and len(lookup_lens) != table_num:
            raise ValueError(f"length of lookup_lens must be equal to table_num when type(lookup_lens) is List, "
                             f"but got len(lookup_lens):{len(lookup_lens)}, table_num:{table_num}")
        self.lookup_lens = lookup_lens
        self.num_embeddings = num_embeddings
        self.table_num = table_num
        self.batch_num = batch_num
        self.permute_features = permute_features
        self.id_repeat_rate = id_repeat_rate
        torch.manual_seed(1)
        self.data = [self.generate_one_batch() for _ in range(batch_num)]

    def __iter__(self) -> Iterator[Batch]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def _generate_ids_by_repeat_rate(self, id_range, lookup_len) -> torch.Tensor:
        n_unique = int(lookup_len * (1 - self.id_repeat_rate))  # 假设id_repeat_rate=0.2, 则需生成80个不同值
        # 1) 先生成 80 个不重复的底数
        unique_ids = np.random.choice(np.arange(0, id_range), size=n_unique, replace=False)
        # 2) 再随机采样 100 次（允许重复），保证 20% 来自重复
        repeat_ids = np.random.choice(unique_ids, size=lookup_len, replace=True)
        all_data = np.concatenate([unique_ids, repeat_ids], axis=0)
        return torch.tensor(all_data)

    def generate_one_batch(self) -> Batch:
        input_dict = {}
        feature_len = len(self.num_embeddings)
        if self.permute_features:
            for ind in range(feature_len - 1, -1, -1):
                self._full_jagged_tensor_dict(ind, input_dict)
        else:
            for ind in range(feature_len):
                self._full_jagged_tensor_dict(ind, input_dict)
        kjt_tensor = KeyedJaggedTensor.from_jt_dict(input_dict)
        label_count = sum(self.lookup_lens) if isinstance(self.lookup_lens, List) else self.lookup_lens
        label = torch.randint(0, 2, (label_count,))
        return Batch(kjt_tensor, label)

    def _full_jagged_tensor_dict(self, ind, input_dict):
        name = f"feat{ind}"
        id_range = self.num_embeddings[ind]
        lookup_len = self.lookup_lens[ind] if isinstance(self.lookup_lens, List) else self.lookup_lens
        if not self.id_repeat_rate:
            ids = torch.randint(0, id_range, (lookup_len,))
        else:
            ids = self._generate_ids_by_repeat_rate(id_range, lookup_len)
        lengths = torch.ones(self.lookup_lens).long()
        input_dict[name] = JaggedTensor(values=ids, lengths=lengths)
