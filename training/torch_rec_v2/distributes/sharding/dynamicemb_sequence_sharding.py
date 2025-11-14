from dataclasses import dataclass
from typing import List, Optional

import torch
from torchrec.distributed.embedding_sharding import EmbeddingShardingContext
from torchrec.distributed.embedding_types import KJTList
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Multistreamable
from torchrec.distributed.sharding.sequence_sharding import SequenceShardingContext


class DynamicEmbSequenceShardingContext(SequenceShardingContext):

    def __init__(
            self,
            # Fields of EmbeddingShardingContext
            batch_size_per_rank: Optional[List[int]] = None,
            batch_size_per_rank_per_feature: Optional[List[List[int]]] = None,
            batch_size_per_feature_pre_a2a: Optional[List[int]] = None,
            variable_batch_per_feature: bool = False,
            # Fields of SequenceShardingContext
            features_before_input_dist: Optional[KeyedJaggedTensor] = None,
            input_splits: Optional[List[int]] = None,
            output_splits: Optional[List[int]] = None,
            sparse_features_recat: Optional[torch.Tensor] = None,
            unbucketize_permute_tensor: Optional[torch.Tensor] = None,
            lengths_after_input_dist: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(
            batch_size_per_rank,
            batch_size_per_rank_per_feature,
            batch_size_per_feature_pre_a2a,
            variable_batch_per_feature,
            features_before_input_dist,
            input_splits,
            output_splits,
            sparse_features_recat,
            unbucketize_permute_tensor,
            lengths_after_input_dist,
        )

    def to(self, device: torch.device, non_blocking: bool = False) -> "HybridSequenceShardingContext":
        newContext = HybridSequenceShardingContext(
            self.batch_size_per_rank,
            self.batch_size_per_rank_per_feature,
            self.batch_size_per_feature_pre_a2a,
            self.variable_batch_per_feature,
            self.features_before_input_dist,
            self.input_splits,
            self.output_splits,
            self.sparse_features_recat,
            self.unbucketize_permute_tensor,
            self.lengths_after_input_dist,
        )

        if self.features_before_input_dist is not None:
            newContext.features_before_input_dist = self.features_before_input_dist.to(device=device,
                                                                                       non_blocking=non_blocking)

        if self.sparse_features_recat is not None:
            newContext.sparse_features_recat = self.sparse_features_recat.to(device=device, non_blocking=non_blocking)

        if self.unbucketize_permute_tensor is not None:
            newContext.unbucketize_permute_tensor = self.unbucketize_permute_tensor.to(device=device,
                                                                                       non_blocking=non_blocking)

        if self.lengths_after_input_dist is not None:
            newContext.lengths_after_input_dist = self.lengths_after_input_dist.to(device=device,
                                                                                   non_blocking=non_blocking)

        return newContext

    def pin_memory(self):
        if self.features_before_input_dist is not None:
            self.features_before_input_dist = self.features_before_input_dist.pin_memory()

        if self.sparse_features_recat is not None:
            self.sparse_features_recat = self.sparse_features_recat.pin_memory()

        if self.unbucketize_permute_tensor is not None:
            self.unbucketize_permute_tensor = self.unbucketize_permute_tensor.pin_memory()

        if self.lengths_after_input_dist is not None:
            self.lengths_after_input_dist = self.lengths_after_input_dist.pin_memory()
        return self