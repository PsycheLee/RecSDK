#!/usr/bin/env python3
# Copyright (c) Huawei Platforms, Inc. and affiliates.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Dict, List, Tuple

import torch
from torchrec.sparse.jagged_tensor import (
    JaggedTensor,
    _permute_tensor_by_segments,
)
from hybrid_torchrec.sparse.extended_jagged_tensor import ExtendedJaggedTensor, KeyedExtendedJaggedTensor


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
        # 为兼容重构后的基类添加extra参数
        extra: Optional[torch.Tensor] = None,
    ) -> None:
        # 校验extra和timestamps不能同时传递
        if extra is not None and timestamps is not None:
            raise ValueError("Cannot specify both 'extra' and 'timestamps' parameters. Please use only one.")
        
        # 处理来自基类的extra参数
        if extra is not None and timestamps is None:
            timestamps = extra
        # 如果都没有提供，timestamps保持为None
            
        super().__init__(
            values=values,
            extra=timestamps,
            weights=weights,
            lengths=lengths,
            offsets=offsets
        )
        # 和values值对应的时间戳，size需和values相同, 仅在input dist前使用
        # 为保持里氏替换原则，不创建自己的属性，直接使用父类的_extra属性

    @property
    def timestamps(self) -> Optional[torch.Tensor]:
        return self._extra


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
    ) -> None:
        # 校验extra和timestamps不能同时传递
        if extra is not None and timestamps is not None:
            raise ValueError("Cannot specify both 'extra' and 'timestamps' parameters. Please use only one.")
        
        # 处理来自基类的extra参数
        if extra is not None and timestamps is None:
            timestamps = extra
        # 如果都没有提供，timestamps保持为None
            
        super().__init__(
            keys=keys,
            values=values,
            extra=timestamps,
            weights=weights,
            lengths=lengths,
            offsets=offsets,
            stride=stride,
            stride_per_key_per_rank=stride_per_key_per_rank,
            stride_per_key=stride_per_key,
            length_per_key=length_per_key,
            lengths_offset_per_key=lengths_offset_per_key,
            offset_per_key=offset_per_key,
            index_per_key=index_per_key,
            jt_dict=jt_dict,
            inverse_indices=inverse_indices,
        )
        # 为保持里氏替换原则，不创建自己的属性，直接使用父类的_extra属性

    def to(
        self, device: torch.device, non_blocking: bool = False
    ) -> "KeyedJaggedTensorWithTimestamp":
        return self.to_base(device, non_blocking, KeyedJaggedTensorWithTimestamp)
