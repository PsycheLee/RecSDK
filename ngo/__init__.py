# Copyright 2025. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
NGO (NPU Graph Optimizer)

A graph optimization framework for PyTorch models on Ascend hardware.
"""

__version__ = "0.1.0"

# Core imports
from .core import OptimizationContext, OptimizationEngine, OptimizerComponent
from .core.config import ConfigManager

# Torch integration
from .core.integration.torch_backend import (
    NGOBackend,
    NGOBackendOptions,
    create_ngo_backend,
)
from .core.unified_registry import UnifiedRegistry

# Pass system imports
from .passes import BasePass, PassManager
from .passes.common_subexpression_elimination import CommonSubexpressionEliminationPass
from .passes.constant_folding import ConstantFoldingPass
from .passes.dead_code_elimination import DeadCodeEliminationPass

# Pattern system imports
from .patterns import BasePattern, BaseStrategy


__all__ = [
    # Core
    "OptimizerComponent",
    "OptimizationEngine",
    "OptimizationContext",
    "ConfigManager",
    "UnifiedRegistry",
    # Torch integration
    "NGOBackend",
    "NGOBackendOptions",
    "create_ngo_backend",
    # Pass system
    "BasePass",
    "PassManager",
    "DeadCodeEliminationPass",
    "ConstantFoldingPass",
    "CommonSubexpressionEliminationPass",
    # Pattern system
    "BasePattern",
    "BaseStrategy"
]
