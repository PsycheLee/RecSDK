"""
NGO (NPU Graph Optimizer)

A graph optimization framework for PyTorch models on Ascend hardware.
"""

__version__ = "0.1.0"
__author__ = "NGO Development Team"
__email__ = "ngo-dev@example.com"

# Core imports
from .core import OptimizerComponent, OptimizationEngine, OptimizationContext
from .core.config import ConfigManager
from .core.registry import ComponentRegistry
from .core.torch_integration import NGOBackend, register_ngo_backend

# Pass system imports
from .passes import BasePass, PassManager
from .passes.common import DeadCodeEliminationPass, ConstantFoldingPass

# Pattern system imports
from .patterns import BasePattern, BaseStrategy, PatternManager
from .patterns.common import ConvBNFusionPattern, MatmulFusionPattern

# Similarity system imports
from .similarity import (
    GraphFeatureExtractor,
    SimilarityCalculator,
    LargeGraphMatcher,
    SubstructureManager,
)

# Utility imports
from .utils import GraphUtils, GraphComparator, GraphVisualizer

# Register NGO backend automatically
register_ngo_backend()

__all__ = [
    # Core
    "OptimizerComponent",
    "OptimizationEngine",
    "OptimizationContext",
    "ConfigManager",
    "ComponentRegistry",
    "NGOBackend",
    "register_ngo_backend",

    # Pass system
    "BasePass",
    "PassManager",
    "DeadCodeEliminationPass",
    "ConstantFoldingPass",

    # Pattern system
    "BasePattern",
    "BaseStrategy",
    "PatternManager",
    "ConvBNFusionPattern",
    "MatmulFusionPattern",

    # Similarity system
    "GraphFeatureExtractor",
    "SimilarityCalculator",
    "LargeGraphMatcher",
    "SubstructureManager",

    # Utilities
    "GraphUtils",
    "GraphComparator",
    "GraphVisualizer",
]