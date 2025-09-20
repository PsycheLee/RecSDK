"""
Pass system for graph optimization.
"""

from .base import BasePass
from .manager import PassManager
from .common import DeadCodeEliminationPass, ConstantFoldingPass

__all__ = [
    "BasePass",
    "PassManager",
    "DeadCodeEliminationPass",
    "ConstantFoldingPass",
]