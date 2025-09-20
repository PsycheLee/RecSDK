"""
Core framework components for NGO.
"""

from .base import OptimizerComponent, OptimizationContext
from .config import ConfigManager
from .engine import OptimizationEngine
from .registry import ComponentRegistry
from .torch_integration import NGOBackend, register_ngo_backend

__all__ = [
    "OptimizerComponent",
    "OptimizationContext",
    "ConfigManager",
    "OptimizationEngine",
    "ComponentRegistry",
    "NGOBackend",
    "register_ngo_backend",
]