"""
Base classes for pattern matching system.
"""

from abc import ABC, abstractmethod


class BasePattern(ABC):
    """Base class for optimization patterns."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def match(self, graph):
        """Check if pattern matches in the graph."""
        pass

    @abstractmethod
    def apply(self, graph):
        """Apply the pattern transformation."""
        pass


class BaseStrategy(ABC):
    """Base class for optimization strategies."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def execute(self, graph, pattern):
        """Execute the optimization strategy."""
        pass