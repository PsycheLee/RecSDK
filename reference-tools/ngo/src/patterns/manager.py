"""
Pattern management system.
"""

from typing import List, Dict, Any
from .base import BasePattern


class PatternManager:
    """Manages optimization patterns."""

    def __init__(self):
        self.patterns: Dict[str, BasePattern] = {}
        self.enabled_patterns: List[str] = []

    def register_pattern(self, pattern: BasePattern):
        """Register a new pattern."""
        self.patterns[pattern.name] = pattern

    def enable_pattern(self, pattern_name: str):
        """Enable a specific pattern."""
        if pattern_name in self.patterns:
            self.enabled_patterns.append(pattern_name)

    def disable_pattern(self, pattern_name: str):
        """Disable a specific pattern."""
        if pattern_name in self.enabled_patterns:
            self.enabled_patterns.remove(pattern_name)

    def get_enabled_patterns(self) -> List[BasePattern]:
        """Get all enabled patterns."""
        return [self.patterns[name] for name in self.enabled_patterns if name in self.patterns]

    def apply_patterns(self, graph):
        """Apply all enabled patterns to the graph."""
        for pattern in self.get_enabled_patterns():
            if pattern.match(graph):
                pattern.apply(graph)