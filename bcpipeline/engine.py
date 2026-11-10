"""Backward-compatible engine name.

BinaryClassifier is the canonical implementation. This alias keeps the
historical BinaryClassificationEngine import working without maintaining a
second, diverging training implementation.
"""

from .classifier import BinaryClassifier

BinaryClassificationEngine = BinaryClassifier

__all__ = ["BinaryClassificationEngine"]
