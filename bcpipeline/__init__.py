"""Public package interface."""

from .classifier import BinaryClassifier, FeatureAdder
from .engine import BinaryClassificationEngine

__version__ = "0.1.0"
__author__ = "Mazyad Alrashidi"

__all__ = [
    "BinaryClassifier",
    "BinaryClassificationEngine",
    "FeatureAdder",
]
