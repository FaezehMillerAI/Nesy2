"""Image-grounded classification and grounding predicates."""

from __future__ import annotations

from nesyv.predicates.calibrate import TemperatureScaler, compute_ece
from nesyv.predicates.classifier import DenseNetClassifier
from nesyv.predicates.detector import AnatomyDetector
from nesyv.predicates.laterality_biovilt import LateralityPredicate
from nesyv.predicates.region_head import RegionHead

__all__ = [
    "DenseNetClassifier",
    "TemperatureScaler",
    "compute_ece",
    "LateralityPredicate",
    "RegionHead",
    "AnatomyDetector",
]
