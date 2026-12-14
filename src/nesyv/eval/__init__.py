"""Evaluation metrics suite, normalisation, and claim-level factuality labels."""

from __future__ import annotations

from .claims import Claim, evaluate_claims, simple_extract_claims
from .evaluator import EvaluationResult, Evaluator
from .normalize import NORM_VERSION, compute_norm_hash, norm_v1

__all__ = [
    "NORM_VERSION",
    "Claim",
    "EvaluationResult",
    "Evaluator",
    "compute_norm_hash",
    "evaluate_claims",
    "norm_v1",
    "simple_extract_claims",
]
