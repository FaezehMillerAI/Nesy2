"""Fuzzy logic operators and aggregation (Ticket A3-01 / docs/03 §4).

Implements:
- Negation: 1 - a
- Conjunction (T-norm): product, godel (min), lukasiewicz
- Implication: reichenbach (1 - a + a*b), godel, lukasiewicz
- Quantifiers:
  - Universal (forall): pMeanError: 1 - ((1/m) sum (1 - u_i)^p)^(1/p) (default p=2)
  - Existential (exists): pMean: ((1/m) sum u_i^p)^(1/p) (default p=2)
- Empty-set policy: truth = 1.0, no_evidence = True
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def fuzzy_not(a: float) -> float:
    """Fuzzy negation: not a = 1 - a."""
    return float(max(0.0, min(1.0, 1.0 - a)))


def fuzzy_and(a: float, b: float, method: str = "product") -> float:
    """Fuzzy conjunction / t-norm."""
    a = max(0.0, min(1.0, a))
    b = max(0.0, min(1.0, b))
    if method == "product":
        return a * b
    elif method == "godel" or method == "min":
        return min(a, b)
    elif method == "lukasiewicz":
        return max(0.0, a + b - 1.0)
    else:
        raise ValueError(f"Unknown t-norm method: {method}")


def fuzzy_or(a: float, b: float, method: str = "product") -> float:
    """Fuzzy disjunction / t-conorm."""
    a = max(0.0, min(1.0, a))
    b = max(0.0, min(1.0, b))
    if method == "product":
        return a + b - a * b
    elif method == "godel" or method == "max":
        return max(a, b)
    elif method == "lukasiewicz":
        return min(1.0, a + b)
    else:
        raise ValueError(f"Unknown t-conorm method: {method}")


def fuzzy_implies(a: float, b: float, method: str = "reichenbach") -> float:
    """Fuzzy implication."""
    a = max(0.0, min(1.0, a))
    b = max(0.0, min(1.0, b))
    if method == "reichenbach":
        # 1 - a + a * b
        return max(0.0, min(1.0, 1.0 - a + a * b))
    elif method == "godel":
        return 1.0 if a <= b else b
    elif method == "lukasiewicz":
        return min(1.0, 1.0 - a + b)
    elif method == "kleene_dienes":
        return max(1.0 - a, b)
    else:
        raise ValueError(f"Unknown implication method: {method}")


def pmean_error(values: Sequence[float], p: float = 2.0) -> tuple[float, bool]:
    """Universal quantification aggregator over groundings:
    1 - ( (1/m) sum_{i=1}^m (1 - u_i)^p )^(1/p)

    Returns:
        (truth_value, no_evidence_flag)
    """
    if not values:
        # Empty grounding set policy: truth = 1.0, no_evidence = True
        return 1.0, True

    m = len(values)
    errors = [(1.0 - max(0.0, min(1.0, float(v)))) ** p for v in values]
    mean_error = sum(errors) / m
    agg_error = math.pow(mean_error, 1.0 / p)
    truth = max(0.0, min(1.0, 1.0 - agg_error))
    return float(truth), False


def pmean(values: Sequence[float], p: float = 2.0) -> tuple[float, bool]:
    """Existential quantification aggregator over groundings:
    ( (1/m) sum_{i=1}^m u_i^p )^(1/p)

    Returns:
        (truth_value, no_evidence_flag)
    """
    if not values:
        return 0.0, True

    m = len(values)
    powers = [math.pow(max(0.0, min(1.0, float(v))), p) for v in values]
    mean_power = sum(powers) / m
    truth = max(0.0, min(1.0, math.pow(mean_power, 1.0 / p)))
    return float(truth), False


def compute_satisfaction(
    groundings: Sequence[float],
    p: float = 2.0,
) -> tuple[float, bool]:
    """Compute report satisfaction Sat(R) over all grounding truth values."""
    return pmean_error(groundings, p=p)
