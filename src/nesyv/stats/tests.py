"""Statistical significance testing and multiplicity corrections (docs/04 §4)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def wilcoxon_signed_rank(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute two-sided Wilcoxon signed-rank test p-value for paired continuous scores."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    diff = a - b
    # Remove exact zeros for Wilcoxon
    nonzero_diff = diff[diff != 0]
    if len(nonzero_diff) < 5:
        # Insufficient non-zero pairs for normal approximation
        return 1.0

    res = stats.wilcoxon(nonzero_diff, alternative="two-sided")
    return float(res.pvalue)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction for multiple hypothesis testing."""
    m = len(p_values)
    if m == 0:
        return []

    # Sort p-values with original indices
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m

    cum_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed_p):
        multiplier = m - rank
        adj_p = min(1.0, p * multiplier)
        # Ensure monotonicity
        adj_p = max(adj_p, cum_max)
        cum_max = adj_p
        adjusted[orig_idx] = float(adj_p)

    return adjusted
