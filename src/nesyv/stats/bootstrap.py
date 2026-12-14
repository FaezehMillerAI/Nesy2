"""Non-parametric and paired bootstrap inference (docs/04 §4).

Follows CLAUDE.md Rules A6, docs/04 §4:
- Seeded: default seed=0
- Non-parametric study-level bootstrap
- Percentile 95% CI
- Paired comparison of delta (A vs B)
- Two-sided bootstrap p-value
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def bootstrap_ci(
    data: Sequence[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Compute non-parametric bootstrap percentile confidence interval.

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0

    point_est = float(stat_fn(arr))
    if len(arr) == 1:
        return point_est, point_est, point_est

    rng = np.random.default_rng(seed)
    n = len(arr)
    # Generate bootstrap sample indices
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_samples = arr[boot_indices]
    boot_stats = np.apply_along_axis(stat_fn, axis=1, arr=boot_samples)

    alpha = 1.0 - ci
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_lower = float(np.percentile(boot_stats, lower_pct))
    ci_upper = float(np.percentile(boot_stats, upper_pct))

    return point_est, ci_lower, ci_upper


def paired_bootstrap(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Paired bootstrap for Delta = A - B on identical studies.

    Returns:
        (delta_point_est, ci_lower, ci_upper, p_value)
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(
            f"Paired bootstrap requires equal length samples (got {len(a)} and {len(b)})"
        )

    delta = a - b
    point_est = float(stat_fn(delta))
    if len(delta) <= 1:
        return point_est, point_est, point_est, 1.0

    rng = np.random.default_rng(seed)
    n = len(delta)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = delta[boot_indices]
    boot_stats = np.apply_along_axis(stat_fn, axis=1, arr=boot_deltas)

    alpha = 1.0 - ci
    ci_lower = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))

    # Two-sided bootstrap p-value: 2 * min(P(delta* <= 0), P(delta* >= 0))
    p_le_zero = np.mean(boot_stats <= 0.0)
    p_ge_zero = np.mean(boot_stats >= 0.0)
    p_val = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return point_est, ci_lower, ci_upper, p_val
