"""Unit tests for bootstrap statistics, paired tests, and coverage simulation (P0-05)."""

from __future__ import annotations

import numpy as np
import pytest

from nesyv.stats.bootstrap import bootstrap_ci, paired_bootstrap
from nesyv.stats.tests import holm_bonferroni, wilcoxon_signed_rank


def test_bootstrap_ci_basic():
    data = [10.0, 11.0, 9.0, 10.5, 9.5, 10.0]
    point, lower, upper = bootstrap_ci(data, n_boot=500, ci=0.95, seed=42)
    assert pytest.approx(point, 0.01) == 10.0
    assert lower < point < upper
    assert 9.0 <= lower <= 10.0
    assert 10.0 <= upper <= 11.0


def test_paired_bootstrap_significant():
    rng = np.random.default_rng(42)
    # System A consistently better than System B
    sample_b = rng.normal(loc=0.5, scale=0.1, size=50)
    sample_a = sample_b + rng.normal(loc=0.2, scale=0.05, size=50)

    delta_pt, ci_l, _ci_u, p_val = paired_bootstrap(sample_a, sample_b, n_boot=1000, seed=42)
    assert delta_pt > 0.15
    assert ci_l > 0.0  # CI excludes 0
    assert p_val < 0.01


def test_paired_bootstrap_null():
    rng = np.random.default_rng(42)
    sample_a = rng.normal(loc=0.5, scale=0.1, size=50)
    sample_b = rng.normal(loc=0.5, scale=0.1, size=50)

    _delta_pt, ci_l, ci_u, p_val = paired_bootstrap(sample_a, sample_b, n_boot=1000, seed=42)
    assert ci_l <= 0.0 <= ci_u  # CI includes 0
    assert p_val > 0.05


def test_wilcoxon():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    b = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    p = wilcoxon_signed_rank(a, b)
    assert p < 0.05


def test_holm_bonferroni():
    p_raw = [0.01, 0.04, 0.03, 0.20]
    p_adj = holm_bonferroni(p_raw)
    assert len(p_adj) == 4
    # Rank 1: p=0.01 * 4 = 0.04
    # Rank 2: p=0.03 * 3 = 0.09
    # Rank 3: p=0.04 * 2 = 0.08 -> adjusted to max(0.08, 0.09) = 0.09
    # Rank 4: p=0.20 * 1 = 0.20
    assert p_adj[0] == pytest.approx(0.04)
    assert p_adj[2] == pytest.approx(0.09)
    assert p_adj[1] == pytest.approx(0.09)
    assert p_adj[3] == pytest.approx(0.20)


def test_bootstrap_coverage_simulation():
    """DoD: A bootstrap-coverage simulation test:
    Verify that 95% bootstrap CIs on a known-mean variable achieve ~95% empirical coverage.
    """
    true_mean = 5.0
    true_std = 1.0
    sample_size = 50
    n_simulations = 100
    n_boot = 500
    nominal_ci = 0.95

    rng = np.random.default_rng(123)
    covered = 0

    for i in range(n_simulations):
        sample = rng.normal(loc=true_mean, scale=true_std, size=sample_size)
        _, ci_lower, ci_upper = bootstrap_ci(
            sample, stat_fn=np.mean, n_boot=n_boot, ci=nominal_ci, seed=i
        )
        if ci_lower <= true_mean <= ci_upper:
            covered += 1

    empirical_coverage = covered / n_simulations
    # For nominal 95% CI across 100 simulations, coverage should typically fall in [0.90, 0.99]
    assert (
        0.88 <= empirical_coverage <= 1.00
    ), f"Empirical coverage was {empirical_coverage:.2%}, expected ~95%"
