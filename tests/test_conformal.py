"""Unit tests for Conformal Risk Control (Ticket A3-06 / Experiment E9).

Verifies finite-sample validity: E[ Loss ] <= eps on exchangeable data.
"""

import numpy as np

from nesyv.conformal.crc import calibrate_crc, simulate_crc_exchangeability


def test_calibrate_crc_monotonicity() -> None:
    # Monotonic losses
    n_cal = 100
    grid = np.linspace(0.0, 1.0, 10)
    # Higher lambda -> lower loss
    cal_losses = np.tile(np.linspace(0.5, 0.05, 10), (n_cal, 1))

    lam_hat = calibrate_crc(cal_losses, grid, eps=0.15)
    assert 0.0 <= lam_hat <= 1.0


def test_crc_empirical_risk_guarantee() -> None:
    # 200 simulations with target risk eps = 0.10
    target_eps = 0.10
    mean_empirical_risk = simulate_crc_exchangeability(
        n_sims=200, n_cal=300, n_test=150, target_eps=target_eps, seed=42
    )

    # The expected test risk must be <= target_eps (within small Monte Carlo tolerance)
    assert (
        mean_empirical_risk <= target_eps + 0.01
    ), f"CRC violated! Empirical test risk was {mean_empirical_risk:.4f}, exceeding eps={target_eps}"
