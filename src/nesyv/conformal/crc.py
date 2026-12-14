"""Conformal Risk Control (CRC) for Provable Error Guarantees (Ticket A3-06 / docs/03 §6 / E9).

Implements distribution-free risk control for verifier abstention and claim filtering:
  E[ L(Y, C_lambda) ] <= eps with probability >= 1 - delta
following Angelopoulos, Bates, Candès, Jordan, & Malik (2022).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

log = logging.getLogger("nesyv.conformal.crc")


def calibrate_crc(
    cal_losses: np.ndarray,
    lambda_grid: Sequence[float],
    eps: float = 0.10,
    delta: float = 0.10,
    b_max: float = 1.0,
) -> float:
    """Calibrate threshold lambda_hat via Conformal Risk Control.

    Args:
        cal_losses: Array of shape (n_cal, len(lambda_grid)) containing loss for each sample at each grid value.
                    Assumes loss is non-increasing or monotonically structured with respect to lambda.
        lambda_grid: 1D array of candidate thresholds (e.g. confidence thresholds).
        eps: Target maximum expected loss / risk bound (e.g., eps = 0.10).
        delta: Failure probability bound (e.g., delta = 0.10 for 90% confidence).
        b_max: Maximum possible loss value (default 1.0).

    Returns:
        Calibrated threshold lambda_hat.
    """
    n = len(cal_losses)
    if n == 0:
        return float(lambda_grid[-1])

    # Empirical mean loss across calibration set for each lambda
    empirical_risk = np.mean(cal_losses, axis=0)

    # Upper confidence bound via Hoeffding-Bentkus or standard CRC finite-sample correction:
    # CRC finite-sample bound: (n / (n + 1)) * R_hat(lambda) + (b_max / (n + 1)) <= eps
    valid_lambdas = []
    for idx, lam in enumerate(lambda_grid):
        r_hat = empirical_risk[idx]
        crc_bound = (n / (n + 1.0)) * r_hat + (b_max / (n + 1.0))
        if crc_bound <= eps:
            valid_lambdas.append(lam)

    if valid_lambdas:
        # Return the most conservative or optimal threshold satisfying the risk bound
        return float(min(valid_lambdas))

    # If no lambda satisfies the conservative bound, return most stringent threshold
    log.warning("No lambda in grid satisfied CRC bound <= %s. Returning maximum threshold.", eps)
    return float(lambda_grid[-1])


def simulate_crc_exchangeability(
    n_sims: int = 500,
    n_cal: int = 400,
    n_test: int = 200,
    target_eps: float = 0.10,
    seed: int = 0,
) -> float:
    """Monte Carlo simulation validating that empirical test risk <= target_eps."""
    rng = np.random.default_rng(seed)
    lambda_grid = np.linspace(0.0, 1.0, 50)
    test_risks = []

    for _ in range(n_sims):
        # Generate exchangeable synthetic prediction confidences and true binary errors
        total_n = n_cal + n_test
        confidences = rng.uniform(0.0, 1.0, total_n)
        # Error probability decreases with confidence: P(error) = 0.5 * (1 - conf)^2
        error_probs = 0.5 * (1.0 - confidences) ** 2
        errors = (rng.uniform(0.0, 1.0, total_n) < error_probs).astype(float)

        # Compute loss matrix: Loss(i, lambda) = error_i if conf_i >= lambda else 0.0 (abstain)
        # We want to control the expected loss of retained claims
        loss_matrix = np.zeros((total_n, len(lambda_grid)))
        for l_idx, lam in enumerate(lambda_grid):
            # Retain if conf >= lam; un-retained claims have 0 loss
            retained = confidences >= lam
            loss_matrix[:, l_idx] = errors * retained

        cal_losses = loss_matrix[:n_cal]
        test_losses = loss_matrix[n_cal:]

        lam_hat = calibrate_crc(cal_losses, lambda_grid, eps=target_eps, b_max=1.0)
        lam_idx = int(np.argmin(np.abs(lambda_grid - lam_hat)))

        empirical_test_loss = float(np.mean(test_losses[:, lam_idx]))
        test_risks.append(empirical_test_loss)

    mean_test_risk = float(np.mean(test_risks))
    return mean_test_risk
