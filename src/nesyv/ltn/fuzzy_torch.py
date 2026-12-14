"""PyTorch differentiable fuzzy logic operators and aggregators for LTN (Ticket B-01 / docs/03 §8).

Implements:
- Negation: 1 - a
- Conjunction (Product t-norm): a * b
- Disjunction (Product t-conorm): a + b - a * b
- Implication (Reichenbach): 1 - a + a * b
- Universal quantification (pMeanError): 1 - ( (1/m) sum (1 - u_i)^p )^(1/p)
- Existential quantification (pMean): ( (1/m) sum u_i^p )^(1/p)
- Fully vectorized and differentiable with PyTorch autograd.
"""

from __future__ import annotations

import torch


def torch_not(a: torch.Tensor) -> torch.Tensor:
    """Fuzzy negation: 1 - a."""
    return torch.clamp(1.0 - a, 0.0, 1.0)


def torch_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fuzzy conjunction using Product t-norm: a * b."""
    return torch.clamp(a * b, 0.0, 1.0)


def torch_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fuzzy disjunction using Product t-conorm: a + b - a * b."""
    return torch.clamp(a + b - a * b, 0.0, 1.0)


def torch_implies(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fuzzy implication using Reichenbach operator: 1 - a + a * b."""
    return torch.clamp(1.0 - a + a * b, 0.0, 1.0)


def torch_pmean_error(u: torch.Tensor, p: float = 2.0, eps: float = 1e-7) -> torch.Tensor:
    """Universal quantifier aggregator for ForAll (pMeanError).

    Formula: 1 - ( (1/m) sum (1 - u_i)^p )^(1/p)
    """
    if u.numel() == 0:
        return torch.tensor(1.0, device=u.device)
    errors = torch.clamp(1.0 - u, 0.0, 1.0)
    mean_error = torch.mean(errors.pow(p))
    agg_error = (mean_error + eps).pow(1.0 / p)
    return torch.clamp(1.0 - agg_error, 0.0, 1.0)


def torch_pmean(u: torch.Tensor, p: float = 2.0, eps: float = 1e-7) -> torch.Tensor:
    """Existential quantifier aggregator for Exists (pMean).

    Formula: ( (1/m) sum u_i^p )^(1/p)
    """
    if u.numel() == 0:
        return torch.tensor(0.0, device=u.device)
    vals = torch.clamp(u, 0.0, 1.0)
    mean_val = torch.mean(vals.pow(p))
    return torch.clamp((mean_val + eps).pow(1.0 / p), 0.0, 1.0)
