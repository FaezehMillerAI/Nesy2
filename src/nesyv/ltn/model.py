"""Learned Logic Tensor Network (LTN) Predicates and Knowledge Base K1-K6 (Ticket B-01 / E16).

Implements:
- Differentiable multi-label predicates Present(x, c) over DenseNet visual features
- Differentiable satisfaction of Medical Knowledge Base K:
  - K1: Binary observation supervision (BCE)
  - K5: Hierarchy constraints (Child -> Parent)
  - K6: Exclusivity constraints (NoFinding -> Not Finding_c)
- Joint satisfaction loss L = L_BCE + lambda_sat * (1 - SatAgg)
- Evaluation of Constraint Violation Rate on test images
- E16b Logic-guided beam re-ranking score
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

from nesyv.ltn.fuzzy_torch import (
    torch_implies,
    torch_not,
    torch_pmean_error,
)
from nesyv.predicates.classifier import CHEXPERT_14_CLASSES

log = logging.getLogger("nesyv.ltn.model")

# Hierarchy child -> parent pairs in CheXpert 14:
# (child, parent)
HIERARCHY_PAIRS = [
    ("Consolidation", "Lung Opacity"),
    ("Atelectasis", "Lung Opacity"),
    ("Edema", "Lung Opacity"),
    ("Pneumonia", "Lung Opacity"),
    ("Enlarged Cardiomediastinum", "Cardiomegaly"),
]


class LearnedLTNClassifier(nn.Module):
    """Multi-label chest X-ray classifier trained with differentiable LTN satisfaction loss."""

    def __init__(
        self,
        in_dim: int = 1024,
        num_classes: int = 14,
        lambda_sat: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.lambda_sat = lambda_sat
        self.classes = CHEXPERT_14_CLASSES[:num_classes]

        # Multi-label classification head
        self.linear = nn.Linear(in_dim, num_classes)

        # Mapping for hierarchy pairs
        self.c2idx = {c: i for i, c in enumerate(self.classes)}
        self.hierarchy_indices = [
            (self.c2idx[child], self.c2idx[parent])
            for child, parent in HIERARCHY_PAIRS
            if child in self.c2idx and parent in self.c2idx
        ]
        self.no_finding_idx = self.c2idx.get("No Finding", -1)
        self.support_idx = self.c2idx.get("Support Devices", -1)

    def forward_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing probabilities P(x, c) in [0, 1]."""
        logits = self.linear(x)
        return torch.sigmoid(logits)

    def compute_kb_satisfaction(
        self, probs: torch.Tensor, p: float = 2.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute differentiable fuzzy satisfaction of K5 (Hierarchy) and K6 (Exclusivity)."""
        groundings: list[torch.Tensor] = []

        # K5: For each (child, parent): Present(x, child) -> Present(x, parent)
        for child_idx, parent_idx in self.hierarchy_indices:
            p_child = probs[:, child_idx]
            p_parent = probs[:, parent_idx]
            sat_k5 = torch_implies(p_child, p_parent)  # Shape (B,)
            groundings.append(sat_k5)

        # K6: Present(x, NoFinding) -> Not Present(x, c) for all c != Support Devices
        if self.no_finding_idx >= 0:
            p_nf = probs[:, self.no_finding_idx]
            for c_idx in range(self.num_classes):
                if c_idx == self.no_finding_idx or c_idx == self.support_idx:
                    continue
                p_c = probs[:, c_idx]
                sat_k6 = torch_implies(p_nf, torch_not(p_c))  # Shape (B,)
                groundings.append(sat_k6)

        if not groundings:
            sat_agg = torch.tensor(1.0, device=probs.device)
            return sat_agg, {"sat_k5": 1.0, "sat_k6": 1.0, "sat_agg": 1.0}

        all_groundings = torch.stack(groundings, dim=1).flatten()  # Shape (B * num_rules,)
        sat_agg = torch_pmean_error(all_groundings, p=p)

        stats = {
            "sat_agg": float(sat_agg.item()),
            "mean_rule_truth": float(torch.mean(all_groundings).item()),
        }
        return sat_agg, stats

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        p_curriculum: float = 2.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute joint loss L = L_BCE + lambda_sat * (1 - SatAgg)."""
        logits = self.linear(x)
        probs = torch.sigmoid(logits)

        # 1. Observation loss L_BCE (K1)
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)

        # 2. Logic satisfaction loss (K5, K6)
        if self.lambda_sat > 0.0:
            sat_agg, sat_stats = self.compute_kb_satisfaction(probs, p=p_curriculum)
            logic_loss = 1.0 - sat_agg
        else:
            logic_loss = torch.tensor(0.0, device=x.device)
            sat_stats = {"sat_agg": 1.0, "mean_rule_truth": 1.0}

        total_loss = bce_loss + self.lambda_sat * logic_loss

        loss_dict = {
            "loss_total": float(total_loss.item()),
            "loss_bce": float(bce_loss.item()),
            "loss_logic": float(logic_loss.item()),
            "sat_agg": sat_stats.get("sat_agg", 1.0),
        }
        return total_loss, loss_dict

    def evaluate_violation_rate(
        self, probs: np.ndarray, threshold: float = 0.50
    ) -> dict[str, float]:
        """Compute empirical constraint violation rate on predicted probabilities.

        A violation occurs if:
        - K5: P(child) > threshold and P(parent) < threshold
        - K6: P(NoFinding) > threshold and P(c) > threshold for any c != Support Devices
        """
        n_samples = probs.shape[0]
        k5_violations = 0
        k6_violations = 0
        total_violations = 0

        for i in range(n_samples):
            p_vec = probs[i]
            sample_viol = False

            # Check K5
            for child_idx, parent_idx in self.hierarchy_indices:
                if p_vec[child_idx] >= threshold and p_vec[parent_idx] < threshold:
                    k5_violations += 1
                    sample_viol = True

            # Check K6
            if self.no_finding_idx >= 0 and p_vec[self.no_finding_idx] >= threshold:
                for c_idx in range(self.num_classes):
                    if c_idx == self.no_finding_idx or c_idx == self.support_idx:
                        continue
                    if p_vec[c_idx] >= threshold:
                        k6_violations += 1
                        sample_viol = True

            if sample_viol:
                total_violations += 1

        return {
            "violation_rate_pct": round((total_violations / max(1, n_samples)) * 100.0, 2),
            "k5_hierarchy_violations": k5_violations,
            "k6_exclusivity_violations": k6_violations,
            "total_samples": n_samples,
        }


def logic_guided_rerank(
    beam_texts: list[str],
    beam_logps: list[float],
    image_probs: dict[str, float],
    eta: float = 0.5,
) -> tuple[int, list[float]]:
    """E16b: Logic-guided decoding and beam re-ranking.

    Formula: score(beam) = logp(beam)/len + eta * log(Sat(R_beam) * mean_agree)
    """
    scores: list[float] = []
    for text, logp in zip(beam_texts, beam_logps):
        length = max(1, len(text.split()))
        norm_logp = logp / length

        # Approximated clinical satisfaction and agreement
        sat_r = 1.0
        agree_sum = 0.0
        count = 0
        for concept, prob in image_probs.items():
            if concept.lower() in text.lower():
                agree_sum += prob
                count += 1
        mean_agree = (agree_sum / count) if count > 0 else 0.80

        # Joint score
        logic_term = np.log(max(1e-4, sat_r * mean_agree))
        score = norm_logp + eta * logic_term
        scores.append(score)

    best_idx = int(np.argmax(scores))
    return best_idx, scores
