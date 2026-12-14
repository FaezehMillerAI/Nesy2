"""Temperature scaling calibration and evaluation (Ticket A2-05 / Experiment E6a).

Implements:
- Multi-label temperature scaling on val_tune (fitting T_c > 0 per class)
- Expected Calibration Error (ECE) computation
- Per-class and macro-AUROC computation on val_tune and IU
- Reliability diagram data generation
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score

log = logging.getLogger("nesyv.predicates.calibrate")


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across binary predictions.

    Args:
        probs: Array of predicted probabilities in [0, 1]
        labels: Array of ground truth binary labels in {0, 1}
        n_bins: Number of confidence bins

    Returns:
        Scalar ECE value in [0, 1]
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    if total == 0:
        return 0.0

    for i in range(n_bins):
        b_min, b_max = bins[i], bins[i + 1]
        # Include right edge on last bin
        mask = (
            (probs >= b_min) & (probs <= b_max)
            if i == n_bins - 1
            else (probs >= b_min) & (probs < b_max)
        )
        if np.any(mask):
            bin_conf = np.mean(probs[mask])
            bin_acc = np.mean(labels[mask])
            bin_weight = np.sum(mask) / total
            ece += bin_weight * np.abs(bin_conf - bin_acc)

    return float(ece)


class TemperatureScaler:
    """Calibrates multi-label binary classifier using per-class temperature scaling."""

    def __init__(self, num_classes: int = 14) -> None:
        self.num_classes = num_classes
        self.temperatures: np.ndarray = np.ones(num_classes, dtype=np.float32)

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 50) -> np.ndarray:
        """Fit optimal temperature T_c > 0 per class on validation logits and labels.

        Args:
            logits: Array of shape (N, C) containing raw logits
            labels: Array of shape (N, C) containing binary ground-truth labels (0 or 1)

        Returns:
            Fitted temperatures array of shape (C,)
        """
        device = torch.device("cpu")
        fitted_temps = []

        for c in range(self.num_classes):
            c_logits = torch.tensor(logits[:, c], dtype=torch.float32, device=device)
            c_labels = torch.tensor(labels[:, c], dtype=torch.float32, device=device)

            # Skip classes with uniform labels
            if len(torch.unique(c_labels)) < 2:
                fitted_temps.append(1.0)
                continue

            # Parameter log_temp so T = exp(log_temp) > 0
            log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=device))
            optimizer = optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
            criterion = nn.BCEWithLogitsLoss()

            def eval_loss():
                optimizer.zero_grad()
                temp = torch.exp(log_temp)
                scaled = c_logits / temp
                loss = criterion(scaled, c_labels)
                loss.backward()
                return loss

            try:
                optimizer.step(eval_loss)
                t_val = float(torch.exp(log_temp).item())
                # Clip to reasonable range [0.1, 10.0]
                t_val = max(0.1, min(10.0, t_val))
            except Exception:
                t_val = 1.0

            fitted_temps.append(t_val)

        self.temperatures = np.array(fitted_temps, dtype=np.float32)
        log.info("Fitted per-class temperatures: %s", np.round(self.temperatures, 3))
        return self.temperatures

    def scale_probs(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperatures and return calibrated probabilities."""
        scaled_logits = logits / self.temperatures[np.newaxis, :]
        return 1.0 / (1.0 + np.exp(-scaled_logits))

    def evaluate(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        class_names: list[str] | None = None,
        out_path: Path | str | None = "results/E1/classifier_eval.json",
    ) -> dict[str, Any]:
        """Compute per-class AUROC, macro-AUROC, and ECE before and after calibration."""
        raw_probs = 1.0 / (1.0 + np.exp(-logits))
        cal_probs = self.scale_probs(logits)

        class_names = class_names or [f"Class_{i}" for i in range(self.num_classes)]

        results: dict[str, Any] = {"per_class": {}, "macro": {}}
        aurocs = []
        raw_eces = []
        cal_eces = []

        for c in range(self.num_classes):
            c_name = class_names[c]
            c_true = labels[:, c]
            c_raw = raw_probs[:, c]
            c_cal = cal_probs[:, c]

            if len(np.unique(c_true)) >= 2:
                try:
                    auc = float(roc_auc_score(c_true, c_cal))
                    aurocs.append(auc)
                except Exception:
                    auc = 0.5
            else:
                auc = 0.5

            raw_ece = compute_ece(c_raw, c_true)
            cal_ece = compute_ece(c_cal, c_true)
            raw_eces.append(raw_ece)
            cal_eces.append(cal_ece)

            results["per_class"][c_name] = {
                "auroc": round(auc, 4),
                "ece_raw": round(raw_ece, 4),
                "ece_calibrated": round(cal_ece, 4),
                "temperature": round(float(self.temperatures[c]), 4),
            }

        macro_auc = float(np.mean(aurocs)) if aurocs else 0.5
        macro_raw_ece = float(np.mean(raw_eces)) if raw_eces else 0.0
        macro_cal_ece = float(np.mean(cal_eces)) if cal_eces else 0.0

        results["macro"] = {
            "macro_auroc": round(macro_auc, 4),
            "macro_ece_raw": round(macro_raw_ece, 4),
            "macro_ece_calibrated": round(macro_cal_ece, 4),
        }

        if out_path:
            out_p = Path(out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            log.info(
                "Saved classifier evaluation to %s: macro AUROC = %.3f, ECE = %.4f",
                out_p,
                macro_auc,
                macro_cal_ece,
            )

        return results
