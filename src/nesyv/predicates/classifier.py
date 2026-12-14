"""Global image classifier P(x,c) (Ticket A2-05 / Experiment E6a).

Evaluates P(x,c) for the 14 CheXpert concepts using DenseNet-121.
Init: densenet121-res224-chex (CheXpert-only weights).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import DenseNet121_Weights, densenet121

log = logging.getLogger("nesyv.predicates.classifier")

CHEXPERT_14_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]


class DenseNetClassifier(nn.Module):
    """DenseNet-121 multi-label chest X-ray classifier P(x,c)."""

    def __init__(
        self,
        num_classes: int = 14,
        weights_path: str | Path | None = None,
        temperatures: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.classes = CHEXPERT_14_CLASSES[:num_classes]

        weights = DenseNet121_Weights.DEFAULT
        densenet = densenet121(weights=weights)
        self.features = densenet.features
        self.classifier = nn.Linear(1024, num_classes)

        # Per-class temperature scaling parameters (default 1.0)
        if temperatures is not None:
            self.temperatures = nn.Parameter(temperatures, requires_grad=False)
        else:
            self.temperatures = nn.Parameter(torch.ones(num_classes), requires_grad=False)

        if weights_path and Path(weights_path).exists():
            log.info("Loading classifier weights from %s", weights_path)
            state = torch.load(weights_path, map_location="cpu")
            self.load_state_dict(state, strict=False)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw uncalibrated logits."""
        feats = self.features(x)
        pooled = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        logits = self.classifier(pooled)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute calibrated probabilities P(x,c) using per-class temperature scaling."""
        logits = self.forward_logits(x)
        # Scaled logits: z_c / T_c
        scaled_logits = logits / self.temperatures.unsqueeze(0).to(x.device)
        return torch.sigmoid(scaled_logits)

    def predict_probs_dict(self, x: torch.Tensor) -> dict[str, float]:
        """Predict calibrated probabilities for a single image tensor."""
        self.eval()
        with torch.no_grad():
            probs = self.forward(x)[0].cpu().tolist()
        return {c: float(probs[i]) for i, c in enumerate(self.classes)}
