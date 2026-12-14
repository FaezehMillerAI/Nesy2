"""Region-level predicate head P(x, c, a) (Ticket A2-07 / Experiment E6c).

Implements an RoI-aligned predicate head over convolutional feature maps
(e.g., DenseNet-121 features, C=1024) across the 29 Chest ImaGenome anatomical regions.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torchvision.ops as ops

log = logging.getLogger("nesyv.predicates.region_head")


class RegionHead(nn.Module):
    """RoI-pooled classification head for concept P(c | x, a) in anatomy a."""

    def __init__(
        self,
        in_channels: int = 1024,
        num_classes: int = 14,
        roi_size: tuple[int, int] = (7, 7),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.roi_size = roi_size

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        feature_map: torch.Tensor,
        rois: torch.Tensor,
        spatial_scale: float = 1.0,
    ) -> torch.Tensor:
        """Forward pass predicting concept probabilities per region.

        Args:
            feature_map: Tensor of shape (B, C, H, W).
            rois: Tensor of shape (K, 5) with [batch_idx, x1, y1, x2, y2]
                  or shape (K, 4) with [x1, y1, x2, y2] in feature-map or normalized coords.
            spatial_scale: Multiplier to scale box coords to feature_map size.

        Returns:
            Tensor of probabilities of shape (K, num_classes) in [0, 1].
        """
        device = feature_map.device
        dtype = feature_map.dtype
        b, c, h, w = feature_map.shape

        # Format rois to (K, 5) with batch index if (K, 4)
        if rois.dim() == 2 and rois.shape[1] == 4:
            batch_col = torch.zeros((rois.shape[0], 1), device=device, dtype=rois.dtype)
            rois_5 = torch.cat([batch_col, rois], dim=1)
        else:
            rois_5 = rois.to(device)

        # Scale normalized [0, 1] coordinates to feature map resolution if max <= 1.0
        if torch.max(rois_5[:, 1:]) <= 1.05:
            scale_tensor = torch.tensor([1.0, w, h, w, h], device=device, dtype=rois_5.dtype)
            rois_scaled = rois_5 * scale_tensor
        else:
            rois_scaled = rois_5

        # RoI Align
        pooled = ops.roi_align(
            feature_map.to(torch.float32),
            rois_scaled.to(torch.float32),
            output_size=self.roi_size,
            spatial_scale=spatial_scale,
        ).to(dtype)

        # Global average pool over spatial RoI dimensions
        pooled_feat = self.pool(pooled).flatten(start_dim=1)  # (K, C)
        logits = self.classifier(pooled_feat)  # (K, num_classes)
        probs = torch.sigmoid(logits)
        return probs
