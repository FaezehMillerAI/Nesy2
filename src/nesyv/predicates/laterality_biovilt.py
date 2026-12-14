"""Laterality predicate q(x, c, side) (Ticket A2-06 / Experiment E6b).

Uses phrase grounding to partition attention mass between patient-left and patient-right hemithoraces.
Orientation rule:
- Standard frontal chest X-ray: patient-left appears on image-right (x in [W/2, W)).
- Patient-right appears on image-left (x in [0, W/2)).
- q(L) = m_L / (m_L + m_R)
- q(R) = 1 - q(L)
- q(B) = 1 - |m_L - m_R| / (m_L + m_R)
- q(U) = 1.0
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("nesyv.predicates.laterality")


class LateralityPredicate:
    """Computes laterality share q(x, c, side) from spatial attention/grounding maps."""

    def __init__(self, kappa: float = 1.0) -> None:
        self.kappa = kappa

    @staticmethod
    def verify_orientation(
        heat_map: np.ndarray,
        left_lung_box: tuple[float, float, float, float],
    ) -> bool:
        """Verify that patient-left lung box corresponds to image-right (x > 0.5).

        Args:
            heat_map: 2D array of spatial grounding activations
            left_lung_box: Normalized coordinates [x1, y1, x2, y2]

        Returns:
            True if patient-left corresponds to image-right.
        """
        x1, y1, x2, y2 = left_lung_box
        box_center_x = (x1 + x2) / 2.0
        # In radiological orientation, patient left lung is on the viewer's right (> 0.5)
        is_anatomical_left = box_center_x >= 0.45
        log.info(
            "Orientation check: patient-left lung center_x = %.3f (is_image_right=%s)",
            box_center_x,
            is_anatomical_left,
        )
        return is_anatomical_left

    def compute_laterality_mass(self, spatial_map: np.ndarray) -> tuple[float, float]:
        """Compute mass in patient-left (image-right) vs patient-right (image-left).

        Args:
            spatial_map: 2D array of shape (H, W) of positive grounding activations

        Returns:
            Tuple of (m_L, m_R)
        """
        h, w = spatial_map.shape
        mid_x = w // 2

        # Patient-right is image-left [0 : mid_x]
        m_R = float(np.sum(spatial_map[:, :mid_x]))
        # Patient-left is image-right [mid_x : w]
        m_L = float(np.sum(spatial_map[:, mid_x:]))

        eps = 1e-8
        total = m_L + m_R + eps
        return m_L / total, m_R / total

    def compute_q(self, m_L: float, m_R: float, side: str) -> float:
        """Compute q(x, c, side) given normalized hemithorax masses.

        Args:
            m_L: Normalized patient-left mass (image-right)
            m_R: Normalized patient-right mass (image-left)
            side: Target side in {"L", "R", "B", "U"}

        Returns:
            Scalar probability share q in [0, 1]
        """
        side = side.upper()
        if side == "U":
            return 1.0
        total = m_L + m_R + 1e-8
        if side == "L":
            return float(m_L / total)
        if side == "R":
            return float(m_R / total)
        if side == "B":
            # Bilateral: penalized if mass is heavily asymmetric
            diff = abs(m_L - m_R) / total
            return float(max(0.0, 1.0 - diff))
        return 1.0

    def compute_joint_prob(self, p_c: float, q_side: float) -> float:
        """Compute P(x, c, s) = P(x, c) * q(x, c, s)^kappa."""
        if self.kappa == 0.0:
            return p_c
        return float(p_c * (q_side**self.kappa))
