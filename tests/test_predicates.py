"""Unit tests for image predicates and calibration (Ticket A2-05 and A2-06)."""

import numpy as np
import torch

from nesyv.predicates.calibrate import TemperatureScaler, compute_ece
from nesyv.predicates.classifier import DenseNetClassifier
from nesyv.predicates.laterality_biovilt import LateralityPredicate


def test_densenet_classifier_forward() -> None:
    model = DenseNetClassifier(num_classes=14)
    dummy_x = torch.randn(2, 3, 224, 224)
    logits = model.forward_logits(dummy_x)
    assert logits.shape == (2, 14)

    probs = model(dummy_x)
    assert probs.shape == (2, 14)
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)


def test_temperature_scaler_and_ece() -> None:
    scaler = TemperatureScaler(num_classes=2)
    # Synthetic logits and labels
    np.random.seed(0)
    logits = np.random.randn(100, 2).astype(np.float32)
    labels = (logits > 0).astype(np.int32)

    ece_before = compute_ece(1.0 / (1.0 + np.exp(-logits[:, 0])), labels[:, 0])
    assert 0.0 <= ece_before <= 1.0

    temps = scaler.fit(logits, labels)
    assert len(temps) == 2
    assert np.all(temps > 0)

    eval_dict = scaler.evaluate(logits, labels)
    assert "macro" in eval_dict
    assert "macro_ece_calibrated" in eval_dict["macro"]


def test_laterality_predicate() -> None:
    lat = LateralityPredicate(kappa=1.0)

    # 1. Orientation test: patient-left lung is on image-right (center_x >= 0.45)
    left_lung_box = (0.55, 0.2, 0.85, 0.7)
    dummy_map = np.ones((10, 10))
    assert lat.verify_orientation(dummy_map, left_lung_box) is True

    # 2. Laterality mass calculation
    # Pure left-sided finding (activation on image-right columns x in [5, 10))
    spatial_left = np.zeros((10, 10))
    spatial_left[:, 5:] = 1.0
    m_L, m_R = lat.compute_laterality_mass(spatial_left)
    assert m_L > 0.95
    assert m_R < 0.05

    # Check q values
    assert lat.compute_q(m_L, m_R, "L") > 0.9
    assert lat.compute_q(m_L, m_R, "R") < 0.1
    assert lat.compute_q(m_L, m_R, "U") == 1.0

    # Symmetric bilateral finding
    spatial_bilateral = np.ones((10, 10))
    m_L_b, m_R_b = lat.compute_laterality_mass(spatial_bilateral)
    assert lat.compute_q(m_L_b, m_R_b, "B") == 1.0

    # Joint probability: P(x,c,s) = P(x,c) * q(x,c,s)^kappa
    p_joint = lat.compute_joint_prob(p_c=0.8, q_side=0.9)
    assert round(p_joint, 3) == 0.720


def test_region_head_forward() -> None:
    from nesyv.predicates.region_head import RegionHead

    head = RegionHead(in_channels=64, num_classes=14, roi_size=(7, 7))
    dummy_feat = torch.randn(2, 64, 14, 14)
    # rois: 3 boxes in normalized coordinates
    rois = torch.tensor(
        [
            [0.1, 0.1, 0.5, 0.5],
            [0.5, 0.2, 0.9, 0.8],
            [0.3, 0.3, 0.7, 0.7],
        ]
    )
    probs = head(dummy_feat, rois)
    assert probs.shape == (3, 14)
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)


def test_anatomy_detector() -> None:
    from nesyv.predicates.detector import AnatomyDetector

    det = AnatomyDetector()
    assert len(det.regions) == 29
    assert "left_lung" in det.regions
    assert "right_lung" in det.regions

    dummy_img = torch.zeros(1, 3, 224, 224)
    boxes = det.predict_boxes(dummy_img)
    assert len(boxes) == 29

    # Check orientation invariant: patient left is image right (x > 0.5)
    left_x1, _, left_x2, _ = boxes["left_lung"]
    right_x1, _, right_x2, _ = boxes["right_lung"]
    assert left_x1 > right_x1
    assert (left_x1 + left_x2) / 2 > 0.5
    assert (right_x1 + right_x2) / 2 < 0.5

    rois_t, names = det.get_rois_tensor(boxes)
    assert rois_t.shape == (29, 5)
    assert len(names) == 29
