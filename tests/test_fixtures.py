"""Unit tests for synthetic fixtures (P0-04)."""

from __future__ import annotations

import torch

from nesyv.data.fixtures import (
    generate_synthetic_image,
    load_axiom_cases,
    load_synthetic_dataset,
    load_synthetic_reports,
)


def test_synthetic_reports_count():
    reports = load_synthetic_reports()
    assert len(reports) == 30
    for r in reports:
        assert "study_id" in r
        assert "case_id" in r
        assert "report" in r
        assert "reference" in r


def test_axiom_cases_coverage():
    reports = load_synthetic_reports()
    cases = load_axiom_cases()

    logic_case_ids = {c["id"] for c in cases.get("logic_cases", [])}
    decision_case_ids = {c["id"] for c in cases.get("decision_cases", [])}
    all_case_ids = logic_case_ids | decision_case_ids

    fixture_case_ids = {r["case_id"] for r in reports}

    # Verify every case in axiom_cases.yaml is present in the synthetic fixture
    for cid in all_case_ids:
        assert cid in fixture_case_ids, f"Axiom case {cid} missing from synthetic_reports.json"


def test_synthetic_image_generation():
    img1 = generate_synthetic_image("syn_001")
    img2 = generate_synthetic_image("syn_001")
    img3 = generate_synthetic_image("syn_002")

    assert isinstance(img1, torch.Tensor)
    assert img1.shape == (3, 224, 224)
    assert torch.equal(img1, img2)  # Deterministic for same study_id
    assert not torch.equal(img1, img3)  # Different for different study_id


def test_synthetic_dataset_loader():
    ds = load_synthetic_dataset(n=10)
    assert len(ds) == 10
    assert "image" in ds[0]
    assert isinstance(ds[0]["image"], torch.Tensor)
