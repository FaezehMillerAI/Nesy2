"""Unit tests for data preparation pipelines and split protocols (Ticket A1-01 to A1-03)."""

import json
from pathlib import Path

import pytest

from nesyv.data.prep_imagenome import prepare_imagenome
from nesyv.data.prep_iu import R2GEN_EXPECTED_COUNTS, prepare_iu
from nesyv.data.prep_mimic import parse_report_sections, prepare_mimic
from nesyv.data.splits import assert_patient_disjoint, assign_val_split, compute_t_m_star


def test_parse_report_sections() -> None:
    text = (
        "INDICATION: Shortness of breath.\n"
        "FINDINGS: The lungs are clear bilaterally. Heart size is normal.\n"
        "IMPRESSION: No acute cardiopulmonary disease."
    )
    sections = parse_report_sections(text)
    assert "clear bilaterally" in sections["findings"]
    assert "No acute" in sections["impression"]
    assert "Shortness of breath" in sections["indication"]


def test_assign_val_split_deterministic() -> None:
    s1 = assign_val_split("p10001", seed=0)
    s2 = assign_val_split("p10001", seed=0)
    assert s1 == s2
    assert s1 in ("val_tune", "val_cal")


def test_assert_patient_disjoint() -> None:
    clean_splits = {
        "train": {"p1", "p2"},
        "val_tune": {"p3"},
        "val_cal": {"p4"},
        "test": {"p5"},
    }
    assert_patient_disjoint(clean_splits)

    leaky_splits = {
        "train": {"p1", "p2"},
        "val_tune": {"p2", "p3"},
    }
    with pytest.raises(AssertionError, match="Patient leakage detected"):
        assert_patient_disjoint(leaky_splits)


def test_compute_t_m_star() -> None:
    t_m = ["s1", "s2", "s3", "s4", "s5"]
    gen_studies = {
        "G1": ["s1", "s2", "s3", "s10"],
        "G2": ["s2", "s3", "s4", "s20"],
    }
    common = compute_t_m_star(t_m, gen_studies)
    assert common == ["s2", "s3"]


def test_prep_mimic_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "mimic"
    stats_out = tmp_path / "split_stats.json"

    stats = prepare_mimic(
        output_dir=out_dir,
        use_fixtures=True,
        stats_out=stats_out,
    )
    assert stats["patient_disjoint"] is True
    assert stats["counts"]["train"] > 0
    assert stats["counts"]["val_tune"] > 0
    assert stats["counts"]["val_cal"] > 0
    assert stats["counts"]["test"] > 0

    # Verify JSONL lines match schema
    val_file = out_dir / "val_tune.jsonl"
    assert val_file.exists()
    with open(val_file) as f:
        line = f.readline()
        item = json.loads(line)
        assert "study_id" in item
        assert "subject_id" in item
        assert item["dataset"] == "mimic"
        assert item["split"] == "val_tune"


def test_prep_iu_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "iu"
    stats_out = tmp_path / "split_stats.json"

    stats = prepare_iu(
        output_dir=out_dir,
        use_fixtures=True,
        stats_out=stats_out,
    )
    assert stats["actual_counts"] == R2GEN_EXPECTED_COUNTS
    assert stats["patient_disjoint"] is True

    test_file = out_dir / "test.jsonl"
    assert test_file.exists()
    with open(test_file) as f:
        item = json.loads(f.readline())
        assert item["dataset"] == "iu_xray"
        assert item["split"] == "test"


def test_prep_imagenome_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "imagenome"
    stats_out = tmp_path / "split_stats.json"

    stats = prepare_imagenome(
        output_dir=out_dir,
        use_fixtures=True,
        stats_out=stats_out,
    )
    assert stats["official_mimic_reassigned"] is True
    assert stats["n_anatomies"] == 29
    assert (out_dir / "anatomy_boxes.jsonl").exists()
    assert (out_dir / "scene_graphs.jsonl").exists()
    assert (out_dir / "gold_subset.jsonl").exists()
