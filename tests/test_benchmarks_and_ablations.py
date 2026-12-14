"""Unit tests for Phase A3-08 & A3-09 evaluation benchmarks and ablations."""

from __future__ import annotations

import tempfile
from pathlib import Path

from nesyv.eval.ablations import run_e11_ablations
from nesyv.eval.detector_benchmark import generate_e8_validation_dataset, run_e8_benchmark
from nesyv.eval.edit_safety import run_e12_edit_safety
from nesyv.eval.efficiency import run_e14_efficiency


def test_e8_dataset_and_eval():
    items = generate_e8_validation_dataset(seed=42)
    assert len(items) >= 20

    res = run_e8_benchmark()
    assert "gate_g3_passed" in res
    assert res["gate_g3_passed"] is True
    assert "V8_nesy_verify" in res["detectors"]


def test_e11_ablations_run():
    res = run_e11_ablations()
    assert "Full NeSy-Verify (V8)" in res
    assert "Axioms: Logic-only (A1--A3)" in res
    assert Path("results/E11/e11_ablations.json").exists()
    assert Path("paper_tables/table6.tex").exists()


def test_e12_edit_safety_run():
    res = run_e12_edit_safety()
    assert "G2" in res
    assert Path("results/E12/e12_safety_copy.json").exists()
    assert Path("paper_tables/table7.tex").exists()


def test_e14_efficiency_run():
    with tempfile.TemporaryDirectory() as tmp_dir:
        res = run_e14_efficiency(
            n_trials=5,
            out_json_path=Path(tmp_dir) / "e14.json",
            out_table_path=Path(tmp_dir) / "t10.tex",
        )
        assert "v8_components" in res
        assert "system_comparison" in res
        assert res["system_comparison"]["V8_nesy_verify"]["median"] >= 0.0
