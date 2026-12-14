"""Unit tests for E0 audit logic (P0-06)."""

from __future__ import annotations

from nesyv.eval.audit import (
    audit_cell_by_cell,
    audit_header_inflation_hypothesis,
    audit_iu_radgraph_anomaly,
    load_reported_tables,
    run_e0_audit,
)


def test_load_reported_tables():
    t1, t2 = load_reported_tables()
    assert len(t1) >= 8
    assert len(t2) >= 14
    assert "Vision-T5 Raw" in t1["system"].values


def test_header_inflation_audit():
    res = audit_header_inflation_hypothesis()
    assert res["hypothesis_confirmed"] is True
    assert res["mean_delta_rouge_l"] > 0.0


def test_iu_radgraph_audit():
    res = audit_iu_radgraph_anomaly()
    assert res["iu_raw_radgraph"] == 4.4
    assert res["iu_nesy_gen_radgraph"] == 49.0
    assert len(res["causes"]) >= 3


def test_audit_cell_by_cell():
    t1, t2 = load_reported_tables()
    records = audit_cell_by_cell(t1, t2)
    assert len(records) >= 8
    no_rev = [r for r in records if r["system"] == "(b) No-Revision" and r["dataset"] == "IU-Xray"]
    assert len(no_rev) == 1
    assert "Formatting artifact" in no_rev[0]["status"]


def test_run_e0_audit():
    summary = run_e0_audit()
    assert "header_audit" in summary
    assert "radgraph_audit" in summary
    assert "cell_audits" in summary
