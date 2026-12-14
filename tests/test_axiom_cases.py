"""Unit tests executing all logic cases from tests/axiom_cases.yaml (CLAUDE.md Rule C2)."""

from pathlib import Path

import pytest
import yaml

from nesyv.logic.axioms import evaluate_axioms
from nesyv.parse.radgraph_parser import ClinicalParser


@pytest.fixture(scope="module")
def logic_cases():
    cases_file = Path("tests/axiom_cases.yaml")
    assert cases_file.exists()
    with open(cases_file) as f:
        data = yaml.safe_load(f)
    return data.get("logic_cases", [])


@pytest.fixture(scope="module")
def parser():
    return ClinicalParser(use_radgraph_model=False)


def test_axiom_cases_loaded(logic_cases):
    assert len(logic_cases) >= 12


def test_all_logic_cases(logic_cases, parser):
    for case in logic_cases:
        cid = case["id"]
        report_text = case["report"]
        exp_violations = case.get("expected_violations", [])
        exp_flags = case.get("expected_flags", [])
        exp_no_evidence = case.get("expected_no_evidence", False)

        parsed = parser.parse_report(report_text, study_id=cid)
        res = evaluate_axioms(parsed)

        # Check violations
        observed_axioms = [v.axiom for v in res["violations"]]
        expected_axioms = [v["axiom"] for v in exp_violations]
        assert set(observed_axioms) == set(expected_axioms), (
            f"Case {cid} failed! Expected violations: {expected_axioms}, got: {observed_axioms}. "
            f"Report: '{report_text}'"
        )

        # Check must_not_violate if specified
        if "must_not_violate" in case:
            for mn in case["must_not_violate"]:
                mn_axiom = mn["axiom"]
                # Must not violate this axiom between sentence 0 and 1
                for v in res["violations"]:
                    if v.axiom == mn_axiom:
                        # Ensure sentence 0 is not causing A2 with sentence 1
                        norm_sent0 = [
                            e for e in parsed.entities if e.sent_idx == 0 and e.type == "normal"
                        ]
                        if norm_sent0:
                            assert "Pneumothorax" not in norm_sent0[0].normal_scope

        # Check expected flags
        if exp_flags:
            flag_types = [f["type"] for f in res["flags"]]
            for ef in exp_flags:
                assert ef["type"] in flag_types

        # Check no evidence
        if exp_no_evidence:
            assert res["no_evidence"] is True
            assert res["sat"] == 1.0
