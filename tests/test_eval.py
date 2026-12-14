"""Unit tests for evaluation harness and metrics (P0-05)."""

from __future__ import annotations

import tempfile

import pytest

from nesyv.data.fixtures import load_synthetic_reports
from nesyv.eval.claims import Claim, evaluate_claims
from nesyv.eval.evaluator import Evaluator
from nesyv.eval.normalize import norm_v1


def test_normalize_v1_headers():
    text = "FINDINGS:\nLungs are clear.\nIMPRESSION:\nNo acute disease."
    clean = norm_v1(text)
    assert "FINDINGS" not in clean
    assert "IMPRESSION" not in clean
    assert "Lungs are clear. No acute disease." in clean


def test_normalize_v1_placeholders():
    text = "Exam date: ___ on patient [ ___ ]."
    clean = norm_v1(text)
    assert "___" not in clean


def test_normalize_v1_empty():
    assert norm_v1(None) == ""
    assert norm_v1("   \n\t  ") == ""


def test_claim_side_overlap():
    c_left = Claim(concept="Pleural Effusion", polarity="pos", side="L")
    c_right = Claim(concept="Pleural Effusion", polarity="pos", side="R")
    c_bilateral = Claim(concept="Pleural Effusion", polarity="pos", side="B")
    c_unspecified = Claim(concept="Pleural Effusion", polarity="pos", side="U")

    assert not c_left.overlaps_side("R")
    assert not c_right.overlaps_side("L")
    assert c_left.overlaps_side("L")
    assert c_bilateral.overlaps_side("L")
    assert c_bilateral.overlaps_side("R")
    assert c_unspecified.overlaps_side("L")
    assert c_unspecified.overlaps_side("R")


def test_claim_evaluation_correct():
    hyp_claims = [Claim(concept="Pneumothorax", polarity="pos", side="R")]
    ref_claims = [Claim(concept="Pneumothorax", polarity="pos", side="R")]
    res = evaluate_claims(hyp_claims, ref_claims)
    assert res["fcr"] == 0.0
    assert res["claim_recall"] == 1.0
    assert res["num_correct"] == 1


def test_claim_evaluation_laterality_error():
    hyp_claims = [Claim(concept="Pleural Effusion", polarity="pos", side="L")]
    ref_claims = [Claim(concept="Pleural Effusion", polarity="pos", side="R")]
    res = evaluate_claims(hyp_claims, ref_claims)
    # Different side -> incorrect -> FCR = 1.0
    assert res["fcr"] == 1.0
    assert res["claim_recall"] == 0.0


def test_claim_evaluation_hallucination():
    hyp_claims = [Claim(concept="Consolidation", polarity="pos", side="U")]
    ref_claims = [Claim(concept="Pneumothorax", polarity="pos", side="U")]
    res = evaluate_claims(hyp_claims, ref_claims)
    # Positive finding not in ref -> hallucination -> incorrect
    assert res["fcr"] == 1.0


def test_claim_evaluation_neutral():
    hyp_claims = [Claim(concept="Consolidation", polarity="neg", side="U")]
    ref_claims = [Claim(concept="Pneumothorax", polarity="pos", side="U")]
    res = evaluate_claims(hyp_claims, ref_claims)
    # Negative finding not in ref -> neutral -> FCR = 0.0
    assert res["fcr"] == 0.0


def test_evaluator_synthetic_pairs():
    reports = load_synthetic_reports()
    hyps = {r["study_id"]: r["report"] for r in reports[:10]}
    refs = {r["study_id"]: r["reference"] for r in reports[:10]}

    with tempfile.TemporaryDirectory() as tmp_cache:
        ev = Evaluator(metrics=["bleu_1", "bleu_4", "rouge_l", "claim"], cache_dir=tmp_cache)
        res = ev.run(hyps, refs)

        assert "bleu_1" in res.corpus
        assert "rouge_l" in res.corpus
        assert "fcr" in res.corpus
        assert len(res.per_sample) == 10
        assert res.meta["norm"] == "norm_v1"

        # Verify caching works by running second time
        res2 = ev.run(hyps, refs)
        assert res2.corpus["rouge_l"] == pytest.approx(res.corpus["rouge_l"])


def test_evaluator_empty_hypothesis():
    hyps = {"s1": ""}
    refs = {"s1": "Normal chest radiograph."}
    ev = Evaluator(metrics=["bleu_1", "rouge_l", "claim"], cache_dir=None, use_radeval=False)
    res = ev.run(hyps, refs)
    assert res.per_sample.loc["s1", "bleu_1"] == 0.0
    assert res.per_sample.loc["s1", "rouge_l"] == 0.0
    assert res.meta["empty_hypotheses"] == 1
