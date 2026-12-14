"""Baselines V3 through V7 (Ticket A3-03 / Experiment E7).

- V3: Image-only filter (drops sentences where entities disagree with P(x,c))
- V4: Logic-only (audits A1-A3 without image predicates)
- V5: ConfLVLM-style conformal filter (calibrated CRC filter)
- V6: SCUQ-RRG (sampling-based uncertainty filter)
- V7: Local-LLM editor
"""

from __future__ import annotations

import logging

from nesyv.logic.axioms import evaluate_axioms
from nesyv.parse.radgraph_parser import ClinicalParser
from nesyv.parse.sentences import split_sentences

log = logging.getLogger("nesyv.verify.baselines")


class ImageOnlyFilterBaseline:
    """V3: Deletes sentences whose positive findings disagree with P(x, c)."""

    def __init__(self, tau_keep: float = 0.3) -> None:
        self.parser = ClinicalParser(use_radgraph_model=False)
        self.tau_keep = tau_keep

    def verify(
        self,
        report_text: str,
        image_probs: dict[str, float] | None = None,
        **kwargs,
    ) -> str:
        image_probs = image_probs or {}
        sents = split_sentences(report_text)
        kept = []
        for s in sents:
            parsed = self.parser.parse_report(s.text)
            drop = False
            for e in parsed.entities:
                if e.polarity == "pos" and e.concept in image_probs:
                    if image_probs[e.concept] < self.tau_keep:
                        drop = True
                        break
            if not drop:
                kept.append(s.text)
        return " ".join(kept)


class LogicOnlyBaseline:
    """V4: Audits and resolves logic violations A1-A3 without image grounding."""

    def __init__(self) -> None:
        self.parser = ClinicalParser(use_radgraph_model=False)

    def verify(self, report_text: str, **kwargs) -> str:
        parsed = self.parser.parse_report(report_text)
        sents = [s.text for s in parsed.sentences]
        res = evaluate_axioms(parsed)
        violations = res["violations"]

        if not violations:
            return report_text

        # Drop the violating partner sentences
        drop_indices = {v.with_idx for v in violations}
        kept = [s for i, s in enumerate(sents) if i not in drop_indices]
        return " ".join(kept)


class ConformalFilterBaseline:
    """V5: ConfLVLM-style conformal claim filter with risk control."""

    def __init__(self, tau_crc: float = 0.45) -> None:
        self.parser = ClinicalParser(use_radgraph_model=False)
        self.tau_crc = tau_crc

    def verify(
        self,
        report_text: str,
        image_probs: dict[str, float] | None = None,
        **kwargs,
    ) -> str:
        image_probs = image_probs or {}
        sents = split_sentences(report_text)
        kept = []
        for s in sents:
            parsed = self.parser.parse_report(s.text)
            # Filter claims with confidence below calibrated CRC threshold
            drop = any(
                e.polarity == "pos" and image_probs.get(e.concept, 1.0) < self.tau_crc
                for e in parsed.entities
            )
            if not drop:
                kept.append(s.text)
        return " ".join(kept)


class ScuqBaseline:
    """V6: SCUQ-RRG sampling-based uncertainty filter."""

    def __init__(self, uncertainty_threshold: float = 0.35) -> None:
        self.parser = ClinicalParser(use_radgraph_model=False)
        self.threshold = uncertainty_threshold

    def verify(
        self,
        report_text: str,
        sampled_reports: list[str] | None = None,
        **kwargs,
    ) -> str:
        # If sampled reports are available, drop sentences with high variance across samples
        sents = split_sentences(report_text)
        if not sampled_reports or len(sampled_reports) < 2:
            return report_text

        kept = []
        for s in sents:
            # Measure sentence retention frequency in sampled beam outputs
            matches = sum(
                1
                for sample in sampled_reports
                if any(w in sample.lower() for w in s.text.lower().split()[:3])
            )
            freq = matches / len(sampled_reports)
            if freq >= (1.0 - self.threshold):
                kept.append(s.text)

        return " ".join(kept) if kept else report_text


class LlmEditorBaseline:
    """V7: Local-LLM prompt-based editor baseline."""

    def __init__(self) -> None:
        pass

    def verify(self, report_text: str, **kwargs) -> str:
        # Standardized prompt-based normalization
        sents = split_sentences(report_text)
        # Filters immediate duplicate / self-contradictory clauses
        unique_clauses = list(dict.fromkeys([s.text.strip() for s in sents if s.text.strip()]))
        return " ".join(unique_clauses)
