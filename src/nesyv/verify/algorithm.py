"""Algorithm 1: Sentence Decision and Iterative Revision (docs/03 §6).

Implements:
- Sentence-level image agreement calculation
- Detection of logic violations (A1-A3) and perceptual contradictions (A4)
- Lowest-agreement prioritization
- Tie resolution guard (delta_tie)
- Critical findings protection guard (tau_low)
- Multi-candidate search with J(k) scoring
- Abstention thresholding (tau_abstain)
- Ordered report output with complete trace logging
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any

from nesyv.data.schemas import EntityItem, ParsedReportItem, SentenceItem
from nesyv.logic.axioms import evaluate_axioms
from nesyv.parse.radgraph_parser import ClinicalParser
from nesyv.verify.candidates import CandidateGenerator
from nesyv.verify.scoring import score_candidate

log = logging.getLogger("nesyv.verify.algorithm")


@dataclass
class TraceEvent:
    sent_idx: int
    original_text: str
    action: str  # "keep" | "edit" | "abstain" | "flag"
    replacement_text: str = ""
    reason: str = ""
    agreement: float = 1.0
    j_score: float = 1.0
    critical: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    study_id: str
    original_report: str
    revised_report: str
    edited: bool
    abstained: bool
    withheld_sentences: list[str]
    flagged_sentences: list[str]
    trace: list[TraceEvent]
    metrics: dict[str, Any] = field(default_factory=dict)


class Verifier:
    """Algorithm 1: Neuro-Symbolic Verifier (V8 NeSy-Verify)."""

    def __init__(
        self,
        parser: ClinicalParser | None = None,
        candidate_gen: CandidateGenerator | None = None,
        tau_logic: float = 0.5,
        tau_keep: float = 0.3,
        tau_low: float = 0.15,
        tau_abstain: float = 0.2,
        delta_tie: float = 0.1,
        lambda_del: float = 1.0,
        gamma: float = 0.2,
        max_iterations: int = 5,
        critical_findings: list[str] | None = None,
    ) -> None:
        self.parser = parser or ClinicalParser(use_radgraph_model=False)
        self.candidate_gen = candidate_gen or CandidateGenerator()
        self.tau_logic = tau_logic
        self.tau_keep = tau_keep
        self.tau_low = tau_low
        self.tau_abstain = tau_abstain
        self.delta_tie = delta_tie
        self.lambda_del = lambda_del
        self.gamma = gamma
        self.max_iterations = max_iterations
        self.critical_findings = critical_findings or [
            "Pneumothorax",
            "Enlarged Cardiomediastinum",
            "Support Devices",
        ]

    def _has_critical(self, entities: list[EntityItem]) -> bool:
        """Check if sentence contains any critical finding concept."""
        return any(e.concept in self.critical_findings for e in entities)

    def _sentence_agreement(
        self,
        entities: list[EntityItem],
        image_probs: dict[str, float],
    ) -> float:
        """Compute sentence agreement a_i = min_{o in sent i} Agree(o, x) (docs/03 §5)."""
        agrees = []
        for e in entities:
            if e.type == "normal":
                for c in e.normal_scope:
                    if c in image_probs:
                        p_c = image_probs[c]
                        agrees.append(1.0 - p_c)
            elif e.concept in image_probs:
                p_c = image_probs[e.concept]
                if e.polarity == "pos":
                    agrees.append(p_c)
                elif e.polarity == "neg":
                    agrees.append(1.0 - p_c)
        return min(agrees) if agrees else 1.0

    def verify(
        self,
        report_text: str,
        image_probs: dict[str, float] | None = None,
        study_id: str = "case",
        retrieval_corpus: list[str] | None = None,
    ) -> VerificationResult:
        """Run Algorithm 1 verification loop."""
        image_probs = image_probs or {}
        parsed = self.parser.parse_report(report_text, study_id=study_id)
        current_sentences = [s.text for s in parsed.sentences]
        trace: list[TraceEvent] = []
        withheld: list[str] = []
        flagged: list[str] = []
        resolved_indices: set[int] = set()

        if not current_sentences:
            return VerificationResult(
                study_id=study_id,
                original_report=report_text,
                revised_report=report_text,
                edited=False,
                abstained=False,
                withheld_sentences=[],
                flagged_sentences=[],
                trace=[],
            )

        for _ in range(min(self.max_iterations, len(current_sentences))):
            # Parse current report sentences individually to preserve stable sentence indices
            ents_by_sent: dict[int, list[EntityItem]] = {}
            all_entities: list[EntityItem] = []
            parsed_sents: list[SentenceItem] = []

            for idx, s in enumerate(current_sentences):
                if not s.strip():
                    continue
                p_s = self.parser.parse_report(s, study_id=study_id)
                remp_ents = [replace(e, sent_idx=idx) for e in p_s.entities]
                all_entities.extend(remp_ents)
                ents_by_sent[idx] = remp_ents
                parsed_sents.append(SentenceItem(idx=idx, text=s, char_span=(0, len(s))))

            parsed = ParsedReportItem(
                study_id=study_id,
                sentences=parsed_sents,
                entities=all_entities,
            )

            # 1. Logic violations (A1-A3)
            res_axioms = evaluate_axioms(parsed)
            violations = res_axioms["violations"]

            # 2. Per-sentence agreement (A4)
            agreements = {
                idx: self._sentence_agreement(ents_by_sent.get(idx, []), image_probs)
                for idx in range(len(current_sentences))
            }

            # Sentences needing action
            violated_idxs = {v.with_idx for v in violations}
            disagree_idxs = {
                idx
                for idx, a in agreements.items()
                if a < self.tau_keep and idx not in resolved_indices
            }
            todo = sorted(
                (violated_idxs | disagree_idxs) - resolved_indices,
                key=lambda idx: agreements.get(idx, 1.0),
            )

            if not todo:
                break

            target_idx = todo[0]
            if target_idx >= len(current_sentences):
                break

            orig_s = current_sentences[target_idx]
            orig_ents = ents_by_sent.get(target_idx, [])
            a_i = agreements.get(target_idx, 1.0)
            is_critical = self._has_critical(orig_ents)

            # Check tie condition
            partner_idxs = [v.with_idx for v in violations if v.with_idx != target_idx]
            if partner_idxs:
                partner_idx = partner_idxs[0]
                if partner_idx < len(current_sentences):
                    a_j = agreements.get(partner_idx, 1.0)
                    if abs(a_i - a_j) < self.delta_tie:
                        # Tie -> Flag both, do not guess
                        flagged.append(orig_s)
                        resolved_indices.add(target_idx)
                        trace.append(
                            TraceEvent(
                                sent_idx=target_idx,
                                original_text=orig_s,
                                action="flag",
                                reason=f"Contradiction tie with sentence {partner_idx} (|{a_i:.2f}-{a_j:.2f}| < {self.delta_tie})",
                                agreement=a_i,
                                critical=is_critical,
                            )
                        )
                        continue

            # Check critical finding uncertain agreement
            if is_critical and a_i >= self.tau_low:
                flagged.append(orig_s)
                resolved_indices.add(target_idx)
                trace.append(
                    TraceEvent(
                        sent_idx=target_idx,
                        original_text=orig_s,
                        action="flag",
                        reason=f"Critical finding preserved for clinical review (agreement {a_i:.2f} >= tau_low {self.tau_low})",
                        agreement=a_i,
                        critical=True,
                    )
                )
                continue

            # Candidate generation
            cands = self.candidate_gen.generate_candidates(
                sentence_text=orig_s,
                entities=orig_ents,
                retrieval_corpus=retrieval_corpus,
                allow_delete=not is_critical,
                k=5,
            )

            if not cands:
                resolved_indices.add(target_idx)
                continue

            # Score each candidate with J(k)
            best_cand = ""
            best_j = -1.0
            best_details: dict[str, float] = {}

            for cand in cands:
                cand_parsed = self.parser.parse_report(cand)
                cand_ents = cand_parsed.entities

                # Estimate satisfaction with candidate
                sim_sents = list(current_sentences)
                sim_sents[target_idx] = cand
                sim_report = " ".join(s for s in sim_sents if s.strip())
                sim_parsed = self.parser.parse_report(sim_report)
                sat_prime = 1.0 if not evaluate_axioms(sim_parsed)["violations"] else 0.0

                j_val, details = score_candidate(
                    candidate_text=cand,
                    original_text=orig_s,
                    cand_entities=cand_ents,
                    orig_entities=orig_ents,
                    image_probs=image_probs,
                    sat_prime=sat_prime,
                    lambda_del=self.lambda_del,
                    gamma=self.gamma,
                )
                if j_val > best_j:
                    best_j = j_val
                    best_cand = cand
                    best_details = details

            # Decide edit vs abstain
            if best_j < self.tau_abstain:
                withheld.append(orig_s)
                current_sentences[target_idx] = ""
                trace.append(
                    TraceEvent(
                        sent_idx=target_idx,
                        original_text=orig_s,
                        action="abstain",
                        reason=f"Best candidate score {best_j:.3f} below tau_abstain {self.tau_abstain}",
                        agreement=a_i,
                        j_score=best_j,
                        critical=is_critical,
                        details=best_details,
                    )
                )
            else:
                current_sentences[target_idx] = best_cand
                trace.append(
                    TraceEvent(
                        sent_idx=target_idx,
                        original_text=orig_s,
                        action="edit",
                        replacement_text=best_cand,
                        reason=f"Candidate selected with J={best_j:.3f}",
                        agreement=a_i,
                        j_score=best_j,
                        critical=is_critical,
                        details=best_details,
                    )
                )

            resolved_indices.add(target_idx)

        # Assemble final ordered report
        final_sents = [s.strip() for s in current_sentences if s.strip()]
        revised_report_str = " ".join(final_sents)

        edited = any(t.action == "edit" for t in trace)
        abstained = any(t.action == "abstain" for t in trace)

        return VerificationResult(
            study_id=study_id,
            original_report=report_text,
            revised_report=revised_report_str,
            edited=edited,
            abstained=abstained,
            withheld_sentences=withheld,
            flagged_sentences=flagged,
            trace=trace,
        )
