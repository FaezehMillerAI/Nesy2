"""Claim-level correctness labels and factuality metrics (docs/04 §3).

Defines:
- Concept polarity and side overlap logic
- Claim categorization: correct, incorrect, neutral
- False Claim Rate (FCR), claim recall, claim precision
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Claim:
    concept: str
    polarity: str  # "pos" | "neg" | "unc"
    side: str  # "L" | "R" | "B" | "U"
    raw: str = ""

    def overlaps_side(self, other_side: str) -> bool:
        """Side overlap Ov(s, s') per docs/03 §4:
        0 if {s, s'} == {L, R}; else 1 (B overlaps L and R; U overlaps everything).
        """
        s1, s2 = self.side.upper(), other_side.upper()
        return not ((s1 == "L" and s2 == "R") or (s1 == "R" and s2 == "L"))


def simple_extract_claims(text: str) -> list[Claim]:
    """Lightweight rule-based claim extractor for fixtures/unit testing.

    Used when full RadGraph parser model weights are not loaded.
    """
    claims = []
    # Concepts to search for
    concept_map = {
        "pneumothorax": "Pneumothorax",
        "pleural effusion": "Pleural Effusion",
        "effusion": "Pleural Effusion",
        "cardiomegaly": "Cardiomegaly",
        "enlarged heart": "Cardiomegaly",
        "consolidation": "Consolidation",
        "edema": "Edema",
        "atelectasis": "Atelectasis",
        "lung opacity": "Lung Opacity",
        "opacity": "Lung Opacity",
        "pneumonia": "Pneumonia",
        "fracture": "Fracture",
        "endotracheal tube": "Support Devices",
        "tube": "Support Devices",
        "catheter": "Support Devices",
    }

    # Split into rough clauses
    clauses = re.split(r"[.;\n]", text)
    for clause in clauses:
        cl = clause.strip().lower()
        if not cl:
            continue

        # Polarity
        if any(
            neg in cl for neg in ("no ", "without ", "free of ", "clear ", "resolved", "negative")
        ):
            polarity = "neg"
        elif any(
            unc in cl for unc in ("possible", "probable", "equivocal", "cannot exclude", "suspect")
        ):
            polarity = "unc"
        else:
            polarity = "pos"

        # Side
        if "bilateral" in cl or "both" in cl or "bibasilar" in cl:
            side = "B"
        elif "left" in cl or "left-sided" in cl:
            side = "L"
        elif "right" in cl or "right-sided" in cl:
            side = "R"
        else:
            side = "U"

        # Find matching concept
        for phrase, cname in concept_map.items():
            if phrase in cl:
                claims.append(
                    Claim(concept=cname, polarity=polarity, side=side, raw=clause.strip())
                )
                break

    return claims


def evaluate_claims(
    hyp_claims: Sequence[Claim],
    ref_claims: Sequence[Claim],
    hierarchy: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate generated claims against reference claims (docs/04 §3).

    For generated claim e = (c, p, s):
    - correct: ref has tuple with same concept (or covering ancestor for negatives),
               same polarity, and Ov(side) == 1.
    - incorrect: ref has same concept with opposite polarity and Ov == 1,
                 OR e is positive and ref does not mention c (hallucination).
    - neutral: e is negative and ref does not mention c.
    - laterality error: same concept and polarity, Ov == 0 -> incorrect.
    """
    if hierarchy is None:
        hierarchy = {
            "Lung Opacity": ["Consolidation", "Atelectasis", "Edema", "Pneumonia", "Lung Lesion"],
            "Enlarged Cardiomediastinum": ["Cardiomegaly"],
        }

    correct_claims: list[Claim] = []
    incorrect_claims: list[Claim] = []
    neutral_claims: list[Claim] = []

    # Map ref claims by concept
    ref_by_concept: dict[str, list[Claim]] = {}
    for r in ref_claims:
        ref_by_concept.setdefault(r.concept, []).append(r)

    def is_ancestor(parent: str, child: str) -> bool:
        return child in hierarchy.get(parent, [])

    for hyp in hyp_claims:
        # Check direct matches or covering ancestor for negations
        matched_refs = ref_by_concept.get(hyp.concept, [])
        if not matched_refs and hyp.polarity == "neg":
            # Check if any parent concept in ref is negated
            for parent, children in hierarchy.items():
                if hyp.concept in children and parent in ref_by_concept:
                    matched_refs = ref_by_concept[parent]
                    break

        if not matched_refs:
            if hyp.polarity == "pos":
                # Hallucination -> incorrect
                incorrect_claims.append(hyp)
            elif hyp.polarity == "neg":
                # Radiologists omit normals -> neutral (counts as correct in FCR)
                neutral_claims.append(hyp)
            else:
                neutral_claims.append(hyp)
            continue

        # Evaluate against matching concept in reference
        has_correct_match = False
        has_laterality_error = False
        has_polarity_error = False

        for r in matched_refs:
            same_polarity = hyp.polarity == r.polarity
            ov = hyp.overlaps_side(r.side)

            if same_polarity and ov:
                has_correct_match = True
                break
            elif same_polarity and not ov:
                has_laterality_error = True
            elif not same_polarity and ov:
                has_polarity_error = True

        if has_correct_match:
            correct_claims.append(hyp)
        elif has_laterality_error or has_polarity_error:
            incorrect_claims.append(hyp)
        else:
            neutral_claims.append(hyp)

    num_claims = len(hyp_claims)
    num_incorrect = len(incorrect_claims)
    fcr = (num_incorrect / num_claims) if num_claims > 0 else 0.0

    # Claim recall: # ref positive tuples matched by correct generated claim / # ref positive tuples
    ref_pos = [r for r in ref_claims if r.polarity == "pos"]
    matched_ref_pos = 0
    for r in ref_pos:
        for c in correct_claims:
            if (
                c.polarity == "pos"
                and (c.concept == r.concept or is_ancestor(c.concept, r.concept))
                and c.overlaps_side(r.side)
            ):
                matched_ref_pos += 1
                break
    claim_recall = (matched_ref_pos / len(ref_pos)) if len(ref_pos) > 0 else 1.0

    return {
        "num_claims": num_claims,
        "num_correct": len(correct_claims),
        "num_incorrect": num_incorrect,
        "num_neutral": len(neutral_claims),
        "fcr": fcr,
        "claim_recall": claim_recall,
        "correct_claims": correct_claims,
        "incorrect_claims": incorrect_claims,
        "neutral_claims": neutral_claims,
    }
