"""Report-level logic axioms A1-A3 (Ticket A2-01 / A3-01 / docs/03 §4).

Evaluates:
- A1: Cross-sentence polarity consistency (with laterality overlap Ov and hierarchy subsumption)
- A2: Normal-scope consistency (mapping normal statements to negated concepts)
- A3: Anatomical admissibility (typed KB CanOccur(concept, anatomy))
- Device position critical flag (tip in stomach/esophagus)
"""

from __future__ import annotations

import logging
from typing import Any

from nesyv.data.schemas import ParsedReportItem, ViolationItem
from nesyv.kb.hierarchy import ConceptHierarchy
from nesyv.kb.imagenome_kb import ImaGenomeKB

log = logging.getLogger("nesyv.logic.axioms")


def side_overlap(s1: str, s2: str) -> bool:
    """Return True if side s1 and s2 overlap. Ov(s, s') = 0 iff {s, s'} == {L, R}."""
    s1, s2 = s1.upper(), s2.upper()
    if {s1, s2} == {"L", "R"}:
        return False
    return True


def evaluate_axioms(
    parsed: ParsedReportItem,
    hierarchy: ConceptHierarchy | None = None,
    kb: ImaGenomeKB | None = None,
) -> dict[str, Any]:
    """Evaluate logic axioms A1-A3 over a parsed report.

    Returns:
        Dict containing:
          - 'violations': List[ViolationItem]
          - 'flags': List[Dict[str, Any]]
          - 'sat': float
          - 'no_evidence': bool
    """
    if hierarchy is None:
        hierarchy = ConceptHierarchy()
    if kb is None:
        kb = ImaGenomeKB()

    if not parsed.sentences or not parsed.entities:
        return {
            "violations": [],
            "flags": [],
            "sat": 1.0,
            "no_evidence": True,
        }

    violations: list[ViolationItem] = []
    flags: list[dict[str, Any]] = []

    # Partition entities
    obs_entities = [e for e in parsed.entities if e.type in ("finding", "device")]
    norm_entities = [e for e in parsed.entities if e.type == "normal"]

    # 1. Axiom A1: Polarity consistency
    for i, o1 in enumerate(obs_entities):
        for j, o2 in enumerate(obs_entities):
            if i >= j or o1.sent_idx == o2.sent_idx:
                continue

            # Check if concepts match or o_neg is ancestor of o_pos
            same_concept = False
            if o1.concept == o2.concept and o1.concept != "OTHER":
                same_concept = True
            elif o1.polarity == "neg" and o2.polarity == "pos":
                if hierarchy.is_ancestor(o1.concept, o2.concept):
                    same_concept = True
            elif o2.polarity == "neg" and o1.polarity == "pos":
                if hierarchy.is_ancestor(o2.concept, o1.concept):
                    same_concept = True

            if not same_concept:
                continue

            # Check side overlap Ov
            if not side_overlap(o1.side, o2.side):
                continue

            # Violation if one is positive and other is negative
            if (o1.polarity == "pos" and o2.polarity == "neg") or (
                o1.polarity == "neg" and o2.polarity == "pos"
            ):
                second_sent = max(o1.sent_idx, o2.sent_idx)
                violations.append(ViolationItem(axiom="A1", with_idx=second_sent, truth=0.0))

    # 2. Axiom A2: Normal-scope consistency
    for n in norm_entities:
        for o in obs_entities:
            if n.sent_idx == o.sent_idx:
                continue
            if o.polarity != "pos":
                continue

            # Check if concept(o) is in Scope(n)
            if o.concept in n.normal_scope:
                violations.append(ViolationItem(axiom="A2", with_idx=o.sent_idx, truth=0.0))

    # 3. Axiom A3: Anatomical admissibility
    for o in obs_entities:
        if o.polarity != "pos":
            continue
        for anat in o.anatomy:
            can_occur = kb.can_occur(o.concept, anat, entity_type=o.type)
            if not can_occur:
                violations.append(ViolationItem(axiom="A3", with_idx=o.sent_idx, truth=0.0))

    # 4. Critical device positions guard (e.g. tip in the stomach)
    for o in obs_entities:
        if o.type == "device":
            for attr in o.unverifiable_attrs:
                if any(k in attr.lower() for k in ["stomach", "esophagus", "mainstem"]):
                    flags.append({"type": "critical_device_position", "sents": [o.sent_idx]})

    # Deduplicate violations
    unique_violations = []
    seen = set()
    for v in violations:
        key = (v.axiom, v.with_idx)
        if key not in seen:
            seen.add(key)
            unique_violations.append(v)

    sat = 0.0 if unique_violations else 1.0

    return {
        "violations": unique_violations,
        "flags": flags,
        "sat": sat,
        "no_evidence": False,
    }
