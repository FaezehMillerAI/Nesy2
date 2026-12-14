r"""Candidate scoring function J(k) (docs/03_METHOD_SPEC.md §6).

Computes:
  gain(k)  = mean_{e in E(k), image-checkable} Agree(e, x) (1 if none)
  loss(k)  = max_{e in E(s_i) \ E(k), Pos(e)} Agree(e, x)  (0 if none)
  Sat'(k)  = Sat(R with s_i := k)
  Sim(k)   = token_jaccard(k, s_i)
  J(k)     = Sat'(k) * gain(k) * (1 - loss(k))^lambda_del * Sim(k)^gamma
"""

from __future__ import annotations

import logging
import math
import re

from nesyv.data.schemas import EntityItem

log = logging.getLogger("nesyv.verify.scoring")


def token_jaccard(s1: str, s2: str) -> float:
    """Compute token Jaccard similarity between two strings."""
    t1 = set(re.findall(r"\b\w+\b", s1.lower()))
    t2 = set(re.findall(r"\b\w+\b", s2.lower()))
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.5
    union = len(t1 | t2)
    return len(t1 & t2) / union if union > 0 else 0.0


def compute_agreement(entity: EntityItem, p_c: float, q_side: float = 1.0) -> float:
    """Compute image agreement for a single entity (docs/03 §5).
    Agree(o, x) = P(x,c,s) if Pos; 1 - P(x,c,s) if Neg; 0.5 if Unc.
    """
    p_joint = p_c * q_side
    if entity.polarity == "pos":
        return float(p_joint)
    elif entity.polarity == "neg":
        return float(1.0 - p_joint)
    else:
        return 0.5


def score_candidate(
    candidate_text: str,
    original_text: str,
    cand_entities: list[EntityItem],
    orig_entities: list[EntityItem],
    image_probs: dict[str, float],
    sat_prime: float = 1.0,
    lambda_del: float = 1.0,
    gamma: float = 0.2,
) -> tuple[float, dict[str, float]]:
    """Compute multi-objective score J(k) for a candidate replacement k.

    Returns:
        (J_score, components_dict)
    """
    # 1. Gain(k) = mean Agree(e, x) over checkable entities in candidate
    cand_agrees: list[float] = []
    for e in cand_entities:
        if getattr(e, "type", None) == "normal" and getattr(e, "normal_scope", None):
            for c in e.normal_scope:
                if c in image_probs:
                    cand_agrees.append(1.0 - float(image_probs[c]))
        elif e.concept in image_probs:
            p_c = image_probs[e.concept]
            cand_agrees.append(compute_agreement(e, p_c))

    gain = sum(cand_agrees) / len(cand_agrees) if cand_agrees else 1.0

    # 2. Loss(k) = max Agree(e, x) over removed positive findings
    cand_concepts: set[str] = set()
    for e in cand_entities:
        if getattr(e, "type", None) == "normal" and getattr(e, "normal_scope", None):
            cand_concepts.update(e.normal_scope)
        else:
            cand_concepts.add(e.concept)

    removed_pos_agrees: list[float] = []
    for e in orig_entities:
        if e.polarity == "pos" and e.concept not in cand_concepts and e.concept in image_probs:
            p_c = image_probs[e.concept]
            removed_pos_agrees.append(compute_agreement(e, p_c))

    loss = max(removed_pos_agrees) if removed_pos_agrees else 0.0

    # 3. Similarity Sim(k)
    if candidate_text == "":
        sim = 0.5  # Deletion penalty default
    else:
        sim = token_jaccard(candidate_text, original_text)
    sim = max(0.01, min(1.0, sim))

    # 4. Total score J(k)
    loss_factor = math.pow(max(0.0, 1.0 - loss), lambda_del)
    sim_factor = math.pow(sim, gamma)
    j_score = sat_prime * gain * loss_factor * sim_factor

    details = {
        "j_score": float(j_score),
        "gain": float(gain),
        "loss": float(loss),
        "sat_prime": float(sat_prime),
        "sim": float(sim),
    }
    return float(j_score), details
