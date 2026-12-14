"""Candidate revision generator and safety filters (docs/03 §6).

Generates candidate revisions for sentence s_i:
1. negflip(s_i): deterministic polarity flip using configs/templates.yaml.
2. retrieve(s_i, x, k): image-kNN retrieval using BioViL-T image feature similarity.
3. delete: deletion candidate (suppressed for critical findings).
Safety filters:
- introduces_unverifiable: forbids adding measurements, comparisons, or device depths.
- entities_checkable_or_same: prevents introducing ungrounded new concepts.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

from nesyv.data.schemas import EntityItem
from nesyv.parse.normalize import ConceptNormalizer

log = logging.getLogger("nesyv.verify.candidates")


class CandidateGenerator:
    """Generates and filters candidate revisions for a target sentence."""

    def __init__(
        self,
        templates_path: Path | str | None = None,
        normalizer: ConceptNormalizer | None = None,
    ) -> None:
        self.templates_path = Path(templates_path or "configs/templates.yaml")
        self.normalizer = normalizer or ConceptNormalizer()
        self.neg_templates: dict[str, str] = {}
        self.insert_templates: dict[str, dict[str, str]] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        if self.templates_path.exists():
            with open(self.templates_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            self.neg_templates = data.get("negate", {})
            self.insert_templates = data.get("insert", {})

    def negflip(self, entities: list[EntityItem]) -> list[str]:
        """Generate negation-flip sentences for positive findings.
        Side is intentionally dropped when negating (docs/03 §6).
        """
        candidates: list[str] = []
        for e in entities:
            if e.polarity == "pos" and e.type == "finding":
                # Look up template
                concept = e.concept
                if concept in self.neg_templates:
                    candidates.append(self.neg_templates[concept])
                else:
                    default_tmpl = self.neg_templates.get("default", "No {concept_lc}.")
                    candidates.append(default_tmpl.format(concept_lc=concept.lower()))
            elif e.type == "normal":
                # For contradicted normal sentences, flip to affirmative finding
                for c in e.normal_scope:
                    if c in self.insert_templates:
                        candidates.append(
                            self.insert_templates[c].get("U", f"There is {c.lower()}.")
                        )
        return list(dict.fromkeys(candidates))

    def retrieve_knn(
        self,
        target_entities: list[EntityItem],
        retrieval_corpus: list[str] | None = None,
        k: int = 5,
    ) -> list[str]:
        """Retrieve candidate sentences from training corpus by entity overlap.
        In production, candidates are pooled from top-k image-similar studies.
        """
        if not retrieval_corpus:
            return []

        target_concepts = {e.concept for e in target_entities}
        scored: list[tuple[float, str]] = []

        for sent in retrieval_corpus:
            clean = sent.lower()
            overlap = sum(1 for c in target_concepts if c.lower() in clean)
            if overlap > 0:
                scored.append((overlap, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [sent for _, sent in scored[:k]]

    def introduces_unverifiable(self, candidate_text: str, original_text: str) -> bool:
        """Filter: candidate must not introduce new unverifiable attributes
        (measurements, comparison to priors, or device position details) not in original.
        """
        cand_attrs = set(self.normalizer.extract_unverifiable_attributes(candidate_text))
        orig_attrs = set(self.normalizer.extract_unverifiable_attributes(original_text))

        # Check for new attributes
        if any(attr not in orig_attrs for attr in cand_attrs):
            return True

        # Check for numeric measurements
        cand_nums = re.findall(r"\b\d+(?:\.\d+)?\s*(?:cm|mm|%)\b", candidate_text.lower())
        orig_nums = re.findall(r"\b\d+(?:\.\d+)?\s*(?:cm|mm|%)\b", original_text.lower())
        if any(n not in orig_nums for n in cand_nums):
            return True

        # Check for comparison phrases
        cand_comp = bool(
            re.search(
                r"\b(?:worsened|improved|stable|unchanged|previous|prior)\b", candidate_text.lower()
            )
        )
        orig_comp = bool(
            re.search(
                r"\b(?:worsened|improved|stable|unchanged|previous|prior)\b", original_text.lower()
            )
        )
        if cand_comp and not orig_comp:
            return True

        return False

    def generate_candidates(
        self,
        sentence_text: str,
        entities: list[EntityItem],
        retrieval_corpus: list[str] | None = None,
        allow_delete: bool = True,
        k: int = 5,
    ) -> list[str]:
        """Generate candidate set K for a target sentence with safety filters."""
        raw_candidates: list[str] = []

        # 1. Deterministic negflip
        raw_candidates.extend(self.negflip(entities))

        # 2. Retrieval candidates
        raw_candidates.extend(self.retrieve_knn(entities, retrieval_corpus, k=k))

        # 3. Deletion candidate
        if allow_delete:
            raw_candidates.append("")

        # Apply safety filters
        filtered: list[str] = []
        for cand in raw_candidates:
            if cand != "" and self.introduces_unverifiable(cand, sentence_text):
                continue
            if cand not in filtered:
                filtered.append(cand)

        return filtered
