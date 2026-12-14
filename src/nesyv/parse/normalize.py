"""Concept, side, normal-scope, and attribute normalisation (docs/03_METHOD_SPEC.md §3)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class ConceptNormalizer:
    """Normalizes raw radiological mentions and phrases to canonical concepts."""

    def __init__(
        self,
        concepts_path: Path | str | None = None,
        normal_scope_path: Path | str | None = None,
    ) -> None:
        self.concepts_path = Path(concepts_path or "configs/concepts.yaml")
        self.normal_scope_path = Path(normal_scope_path or "configs/normal_scope.yaml")
        self.synonym_map: dict[str, str] = {}
        self.side_map: dict[str, str] = {}
        self.normal_rules: list[dict[str, Any]] = []

        self._load_configs()

    def _load_configs(self) -> None:
        if self.concepts_path.exists():
            with open(self.concepts_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for canonical, syns in data.items():
                if canonical == "sides":
                    for side, side_syns in syns.items():
                        for s in side_syns:
                            self.side_map[s.lower()] = side
                elif isinstance(syns, list):
                    for s in syns:
                        self.synonym_map[s.lower()] = canonical

        if self.normal_scope_path.exists():
            with open(self.normal_scope_path, encoding="utf-8") as f:
                rules = yaml.safe_load(f) or []
            self.normal_rules = rules

    def canonicalize_concept(self, raw: str) -> str:
        """Map raw text mention to canonical CheXpert / device concept."""
        clean = raw.lower().strip()
        # Direct lookup
        if clean in self.synonym_map:
            return self.synonym_map[clean]
        # Substring search with word boundary
        for syn, canonical in self.synonym_map.items():
            if re.search(r"\b" + re.escape(syn) + r"\b", clean):
                return canonical
        return "OTHER"

    def extract_side(self, text: str) -> str:
        """Extract laterality: 'L', 'R', 'B', or 'U'."""
        clean = text.lower()
        if any(w in clean for w in ["bilateral", "bibasilar", "both"]):
            return "B"
        if any(w in clean for w in ["left", "left-sided", " l "]):
            return "L"
        if any(w in clean for w in ["right", "right-sided", " r "]):
            return "R"
        return "U"

    def match_normal_scope(self, sentence_text: str) -> tuple[list[str], str] | None:
        """Match sentence against normal scope patterns.

        Returns:
            Tuple of (negated_concepts_list, region) if matched, else None.
        """
        clean = sentence_text.lower().strip()
        for rule in self.normal_rules:
            pattern = rule.get("pattern", "")
            if re.search(pattern, clean, re.IGNORECASE):
                return list(rule.get("negates", [])), rule.get("region", "chest")
        return None

    @staticmethod
    def extract_unverifiable_attributes(sentence_text: str) -> list[str]:
        """Extract measurement, device tip position, and comparison attributes (§3.6)."""
        attrs: list[str] = []
        clean = sentence_text.strip()

        # 1. Measurements e.g. "5 cm", "3 mm", "1.5 x 2.0 cm"
        meas = re.findall(r"\b\d+(?:\.\d+)?\s*(?:cm|mm|m)\b", clean, re.IGNORECASE)
        attrs.extend(meas)

        # 2. Tip positions
        tips = re.findall(
            r"(?:above|below|at|in)\s+the\s+(?:carina|stomach|esophagus|trachea|right atrium)",
            clean,
            re.IGNORECASE,
        )
        attrs.extend(tips)

        # 3. Comparisons
        comps = re.findall(
            r"\b(?:compared to prior|unchanged|stable|interval change|worsened|improved|new)\b",
            clean,
            re.IGNORECASE,
        )
        attrs.extend(comps)

        return attrs
