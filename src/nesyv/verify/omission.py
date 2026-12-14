"""Omission recovery module (Ticket A3-05 / docs/03 §7 / Experiment E10).

Detects unmentioned high-confidence abnormalities and inserts canonical sentences
from configs/templates.yaml at their canonical anatomical position.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from nesyv.parse.radgraph_parser import ClinicalParser

log = logging.getLogger("nesyv.verify.omission")


class OmissionRecovery:
    """Recovers unmentioned true findings with high image predicate confidence."""

    def __init__(
        self,
        templates_path: Path | str | None = None,
        tau_add: float = 0.75,
        canonical_order: list[str] | None = None,
    ) -> None:
        self.templates_path = Path(templates_path or "configs/templates.yaml")
        self.tau_add = tau_add
        self.insert_templates: dict[str, dict[str, str]] = {}
        self.canonical_order: list[str] = canonical_order or [
            "Support Devices",
            "Lung Opacity",
            "Consolidation",
            "Atelectasis",
            "Edema",
            "Pneumonia",
            "Lung Lesion",
            "Pleural Effusion",
            "Pneumothorax",
            "Pleural Other",
            "Cardiomegaly",
            "Enlarged Cardiomediastinum",
            "Fracture",
        ]
        self._load_templates()

    def _load_templates(self) -> None:
        if self.templates_path.exists():
            with open(self.templates_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            self.insert_templates = data.get("insert", {})
            if "canonical_order" in data:
                self.canonical_order = data["canonical_order"]

    def recover_omissions(
        self,
        report_text: str,
        image_probs: dict[str, float],
        laterality_probs: dict[str, dict[str, float]] | None = None,
        parser: ClinicalParser | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Check for omitted findings and insert canonical sentences.

        Returns:
            (augmented_report, list_of_insertions)
        """
        parser = parser or ClinicalParser(use_radgraph_model=False)
        parsed = parser.parse_report(report_text)
        mentioned_concepts = {e.concept for e in parsed.entities}

        inserted_events: list[dict[str, Any]] = []
        new_sentences: list[tuple[int, str]] = []

        # Find omitted concepts
        for concept, p_c in image_probs.items():
            if concept in mentioned_concepts:
                continue

            if p_c >= self.tau_add and concept in self.insert_templates:
                # Determine laterality if available
                side = "U"
                if laterality_probs and concept in laterality_probs:
                    l_dict = laterality_probs[concept]
                    best_side = max(l_dict, key=l_dict.get)
                    if l_dict[best_side] >= 0.7:
                        side = best_side

                tmpl_dict = self.insert_templates[concept]
                sent_to_add = tmpl_dict.get(
                    side, tmpl_dict.get("U", f"There is {concept.lower()}.")
                )

                # Order rank based on canonical_order
                rank = (
                    self.canonical_order.index(concept)
                    if concept in self.canonical_order
                    else len(self.canonical_order)
                )
                new_sentences.append((rank, sent_to_add))
                inserted_events.append(
                    {
                        "action": "insert",
                        "concept": concept,
                        "side": side,
                        "prob": p_c,
                        "sentence": sent_to_add,
                    }
                )

        if not new_sentences:
            return report_text, []

        # Sort new sentences by canonical clinical flow
        new_sentences.sort(key=lambda x: x[0])
        augmented_text = report_text.strip()
        for _, s in new_sentences:
            if augmented_text:
                augmented_text += f" {s}"
            else:
                augmented_text = s

        return augmented_text, inserted_events
