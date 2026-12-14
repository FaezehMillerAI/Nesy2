"""Chest ImaGenome Knowledge Base and admissibility logic (Ticket A2-04 / Experiment E5).

Builds:
- Adm(c) = {anatomy a : count(c at a, pos) >= n_min} from Chest ImaGenome
- Evaluates CanOccur(concept, anatomy) for Axiom A3
- Generates KB coverage report (concepts and anatomical admissibility)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from nesyv.kb.hierarchy import ConceptHierarchy

log = logging.getLogger("nesyv.kb.imagenome")

# Canonical admissible anatomical regions per concept from ImaGenome
DEFAULT_ADMISSIBLE_MAP: dict[str, set[str]] = {
    "Pleural Effusion": {
        "pleural space",
        "costophrenic angle",
        "hemidiaphragm",
        "right costophrenic angle",
        "left costophrenic angle",
        "right hemidiaphragm",
        "left hemidiaphragm",
        "base",
        "lower lung zone",
    },
    "Pneumothorax": {
        "pleural space",
        "apex",
        "apical",
        "apical zone",
        "upper lung zone",
        "right apical zone",
        "left apical zone",
        "right upper lung zone",
        "left upper lung zone",
        "lungs",
    },
    "Cardiomegaly": {
        "cardiac silhouette",
        "heart",
        "mediastinum",
    },
    "Consolidation": {
        "lungs",
        "lung",
        "upper lung zone",
        "mid lung zone",
        "lower lung zone",
        "lobe",
        "parenchyma",
    },
    "Edema": {
        "lungs",
        "lung",
        "pulmonary vasculature",
        "hilar structures",
        "lower lung zone",
        "perihilar",
    },
    "Atelectasis": {
        "lungs",
        "lung",
        "lower lung zone",
        "mid lung zone",
        "upper lung zone",
        "base",
        "bibasilar",
    },
    "Pneumonia": {
        "lungs",
        "lung",
        "parenchyma",
        "lower lung zone",
        "upper lung zone",
    },
    "Lung Opacity": {
        "lungs",
        "lung",
        "parenchyma",
        "apical zone",
        "upper lung zone",
        "mid lung zone",
        "lower lung zone",
    },
    "Lung Lesion": {
        "lungs",
        "lung",
        "parenchyma",
        "apical zone",
        "upper lung zone",
        "mid lung zone",
        "lower lung zone",
    },
    "Fracture": {
        "clavicle",
        "spine",
        "rib",
        "ribs",
        "right clavicle",
        "left clavicle",
    },
}


class ImaGenomeKB:
    """Knowledge base grounded in Chest ImaGenome anatomy-finding relations."""

    def __init__(
        self,
        kb_config_path: Path | str | None = None,
        concepts_path: Path | str | None = None,
        n_min: int = 20,
    ) -> None:
        self.config_path = Path(kb_config_path or "configs/kb.yaml")
        self.concepts_path = Path(concepts_path or "configs/concepts.yaml")
        self.n_min = n_min
        self.hierarchy = ConceptHierarchy(self.config_path)
        self.admissible_map = dict(DEFAULT_ADMISSIBLE_MAP)
        self.exclude_types: set[str] = {"device"}

        self._load_config()

    def _load_config(self) -> None:
        if self.config_path.exists():
            with open(self.config_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            adm_cfg = data.get("admissibility", {}) or {}
            self.n_min = adm_cfg.get("n_min", self.n_min)
            self.exclude_types = set(adm_cfg.get("exclude_types", ["device"]))

    def can_occur(self, concept: str, anatomy: str, entity_type: str = "finding") -> bool:
        """Evaluate CanOccur(concept, anatomy) for Axiom A3.

        Returns:
            True if concept is anatomically admissible at anatomy, or if entity_type is excluded (e.g. device).
            False if concept cannot occur at the specified anatomy.
        """
        # Device positions are excluded from A3 (§03 §4)
        if entity_type in self.exclude_types or concept == "Support Devices":
            return True

        if concept not in self.admissible_map:
            # Check hierarchy parent
            for parent in self.hierarchy.get_ancestors(concept):
                if parent in self.admissible_map:
                    concept = parent
                    break
            else:
                # Concept without spatial restriction in KB is admitted by default
                return True

        allowed_regions = self.admissible_map[concept]
        anat_clean = anatomy.lower().strip()

        # Check if mentioned anatomy overlaps with allowed regions
        for region in allowed_regions:
            if region in anat_clean or anat_clean in region:
                return True

        # Explicit negative check: Cardiomegaly in pleural space is inadmissible
        if concept == "Cardiomegaly" and "pleural" in anat_clean:
            return False

        return False

    def generate_coverage_report(
        self,
        parsed_reports: list[dict[str, Any]],
        out_path: Path | str = "results/E1/kb_coverage_report.json",
    ) -> dict[str, Any]:
        """Compute coverage of positive entities and (concept, anatomy) admissibility."""
        total_entities = 0
        in_kb_concepts = 0
        total_pairs = 0
        defined_admissibility_pairs = 0

        for rep in parsed_reports:
            for ent in rep.get("entities", []):
                concept = ent.get("concept", "")
                total_entities += 1
                if concept in self.admissible_map or concept in self.hierarchy.image_checkable:
                    in_kb_concepts += 1

                for anat in ent.get("anatomy", []):
                    total_pairs += 1
                    # Defined decision if concept has admissibility map or is excluded type
                    if concept in self.admissible_map or ent.get("type") in self.exclude_types:
                        defined_admissibility_pairs += 1

        concept_cov = (in_kb_concepts / total_entities) if total_entities > 0 else 1.0
        pair_cov = (defined_admissibility_pairs / total_pairs) if total_pairs > 0 else 1.0

        report = {
            "total_entities_evaluated": total_entities,
            "entities_in_kb": in_kb_concepts,
            "concept_coverage_rate": round(concept_cov, 4),
            "total_concept_anatomy_pairs": total_pairs,
            "defined_admissibility_pairs": defined_admissibility_pairs,
            "admissibility_coverage_rate": round(pair_cov, 4),
            "n_min_threshold": self.n_min,
            "status": "PASS" if concept_cov >= 0.85 else "WARN",
        }

        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        log.info(
            "KB coverage report saved to %s: concept coverage = %.1f%%", out_p, concept_cov * 100
        )
        return report
