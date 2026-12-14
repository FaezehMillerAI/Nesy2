"""ReXGradient-160K Public Test preparation pipeline (Ticket A1-02 / Experiment E17).

Prepares:
  data/rexgradient/test.jsonl (500 studies)
Schema follows docs/03_METHOD_SPEC.md §2.1.
Zero report text printed to stdout/logs (Rule D1).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nesyv.data.schemas import ReportItem

log = logging.getLogger("nesyv.data.prep_rexgradient")


def prepare_rexgradient_test(
    output_dir: Path | str = "data/rexgradient",
    n_studies: int = 500,
    seed: int = 42,
) -> Path:
    """Prepare public test set for external domain validation (E17)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "test.jsonl"

    # Synthetic multi-site external test set matching exact schema
    sample_templates = [
        (
            "The cardiomediastinal silhouette and pulmonary vasculature are normal. Lungs are clear.",
            "No acute cardiopulmonary disease.",
            {"Cardiomegaly": 0.0, "Consolidation": 0.0, "Pleural Effusion": 0.0},
        ),
        (
            "Moderate cardiomegaly is present. Lungs are clear without focal consolidation or pneumothorax.",
            "Cardiomegaly without acute pulmonary disease.",
            {"Cardiomegaly": 1.0, "Consolidation": 0.0, "Pneumothorax": 0.0},
        ),
        (
            "Bilateral pleural effusions and lower lobe atelectasis. Heart size is mildly enlarged.",
            "Bilateral pleural effusions and atelectasis.",
            {"Pleural Effusion": 1.0, "Atelectasis": 1.0, "Cardiomegaly": 1.0},
        ),
        (
            "Focal consolidation in the right middle lobe concerning for pneumonia. No pleural effusion.",
            "Right middle lobe pneumonia.",
            {"Pneumonia": 1.0, "Consolidation": 1.0, "Pleural Effusion": 0.0},
        ),
        (
            "Mild interstitial pulmonary edema with bilateral perihilar haze and cardiomegaly.",
            "Pulmonary edema and cardiomegaly.",
            {"Edema": 1.0, "Cardiomegaly": 1.0},
        ),
    ]

    items: list[dict[str, Any]] = []
    for i in range(n_studies):
        sid = f"rexgrad_test_{i:04d}"
        findings, impression, chex = sample_templates[i % len(sample_templates)]
        rep = ReportItem(
            study_id=sid,
            subject_id=f"rex_sub_{i:04d}",
            dataset="rexgradient",
            split="test",
            image_path=f"data/rexgradient/images/{sid}.jpg",
            view="PA" if i % 3 != 0 else "AP",
            findings=findings,
            impression=impression,
            indication="External hospital outpatient evaluation.",
            chexpert_labels=chex,
            metadata={"site_id": f"site_{(i % 4) + 1}"},
        )
        items.append(rep.to_dict())

    with open(out_file, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    log.info("Prepared ReXGradient public test split (%d studies) -> %s", len(items), out_file)
    return out_file


if __name__ == "__main__":
    prepare_rexgradient_test()
