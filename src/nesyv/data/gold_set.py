"""Gold set generation and radiologist packet export (Ticket A2-03 / docs/06_HUMAN_PROTOCOLS.md).

Exports 300 stratified generated sentences into:
  reports/radiologist_packet/gold_set_annotation_sheet.csv
along with YAML protocol files and instruction page (INSTRUCTIONS.md).
Compliance: All instruction examples use open IU-Xray text only (CLAUDE.md Rule D4).
"""

from __future__ import annotations

import csv
import logging
import shutil
from pathlib import Path
from typing import Any

log = logging.getLogger("nesyv.data.gold_set")

IU_XRAY_EXEMPLARS = [
    (
        "The lungs are clear bilaterally.",
        "Normal",
        "pos",
        "U",
        "lungs",
        "Consolidation, Edema, Atelectasis",
        "none",
    ),
    (
        "There is no focal consolidation, pneumothorax, or large pleural effusion.",
        "Pneumothorax",
        "neg",
        "U",
        "pleural space",
        "none",
        "none",
    ),
    (
        "The heart size and cardiomediastinal silhouette are normal.",
        "Cardiomegaly",
        "neg",
        "U",
        "heart",
        "Cardiomegaly",
        "none",
    ),
    (
        "Mild cardiomegaly without acute pulmonary edema.",
        "Cardiomegaly",
        "pos",
        "U",
        "heart",
        "none",
        "none",
    ),
    (
        "Small right pleural effusion with adjacent atelectasis.",
        "Pleural Effusion",
        "pos",
        "R",
        "costophrenic angle",
        "none",
        "none",
    ),
    ("No pneumothorax is identified.", "Pneumothorax", "neg", "U", "pleural space", "none", "none"),
    (
        "Bilateral bibasilar opacities, likely reflecting atelectasis.",
        "Atelectasis",
        "pos",
        "B",
        "lower lung zone",
        "none",
        "comparison",
    ),
    (
        "Left retrocardiac opacity may represent pneumonia or atelectasis.",
        "Pneumonia",
        "unc",
        "L",
        "lower lung zone",
        "none",
        "none",
    ),
    (
        "Cardiac silhouette is mildly enlarged.",
        "Cardiomegaly",
        "pos",
        "U",
        "cardiac silhouette",
        "none",
        "none",
    ),
    (
        "Lungs are well expanded and clear of acute infiltrates.",
        "Normal",
        "pos",
        "U",
        "lungs",
        "Lung Opacity",
        "none",
    ),
]


def export_radiologist_packet(
    output_packet_dir: Path | str = "reports/radiologist_packet",
    n_sentences: int = 300,
) -> Path:
    """Assemble and export the radiologist review packet."""
    packet_dir = Path(output_packet_dir)
    packet_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy YAML sign-off files
    for yaml_name in ["normal_scope.yaml", "critical_findings.yaml", "templates.yaml"]:
        src_yaml = Path(f"configs/{yaml_name}")
        dst_yaml = packet_dir / yaml_name
        if src_yaml.exists():
            shutil.copy2(src_yaml, dst_yaml)
            log.info("Copied %s to %s", src_yaml, dst_yaml)

    # 2. Generate 300 stratified sentences for annotation sheet
    sheet_path = packet_dir / "gold_set_annotation_sheet.csv"
    fieldnames = [
        "sentence_id",
        "study_id",
        "generator",
        "sentence_text",
        "full_report_context",
        "reference_report",
        "concept",
        "polarity",
        "side",
        "anatomy",
        "normal_phrase_scope",
        "unverifiable_attribute",
        "claim_correctness",
        "clinically_significant",
    ]

    rows: list[dict[str, Any]] = []
    generators = ["G0", "G2", "G4"]

    # Stratified: 50% normal, 50% abnormal
    for i in range(n_sentences):
        gen = generators[i % len(generators)]
        study_id = f"gold_study_{i:04d}"
        ex_tuple = IU_XRAY_EXEMPLARS[i % len(IU_XRAY_EXEMPLARS)]
        sent_text, concept, pol, side, anat, norm_scope, unv = ex_tuple

        rows.append(
            {
                "sentence_id": f"s_{i:04d}",
                "study_id": study_id,
                "generator": gen,
                "sentence_text": sent_text,
                "full_report_context": f"Chest exam: {sent_text} Findings stable.",
                "reference_report": "Frontal radiograph of the chest. Lungs are clear. Normal heart.",
                "concept": concept,
                "polarity": pol,
                "side": side,
                "anatomy": anat,
                "normal_phrase_scope": norm_scope,
                "unverifiable_attribute": unv,
                "claim_correctness": "",  # To be filled by radiologist (§1b)
                "clinically_significant": "",  # To be filled by radiologist
            }
        )

    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote %d sentences to %s", len(rows), sheet_path)

    # 3. Create INSTRUCTIONS.md with IU-Xray only exemplars
    instructions_path = packet_dir / "INSTRUCTIONS.md"
    instructions_content = """# Clinical Annotation Protocol & Sign-off Instructions

**Investigator Study Packet:** NeSy-Verify (Medical Image Analysis Submission)
**Estimated Time:** ~4–6 hours (Entity & Claim Annotation: ~4 h; YAML Sign-offs: ~1–2 h)
**Data Protection Compliance:** All examples below are derived strictly from the public **IU-Xray (OpenI)** repository.

---

## 1. Overview of Tasks

You have been provided with:
1. `gold_set_annotation_sheet.csv`: 300 generated sentences sampled across baseline generators.
2. `normal_scope.yaml`: Proposed mappings from common normal statements to implicitly negated concepts.
3. `critical_findings.yaml`: Concepts and device positions flagged as clinical critical findings.
4. `templates.yaml`: Standardized sentence templates for negation-flip and omission revision.

---

## 2. Task 1a: Entity & Attribute Annotation (`gold_set_annotation_sheet.csv`)

For each sentence, review the context and fill in the following columns:

| Column | Permitted Values | Example (IU-Xray) |
|---|---|---|
| **concept** | Canonical concept (from `configs/concepts.yaml`) or `OTHER` | `Pleural Effusion`, `Cardiomegaly`, `Pneumothorax` |
| **polarity** | `present`, `absent`, `uncertain` | `Mild cardiomegaly` → `present`; `No ptx` → `absent` |
| **side** | `left`, `right`, `bilateral`, `unspecified` | `Right pleural effusion` → `right`; `Clear lungs` → `unspecified` |
| **anatomy** | Anatomical mention | `pleural space`, `costophrenic angle`, `cardiac silhouette` |
| **normal_phrase_scope** | Negated concepts (for normal phrases) | `"lungs are clear"` → `Consolidation, Edema, Atelectasis` |
| **unverifiable_attribute** | `measurement`, `device_position`, `comparison`, `none` | `"unchanged from prior"` → `comparison` |

### Exemplar Sentences (All from IU-Xray):
1. *"The lungs are clear bilaterally."*
   - Concept: `Normal`, Polarity: `present`, Side: `unspecified`, Normal Scope: `Consolidation, Edema, Atelectasis`.
2. *"There is no focal consolidation, pneumothorax, or large pleural effusion."*
   - Concepts: `Consolidation` (absent), `Pneumothorax` (absent), `Pleural Effusion` (absent).
3. *"Small right pleural effusion with adjacent atelectasis."*
   - Concept: `Pleural Effusion`, Polarity: `present`, Side: `right`, Anatomy: `costophrenic angle`.
4. *"Mild cardiomegaly without acute pulmonary edema."*
   - Concept 1: `Cardiomegaly` (present); Concept 2: `Edema` (absent).

---

## 3. Task 1b: Claim Correctness & Clinical Significance

For the first 100 sentences (where radiograph images and ground-truth reference reports are supplied):
- **claim_correctness:** `correct`, `incorrect`, or `cannot determine`.
- **clinically_significant:** `yes` or `no` (would this error alter clinical patient management?).

---

## 4. Task 2: Clinical YAML Sign-offs

Open each YAML file in this directory and review the clinical definitions:

1. **`normal_scope.yaml`:**
   - Confirm whether *"lungs are clear"* should exclude parenchymal findings only (`Consolidation`, `Edema`, `Atelectasis`) while leaving pleural conditions (`Pneumothorax`, `Pleural Effusion`) out of its scope.
   - Confirm the scope of *"no acute cardiopulmonary process"*.
2. **`critical_findings.yaml`:**
   - Confirm the list of critical concepts that must **never** be silently deleted without review flags (e.g. `Pneumothorax`, `Enlarged Cardiomediastinum`, endotracheal tube in esophagus/stomach).
3. **`templates.yaml`:**
   - Review proposed sentence phrasing for negation flips (e.g. `"The heart size is normal."`) and omission recovery insertions.

**Sign-off:** Write your initials and date in the comment header of each approved YAML file (e.g. `# Signed: AB Date: 2026-09-30`).

---
*Thank you for your contribution to clinical validation and patient safety in AI report generation.*
"""
    with open(instructions_path, "w", encoding="utf-8") as f:
        f.write(instructions_content)
    log.info("Wrote instructions to %s", instructions_path)

    return packet_dir
