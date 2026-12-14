"""MIMIC-CXR preparation pipeline (Ticket A1-01 / Experiment E1).

Processes official MIMIC-CXR splits into:
  data/mimic/train.jsonl
  data/mimic/val_tune.jsonl
  data/mimic/val_cal.jsonl
  data/mimic/test.jsonl

Schema follows docs/03_METHOD_SPEC.md §2.1.
Compliance:
- Zero report text printed to stdout, stderr, or log files (CLAUDE.md Rule D1).
- Patient-disjointness asserted across all 4 splits.
- Test split generated and locked (CLAUDE.md Rule A2).
"""

from __future__ import annotations

import json
import logging
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from nesyv.data.schemas import ReportItem
from nesyv.data.splits import assert_patient_disjoint, assign_val_split, save_split_stats

log = logging.getLogger("nesyv.data.prep_mimic")

# Section regex patterns following MIT-LCP mimic-cxr section parser
_PATTERNS = {
    "findings": re.compile(
        r"(?:FINDINGS|FINDINGS AND IMPRESSION|FINDINGS/IMPRESSION)[:\s]+(.*?)(?=\n\s*(?:IMPRESSION|RECOMMENDATION|NOTIFICATION|CONCLUSION|ADDENDUM|COMMENT)|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    "impression": re.compile(
        r"(?:IMPRESSION|CONCLUSIONS?|SUMMARY)[:\s]+(.*?)(?=\n\s*(?:RECOMMENDATION|NOTIFICATION|ADDENDUM|COMMENT)|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    "indication": re.compile(
        r"(?:INDICATION|CLINICAL HISTORY|HISTORY|REASON FOR EXAM(?:INATION)?|CLINICAL INDICATION)[:\s]+(.*?)(?=\n\s*(?:TECHNIQUE|COMPARISON|FINDINGS|IMPRESSION)|$)",
        re.DOTALL | re.IGNORECASE,
    ),
}


def parse_report_sections(report_text: str) -> dict[str, str]:
    """Extract findings, impression, and indication sections from report text."""
    sections = {"findings": "", "impression": "", "indication": ""}
    for key, pattern in _PATTERNS.items():
        m = pattern.search(report_text)
        if m:
            clean_text = m.group(1).strip()
            # Clean up whitespace
            clean_text = re.sub(r"\s+", " ", clean_text)
            sections[key] = clean_text
    # Fallback if both findings and impression are empty: use full text as findings
    if not sections["findings"] and not sections["impression"]:
        clean_text = re.sub(r"\s+", " ", report_text.strip())
        sections["findings"] = clean_text
    return sections


def load_synthetic_fixtures(fixture_path: Path) -> list[dict[str, Any]]:
    """Load synthetic reports fixture for testing without dataset access."""
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")
    with open(fixture_path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("reports", [])


def prepare_mimic(
    secure_data_root: Path | str | None = None,
    output_dir: Path | str = "data/mimic",
    use_fixtures: bool = False,
    stats_out: Path | str = "results/E1/split_stats.json",
) -> dict[str, Any]:
    """Run the MIMIC-CXR preparation pipeline.

    Args:
        secure_data_root: Root directory of secure_data (if None, reads $SECURE_DATA)
        output_dir: Destination folder for jsonl files
        use_fixtures: If True, uses synthetic fixtures instead of disk dataset
        stats_out: Destination path for split_stats.json

    Returns:
        Summary statistics dictionary (counts and validation status only).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if secure_data_root is None:
        env_val = os.environ.get("SECURE_DATA", "")
        secure_data_root = Path(env_val).expanduser() if env_val else None
    else:
        secure_data_root = Path(secure_data_root).expanduser()

    # Determine if real data exists
    has_real_data = False
    if secure_data_root and secure_data_root.is_dir() and not use_fixtures:
        jpg_dir = secure_data_root / "mimic-cxr-jpg"
        split_f = jpg_dir / "mimic-cxr-2.0.0-split.csv.gz"
        meta_f = jpg_dir / "mimic-cxr-2.0.0-metadata.csv.gz"
        if split_f.exists() and meta_f.exists():
            has_real_data = True

    split_items: dict[str, list[ReportItem]] = {
        "train": [],
        "val_tune": [],
        "val_cal": [],
        "test": [],
    }
    split_subjects: dict[str, set[str]] = {
        "train": set(),
        "val_tune": set(),
        "val_cal": set(),
        "test": set(),
    }

    if has_real_data and secure_data_root is not None:
        log.info("Processing official MIMIC-CXR dataset from %s", secure_data_root)
        jpg_dir = secure_data_root / "mimic-cxr-jpg"
        split_df = pd.read_csv(jpg_dir / "mimic-cxr-2.0.0-split.csv.gz")
        meta_df = pd.read_csv(
            jpg_dir / "mimic-cxr-2.0.0-metadata.csv.gz",
            usecols=["dicom_id", "ViewPosition"],
        )
        df = split_df.merge(meta_df, on="dicom_id", how="left")

        chex_file = jpg_dir / "mimic-cxr-2.0.0-chexpert.csv.gz"
        chex_df = pd.read_csv(chex_file) if chex_file.exists() else None
        chex_dict: dict[int, dict[str, Any]] = {}
        if chex_df is not None:
            chex_cols = [c for c in chex_df.columns if c not in ("subject_id", "study_id")]
            raw_dict = chex_df.set_index("study_id")[chex_cols].to_dict(orient="index")
            for sid_k, lab_dict in raw_dict.items():
                chex_dict[int(sid_k)] = {
                    c: (0.0 if pd.isna(v) else float(v)) for c, v in lab_dict.items()
                }

        # Open reports archive if present
        reports_zip_path = secure_data_root / "mimic-cxr-reports" / "mimic-cxr-reports.zip"
        zip_ref = zipfile.ZipFile(reports_zip_path) if reports_zip_path.exists() else None

        # Filter: PA or AP views
        df_frontal = df[df["ViewPosition"].isin(["PA", "AP"])].copy()

        for r in df_frontal.itertuples():
            sub_id = f"p{r.subject_id}"
            study_id = f"s{r.study_id}"
            view = str(r.ViewPosition)
            split_raw = str(r.split)

            # Assign split
            if split_raw == "train":
                target_split = "train"
            elif split_raw == "validate":
                target_split = assign_val_split(sub_id)
            elif split_raw == "test":
                target_split = "test"
            else:
                continue

            # Read report text from zip if available
            report_text = ""
            if zip_ref:
                report_arc = f"files/p{str(r.subject_id)[:2]}/{sub_id}/{study_id}.txt"
                try:
                    with zip_ref.open(report_arc) as rf:
                        report_text = rf.read().decode("utf-8", errors="ignore")
                except KeyError:
                    pass

            sections = (
                parse_report_sections(report_text)
                if report_text
                else {"findings": "", "impression": "", "indication": ""}
            )
            rel_img = f"files/p{str(r.subject_id)[:2]}/{sub_id}/{study_id}/{r.dicom_id}.jpg"
            labels = chex_dict.get(int(r.study_id), {})

            item = ReportItem(
                study_id=study_id,
                subject_id=sub_id,
                dataset="mimic",
                split=target_split,
                image_path=rel_img,
                view=view,
                findings=sections["findings"],
                impression=sections["impression"],
                indication=sections["indication"],
                chexpert_labels=labels,
            )
            split_items[target_split].append(item)
            split_subjects[target_split].add(sub_id)

        if zip_ref:
            zip_ref.close()

    else:
        log.info("Processing using synthetic fixtures (dry-run / testing mode)")
        fixture_path = Path("tests/fixtures/synthetic_reports.json")
        raw_reports = load_synthetic_fixtures(fixture_path)

        # Distribute synthetic reports deterministically across splits
        # 30 reports -> 15 train, 5 val_tune, 5 val_cal, 5 test
        for idx, rep in enumerate(raw_reports):
            sub_id = f"p1000{idx:04d}"
            study_id = rep.get("study_id", f"s5000{idx:04d}")
            if idx < 15:
                target_split = "train"
            elif idx < 20:
                target_split = "val_tune"
            elif idx < 25:
                target_split = "val_cal"
            else:
                target_split = "test"

            # Parse synthetic sections from ground truth reference
            full_text = rep.get("reference", rep.get("report", ""))
            sections = parse_report_sections(full_text)
            chex_labels = rep.get("chexpert_labels")
            if chex_labels is None:
                chex_labels = {"Cardiomegaly": 1.0 if "cardiomegaly" in full_text.lower() else 0.0}

            item = ReportItem(
                study_id=study_id,
                subject_id=sub_id,
                dataset="mimic",
                split=target_split,
                image_path=f"files/p10/{sub_id}/{study_id}/synthetic_{idx}.jpg",
                view="PA",
                findings=sections["findings"],
                impression=sections["impression"],
                indication=sections["indication"],
                chexpert_labels=chex_labels,
            )
            split_items[target_split].append(item)
            split_subjects[target_split].add(sub_id)

    # Assert patient disjointness across splits
    assert_patient_disjoint(split_subjects)

    # Write output JSONL files
    written_counts: dict[str, int] = {}
    for split_name, items in split_items.items():
        file_path = out_dir / f"{split_name}.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item.to_dict()) + "\n")
        written_counts[split_name] = len(items)

    stats: dict[str, Any] = {
        "dataset": "mimic_cxr",
        "mode": "real_physionet" if has_real_data else "synthetic_fixtures",
        "counts": written_counts,
        "unique_patients": {k: len(v) for k, v in split_subjects.items()},
        "patient_disjoint": True,
        "views": "frontal_PA_AP",
    }

    # Save to stats file
    save_split_stats(stats, out_path=stats_out)
    log.info("MIMIC prep complete: %s", written_counts)
    return stats
