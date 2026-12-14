#!/usr/bin/env python3
"""Step 4: build download lists from the official split + metadata CSVs.

Writes (relative paths like files/p10/p10000032/s50414267/<dicom_id>.jpg):
  manifests/mimic_valtest_all.txt        all views, official validate+test (original resolution)
  manifests/mimic_train_frontal_pXX.txt  PA/AP views, official train, one list per top folder p10..p19
  manifests/manifest_counts.json         counts only (no patient data)
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

root = Path(os.environ.get("SECURE_DATA", "")).expanduser()
if not root.is_dir():
    sys.exit("Set SECURE_DATA to your secure_data folder first.")
jpg = root / "mimic-cxr-jpg"
split_f, meta_f = jpg / "mimic-cxr-2.0.0-split.csv.gz", jpg / "mimic-cxr-2.0.0-metadata.csv.gz"
for f in (split_f, meta_f):
    if not f.exists():
        sys.exit(f"Missing {f.name}. Run 01_download_small_files.sh first.")

split = pd.read_csv(split_f)
meta = pd.read_csv(meta_f, usecols=["dicom_id", "ViewPosition"])
df = split.merge(meta, on="dicom_id", how="left")
assert len(df) == len(split), "metadata join changed row count"


def rel(r):
    s = str(r.subject_id)
    return f"files/p{s[:2]}/p{s}/s{r.study_id}/{r.dicom_id}.jpg"


df["rel"] = [rel(r) for r in df.itertuples()]
out = root / "manifests"
out.mkdir(exist_ok=True)

valtest = df[df.split.isin(["validate", "test"])]
(out / "mimic_valtest_all.txt").write_text("\n".join(valtest.rel) + "\n")

train_f = df[(df.split == "train") & (df.ViewPosition.isin(["PA", "AP"]))].copy()
train_f["top"] = train_f.rel.str.slice(6, 9)  # "p10".."p19"
counts = {
    "validate_all_views": int((df.split == "validate").sum()),
    "test_all_views": int((df.split == "test").sum()),
    "train_frontal_total": int(len(train_f)),
    "train_frontal_by_folder": {},
}
for top, g in sorted(train_f.groupby("top")):
    (out / f"mimic_train_frontal_{top}.txt").write_text("\n".join(g.rel) + "\n")
    counts["train_frontal_by_folder"][top] = int(len(g))

# patient-disjointness sanity check of the official split
pats = df.groupby("split").subject_id.apply(set)
overlap = {f"{a}&{b}": len(pats[a] & pats[b]) for a in pats.index for b in pats.index if a < b}
counts["patient_overlap_between_splits"] = overlap
(out / "manifest_counts.json").write_text(json.dumps(counts, indent=2))
print(json.dumps(counts, indent=2))
if any(overlap.values()):
    print("WARNING: patients overlap between official splits. Tell the agent (Gate G1).")
