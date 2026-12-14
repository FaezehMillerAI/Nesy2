#!/usr/bin/env python3
"""Step 7b: ReXGradient-160K, PUBLIC TEST split only (external multi-site test set for E17).

Prerequisites: accept the dataset licence on https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K
with your HF account, then `export HF_TOKEN=hf_...` (or `huggingface-cli login`). pip install huggingface_hub.

Usage:
  python3 07_download_rexgradient_test.py --list                 # show the repo layout (file names/counts only)
  python3 07_download_rexgradient_test.py                        # download files whose path contains 'test'
  python3 07_download_rexgradient_test.py --pattern "*test*" --pattern "*.md"   # custom patterns
The repo layout may change; ALWAYS run --list first and adjust --pattern so you get only the public test split
(10,000 studies) plus its report/metadata files, and NOT train/valid.
"""

import argparse
import collections
import os
import sys
from pathlib import Path

REPO = "rajpurkarlab/ReXGradient-160K"
ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true")
ap.add_argument("--pattern", action="append", help="glob pattern(s) passed to allow_patterns")
a = ap.parse_args()

try:
    from huggingface_hub import list_repo_files, snapshot_download
except ImportError:
    sys.exit("pip install huggingface_hub")
root = Path(os.environ.get("SECURE_DATA", "")).expanduser()
if not root.is_dir():
    sys.exit("Set SECURE_DATA first.")
token = os.environ.get("HF_TOKEN")

files = list_repo_files(REPO, repo_type="dataset", token=token)
if a.list:
    tops = collections.Counter(f.split("/")[0] for f in files)
    print(f"{len(files)} files in {REPO}. Top-level entries (name: file count):")
    for k, v in sorted(tops.items()):
        print(f"  {k}: {v}")
    print(
        "Non-image files:",
        [f for f in files if not f.lower().endswith((".png", ".jpg", ".jpeg", ".dcm"))][:50],
    )
    sys.exit(0)

patterns = a.pattern or ["*test*", "*Test*", "README*", "*.md", "LICENSE*"]
selected = [
    f for f in files if any(Path(f).match(p) or p.strip("*").lower() in f.lower() for p in patterns)
]
if any(
    ("train" in f.lower() or "valid" in f.lower()) and "test" not in f.lower() for f in selected
):
    print("WARNING: selection includes train/valid files. Refine --pattern after running --list.")
print(f"Downloading {len(selected)} of {len(files)} files -> {root / 'rexgradient'}")
snapshot_download(
    REPO,
    repo_type="dataset",
    token=token,
    local_dir=str(root / "rexgradient"),
    allow_patterns=patterns,
)
print("Done. Now run: python3 scripts/data/05_verify.py --stage all")
