#!/usr/bin/env python3
"""Verify what has been downloaded and write secure_data/data_inventory.json (aggregate counts only, no text).
Usage: python3 05_verify.py [--stage valtest|train|all]
"""

import argparse
import json
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="all")
a = ap.parse_args()
root = Path(os.environ.get("SECURE_DATA", "")).expanduser()
if not root.is_dir():
    sys.exit("Set SECURE_DATA first.")
here = Path(__file__).parent
man = root / "manifests"
inv_path = root / "data_inventory.json"
inv = json.loads(inv_path.read_text()) if inv_path.exists() else {}


def count_present(base, lst):
    rels = [line.strip() for line in open(lst) if line.strip()]
    return sum((base / r).is_file() and (base / r).stat().st_size > 0 for r in rels), len(rels)


def can_open(base, lst, n=100):
    from PIL import Image

    rels = [line.strip() for line in open(lst) if line.strip()]
    rels = [r for r in rels if (base / r).is_file()]
    ok = 0
    for r in random.Random(0).sample(rels, min(n, len(rels))):
        try:
            with Image.open(base / r) as im:
                im.verify()
                ok += 1
        except Exception:
            pass
    return ok, min(n, len(rels))


if a.stage in ("valtest", "all"):
    lst = man / "mimic_valtest_all.txt"
    if lst.exists():
        have, total = count_present(root / "mimic-cxr-jpg", lst)
        rc = subprocess.call(
            [
                sys.executable,
                str(here / "verify_checksums.py"),
                "--root",
                str(root / "mimic-cxr-jpg"),
                "--list",
                str(lst),
                "--sums",
                str(root / "mimic-cxr-jpg" / "SHA256SUMS.txt"),
            ]
        )
        o, n = can_open(root / "mimic-cxr-jpg", lst)
        inv["mimic_valtest"] = {
            "present": have,
            "expected": total,
            "checksums_ok": rc == 0,
            "open_ok": f"{o}/{n}",
        }

if a.stage in ("train", "all"):
    tops = sorted(man.glob("mimic_train_frontal_p*.txt"))
    tr = {}
    for lst in tops:
        have, total = count_present(root / "mimic-cxr-jpg-512", lst)
        tr[lst.stem[-3:]] = {"present_resized": have, "expected": total}
    inv["mimic_train_frontal_512"] = tr

if a.stage == "all":
    z = root / "mimic-cxr-reports" / "mimic-cxr-reports.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            inv["mimic_reports_txt_files"] = sum(n.endswith(".txt") for n in zf.namelist())
    for name in [
        "chest-imagenome",
        "rexval",
        "rexerr",
        "ms-cxr",
        "iu_xray",
        "r2gen",
        "rexgradient",
    ]:
        d = root / name
        if d.exists():
            files = [p for p in d.rglob("*") if p.is_file()]
            inv[name] = {
                "files": len(files),
                "size_gb": round(sum(p.stat().st_size for p in files) / 1e9, 2),
            }
        else:
            inv[name] = "MISSING"

inv_path.write_text(json.dumps(inv, indent=2))
print(json.dumps(inv, indent=2))
print(f"Inventory written to {inv_path} (counts only; safe to share with the agent).")
