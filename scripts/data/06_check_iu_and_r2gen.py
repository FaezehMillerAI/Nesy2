#!/usr/bin/env python3
"""Step 7: check the manually downloaded R2Gen packages.
Expected layout:
  secure_data/iu_xray/annotation.json + secure_data/iu_xray/images/...
  secure_data/r2gen/mimic_cxr/annotation.json   (contains MIMIC report text -> keep in secure_data)
Prints counts only.
"""

import json
import os
import sys
from pathlib import Path

root = Path(os.environ.get("SECURE_DATA", "")).expanduser()
iu = root / "iu_xray"
ann = iu / "annotation.json"
if not ann.exists():
    sys.exit(f"Missing {ann}. See docs/DATA_ACQUISITION.md Step 7.")
d = json.loads(ann.read_text())
counts = {k: len(v) for k, v in d.items()}
print("IU-Xray reports per split:", counts, "(expected train 2069 / val 296 / test 590)")
missing = 0
n_img = 0
for split, items in d.items():
    for it in items:
        for p in it.get("image_path", []):
            n_img += 1
            missing += not (iu / "images" / p).is_file()
print(f"IU images referenced: {n_img}, missing: {missing}")
m = root / "r2gen" / "mimic_cxr" / "annotation.json"
if m.exists():
    dm = json.loads(m.read_text())
    print("R2Gen MIMIC annotation per split:", {k: len(v) for k, v in dm.items()})
else:
    print("R2Gen MIMIC annotation.json not found (optional but recommended for building T_M*).")
