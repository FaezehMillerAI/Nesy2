#!/usr/bin/env python3
"""Verify downloaded files against PhysioNet's SHA256SUMS.txt. Exit code 1 if any file is missing or bad."""

import argparse
import hashlib
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--list", required=True)
ap.add_argument("--sums", required=True)
ap.add_argument("--delete-bad", action="store_true")
a = ap.parse_args()

want = {line.strip() for line in open(a.list) if line.strip()}
sums = {}
with open(a.sums) as f:
    for line in f:
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[1] in want:
            sums[parts[1]] = parts[0]

missing = bad = nosum = 0
for rel in want:
    p = Path(a.root) / rel
    if not p.is_file() or p.stat().st_size == 0:
        missing += 1
        continue
    if rel not in sums:
        nosum += 1
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sums[rel]:
        bad += 1
        if a.delete_bad:
            p.unlink()
print(
    f"  checksum: ok={len(want) - missing - bad - nosum} missing={missing} bad={bad} no_checksum_entry={nosum}"
)
sys.exit(1 if (missing or bad) else 0)
