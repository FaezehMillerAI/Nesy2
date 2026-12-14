#!/usr/bin/env python3
"""Resize JPGs so the longest side == --size (never upsamples), keeping relative paths. Grayscale kept."""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

from PIL import Image


def work(args):
    src, dst, size = args
    if dst.exists() and dst.stat().st_size > 0:
        return 0
    try:
        with Image.open(src) as im:
            im = im.convert("L")
            w, h = im.size
            s = size / max(w, h)
            if s < 1:
                im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp.jpg")
            im.save(tmp, "JPEG", quality=95)
            os.replace(tmp, dst)
        return 0
    except Exception as e:  # corrupt/missing source
        print(f"  resize failed: {src.name}: {type(e).__name__}")
        return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )  # half the cores: cooler laptop
    a = ap.parse_args()
    rels = [line.strip() for line in open(a.list) if line.strip()]
    jobs = [(Path(a.src) / r, Path(a.dst) / r, a.size) for r in rels if (Path(a.src) / r).exists()]
    with Pool(a.workers) as p:
        fails = sum(p.imap_unordered(work, jobs, chunksize=64))
    print(
        f"  resized {len(jobs) - fails}/{len(rels)} (failures: {fails}, missing sources: {len(rels) - len(jobs)})"
    )
