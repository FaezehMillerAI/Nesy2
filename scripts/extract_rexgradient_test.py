#!/usr/bin/env python3
"""Streaming extractor for ReXGradient-160K Public Test split images.

Extracts only the images referenced in test_metadata.json (17,029 images across 10,000 studies)
directly from the multi-part Zstandard archives (deid_png.part00 - deid_png.part09)
without creating a 145 GB intermediate concatenated archive on disk.

Usage:
    .venv/bin/python scripts/extract_rexgradient_test.py
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Set

import zstandard as zstd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("extract_rexgradient_test")


class MultiFileReader(io.RawIOBase):
    """Seamlessly chains multiple file parts into a single continuous readable byte stream."""

    def __init__(self, file_paths: list[Path]) -> None:
        self.file_paths = file_paths
        self.current_idx = 0
        self.current_file = open(file_paths[0], "rb") if file_paths else None
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        while self.current_file:
            n = self.current_file.readinto(b)
            if n > 0:
                self.bytes_read += n
                return n
            self.current_file.close()
            self.current_idx += 1
            if self.current_idx < len(self.file_paths):
                log.info(
                    "Switching to next part: %s (part %d of %d)",
                    self.file_paths[self.current_idx].name,
                    self.current_idx + 1,
                    len(self.file_paths),
                )
                self.current_file = open(self.file_paths[self.current_idx], "rb")
            else:
                self.current_file = None
                return 0
        return 0

    def close(self) -> None:
        if self.current_file:
            self.current_file.close()
            self.current_file = None


def load_test_targets(meta_path: Path) -> tuple[Set[str], Set[str]]:
    """Extract set of relative image paths and instance filenames from test metadata."""
    log.info("Loading target test image paths from %s...", meta_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    target_paths: Set[str] = set()
    target_instances: Set[str] = set()

    for sid, info in meta.items():
        for p in info.get("ImagePath", []):
            clean_p = p.replace("../", "").lstrip("/")
            target_paths.add(clean_p)
            target_instances.add(clean_p.split("/")[-1])

    log.info(
        "Loaded %d target test images across %d studies.",
        len(target_paths),
        len(meta),
    )
    return target_paths, target_instances


def extract_rexgradient_test_split(
    rex_dir: Path | str = "ReXGradient-160K",
    output_dir: Path | str = "ReXGradient-160K",
) -> None:
    rex_path = Path(rex_dir)
    out_path = Path(output_dir)
    meta_path = rex_path / "test_metadata.json"

    if not meta_path.exists():
        sys.exit(f"Missing metadata file: {meta_path}")

    target_paths, target_instances = load_test_targets(meta_path)
    total_targets = len(target_paths)

    part_files = sorted(rex_path.glob("deid_png.part*"))
    if not part_files:
        sys.exit(f"No deid_png.part* files found in {rex_path}")

    log.info("Found %d archive part files totaling %.2f GB.", len(part_files), sum(p.stat().st_size for p in part_files) / (1024**3))

    # Check already extracted files (resumable)
    already_extracted: Set[str] = set()
    for rel_p in target_paths:
        dest_file = out_path / rel_p
        if dest_file.is_file() and dest_file.stat().st_size > 0:
            already_extracted.add(rel_p)

    log.info("Already extracted: %d / %d images.", len(already_extracted), total_targets)
    if len(already_extracted) == total_targets:
        log.info("All %d test images are already extracted. Nothing to do!", total_targets)
        return

    multi_stream = MultiFileReader(part_files)
    dctx = zstd.ZstdDecompressor()
    zstd_stream = dctx.stream_reader(multi_stream)

    extracted_count = len(already_extracted)
    t0 = time.time()
    last_log_time = t0
    scanned_members = 0

    log.info("Starting streaming extraction...")
    try:
        with tarfile.open(fileobj=zstd_stream, mode="r|*") as tar:
            for member in tar:
                scanned_members += 1
                clean_name = member.name.replace("../", "").lstrip("./")
                fname = clean_name.split("/")[-1]

                if fname in target_instances or clean_name in target_paths:
                    dest_file = out_path / clean_name
                    if dest_file.is_file() and dest_file.stat().st_size == member.size:
                        continue

                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    f_in = tar.extractfile(member)
                    if f_in is not None:
                        with open(dest_file, "wb") as f_out:
                            while chunk := f_in.read(1024 * 1024):
                                f_out.write(chunk)

                    extracted_count += 1

                    if extracted_count % 500 == 0 or (time.time() - last_log_time) > 10.0:
                        elapsed = time.time() - t0
                        rate = (extracted_count - len(already_extracted)) / max(1e-3, elapsed)
                        mb_read = multi_stream.bytes_read / (1024**2)
                        log.info(
                            "Progress: %d / %d images extracted (%.1f%%) | %.1f img/s | Read %.1f MB | Scanned %d tar members",
                            extracted_count,
                            total_targets,
                            (extracted_count / total_targets) * 100,
                            rate,
                            mb_read,
                            scanned_members,
                        )
                        last_log_time = time.time()

                    if extracted_count >= total_targets:
                        log.info("Successfully extracted all %d target test images!", total_targets)
                        break

    except Exception as e:
        log.error("Extraction encountered error: %s", e)
        raise

    total_time = time.time() - t0
    log.info(
        "Finished extraction: %d / %d test images in %.2f seconds (%.1f img/s).",
        extracted_count,
        total_targets,
        total_time,
        extracted_count / max(1e-3, total_time),
    )


if __name__ == "__main__":
    extract_rexgradient_test_split()
