#!/usr/bin/env python3
"""Thin CLI wrapper for MIMIC-CXR data preparation (Ticket A1-01).

Usage:
  python scripts/prep_mimic.py [--fixtures] [--out-dir data/mimic]
"""

import argparse
import logging
from pathlib import Path

from nesyv.data.prep_mimic import prepare_mimic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MIMIC-CXR dataset into JSONL splits.")
    parser.add_argument("--secure-data", default=None, help="Path to secure_data root directory")
    parser.add_argument("--out-dir", default="data/mimic", help="Output directory for JSONL files")
    parser.add_argument("--fixtures", action="store_true", help="Force synthetic fixture mode")
    parser.add_argument(
        "--stats-out", default="results/E1/split_stats.json", help="Path to output split_stats.json"
    )
    args = parser.parse_args()

    stats = prepare_mimic(
        secure_data_root=args.secure_data,
        output_dir=Path(args.out_dir),
        use_fixtures=args.fixtures,
        stats_out=Path(args.stats_out),
    )
    print("MIMIC-CXR preparation complete:")
    print(f"  Counts per split: {stats['counts']}")
    print(f"  Unique patients:  {stats['unique_patients']}")
    print(f"  Patient disjoint: {stats['patient_disjoint']}")


if __name__ == "__main__":
    main()
