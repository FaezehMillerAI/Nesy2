#!/usr/bin/env python3
"""Thin CLI wrapper for Chest ImaGenome data preparation (Ticket A1-03).

Usage:
  python scripts/prep_imagenome.py [--fixtures] [--out-dir data/imagenome]
"""

import argparse
import logging
from pathlib import Path

from nesyv.data.prep_imagenome import prepare_imagenome

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Chest ImaGenome dataset into JSONL splits."
    )
    parser.add_argument("--secure-data", default=None, help="Path to secure_data root directory")
    parser.add_argument(
        "--out-dir", default="data/imagenome", help="Output directory for JSONL files"
    )
    parser.add_argument("--fixtures", action="store_true", help="Force synthetic fixture mode")
    parser.add_argument(
        "--stats-out", default="results/E1/split_stats.json", help="Path to output split_stats.json"
    )
    args = parser.parse_args()

    stats = prepare_imagenome(
        secure_data_root=args.secure_data,
        output_dir=Path(args.out_dir),
        use_fixtures=args.fixtures,
        stats_out=Path(args.stats_out),
    )
    print("Chest ImaGenome preparation complete:")
    print(f"  Official MIMIC reassigned: {stats['official_mimic_reassigned']}")
    print(f"  Split counts:              {stats['split_counts']}")
    print(f"  Gold subset counts:        {stats['gold_subset_counts']}")
    print(f"  Total boxes exported:      {stats['total_boxes_exported']}")
    print(f"  Total triples exported:    {stats['total_triples_exported']}")


if __name__ == "__main__":
    main()
