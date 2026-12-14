#!/usr/bin/env python3
"""Thin CLI wrapper for IU-Xray data preparation (Ticket A1-02).

Usage:
  python scripts/prep_iu.py [--fixtures] [--out-dir data/iu]
"""

import argparse
import logging
from pathlib import Path

from nesyv.data.prep_iu import prepare_iu

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IU-Xray dataset into JSONL splits.")
    parser.add_argument("--secure-data", default=None, help="Path to secure_data root directory")
    parser.add_argument("--out-dir", default="data/iu", help="Output directory for JSONL files")
    parser.add_argument("--fixtures", action="store_true", help="Force synthetic fixture mode")
    parser.add_argument(
        "--stats-out", default="results/E1/split_stats.json", help="Path to output split_stats.json"
    )
    args = parser.parse_args()

    stats = prepare_iu(
        secure_data_root=args.secure_data,
        output_dir=Path(args.out_dir),
        use_fixtures=args.fixtures,
        stats_out=Path(args.stats_out),
    )
    print("IU-Xray preparation complete:")
    print(f"  Actual counts:     {stats['actual_counts']}")
    print(f"  Expected R2Gen:    {stats['expected_counts']}")
    print(f"  Matches R2Gen:     {stats['counts_match_r2gen']}")
    print(f"  Patient disjoint:  {stats['patient_disjoint']}")


if __name__ == "__main__":
    main()
