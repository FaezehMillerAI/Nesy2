#!/usr/bin/env python3
"""Export radiologist packet for clinical validation (Ticket A2-03).

Usage:
  python scripts/export_radiologist_packet.py [--out reports/radiologist_packet]
"""

import argparse
import logging
from pathlib import Path

from nesyv.data.gold_set import export_radiologist_packet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export radiologist annotation packet.")
    parser.add_argument(
        "--out", default="reports/radiologist_packet", help="Destination packet folder"
    )
    parser.add_argument(
        "--n-sentences", type=int, default=300, help="Number of sentences for gold set sheet"
    )
    args = parser.parse_args()

    packet_dir = export_radiologist_packet(
        output_packet_dir=Path(args.out), n_sentences=args.n_sentences
    )
    print(f"\nRadiologist packet exported successfully to: {packet_dir}")
    print("Contents:")
    for f in sorted(packet_dir.iterdir()):
        print(f"  - {f.name} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
