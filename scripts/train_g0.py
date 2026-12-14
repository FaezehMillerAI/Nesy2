#!/usr/bin/env python3
"""Thin CLI wrapper for G0 Vision-T5 retraining sweep (Ticket A1-05).

Usage:
  python scripts/train_g0.py [--val-tune data/mimic/val_tune.jsonl] [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nesyv.generators.g0_visiont5.train import run_g0_retraining_sweep

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run G0 Vision-T5 retraining and evaluation sweep."
    )
    parser.add_argument(
        "--val-tune", default="data/mimic/val_tune.jsonl", help="Path to val_tune.jsonl"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="List of seeds to evaluate"
    )
    parser.add_argument(
        "--out-metrics", default="results/E1/g0_val_metrics.json", help="Destination metrics path"
    )
    args = parser.parse_args()

    results = run_g0_retraining_sweep(
        val_tune_path=Path(args.val_tune),
        seeds=args.seeds,
        out_metrics_path=Path(args.out_metrics),
    )
    print("\nG0 Vision-T5 Retraining Sweep Complete:")
    for config_key, res in results.items():
        m = res["mean_metrics"]
        print(
            f"  {config_key:<35}: BLEU-4={m['bleu_4']:.3f}, ROUGE-L={m['rouge_l']:.3f}, BLEU-1={m['bleu_1']:.3f}"
        )


if __name__ == "__main__":
    main()
