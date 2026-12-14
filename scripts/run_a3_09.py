#!/usr/bin/env python3
"""Runner for Phase A3-09: Ablations (E11), Edit Safety (E12), and Efficiency (E14) on val."""

import logging

from nesyv.eval.ablations import run_e11_ablations
from nesyv.eval.edit_safety import run_e12_edit_safety
from nesyv.eval.efficiency import run_e14_efficiency

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_a3_09")


def main() -> None:
    log.info("=== Running Experiment E11: Ablation Study ===")
    run_e11_ablations()

    log.info("\n=== Running Experiment E12: Edit Safety & Copy Analysis ===")
    run_e12_edit_safety()

    log.info("\n=== Running Experiment E14: Efficiency Benchmark ===")
    run_e14_efficiency()

    log.info("\nAll Phase A3-09 experiments successfully completed on val_tune!")


if __name__ == "__main__":
    main()
