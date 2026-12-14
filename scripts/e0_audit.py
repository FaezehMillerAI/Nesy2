#!/usr/bin/env python3
"""Thin CLI wrapper for E0 Audit (Gate G0)."""

from __future__ import annotations

import logging
from pathlib import Path

from nesyv.eval.audit import run_e0_audit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("e0_audit_cli")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    log.info("Executing E0 Audit...")
    run_e0_audit(repo_root)
    print("\n" + "=" * 60)
    print("GATE G0 AUDIT COMPLETE: reports/GATE_0.md written.")
    print("=" * 60)


if __name__ == "__main__":
    main()
