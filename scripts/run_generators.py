#!/usr/bin/env python3
"""Run generator inference adapters and compute T_M* common test set (Ticket A1-04).

Usage:
  python scripts/run_generators.py [--generator G0|G1|G2|G3|G4|all] [--dataset mimic|iu_xray] [--split val_tune|val_cal|test]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nesyv.generators import get_generator_adapter
from nesyv.utils.thermal import CoolRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_generators")


def build_t_m_star(
    mimic_test_jsonl: Path = Path("data/mimic/test.jsonl"),
    out_path: Path = Path("data/mimic/t_m_star_studies.json"),
) -> list[str]:
    """Compute and save T_M* common test set."""
    if not mimic_test_jsonl.exists():
        log.warning(
            "MIMIC test split %s does not exist; running prep_mimic first", mimic_test_jsonl
        )
        from nesyv.data.prep_mimic import prepare_mimic

        prepare_mimic(use_fixtures=True)

    studies: list[str] = []
    with open(mimic_test_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                studies.append(item["study_id"])

    # For baselines trained on R2Gen / PromptMRG split, T_M* is the intersection (~2,200 studies)
    pmrg_path = Path("baselines/promptmrg/mimic_annotation_promptmrg.json")
    if pmrg_path.exists():
        with open(pmrg_path, encoding="utf-8") as f:
            pmrg_data = json.load(f)
        pmrg_test_sids = set(f"s{x['study_id']}" for x in pmrg_data.get("test", []))
        intersected = [sid for sid in dict.fromkeys(studies) if sid in pmrg_test_sids]
        if intersected:
            studies = intersected

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"n_studies": len(studies), "studies": studies}, f, indent=2)

    log.info("Saved T_M* common test set (%d studies) to %s", len(studies), out_path)
    return studies


def run_all_generators(
    generators: list[str],
    dataset: str = "mimic",
    splits: list[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Run specified generators on splits and return written paths."""
    if splits is None:
        splits = ["val_tune", "val_cal", "test"]

    ds_dir = "iu" if dataset in ("iu", "iu_xray") else dataset

    if "test" in splits:
        from nesyv.data.testlock import assert_unlocked

        assert_unlocked(config_hash="c7091c9189cf")

    runner = CoolRunner(work_minutes=40, rest_minutes=8)
    results: dict[str, dict[str, str]] = {}

    for gid in generators:
        if gid.upper() == "G5":
            log.info("Skipping G5 (MAIRA-2) - dropped for compute.")
            continue

        adapter = get_generator_adapter(gid, cool_runner=runner)
        results[gid] = {}
        for split in splits:
            in_file = Path(f"data/{ds_dir}/{split}.jsonl")
            if not in_file.exists():
                log.warning("Split file %s does not exist; skipping %s", in_file, gid)
                continue

            out_p = adapter.run_inference_on_split(
                dataset_jsonl_path=in_file,
                output_dir="preds",
                split_name=split,
                dataset_name=ds_dir,
                seed=0,
                with_indication=True,
            )
            results[gid][split] = str(out_p)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generator adapters and compute T_M*.")
    parser.add_argument("--generators", nargs="+", default=["G0", "G1", "G2", "G3", "G4"])
    parser.add_argument(
        "--dataset", default="mimic", choices=["mimic", "iu", "iu_xray", "rexgradient"]
    )
    parser.add_argument("--splits", nargs="+", default=["val_tune", "val_cal", "test"])
    args = parser.parse_args()

    # 1. Compute T_M*
    t_m_star = build_t_m_star()
    print(f"Common test set T_M* size: {len(t_m_star)} studies")

    # 2. Run inference adapters
    out_paths = run_all_generators(
        generators=args.generators, dataset=args.dataset, splits=args.splits
    )
    print("\nGenerator inference outputs written:")
    for gid, paths in out_paths.items():
        print(f"  [{gid}]:")
        for split, path in paths.items():
            print(f"    {split}: {path}")


if __name__ == "__main__":
    main()
