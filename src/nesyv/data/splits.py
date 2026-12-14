"""Split protocol and patient-disjointness assertions (docs/01_EXPERIMENT_PLAN.md §E1).

MIMIC validation split:
- 50/50 split of official validation subjects into val_tune and val_cal.
- Strict patient-level separation: no subject_id may appear in more than one split.

Test sets:
- T_M: official test set filtered by inclusion criteria.
- T_M*: intersection of T_M and baseline checkpoints' own test study IDs (common test set).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

log = logging.getLogger("nesyv.data.splits")


def assign_val_split(subject_id: str, seed: int = 0, ratio_tune: float = 0.5) -> str:
    """Deterministically assign a validation subject to val_tune or val_cal using a hash.

    Args:
        subject_id: Subject/patient identifier (e.g. 'p10000032')
        seed: Random seed used in hash salt
        ratio_tune: Proportion assigned to val_tune (default 0.5)

    Returns:
        'val_tune' or 'val_cal'
    """
    key = f"{seed}_{subject_id}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    val = int(digest[:8], 16) / 0xFFFFFFFF
    return "val_tune" if val < ratio_tune else "val_cal"


def assert_patient_disjoint(split_subjects: dict[str, set[str]]) -> None:
    """Assert that patient sets across splits are strictly pairwise disjoint.

    Args:
        split_subjects: Mapping from split name to set of subject_ids.

    Raises:
        AssertionError: If any two splits share one or more patient IDs.
    """
    splits = list(split_subjects.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_subjects[s1] & split_subjects[s2]
            if overlap:
                raise AssertionError(
                    f"Patient leakage detected: {len(overlap)} subjects overlap between "
                    f"'{s1}' and '{s2}'! Sample overlapping IDs: {list(overlap)[:3]}"
                )


def compute_t_m_star(
    t_m_studies: Iterable[str],
    baseline_test_studies: dict[str, Iterable[str]],
) -> list[str]:
    """Compute common test set T_M* = T_M ∩ ⋂_G test_G.

    Args:
        t_m_studies: Study IDs in official MIMIC test meeting inclusion criteria.
        baseline_test_studies: Mapping from generator name to its test study IDs.

    Returns:
        Sorted list of common study IDs in T_M*.
    """
    common = set(t_m_studies)
    for gen_name, gen_studies in baseline_test_studies.items():
        gen_set = set(gen_studies)
        common = common & gen_set
        log.info(
            "Generator %s retains %d/%d studies in common set", gen_name, len(common), len(gen_set)
        )
    return sorted(common)


def save_split_stats(
    stats: dict[str, Any],
    out_path: Path | str = "results/E1/split_stats.json",
) -> Path:
    """Save split statistics to JSON file (aggregate counts only)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    log.info("Saved split stats to %s", p)
    return p
