"""Synthetic data fixtures loader for CPU unit tests and offline testing (P0-04).

Follows CLAUDE.md Rules C4, D1:
- CPU unit tests run in < 2 min with synthetic fixtures, with no dataset access.
- Provides 30 synthetic reports and reproducible fake image tensors covering all axiom cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import yaml


def get_fixtures_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    fixtures_dir = repo_root / "tests" / "fixtures"
    if not fixtures_dir.is_dir():
        fixtures_dir = Path("tests/fixtures")
    return fixtures_dir


def load_synthetic_reports(fixtures_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the 30 synthetic test reports covering all axiom cases."""
    if fixtures_path is None:
        f_dir = get_fixtures_dir()
        path = f_dir / "synthetic_reports.json"
    else:
        path = Path(fixtures_path)

    if not path.is_file():
        raise FileNotFoundError(f"Synthetic reports fixture not found at {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_axiom_cases(cases_path: Path | str | None = None) -> dict[str, Any]:
    """Load axiom cases from tests/axiom_cases.yaml."""
    if cases_path is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        path = repo_root / "tests" / "axiom_cases.yaml"
        if not path.is_file():
            path = Path("tests/axiom_cases.yaml")
    else:
        path = Path(cases_path)

    if not path.is_file():
        raise FileNotFoundError(f"Axiom cases file not found at {path}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def generate_synthetic_image(
    study_id: str,
    shape: tuple[int, int, int] = (3, 224, 224),
    seed_offset: int = 0,
) -> torch.Tensor:
    """Generate a deterministic synthetic chest X-ray image tensor for a study_id."""
    # Deterministic seed from study_id hash
    seed = (hash(study_id) + seed_offset) & 0xFFFFFFFF
    gen = torch.Generator().manual_seed(seed)
    # Generate normalized image-like tensor (values in ~[-2, 2])
    tensor = torch.randn(shape, generator=gen, dtype=torch.float32)
    return tensor


def load_synthetic_dataset(n: int = 30) -> list[dict[str, Any]]:
    """Return synthetic dataset records with paired reports and images."""
    reports = load_synthetic_reports()
    dataset = []
    for item in reports[:n]:
        record = dict(item)
        record["image"] = generate_synthetic_image(item["study_id"])
        dataset.append(record)
    return dataset
