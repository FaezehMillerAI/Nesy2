"""Test split locking mechanism enforcing scientific integrity (CLAUDE.md Rule A2).

Rule A2:
The test split is locked. Code paths that load split == 'test' must call
nesyv.data.testlock.assert_unlocked(). This requires NESYV_UNLOCK_TEST=1 and a matching
frozen-config hash in results/frozen_configs.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class TestLockError(RuntimeError):
    """Raised when an attempt is made to access the locked test split without authorization."""

    __test__ = False


def get_default_frozen_registry_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    return repo_root / "results" / "frozen_configs.json"


def assert_unlocked(
    config_hash: str | None = None,
    frozen_registry_path: Path | str | None = None,
) -> None:
    """Verify that test split access is explicitly authorized and config is frozen.

    Raises TestLockError if:
    1. NESYV_UNLOCK_TEST environment variable != '1'
    2. config_hash is given and not found in results/frozen_configs.json
    """
    env_unlocked = os.environ.get("NESYV_UNLOCK_TEST", "0").strip()
    if env_unlocked != "1":
        raise TestLockError(
            "TEST SPLIT LOCKED: Attempted to access split == 'test' without authorization.\n"
            "To unlock, the user must explicitly type UNLOCK-TEST at Gate G5,\n"
            "which sets NESYV_UNLOCK_TEST=1 and registers the frozen configuration hash."
        )

    if config_hash is not None:
        reg_path = (
            Path(frozen_registry_path)
            if frozen_registry_path
            else get_default_frozen_registry_path()
        )
        if not reg_path.is_file():
            raise TestLockError(
                f"TEST SPLIT LOCKED: Frozen configuration registry not found at {reg_path}.\n"
                f"Config hash '{config_hash}' cannot be verified."
            )

        try:
            with open(reg_path, encoding="utf-8") as f:
                data: dict[str, Any] = json.load(f)
        except Exception as e:
            raise TestLockError(
                f"TEST SPLIT LOCKED: Failed to read frozen registry {reg_path}: {e}"
            ) from e

        frozen_hashes = data.get("frozen_hashes", {})
        if config_hash not in frozen_hashes:
            raise TestLockError(
                f"TEST SPLIT LOCKED: Config hash '{config_hash}' is not in frozen registry {reg_path}.\n"
                f"Registered hashes: {list(frozen_hashes.keys())}."
            )


def is_test_unlocked(
    config_hash: str | None = None, frozen_registry_path: Path | str | None = None
) -> bool:
    """Return True if test split is unlocked and authorized; False otherwise."""
    try:
        assert_unlocked(config_hash=config_hash, frozen_registry_path=frozen_registry_path)
        return True
    except TestLockError:
        return False


def register_frozen_config(
    config_hash: str,
    meta: dict[str, Any] | None = None,
    frozen_registry_path: Path | str | None = None,
) -> Path:
    """Register a frozen config hash in results/frozen_configs.json."""
    reg_path = (
        Path(frozen_registry_path) if frozen_registry_path else get_default_frozen_registry_path()
    )
    reg_path.parent.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {"frozen_hashes": {}}
    if reg_path.is_file():
        try:
            with open(reg_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {"frozen_hashes": {}}

    if "frozen_hashes" not in data:
        data["frozen_hashes"] = {}

    data["frozen_hashes"][config_hash] = meta or {"registered": True}
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return reg_path
