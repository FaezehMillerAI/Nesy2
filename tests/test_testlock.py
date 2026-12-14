"""Unit tests for test split lock mechanism (P0-03)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from nesyv.data.testlock import (
    TestLockError,
    assert_unlocked,
    is_test_unlocked,
    register_frozen_config,
)


def test_testlock_raises_by_default(monkeypatch):
    monkeypatch.delenv("NESYV_UNLOCK_TEST", raising=False)
    assert not is_test_unlocked()
    with pytest.raises(TestLockError, match="TEST SPLIT LOCKED"):
        assert_unlocked()


def test_testlock_raises_when_env_zero(monkeypatch):
    monkeypatch.setenv("NESYV_UNLOCK_TEST", "0")
    assert not is_test_unlocked()
    with pytest.raises(TestLockError, match="TEST SPLIT LOCKED"):
        assert_unlocked()


def test_testlock_env_unlocked_without_hash(monkeypatch):
    monkeypatch.setenv("NESYV_UNLOCK_TEST", "1")
    # Without specific config hash, env check alone passes
    assert is_test_unlocked()
    assert_unlocked()


def test_testlock_with_registered_hash(monkeypatch):
    monkeypatch.setenv("NESYV_UNLOCK_TEST", "1")
    with tempfile.TemporaryDirectory() as tmpdir:
        reg_file = Path(tmpdir) / "frozen_configs.json"
        config_hash = "abc123xyz890"

        # Missing registry file raises
        with pytest.raises(TestLockError, match="Frozen configuration registry not found"):
            assert_unlocked(config_hash=config_hash, frozen_registry_path=reg_file)

        # Register config hash
        register_frozen_config(config_hash, {"author": "test"}, frozen_registry_path=reg_file)

        # Unregistered hash raises
        with pytest.raises(TestLockError, match="not in frozen registry"):
            assert_unlocked(config_hash="different_hash", frozen_registry_path=reg_file)

        # Registered hash succeeds
        assert is_test_unlocked(config_hash=config_hash, frozen_registry_path=reg_file)
        assert_unlocked(config_hash=config_hash, frozen_registry_path=reg_file)
