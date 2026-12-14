"""Unit tests for config system (P0-02)."""

from __future__ import annotations

import tempfile

from nesyv.cfg import compute_config_hash, dump_resolved_config, load_config


def test_load_default_config():
    cfg = load_config()
    assert cfg.project_name == "nesy-verify"
    assert "compute" in cfg
    assert "verifier" in cfg
    assert "data" in cfg
    assert cfg.verifier.parser == "radgraph_xl"


def test_config_hash_deterministic():
    cfg1 = load_config()
    cfg2 = load_config()
    hash1 = compute_config_hash(cfg1)
    hash2 = compute_config_hash(cfg2)
    assert hash1 == hash2
    assert len(hash1) == 12


def test_config_overrides():
    cfg = load_config(overrides=["verifier.defaults.tau_keep=0.95", "seed=42"])
    assert cfg.verifier.defaults.tau_keep == 0.95
    assert cfg.seed == 42


def test_dump_resolved_config():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file, cfg_hash = dump_resolved_config(cfg, tmpdir)
        assert out_file.is_file()
        assert len(cfg_hash) == 12
        content = out_file.read_text()
        assert "radgraph_xl" in content
