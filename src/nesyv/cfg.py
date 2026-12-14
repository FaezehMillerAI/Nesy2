"""Configuration system for NeSy-Verify using OmegaConf.

Follows CLAUDE.md Rules B1, B2, C3:
- Fully resolved config dumped per run: results/<EXP_ID>/<run_id>/config.yaml
- run_id = <timestamp>_<short config hash>
- No magic constants: every threshold lives in configs/
- CLI entrypoint: `python -m nesyv.cfg --print`
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def get_configs_dir() -> Path:
    """Locate the configs directory relative to repository root."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    configs_dir = repo_root / "configs"
    if not configs_dir.is_dir():
        # Fallback to local ./configs if running from repo root
        configs_dir = Path("configs")
    return configs_dir


def load_config(
    config_name: str = "default.yaml",
    overrides: Sequence[str] | None = None,
    configs_dir: Path | str | None = None,
) -> DictConfig:
    """Load and merge all config files in configs_dir with optional CLI overrides."""
    if configs_dir is None:
        cdir = get_configs_dir()
    else:
        cdir = Path(configs_dir)

    default_file = cdir / config_name
    if default_file.is_file():
        cfg = OmegaConf.load(default_file)
    else:
        cfg = OmegaConf.create()

    # Automatically load and nest each yaml in configs/
    yaml_files = sorted(cdir.glob("*.yaml"))
    for yf in yaml_files:
        section_name = yf.stem
        if section_name in ("default", "ablations"):
            continue
        sub_cfg = OmegaConf.load(yf)
        cfg[section_name] = sub_cfg

    # Apply overrides (key=value pairs)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(cfg, override_cfg)

    # Ensure everything is resolved
    OmegaConf.resolve(cfg)
    return cfg


def compute_config_hash(cfg: DictConfig, length: int = 12) -> str:
    """Compute a deterministic SHA-256 hash of the resolved configuration."""
    yaml_str = OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)
    full_hash = hashlib.sha256(yaml_str.encode("utf-8")).hexdigest()
    return full_hash[:length] if length > 0 else full_hash


def dump_resolved_config(cfg: DictConfig, output_dir: Path | str) -> tuple[Path, str]:
    """Dump resolved config.yaml to output directory and return (path, config_hash)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = compute_config_hash(cfg)
    out_file = out_dir / "config.yaml"
    OmegaConf.save(cfg, out_file, resolve=True)
    return out_file, cfg_hash


def main() -> None:
    parser = argparse.ArgumentParser(description="NeSy-Verify Config CLI")
    parser.add_argument(
        "--print", action="store_true", help="Print fully resolved configuration to stdout"
    )
    parser.add_argument("--hash", action="store_true", help="Print short config hash to stdout")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Config overrides in dotlist format, e.g. verifier.defaults.tau_keep=0.4",
    )
    args = parser.parse_args()

    cfg = load_config(overrides=args.overrides)
    cfg_hash = compute_config_hash(cfg)

    if args.hash:
        print(cfg_hash)
    elif args.print or len(sys.argv) == 1:
        print(f"# Resolved Configuration (Hash: {cfg_hash})")
        print(OmegaConf.to_yaml(cfg))
    else:
        print(f"Config loaded successfully. Hash: {cfg_hash}")


if __name__ == "__main__":
    import sys

    main()
