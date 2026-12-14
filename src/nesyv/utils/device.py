"""Device-agnostic device management for PyTorch (CUDA -> MPS -> CPU).

Follows CLAUDE.md Rule F1:
- Device-agnostic code: resolves cuda -> mps -> cpu dynamically.
- fp16 on MPS (no bfloat16).
- Empty cache utility for cooling intervals.
"""

from __future__ import annotations

import contextlib
import logging
import random
from collections.abc import Generator

import numpy as np
import torch

log = logging.getLogger("nesyv.device")


def set_seed(seed: int = 0) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (CLAUDE.md Rule A6)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def get_device(preferred: str | None = None) -> torch.device:
    """Resolve compute device according to priority: CUDA -> MPS -> CPU.

    If `preferred` is specified, attempts to use it if available.
    """
    if preferred is not None:
        if preferred == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if (
            preferred == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        if preferred == "cpu":
            return torch.device("cpu")
        log.warning("Preferred device '%s' not available; resolving automatically.", preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device: torch.device | None = None, requested_dtype: str = "float16") -> torch.dtype:
    """Return device-compatible floating point precision.

    On MPS, float16 is enforced over bfloat16 due to kernel coverage gaps.
    On CPU, float32 is returned if float16 is requested for stability.
    """
    if device is None:
        device = get_device()

    if device.type == "mps":
        if requested_dtype in ("bfloat16", "bf16"):
            log.warning("bfloat16 requested on MPS; falling back to float16 per CLAUDE.md F1.")
            return torch.float16
        if requested_dtype in ("float16", "fp16"):
            return torch.float16
        return torch.float32

    if device.type == "cpu":
        if requested_dtype in ("float16", "fp16", "bfloat16", "bf16"):
            return torch.float32
        return torch.float32

    # CUDA
    if requested_dtype in ("bfloat16", "bf16"):
        return torch.bfloat16
    if requested_dtype in ("float16", "fp16"):
        return torch.float16
    return torch.float32


def empty_cache(device: torch.device | None = None) -> None:
    """Flush memory cache for the active device."""
    if device is None:
        device = get_device()

    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def get_autocast_context(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> Generator[None, None, None]:
    """Yield device-appropriate autocast context."""
    if device is None:
        device = get_device()
    if dtype is None:
        dtype = get_dtype(device)

    if device.type in ("cuda", "mps", "cpu"):
        with torch.autocast(device_type=device.type, dtype=dtype):
            yield
    else:
        yield
