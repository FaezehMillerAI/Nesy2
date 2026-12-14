"""Thermal management and cool-mode duty cycling for Apple Silicon / long runs.

Follows CLAUDE.md Rule F3:
- Every long loop calls CoolRunner.step() between batches or shards.
- Empties MPS cache during duty cycle rest periods.
- Monitors macOS thermal/performance state via `pmset -g therm`.
- No-op on non-macOS or when disabled in compute profile.
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger("nesyv.thermal")


def thermal_pressure() -> str:
    """Return 'elevated', 'nominal' or 'unknown' (never raises)."""
    if platform.system() != "Darwin":
        return "unknown"
    try:
        out = subprocess.run(
            ["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5
        ).stdout
    except Exception:
        return "unknown"
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    if m and int(m.group(1)) < 100:
        return "elevated"
    if re.search(r"(thermal|performance) warning level\s*[=:]\s*([1-9]\d*)", out, re.IGNORECASE):
        return "elevated"
    if (
        re.search(r"no (thermal|performance) warning level has been recorded", out, re.IGNORECASE)
        or m
    ):
        return "nominal"
    return "unknown"


def _empty_device_cache() -> None:
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class CoolRunner:
    """Manages duty cycles (e.g. 40m work / 8m rest) and pauses during thermal throttle."""

    def __init__(
        self,
        work_minutes: float = 40.0,
        rest_minutes: float = 8.0,
        check_every_s: float = 60.0,
        pause_minutes: float = 10.0,
        duty_cycle: bool = True,
        thermal: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.work_s = work_minutes * 60.0
        self.rest_s = rest_minutes * 60.0
        self.check_s = check_every_s
        self.pause_s = pause_minutes * 60.0
        self.duty = duty_cycle
        self.thermal = thermal
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._work_start = self._last_check = clock_fn()
        self.total_rest_s = 0.0

    @classmethod
    def from_config(cls, profile: dict[str, Any]) -> CoolRunner:
        """Instantiate CoolRunner from compute.yaml profile dict."""
        d = profile.get("duty_cycle", {}) or {}
        t = profile.get("thermal_guard", {}) or {}
        return cls(
            work_minutes=d.get("work_minutes", 40.0),
            rest_minutes=d.get("rest_minutes", 8.0),
            check_every_s=t.get("check_every_s", 60.0),
            pause_minutes=t.get("pause_minutes", 10.0),
            duty_cycle=d.get("enabled", True),
            thermal=t.get("enabled", True),
        )

    def _rest(self, seconds: float, why: str) -> None:
        log.info("Cooling pause %.1f min (%s)", seconds / 60.0, why)
        _empty_device_cache()
        self._sleep(seconds)
        self.total_rest_s += seconds
        self._work_start = self._last_check = self._clock()

    def step(self) -> None:
        """Periodic check called inside long loops between batches or shards."""
        now = self._clock()
        if self.thermal and now - self._last_check >= self.check_s:
            self._last_check = now
            if thermal_pressure() == "elevated":
                self._rest(self.pause_s, "macOS reports thermal/performance pressure")
                return
        if self.duty and now - self._work_start >= self.work_s:
            self._rest(self.rest_s, "duty cycle")
