"""Laptop-friendly long runs on Apple Silicon.

Reference implementation the agent must use (copy into src/nesyv/utils/thermal.py).
Call `guard.step()` between batches/shards of every long loop (inference, training, metrics).

- Duty cycle: after `work_minutes` of work, rest `rest_minutes` (MPS cache emptied during rest).
- Thermal guard: every `check_every_s`, read macOS thermal/performance state via `pmset -g therm`;
  if the system reports a thermal or performance warning (or a CPU speed limit < 100), pause `pause_minutes`.
- No-op on non-macOS machines (e.g., Kaggle), so the same code runs everywhere.
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess
import time

log = logging.getLogger("thermal_guard")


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
    if re.search(r"(thermal|performance) warning level\s*[=:]\s*([1-9]\d*)", out, re.I):
        return "elevated"
    if re.search(r"no (thermal|performance) warning level has been recorded", out, re.I) or m:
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
    def __init__(
        self,
        work_minutes: float = 40,
        rest_minutes: float = 8,
        check_every_s: float = 60,
        pause_minutes: float = 10,
        duty_cycle: bool = True,
        thermal: bool = True,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.work_s, self.rest_s = work_minutes * 60, rest_minutes * 60
        self.check_s, self.pause_s = check_every_s, pause_minutes * 60
        self.duty, self.thermal = duty_cycle, thermal
        self._sleep, self._clock = sleep, clock
        self._work_start = self._last_check = clock()
        self.total_rest_s = 0.0

    @classmethod
    def from_config(cls, profile: dict) -> CoolRunner:
        d = profile.get("duty_cycle", {}) or {}
        t = profile.get("thermal_guard", {}) or {}
        return cls(
            work_minutes=d.get("work_minutes", 40),
            rest_minutes=d.get("rest_minutes", 8),
            check_every_s=t.get("check_every_s", 60),
            pause_minutes=t.get("pause_minutes", 10),
            duty_cycle=d.get("enabled", True),
            thermal=t.get("enabled", True),
        )

    def _rest(self, seconds: float, why: str) -> None:
        log.info("cooling pause %.0f min (%s)", seconds / 60, why)
        _empty_device_cache()
        self._sleep(seconds)
        self.total_rest_s += seconds
        self._work_start = self._last_check = self._clock()

    def step(self) -> None:
        now = self._clock()
        if self.thermal and now - self._last_check >= self.check_s:
            self._last_check = now
            if thermal_pressure() == "elevated":
                self._rest(self.pause_s, "macOS reports thermal/performance pressure")
                return
        if self.duty and now - self._work_start >= self.work_s:
            self._rest(self.rest_s, "duty cycle")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("thermal pressure now:", thermal_pressure())
