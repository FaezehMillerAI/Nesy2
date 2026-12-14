"""Unit tests for repo scaffold, device management, and thermal utilities."""

from __future__ import annotations

import pytest
import torch

from nesyv.utils.device import empty_cache, get_autocast_context, get_device, get_dtype
from nesyv.utils.thermal import CoolRunner, thermal_pressure


def test_device_resolution():
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in ("cuda", "mps", "cpu")


def test_dtype_resolution():
    device = torch.device("mps")
    dtype = get_dtype(device, "float16")
    assert dtype == torch.float16

    # Test bf16 fallback on MPS per CLAUDE.md F1
    bf16_fallback = get_dtype(device, "bfloat16")
    assert bf16_fallback == torch.float16

    cpu_device = torch.device("cpu")
    cpu_dtype = get_dtype(cpu_device, "float16")
    assert cpu_dtype == torch.float32


def test_empty_cache():
    # Should not raise on any platform
    empty_cache()


def test_autocast_context():
    device = get_device()
    with get_autocast_context(device):
        x = torch.ones(2, 2, device=device)
        y = x * 2.0
        assert y.shape == (2, 2)


def test_thermal_pressure():
    pressure = thermal_pressure()
    assert pressure in ("nominal", "elevated", "unknown")


def test_cool_runner_mocked():
    slept = []
    fake_time = [0.0]

    def mock_sleep(s: float):
        slept.append(s)
        fake_time[0] += s

    def mock_clock() -> float:
        return fake_time[0]

    runner = CoolRunner(
        work_minutes=1.0,
        rest_minutes=0.2,
        check_every_s=10.0,
        pause_minutes=0.5,
        duty_cycle=True,
        thermal=False,
        sleep_fn=mock_sleep,
        clock_fn=mock_clock,
    )

    # Initial step at t=0
    runner.step()
    assert len(slept) == 0

    # Advance time past work_minutes (60 seconds)
    fake_time[0] = 65.0
    runner.step()

    # Duty cycle pause should have been triggered (12 seconds)
    assert len(slept) == 1
    assert pytest.approx(slept[0]) == 12.0
