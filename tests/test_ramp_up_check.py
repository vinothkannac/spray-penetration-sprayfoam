#!/usr/bin/env python3
"""Tests for the ramp-up check. They need no OpenFOAM and no synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ramp_up_check as check  # noqa: E402

PARAMS = json.loads((ROOT / "params.json").read_text())
INJECTOR = PARAMS["injector"]
RHO_A = 59.5
END = 1e-3


def flat_injection(rate):
    """An injection table with a constant flow rate."""
    return {"t": np.array([0.0, 1.25e-3]), "profile": np.array([rate, rate]), "massTotal": 6.0e-6,
            "duration": 1.25e-3, "outerDiameter": 1.9e-4, "Cd": 0.9}


def test_flat_injection_has_a_constant_velocity_and_mean():
    t, u, mean = check.velocity_history(flat_injection(3.0), 662.0, END)
    assert np.ptp(u) / u.mean() < 1e-12
    np.testing.assert_allclose(mean, u, rtol=1e-9)


def test_velocity_follows_the_solver_formula():
    # U = massTotal / duration / (rho * Cd * A) for a flat table
    _, u, _ = check.velocity_history(flat_injection(3.0), 662.0, END)
    expected = 6.0e-6 / 1.25e-3 / (662.0 * 0.9 * 0.25 * np.pi * 1.9e-4 ** 2)
    assert u[0] == pytest.approx(expected, rel=1e-9)


def test_variants_agree_for_a_constant_velocity():
    # A flat table at the baseline velocity must give the constant-velocity correlation in all variants
    t, u, mean = check.velocity_history(flat_injection(3.0), 662.0, END)
    injector = {**INJECTOR, "injection_velocity_m_s": float(u[0])}
    times = np.arange(1, 21) * 5e-5
    variants = check.correlation_variants(times, injector, RHO_A, INJECTOR["velocity_coefficient"], t, u, mean)
    np.testing.assert_allclose(variants["cumulative_mean"], variants["constant"], rtol=1e-6)
    np.testing.assert_allclose(variants["instantaneous"], variants["constant"], rtol=1e-6)


def test_ramp_up_lowers_the_early_cumulative_mean():
    # The velocity starts low, so the mean since the start is below the later velocity
    injection = {"t": np.array([0.0, 1e-4, 1.25e-3]), "profile": np.array([0.1, 9.0, 4.0]),
                 "massTotal": 6.0e-6, "duration": 1.25e-3, "outerDiameter": 1.9e-4, "Cd": 0.9}
    t, u, mean = check.velocity_history(injection, 662.0, END)
    assert mean[len(t) // 20] < u[len(t) // 20]


def test_exponent_of_a_power_law():
    t = np.linspace(2e-4, 1e-3, 17)
    assert check.time_exponent(t, 3.0 * t ** 0.7) == pytest.approx(0.7)


def test_correlation_after_break_up_grows_with_the_square_root_of_time():
    t = np.linspace(2e-4, 1e-3, 17)
    s = check.corr.hiroyasu_arai(t, INJECTOR["nozzle_diameter_m"], 305.0, 662.0, RHO_A, 0.39)
    assert check.time_exponent(t, s) == pytest.approx(0.5)


def test_implied_cv_reproduces_the_simulation():
    # Take the correlation with cv = 0.7, ask for the implied cv, and get 0.7 back
    t = np.linspace(2e-4, 1e-3, 17)
    s = check.corr.hiroyasu_arai(t, INJECTOR["nozzle_diameter_m"], 305.0, 662.0, RHO_A, 0.7)
    cv, second_stage = check.implied_cv(t, s, INJECTOR, RHO_A, 305.0)
    np.testing.assert_allclose(cv, 0.7, rtol=1e-9)
    assert second_stage.all()


def test_implied_cv_summary_leaves_out_times_before_break_up():
    t = np.array([2e-4, 3e-4, 4e-4])
    out = check.summarise_implied_cv(t, np.array([3.4, 2.0, 1.0]), np.array([False, True, True]))
    assert out["implied_cv_mean"] == pytest.approx(1.5)
    assert out["implied_cv_first"] == 2.0
    assert out["first_used_time_s"] == 3e-4


def test_implied_cv_summary_without_any_second_stage_time():
    out = check.summarise_implied_cv(np.array([2e-4]), np.array([3.4]), np.array([False]))
    assert all(np.isnan(value) for value in out.values())
