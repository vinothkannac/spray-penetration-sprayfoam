#!/usr/bin/env python3
"""Tests for the correlation input study. They need no OpenFOAM and no synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import input_sensitivity as study  # noqa: E402

PARAMS = json.loads((ROOT / "params.json").read_text())
RHO_A = 59.5
TIMES = np.arange(1, 21) * 5e-5


def test_baseline_matches_the_saved_results():
    # With the baseline inputs I must get the same correlation values as in results/
    saved = pd.read_csv(ROOT / "results" / "metrics_medium.csv")
    ambient = PARAMS["ambient"]
    rho_a = study.corr.gas_density(ambient["pressure_Pa"], ambient["temperature_K"],
                                   ambient["gas_constant_J_per_kgK"])
    s = study.correlation(saved["t"].values, PARAMS["injector"], rho_a,
                          **study.baseline_inputs(PARAMS["injector"]))
    np.testing.assert_allclose(s, saved["S_corr"].values, rtol=1e-9)


@pytest.mark.parametrize("name, value, expected_ratio", [
    ("velocity", 1.1, 1.1 ** 0.5),    # after break-up S grows with sqrt(U)
    ("cv", 0.8, 0.8 ** -0.5),         # and with 1/sqrt(cv)
    ("density", 1.1, 1.1 ** -0.25),   # rho_l^0.25 from dp, and U ~ 1/rho_l from the mass flow
])
def test_scaling_after_break_up(name, value, expected_ratio):
    injector = PARAMS["injector"]
    base = study.baseline_inputs(injector)
    changed = dict(base)
    changed[name] = base[name] * value
    late = np.array([5e-4])
    ratio = study.correlation(late, injector, RHO_A, **changed) / study.correlation(late, injector, RHO_A, **base)
    assert ratio[0] == pytest.approx(expected_ratio)


def test_envelope_contains_the_baseline():
    band = study.envelope(TIMES, PARAMS, RHO_A)
    assert (band["S_corr_low"] <= band["S_corr_base"]).all()
    assert (band["S_corr_high"] >= band["S_corr_base"]).all()
    assert (band["S_corr_low"] < band["S_corr_high"]).all()
