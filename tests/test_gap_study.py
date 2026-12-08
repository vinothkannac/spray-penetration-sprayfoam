"""Tests of gap_study.py with curves where I know the answer."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import gap_study  # noqa: E402

PARAMS = json.loads((ROOT / "params.json").read_text())
RHO_A = 59.46


def curve(factor):
    """A penetration that is factor times the correlation with cv = 1."""
    t = np.arange(1, 21) * 5e-5
    return pd.DataFrame({"t": t, "S99": factor * gap_study.correlation(t, PARAMS, RHO_A, 1.0)})


def test_summarise_gives_deviation_change_and_exponent():
    table = gap_study.summarise({"baseline": curve(1.0), "longer": curve(1.1)}, PARAMS, RHO_A, "S99")
    rows = table.set_index("case")
    assert rows.loc["baseline", "dev_cv1_pct"] == pytest.approx(0.0, abs=1e-9)
    assert rows.loc["longer", "dev_cv1_pct"] == pytest.approx(10.0)
    assert rows.loc["longer", "change_vs_baseline_pct"] == pytest.approx(10.0)
    assert rows.loc["longer", "exponent_n"] == pytest.approx(0.5)
    # a smaller cv means a higher pressure drop and a longer correlation
    assert rows.loc["baseline", "dev_cv0.39_pct"] < rows.loc["baseline", "dev_cv0.9_pct"] < 0
