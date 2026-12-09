#!/usr/bin/env python3
"""Create cases that each change one thing in the medium-mesh case, to trace the gap to the correlation.

Run with the OpenFOAM environment sourced, then run the cases:
    python3 scripts/make_gap_cases.py
    ./scripts/run_gap_cases.sh

The cases go to cases/gap/<name>. The tutorial is copied and never edited.
"""
import argparse
import json
import math
import re
import shutil
from pathlib import Path

from make_cases import (ROOT, find_tutorial, run_command, scale_blockmesh, set_chamber_temperature,
                        set_control_dict)

SPRAY = "constant/sprayCloudProperties"
INJECTOR = "subModels/injectionModels/model1"
DISCHARGE_COEFFICIENT = 0.9  # Cd in the tutorial's sprayCloudProperties


def set_entry(case, file, entry, value, add=False):
    run_command(["foamDictionary", "-entry", entry, "-add" if add else "-set", value, file], case)


def baseline(case, params):
    """No change."""


def early_output(case, params):
    """Write every 5 us up to 0.1 ms, to see the stage before break-up."""
    set_control_dict(case, "endTime", "0.0001")
    set_control_dict(case, "writeInterval", "5e-06")


def constant_velocity(case, params):
    """Rectangular injection at the velocity that the correlation assumes."""
    injector = params["injector"]
    area = math.pi / 4 * injector["nozzle_diameter_m"] ** 2
    flow = (injector["injection_velocity_m_s"] * injector["liquid_density_kg_m3"]
            * DISCHARGE_COEFFICIENT * area)
    path = case / SPRAY
    text, count = re.subn(r"flowRateProfile\s+table\s*\(.*?\)\s*;",
                          "flowRateProfile table ((0 1) (0.00125 1) (0.001251 0) (1000 0));",
                          path.read_text(), flags=re.S)
    if count != 1:
        raise SystemExit("flowRateProfile table not found in sprayCloudProperties")
    path.write_text(text)
    set_entry(case, SPRAY, f"{INJECTOR}/massTotal", f"{flow * 0.00125:.6g}")


def parcels_quarter(case, params):
    set_entry(case, SPRAY, f"{INJECTOR}/parcelsPerSecond", "5000000")


def parcels_four_times(case, params):
    set_entry(case, SPRAY, f"{INJECTOR}/parcelsPerSecond", "80000000")


def small_time_step(case, params):
    """A quarter of the Courant numbers of gas and parcels."""
    set_control_dict(case, "maxCo", "0.025")
    set_control_dict(case, "deltaT", "6e-07")
    set_entry(case, SPRAY, "solution/maxCo", "0.075")


def no_breakup(case, params):
    set_entry(case, SPRAY, "subModels/breakupModel", "none")


def breakup_khrt(case, params):
    """Kelvin-Helmholtz / Rayleigh-Taylor break-up with the coefficients the tutorial lists."""
    set_entry(case, SPRAY, "subModels/breakupModel", "ReitzKHRT")
    set_entry(case, SPRAY, "subModels/ReitzKHRTCoeffs",
              "{ solveOscillationEq yes; B0 0.61; B1 40; Ctau 1; CRT 0.1; msLimit 0.2; WeberLimit 6; }",
              add=True)


def turbulent_dispersion(case, params):
    set_entry(case, SPRAY, "subModels/dispersionModel", "stochasticDispersionRAS")


def round_jet_correction(case, params):
    """C1 = 1.55 instead of 1.44 in k-epsilon, a common correction for round jets."""
    set_entry(case, "constant/turbulenceProperties", "RAS/kEpsilonCoeffs", "{ C1 1.55; }", add=True)


VARIANTS = [baseline, early_output, constant_velocity, parcels_quarter, parcels_four_times,
            small_time_step, no_breakup, breakup_khrt, turbulent_dispersion, round_jet_correction]


def make_case(name, change, tutorial, params, out_dir):
    case = out_dir / name
    if case.exists():
        shutil.rmtree(case)
    shutil.copytree(tutorial, case)
    for script in ("Allrun", "Allclean"):
        (case / script).unlink(missing_ok=True)
    if not (case / "0").is_dir():
        shutil.copytree(case / "0.orig", case / "0")
    set_control_dict(case, "endTime", str(params["end_time_s"]))
    set_control_dict(case, "writeControl", "adjustableRunTime")
    set_control_dict(case, "writeInterval", str(params["write_interval_s"]))
    set_control_dict(case, "writeFormat", "ascii")
    set_chamber_temperature(case, params["cold_temperature_K"])
    nx, ny, nz = scale_blockmesh(case / "system" / "blockMeshDict", params["mesh_levels"]["medium"])
    (case / "mesh_info.json").write_text(json.dumps({"level": name, "n_cells": nx * ny * nz}))
    change(case, params)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default=str(ROOT / "params.json"))
    parser.add_argument("--tutorial", default=None)
    args = parser.parse_args()

    params = json.loads(Path(args.params).read_text())
    tutorial = find_tutorial(args.tutorial)
    out_dir = ROOT / "cases" / "gap"
    out_dir.mkdir(parents=True, exist_ok=True)
    for change in VARIANTS:
        make_case(change.__name__, change, tutorial, params, out_dir)
        print(change.__name__)


if __name__ == "__main__":
    main()
