#!/usr/bin/env python3
"""How much do my assumed correlation inputs change the comparison with Hiroyasu-Arai?

I read the saved parcel results (results/metrics_<level>.csv) and only recalculate the
correlation, so this needs no OpenFOAM and no new simulation:

    python3 analysis/input_sensitivity.py

Files written to the --out folder:
  one_at_a_time.csv    one input changed at a time, one row per case and mesh
  envelope.csv         lowest, baseline and highest correlation value at every time
  summary.md           the same numbers as tables
  penetration_band.png penetration with the band of the correlation

How I set it up
- The ranges are in params.json (sensitivity). I chose them myself. They are not measured
  uncertainties, so the band is NOT a confidence interval.
  Velocity: -10 % from the time mean up to the peak of the injection table (389 m/s).
  Velocity coefficient cv: 0.39 (the baseline, the value of the correlation) to 1.0 (no loss in
  the nozzle). A lower cv gives a higher pressure drop for the same velocity. Liquid density: 640 to 685 kg/m3.
- The solver gets the velocity from the mass flow rate, U = mdot / (Cd * A * rho_l). So a
  different density also means a different velocity: U is proportional to 1/rho_l. I keep
  that link when I change the density.
- The envelope uses all combinations of the low, baseline and high values.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correlations as corr
import plotting as pl

ROOT = Path(__file__).resolve().parents[1]


def correlation(t, injector, rho_a, velocity, cv, density):
    """Hiroyasu-Arai penetration in m. velocity is the value at the baseline density."""
    coupled_velocity = velocity * injector["liquid_density_kg_m3"] / density
    return corr.hiroyasu_arai(t, injector["nozzle_diameter_m"], coupled_velocity, density, rho_a, cv)


def baseline_inputs(injector):
    return {"velocity": injector["injection_velocity_m_s"], "cv": injector["velocity_coefficient"],
            "density": injector["liquid_density_kg_m3"]}


def input_ranges(ranges):
    return {"velocity": ranges["injection_velocity_m_s"], "cv": ranges["velocity_coefficient"],
            "density": ranges["liquid_density_kg_m3"]}


def deviations(table, s_corr, window, primary):
    """Mean absolute and mean signed deviation (%) in the evaluation window."""
    t = table["t"].values
    selected = (t >= window[0] - 1e-12) & (t <= window[1] + 1e-12) & table[primary].notna().values
    errors = 100.0 * (table[primary].values[selected] - s_corr[selected]) / s_corr[selected]
    return float(np.mean(np.abs(errors))), float(np.mean(errors))


def one_at_a_time(series, params, rho_a, primary):
    """Change one input at a time and keep the others at the baseline."""
    injector = params["injector"]
    window = params["metrics"]["eval_window_s"]
    base = baseline_inputs(injector)
    cases = [("baseline", base)]
    for name, limits in input_ranges(params["sensitivity"]).items():
        for value in limits:
            if value != base[name]:
                cases.append((name, {**base, name: value}))

    rows = []
    for changed, inputs in cases:
        for level, table in series.items():
            s_corr = correlation(table["t"].values, injector, rho_a, **inputs)
            mean_abs, bias = deviations(table, s_corr, window, primary)
            rows.append({"changed": changed, **inputs, "mesh": level,
                         "mean_abs_dev_pct": mean_abs, "mean_dev_pct": bias})
    return pd.DataFrame(rows)


def envelope(t, params, rho_a):
    """Lowest and highest correlation value over all combinations of the inputs."""
    injector = params["injector"]
    base = baseline_inputs(injector)
    ranges = input_ranges(params["sensitivity"])
    choices = [sorted({low, base[name], high}) for name, (low, high) in ranges.items()]
    curves = np.array([correlation(t, injector, rho_a, **dict(zip(ranges, values)))
                       for values in itertools.product(*choices)])
    return pd.DataFrame({"t": t, "S_corr_low": curves.min(axis=0),
                         "S_corr_base": correlation(t, injector, rho_a, **base),
                         "S_corr_high": curves.max(axis=0)})


def write_markdown(cases, path, levels):
    lines = ["Mean absolute deviation (mean deviation) from Hiroyasu-Arai in the evaluation window, in %.",
             "One input is changed at a time. The velocity is the value at the baseline density.", "",
             "| Changed | U (m/s) | cv | rho_l (kg/m3) | " + " | ".join(levels) + " |",
             "|---|---:|---:|---:|" + "---:|" * len(levels)]
    for _, group in cases.groupby(["changed", "velocity", "cv", "density"], sort=False):
        first = group.iloc[0]
        values = group.set_index("mesh")
        cells = [f"{values.loc[lv, 'mean_abs_dev_pct']:.1f} ({values.loc[lv, 'mean_dev_pct']:+.1f})"
                 for lv in levels]
        lines.append(f"| {first['changed']} | {first['velocity']:g} | {first['cv']:g} | "
                     f"{first['density']:g} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def plot_band(series, band, params, primary, out):
    window = params["metrics"]["eval_window_s"]
    fig, ax = pl.plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(top=0.84, left=0.1, right=0.97, bottom=0.11)
    ax.fill_between(band["t"] * 1e3, band["S_corr_low"] * 1e3, band["S_corr_high"] * 1e3,
                    color=pl.COLORS["corr"], alpha=0.15, lw=0, label="correlation, assumed input ranges")
    ax.plot(band["t"] * 1e3, band["S_corr_base"] * 1e3, "--", color=pl.COLORS["corr"], lw=2,
            label="correlation, baseline inputs")
    for level, table in series.items():
        ax.plot(table["t"] * 1e3, table[primary] * 1e3, "-o", ms=3.2, color=pl.COLORS[level],
                label=f"sprayFoam, {level} mesh")
    for edge in window:
        ax.axvline(edge * 1e3, color="#999999", lw=0.8, ls=":")
    ax.set_xlabel("time after start of injection (ms)")
    ax.set_ylabel(f"penetration length {primary} (mm)")
    ax.legend(loc="upper left")
    pl.add_titles(fig, "Penetration and the effect of the correlation inputs",
                  "Band: all combinations of the assumed ranges in params.json (not a confidence interval)", 0.975)
    pl.save_figure(fig, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default=str(ROOT / "params.json"))
    parser.add_argument("--results", default=str(ROOT / "results"), help="folder with metrics_<level>.csv")
    parser.add_argument("--out", default=str(ROOT / "results" / "input_sensitivity"))
    args = parser.parse_args()

    params = json.loads(Path(args.params).read_text())
    ambient = params["ambient"]
    rho_a = corr.gas_density(ambient["pressure_Pa"], ambient["temperature_K"], ambient["gas_constant_J_per_kgK"])
    primary = f"S{params['metrics']['primary_percentile']}"
    levels = list(params["mesh_levels"])
    series = {lv: pd.read_csv(Path(args.results) / f"metrics_{lv}.csv") for lv in levels}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = one_at_a_time(series, params, rho_a, primary)
    cases.round(3).to_csv(out_dir / "one_at_a_time.csv", index=False)
    band = envelope(series[levels[0]]["t"].values, params, rho_a)
    band.to_csv(out_dir / "envelope.csv", index=False)
    write_markdown(cases, out_dir / "summary.md", levels)
    pl.apply_style()
    plot_band(series, band, params, primary, out_dir / "penetration_band.png")

    print((out_dir / "summary.md").read_text())
    last = band.iloc[-1]
    print(f"band at {1e3 * last['t']:.2f} ms: {1e3 * last['S_corr_low']:.2f} to "
          f"{1e3 * last['S_corr_high']:.2f} mm (baseline {1e3 * last['S_corr_base']:.2f} mm)")


if __name__ == "__main__":
    main()
