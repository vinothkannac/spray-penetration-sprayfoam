#!/usr/bin/env python3
"""Which part of the setup is behind the gap between sprayFoam and Hiroyasu-Arai?

The cases of scripts/make_gap_cases.py each change one thing in the medium-mesh case. For each
one I compare the penetration with the baseline and with the correlation, and I fit the
exponent n in S ~ t^n (the correlation gives 0.5 after break-up).

    python3 analysis/gap_study.py                 # reads cases/gap and writes results/gap_study
    python3 analysis/gap_study.py --from-csv      # only redo the tables from the saved csv files

Which correlation
- The correlation takes a pressure drop, and the tutorial only gives a velocity. The solver
  injects at U = mdot / (rho_l * Cd * A), and its pressure-driven option uses
  U = sqrt(2*dp/rho_l). So the pressure drop that belongs to this injector is
  0.5 * rho_l * (U / cv)^2 with cv near 1. A discharge coefficient is the velocity coefficient
  times the area coefficient, and the area coefficient is at most 1, so cv >= Cd = 0.9.
- I therefore list the deviation for cv = 0.9 (params.json) and 1. cv = 0.39 is listed too, to
  show what the earlier choice gave.

The constant-velocity case is compared with the same constant U as the others. It is the only
case that injects the way the correlation assumes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudio
import correlations as corr
import plotting as pl
import spray_metrics as sm
from ramp_up_check import time_exponent, velocity_history

ROOT = Path(__file__).resolve().parents[1]
EARLY = "early_output"
COEFFICIENTS = (0.39, 0.9, 1.0)
LATE_START_S = 5e-4  # start of the second window for the exponent


def correlation(t, params, rho_a, cv):
    injector = params["injector"]
    return corr.hiroyasu_arai(t, injector["nozzle_diameter_m"], injector["injection_velocity_m_s"],
                              injector["liquid_density_kg_m3"], rho_a, cv)


def summarise(series, params, rho_a, primary):
    """One row per case. series maps the case name to its parcel table."""
    window = params["metrics"]["eval_window_s"]

    def between(table, start):
        t = table["t"].values
        return (t >= start - 1e-12) & (t <= window[1] + 1e-12) & table[primary].notna().values

    base = series["baseline"]
    base_mean = base.loc[between(base, window[0]), primary].mean()
    rows = []
    for name, table in series.items():
        if name == EARLY:
            continue
        selected, late = between(table, window[0]), between(table, LATE_START_S)
        t, s = table["t"].values, table[primary].values
        row = {"case": name, "S_end_mm": 1e3 * s[selected][-1], "mean_S_mm": 1e3 * s[selected].mean(),
               "change_vs_baseline_pct": 100 * (s[selected].mean() / base_mean - 1),
               "exponent_n": time_exponent(t[selected], s[selected]),
               "exponent_n_late": time_exponent(t[late], s[late])}
        for cv in COEFFICIENTS:
            s_corr = correlation(t[selected], params, rho_a, cv)
            row[f"dev_cv{cv:g}_pct"] = float(np.mean(100 * (s[selected] / s_corr - 1)))
        rows.append(row)
    return pd.DataFrame(rows)


def write_markdown(path, table, early, window):
    lines = [f"One change per case, medium mesh. Mean over {window[0] * 1e3:g}-{window[1] * 1e3:g} ms; "
             "deviations are signed means in %. The correlation after break-up has n = 0.50.", "",
             "| Case | S99 at 1 ms (mm) | change of mean S99 (%) | n | n from 0.5 ms | dev. cv = 0.39 | "
             "dev. cv = 0.9 | dev. cv = 1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table.to_dict(orient="records"):
        lines.append(f"| {row['case']} | {row['S_end_mm']:.1f} | {row['change_vs_baseline_pct']:+.1f} | "
                     f"{row['exponent_n']:.2f} | {row['exponent_n_late']:.2f} | {row['dev_cv0.39_pct']:+.1f} | "
                     f"{row['dev_cv0.9_pct']:+.1f} | {row['dev_cv1_pct']:+.1f} |")
    if early is not None:
        lines += ["", "Start of injection, written every 5 us. 'Exit distance' is the integral of the injection "
                  "velocity: how far liquid would get without drag.", "",
                  "| t (us) | S_max (mm) | S99 (mm) | exit distance (mm) | S_max / exit distance |",
                  "|---:|---:|---:|---:|---:|"]
        for row in early.to_dict(orient="records"):
            lines.append(f"| {row['t'] * 1e6:.0f} | {row['S_max'] * 1e3:.2f} | {row['S99'] * 1e3:.2f} | "
                         f"{row['exit_distance'] * 1e3:.2f} | {row['S_max'] / row['exit_distance']:.2f} |")
    path.write_text("\n".join(lines) + "\n")


def plot_cases(series, params, rho_a, primary, out):
    window = params["metrics"]["eval_window_s"]
    names = [name for name in series if name != EARLY]
    fig, axes = pl.plt.subplots(3, 3, figsize=(10, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.87, left=0.08, right=0.98, bottom=0.08, hspace=0.25, wspace=0.08)
    base = series["baseline"]
    for axis, name in zip(axes.flat, [n for n in names if n != "baseline"]):
        axis.axvspan(window[0] * 1e3, window[1] * 1e3, color=pl.COLORS["window"], zorder=0)
        t = base["t"].values
        for cv, style in ((0.9, "--"), (1.0, ":")):
            axis.plot(t * 1e3, correlation(t, params, rho_a, cv) * 1e3, style, color=pl.COLORS["corr"],
                      lw=1.4, label=f"correlation, cv = {cv:g}")
        axis.plot(t * 1e3, base[primary] * 1e3, color=pl.COLORS["medium"], lw=1.6, label="baseline")
        axis.plot(series[name]["t"] * 1e3, series[name][primary] * 1e3, color=pl.COLORS["fine"], lw=1.6,
                  label="changed case")
        axis.set_title(name.replace("_", " "), fontsize=10)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    for axis in list(axes.flat)[len(names) - 1:]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel(f"{primary} (mm)")
    for axis in axes[-1]:
        axis.set_xlabel("time (ms)")
    pl.add_titles(fig, "What moves the penetration?", "One change per case, medium mesh", 0.985)
    pl.save_figure(fig, out)


def early_table(case, params):
    """Parcel penetration in the first 0.1 ms next to the distance the injection velocity covers."""
    injector = params["injector"]
    table = sm.parcel_timeseries(cloudio.read_cloud(case), injector["origin_m"], injector["direction"],
                                 params["metrics"])
    injection = cloudio.read_injection(case)
    t_grid, _, mean = velocity_history(injection, injector["liquid_density_kg_m3"], table["t"].max())
    table["exit_distance"] = np.interp(table["t"], t_grid, mean) * table["t"]
    return table[["t", "S_max", "S99", "exit_distance"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default=str(ROOT / "params.json"))
    parser.add_argument("--cases", default=str(ROOT / "cases" / "gap"))
    parser.add_argument("--out", default=str(ROOT / "results" / "gap_study"))
    parser.add_argument("--from-csv", action="store_true", help="use the saved csv files, no case data needed")
    args = parser.parse_args()

    params = json.loads(Path(args.params).read_text())
    ambient, injector = params["ambient"], params["injector"]
    rho_a = corr.gas_density(ambient["pressure_Pa"], ambient["temperature_K"], ambient["gas_constant_J_per_kgK"])
    primary = f"S{params['metrics']['primary_percentile']}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        series = {p.stem.removeprefix("metrics_"): pd.read_csv(p) for p in sorted(out_dir.glob("metrics_*.csv"))}
        early_file = out_dir / "early.csv"
        early = pd.read_csv(early_file) if early_file.is_file() else None
    else:
        series, early = {}, None
        for case in sorted(Path(args.cases).iterdir()):
            if case.name == EARLY:
                early = early_table(case, params)
                early.to_csv(out_dir / "early.csv", index=False)
                continue
            frames = cloudio.read_cloud(case)
            # A run that stopped early must not be compared with complete runs
            if frames[-1]["t"] < params["end_time_s"] - 1e-9:
                sys.exit(f"{case.name} ends at {frames[-1]['t']} s; run it to the end first")
            series[case.name] = sm.parcel_timeseries(frames, injector["origin_m"], injector["direction"],
                                                     params["metrics"])
            series[case.name].to_csv(out_dir / f"metrics_{case.name}.csv", index=False)

    table = summarise(series, params, rho_a, primary)
    write_markdown(out_dir / "summary.md", table, early, params["metrics"]["eval_window_s"])
    pl.apply_style()
    plot_cases(series, params, rho_a, primary, out_dir / "gap_study.png")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
