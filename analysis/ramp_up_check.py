#!/usr/bin/env python3
"""Does the injection ramp-up explain why sprayFoam is below Hiroyasu-Arai? And what does the
shape of the curve say when the velocity coefficient is left out?

I read the saved parcel results (results/metrics_<level>.csv) and the injection table of the
case, and only recalculate the correlation. This needs no new simulation:

    python3 analysis/ramp_up_check.py --injection-case $FOAM_TUTORIALS/lagrangian/sprayFoam/aachenBomb

The injection table is read from constant/sprayCloudProperties of that folder (a case or the
tutorial). make_cases.py does not change the injection, so the tutorial gives the same table
as the cases that were run.

Files written to the --out folder:
  quasi_steady.csv   correlation with the constant, the cumulative-mean and the instantaneous velocity
  summary.md         the numbers of both checks as tables
  ramp_up_check.png  penetration and deviation for the three correlation variants

Check 1: velocity history
- Hiroyasu-Arai assumes a constant velocity. The simulation does not have one: it starts low,
  peaks at 389 m/s and falls to about 200 m/s at 1 ms (README, Figure 3).
- Variant "cumulative mean": at every time t I use the mean velocity since the start of
  injection, U_mean(t) = (1/t) * integral of U from 0 to t. The tip position depends on the
  history, so this is the fairer quasi-steady choice. It is my own heuristic, not part of the
  published correlation. At the end of the window it equals the constant velocity I used before
  (the baseline is the mean over 0-1 ms), so it can only change the early times.
- Variant "instantaneous": I use U(t) at every time. This ignores the history and falls to
  about 200 m/s at 1 ms. It is not a prediction, only a check of how much the late velocity matters.

Check 2: comparison without the velocity coefficient
- Before break-up the correlation is S = U * t and does not contain cv. After break-up it
  scales with cv^(-1/2) and with t^(1/2). So two things can be compared without choosing cv:
  the exponent n in S ~ t^n (the correlation gives 0.5), and the cv that would make the second
  stage of the correlation equal to the simulation ("implied cv"). The implied cv is a
  diagnostic and not a fit. A value above 1 is not physical for a nozzle. Times before the
  break-up time of their own implied cv are left out, because the second stage does not apply.
- The stage before break-up cannot be checked with the saved data. With cv = 0.39 it ends at
  32.8 us and the first saved time is 50 us. The report says so.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudio
import correlations as corr
import plotting as pl

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = Path("lagrangian") / "sprayFoam" / "aachenBomb"


def find_injection_case(user_path):
    """The folder with constant/sprayCloudProperties: the argument, or the tutorial."""
    if user_path:
        return Path(user_path)
    foam_tutorials = os.environ.get("FOAM_TUTORIALS")
    if not foam_tutorials:
        sys.exit("Pass --injection-case (a case or the aachenBomb tutorial), or source the OpenFOAM bashrc.")
    return Path(foam_tutorials) / TUTORIAL


def velocity_history(injection, rho_l, end_time, n=20001):
    """Injection velocity U(t) from the table, same formula as the solver (plotting.injection_velocity),
    and its cumulative mean from 0 to t. Both on a fine time grid up to end_time."""
    t_tab, profile = injection["t"], injection["profile"]
    t = np.linspace(0.0, end_time, n)
    full = np.linspace(0.0, injection["duration"], n)
    integral = np.trapezoid(np.interp(full, t_tab, profile), full)
    area = 0.25 * np.pi * injection["outerDiameter"] ** 2
    u = injection["massTotal"] * np.interp(t, t_tab, profile) / integral / (rho_l * injection["Cd"] * area)
    steps = 0.5 * (u[1:] + u[:-1]) * np.diff(t)
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    mean = np.empty_like(u)
    mean[1:] = travelled[1:] / t[1:]
    mean[0] = u[0]
    return t, u, mean


def correlation_variants(times, injector, rho_a, cv, t_grid, u_grid, mean_grid):
    """Correlation at the given times with a constant, a cumulative-mean and an instantaneous velocity."""
    d0, rho_l = injector["nozzle_diameter_m"], injector["liquid_density_kg_m3"]
    constant = corr.hiroyasu_arai(times, d0, injector["injection_velocity_m_s"], rho_l, rho_a, cv)
    u_mean = np.interp(times, t_grid, mean_grid)
    u_inst = np.interp(times, t_grid, u_grid)
    # The correlation takes one velocity, so I call it once for every time
    cumulative = np.array([float(corr.hiroyasu_arai(t, d0, u, rho_l, rho_a, cv)) for t, u in zip(times, u_mean)])
    instantaneous = np.array([float(corr.hiroyasu_arai(t, d0, u, rho_l, rho_a, cv)) for t, u in zip(times, u_inst)])
    return {"constant": constant, "cumulative_mean": cumulative, "instantaneous": instantaneous,
            "U_cumulative_mean": u_mean, "U_instantaneous": u_inst}


def window_selection(table, window, primary):
    t = table["t"].values
    return (t >= window[0] - 1e-12) & (t <= window[1] + 1e-12) & table[primary].notna().values


def deviation_pct(s_sim, s_corr):
    return 100.0 * (s_sim - s_corr) / s_corr


def time_exponent(t, s):
    """Exponent n of a power law S = a * t^n, from a straight line fit in log-log."""
    return float(np.polyfit(np.log(t), np.log(s), 1)[0])


def implied_cv(t, s_sim, injector, rho_a, u):
    """The velocity coefficient for which the second stage of the correlation equals the simulation.

    S = 2.95 * (dp/rho_a)^0.25 * sqrt(d0*t) gives the pressure drop that is needed, and then
    cv = U / sqrt(2*dp/rho_l). It is a diagnostic and not a fit: a value above 1 is not
    physical for a nozzle. Returns cv and a flag that says whether the second stage applies
    at that time (t is after the break-up time that belongs to this cv).
    """
    d0, rho_l = injector["nozzle_diameter_m"], injector["liquid_density_kg_m3"]
    dp = rho_a * (s_sim / (2.95 * np.sqrt(d0 * t))) ** 4
    cv = u / np.sqrt(2.0 * dp / rho_l)
    t_break = np.array([corr.break_up_time(d0, u, rho_l, rho_a, c) for c in cv])
    return cv, t >= t_break


def summarise_implied_cv(t, cv, second_stage):
    """Mean, first and last implied cv, only over the times where the second stage applies."""
    t, cv = t[second_stage], cv[second_stage]
    if not len(cv):
        return {"implied_cv_mean": np.nan, "implied_cv_first": np.nan, "implied_cv_last": np.nan,
                "first_used_time_s": np.nan}
    return {"implied_cv_mean": float(np.mean(cv)), "implied_cv_first": float(cv[0]),
            "implied_cv_last": float(cv[-1]), "first_used_time_s": float(t[0])}


def analyse(series, params, rho_a, primary, injection):
    injector = params["injector"]
    window = params["metrics"]["eval_window_s"]
    cv = injector["velocity_coefficient"]
    levels = list(series)
    t_all = series[levels[0]]["t"].values
    t_grid, u_grid, mean_grid = velocity_history(injection, injector["liquid_density_kg_m3"], t_all.max())

    variants = correlation_variants(t_all, injector, rho_a, cv, t_grid, u_grid, mean_grid)
    curves = pd.DataFrame({"t": t_all, "U_instantaneous_m_s": variants["U_instantaneous"],
                           "U_cumulative_mean_m_s": variants["U_cumulative_mean"],
                           "S_corr_constant": variants["constant"],
                           "S_corr_cumulative_mean": variants["cumulative_mean"],
                           "S_corr_instantaneous": variants["instantaneous"]})

    rows, shape_rows = [], []
    for level in levels:
        table = series[level]
        selected = window_selection(table, window, primary)
        s_sim = table[primary].values
        for name in ("constant", "cumulative_mean", "instantaneous"):
            errors = deviation_pct(s_sim[selected], variants[name][selected])
            rows.append({"mesh": level, "variant": name, "mean_abs_dev_pct": float(np.mean(np.abs(errors))),
                         "mean_dev_pct": float(np.mean(errors)),
                         "dev_at_last_time_pct": float(deviation_pct(s_sim[-1], variants[name][-1])),
                         "dev_at_first_time_pct": float(deviation_pct(s_sim[0], variants[name][0]))})
        t_w = table["t"].values[selected]
        cv_implied, second_stage = implied_cv(t_w, s_sim[selected], injector, rho_a, injector["injection_velocity_m_s"])
        shape_rows.append({"mesh": level, "exponent_n": time_exponent(t_w, s_sim[selected]),
                           **summarise_implied_cv(t_w, cv_implied, second_stage),
                           "second_stage_times": int(second_stage.sum()), "window_times": int(len(t_w))})
    exponent_corr = time_exponent(t_all[(t_all >= window[0] - 1e-12) & (t_all <= window[1] + 1e-12)],
                                  variants["constant"][(t_all >= window[0] - 1e-12) & (t_all <= window[1] + 1e-12)])
    t_break = corr.break_up_time(injector["nozzle_diameter_m"], injector["injection_velocity_m_s"],
                                 injector["liquid_density_kg_m3"], rho_a, cv)
    return curves, pd.DataFrame(rows), pd.DataFrame(shape_rows), exponent_corr, t_break


def write_markdown(path, variants, shape, exponent_corr, t_break, first_time, levels, window):
    names = {"constant": "constant mean velocity (my baseline)", "cumulative_mean": "cumulative-mean velocity",
             "instantaneous": "instantaneous velocity (ignores the history)"}
    lines = [f"Check 1: velocity history. Mean absolute deviation (mean deviation) of S99 from the correlation over "
             f"{window[0] * 1e3:g}-{window[1] * 1e3:g} ms, in %.", "",
             "| Correlation with | " + " | ".join(levels) + " | medium, at the first saved time | medium, at the last time |",
             "|---|" + "---:|" * (len(levels) + 2)]
    for name, label in names.items():
        cells = []
        for level in levels:
            row = variants[(variants["mesh"] == level) & (variants["variant"] == name)].iloc[0]
            cells.append(f"{row['mean_abs_dev_pct']:.1f} ({row['mean_dev_pct']:+.1f})")
        medium = variants[(variants["mesh"] == "medium") & (variants["variant"] == name)].iloc[0]
        lines.append(f"| {label} | " + " | ".join(cells) +
                     f" | {medium['dev_at_first_time_pct']:+.1f} | {medium['dev_at_last_time_pct']:+.1f} |")
    lines += ["", "Check 2: shape and implied velocity coefficient (window only).", "",
              f"The correlation after break-up gives an exponent n = {exponent_corr:.2f} in S ~ t^n.", "",
              "The implied cv uses only the times in the second stage. Before break-up the formula does not apply.", "",
              "| Mesh | exponent n of S99 | implied cv, mean | implied cv at first used time | implied cv at last used time | first used time (ms) | times in the second stage |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in shape.to_dict(orient="records"):
        lines.append(f"| {row['mesh']} | {row['exponent_n']:.2f} | {row['implied_cv_mean']:.2f} | "
                     f"{row['implied_cv_first']:.2f} | {row['implied_cv_last']:.2f} | {row['first_used_time_s'] * 1e3:g} | "
                     f"{row['second_stage_times']} of {row['window_times']} |")
    lines += ["", f"Stage before break-up (S = U t, no cv): it ends at {t_break * 1e6:.1f} us and the first saved time is "
              f"{first_time * 1e6:.0f} us, so the saved data cannot test it."]
    path.write_text("\n".join(lines) + "\n")


def plot_check(series, curves, params, primary, out):
    window = params["metrics"]["eval_window_s"]
    levels = list(series)
    fig, (a1, a2) = pl.plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.1})
    fig.subplots_adjust(top=0.865, left=0.1, right=0.97, bottom=0.08)
    for a in (a1, a2):
        a.axvspan(window[0] * 1e3, window[1] * 1e3, color=pl.COLORS["window"], zorder=0)
    t = curves["t"] * 1e3
    a1.plot(t, curves["S_corr_constant"] * 1e3, "--", color=pl.COLORS["corr"], lw=2, label="correlation, constant mean velocity")
    a1.plot(t, curves["S_corr_cumulative_mean"] * 1e3, "-", color=pl.COLORS["corr"], lw=1.6,
            label="correlation, cumulative-mean velocity")
    a1.plot(t, curves["S_corr_instantaneous"] * 1e3, ":", color=pl.COLORS["corr"], lw=1.6,
            label="correlation, instantaneous velocity (ignores the history)")
    for level in levels:
        table = series[level]
        a1.plot(table["t"] * 1e3, table[primary] * 1e3, "-o", ms=3.2, color=pl.COLORS[level], label=f"sprayFoam, {level} mesh")
        for column, style in (("S_corr_cumulative_mean", "-"), ("S_corr_instantaneous", ":")):
            err = deviation_pct(table[primary].values, curves[column].values)
            a2.plot(table["t"] * 1e3, err, style, marker="o", ms=2.6, color=pl.COLORS[level])
    a1.set_ylabel(f"penetration length {primary} (mm)")
    a1.legend(loc="upper left", fontsize=8.5)
    a2.axhline(0, color=pl.COLORS["corr"], lw=1.0, ls="--")
    a2.set_ylabel("deviation (%)")
    a2.text(0.985, 0.06, "solid: cumulative mean, dotted: instantaneous", transform=a2.transAxes, ha="right", fontsize=8.5, color="#555555")
    a2.set_xlabel("time after start of injection (ms)")
    pl.add_titles(fig, "Does the injection ramp-up explain the gap?",
                  "Correlation with the velocity history of the injection table (my own quasi-steady variants)", 0.985)
    pl.save_figure(fig, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default=str(ROOT / "params.json"))
    parser.add_argument("--results", default=str(ROOT / "results"), help="folder with metrics_<level>.csv")
    parser.add_argument("--injection-case", default=None, help="folder with constant/sprayCloudProperties")
    parser.add_argument("--out", default=str(ROOT / "results" / "ramp_up_check"))
    args = parser.parse_args()

    params = json.loads(Path(args.params).read_text())
    ambient = params["ambient"]
    rho_a = corr.gas_density(ambient["pressure_Pa"], ambient["temperature_K"], ambient["gas_constant_J_per_kgK"])
    primary = f"S{params['metrics']['primary_percentile']}"
    levels = list(params["mesh_levels"])
    series = {lv: pd.read_csv(Path(args.results) / f"metrics_{lv}.csv") for lv in levels}
    injection = cloudio.read_injection(find_injection_case(args.injection_case))

    curves, variants, shape, exponent_corr, t_break = analyse(series, params, rho_a, primary, injection)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out_dir / "quasi_steady.csv", index=False)
    write_markdown(out_dir / "summary.md", variants, shape, exponent_corr, t_break,
                   float(series[levels[0]]["t"].iloc[0]), levels, params["metrics"]["eval_window_s"])
    pl.apply_style()
    plot_check(series, curves, params, primary, out_dir / "ramp_up_check.png")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
