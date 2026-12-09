#!/usr/bin/env python3
"""Animated GIF of the spray for the three meshes, built from the written parcel files.

Output: results/figures/spray_growth.gif (one frame for every written time).
It uses the same readers and the same S99 definition as the analysis, so the animation
shows the numbers in the tables and nothing else.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudio
import plotting as pl
import render_images as ri
import spray_metrics as sm

import matplotlib.pyplot as plt
from PIL import Image
import io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.json")
    ap.add_argument("--cases", default="cases")
    ap.add_argument("--out", default="results/figures/spray_growth.gif")
    ap.add_argument("--ms-per-frame", type=int, default=180)
    args = ap.parse_args()

    params = json.loads(Path(args.params).read_text())
    inj = params["injector"]
    d_ax = sm.unit(inj["direction"])
    lat_ax = ri.lateral_axis(inj["direction"], params["images"]["view_lateral_axis"])
    primary = f"S{params['metrics']['primary_percentile']}"
    levels = ["coarse", "medium", "fine"]
    data = {lv: [f for f in cloudio.read_cloud(Path(args.cases) / lv) if len(f["pos"])] for lv in levels}
    times = [f["t"] for f in data["medium"]]
    vmax = np.percentile(np.concatenate([f["d"] for f in data["medium"]]) * 1e6, 99.5)
    s_max = max(sm.mass_percentile_axial(
        (f["pos"] - inj["origin_m"]) @ d_ax, sm.liquid_mass_weight(f["d"], f["nParticle"]), 99)
        for lv in levels for f in data[lv]) * 1e3

    pl.apply_style()
    rng = np.random.default_rng(1)
    images = []
    for t in times:
        fig, axes = plt.subplots(1, 3, figsize=(9, 5.4), sharey=True)
        fig.subplots_adjust(top=0.80, left=0.08, right=0.88, bottom=0.12, wspace=0.12)
        sc = None
        for a, lv in zip(axes, levels):
            fr = min(data[lv], key=lambda f: abs(f["t"] - t))
            rel = fr["pos"] - np.asarray(inj["origin_m"])
            s, lat = rel @ d_ax * 1e3, rel @ lat_ax * 1e3
            dia = fr["d"] * 1e6
            idx = rng.permutation(len(s))[:25000]
            idx = idx[np.argsort(dia[idx])[::-1]]
            sc = a.scatter(lat[idx], s[idx], c=dia[idx], s=2.2, cmap="viridis", vmin=0, vmax=vmax,
                           rasterized=True, linewidths=0)
            s99 = sm.mass_percentile_axial(s, sm.liquid_mass_weight(fr["d"], fr["nParticle"]), 99)
            a.axhline(s99, color=pl.COLORS["corr"], ls="--", lw=1.2)
            a.text(9.6, s99 + 0.8, f"{primary} = {s99:.1f} mm", ha="right", va="top", fontsize=8.5)
            a.set_xlim(-10, 10)
            a.set_ylim(s_max * 1.15, -1)
            a.set_aspect("equal")
            a.set_xlabel("lateral position (mm)")
            a.set_title(f"{lv}\n{len(s):,} parcels", color=pl.COLORS[lv], fontweight="bold", fontsize=9.5, loc="left")
        axes[0].set_ylabel("axial distance from nozzle (mm)")
        cb = fig.colorbar(sc, cax=fig.add_axes([0.9, 0.12, 0.015, 0.68]))
        cb.set_label("parcel diameter (µm)")
        pl.add_titles(fig, f"Spray growth, t = {t * 1e3:.2f} ms",
                      "Side projection of the Lagrangian parcels; dashed = penetration length", 0.985)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="white")
        plt.close(fig)
        images.append(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    durations = [args.ms_per_frame] * len(images)
    durations[-1] = 1800  # hold the last frame
    pal = [im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in images]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {out} ({len(images)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
