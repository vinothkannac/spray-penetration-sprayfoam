# Spray penetration in a constant-volume chamber: OpenFOAM `sprayFoam` vs. Hiroyasu–Arai, with a Python image pipeline

I simulate a liquid n-heptane spray injected into a high-pressure chamber (the OpenFOAM **aachenBomb** tutorial)
with ESI OpenFOAM v2606 on three meshes. I measure the liquid penetration length and the spray angle from the
Lagrangian parcels, compare the penetration with the **Hiroyasu–Arai correlation**, quantify the mesh sensitivity
(grid convergence index, GCI), and run a classical **image-processing pipeline** on back-lit frames that I render
from the parcels. The same pipeline also runs on real camera frames.

![Penetration length over time for three meshes against the Hiroyasu–Arai correlation](results/figures/04_penetration.png)

*Figure 1. Liquid penetration length S99 (axial distance containing 99 % of the liquid mass) over time for the three
meshes, against the Hiroyasu–Arai correlation (dashed). Pink crosses: the same quantity measured with the image
pipeline on frames rendered from the medium-mesh parcels. Panel (b) shows the deviation from the correlation; the
grey band is the evaluation window (0.2–1.0 ms).*

The reference is an empirical correlation, not measured data, and the image frames are rendered from the simulation
parcels (see [Limitations](#5-limitations)).

## Headline results

All numbers are from my run (`results/summary.json`, `results/validation_table.md`). Window 0.2–1.0 ms, metric S99.

| Mesh | Cells | Mean S99 (mm) | Mean abs. deviation from correlation (%) | Mean deviation (%) | Deviation at 1 ms (%) | Spray angle from parcels (°) | Run time (serial) |
|---|---:|---:|---:|---:|---:|---:|---:|
| coarse | 78,848 | 18.41 | 34.7 | −34.7 | −24.9 | 26.0 | 6 min |
| medium | 168,100 | 24.08 | 14.3 | −14.3 | −5.1 | 20.4 | 30 min |
| fine | 365,170 | 25.33 | 9.5 | −9.5 | −2.1 | 19.0 | 100 min |

- The mean absolute deviation from Hiroyasu–Arai is **9.5 % on the fine and 14.3 % on the medium mesh** (34.7 % on the
  coarse mesh), with the velocity coefficient c_v = 0.9. With c_v = 1, the other end of the range for this injector, it
  is 6.1 %, 9.6 % and 31.1 % (see [Velocity coefficient](#velocity-coefficient)).
- sprayFoam is below the correlation on all meshes, mostly early on. It grows as about t^0.7, the correlation as t^0.5,
  so the deviation at 1 ms is only a few percent on the medium and fine meshes.
- Single changes of the turbulence, break-up or time-step settings move the penetration by 5–20 %
  (see [What moves the deviation](#what-moves-the-deviation)). The agreement is therefore not a validation.
- Mesh sensitivity of the window-mean S99: 5.2 % between medium and fine (24.08 → 25.33 mm).
  **Grid convergence index: 9.1 % at the fine mesh** if I assume the formal second order. The script's observed
  order is p = 6.0, which gives a GCI of only 1.6 %, but I do not trust that value (see
  [Mesh convergence](#3-mesh-convergence)).
- The image pipeline recovers the parcel-based penetration to 2.9 % on average over the 17 frames in the window
  (3.7 % over all 20 rendered frames).
- Spray angle from the images is 21.2°, from the parcels 20.4° (see [Imaging pipeline](#4-imaging-pipeline)).

## 1. The test case: the Aachen bomb

The **aachenBomb** tutorial of OpenFOAM (`tutorials/lagrangian/sprayFoam/aachenBomb`) is a liquid n-heptane spray
injected into a closed chamber filled with gas. It is named after the constant-volume combustion chamber ("bomb")
used in spray research at RWTH Aachen; I did not check the original experimental publication, so I make **no claim
that my results match its measurements**. A constant-volume chamber is a standard spray experiment because the
ambient pressure, temperature and density are fixed and known, so the spray can be studied without engine motion.

![Chamber geometry, injector cone and the three meshes](results/figures/01_setup.png)

*Figure 2. (a) The chamber: 20 × 20 × 100 mm, injector at the top end on the axis, spraying downward into
quiescent air at 5 MPa and 293 K. The injection cone has a full angle of 20° (half angle 10°). (b–d) Zoom on the
injector end of the three meshes, with the cone drawn on top. (e) Cell edge lengths compared with the nozzle
diameter: the 190 µm nozzle is smaller than a single cell on every mesh, so the injection is sub-grid and
the spray starts as parcels in one cell.*

**Solver and models** (all unchanged from the tutorial; I only changed what the table lists below):

| Item | Setting |
|---|---|
| Solver | `sprayFoam` (compressible, Eulerian gas + Lagrangian liquid parcels, two-way coupled) |
| Turbulence | RAS, k–ε |
| Injection | `coneNozzleInjection`, solid cone, 10° half angle, 6 mg in 1.25 ms, Rosin–Rammler size distribution between 1 and 150 µm, 2·10⁷ parcels/s |
| Drag, heat transfer | sphere drag, Ranz–Marshall |
| Break-up | Reitz–Diwakar (no atomization model, no dispersion model, no stochastic collisions) |
| Evaporation | `liquidEvaporationBoil`; walls rebound parcels |
| Gas | air (O₂ 0.234, N₂ 0.766 mass fraction), 5 MPa |

**What I changed in the tutorial** (done by `scripts/make_cases.py` on a copy; the tutorial itself is never edited):

| Change | Value | Why |
|---|---|---|
| End time / write interval | 1 ms / 50 µs | enough time for the correlation's square-root regime, 20 frames |
| Chamber temperature | 800 K → 293 K (`mode: cold`) | I want the tip penetration of a *non-evaporating* spray, which is what Hiroyasu–Arai describes. At the tutorial's 800 K the liquid evaporates and its length saturates. I did not quantify the evaporated mass in the cold case; the premise is the low gas temperature. |
| Output format | ASCII | my parcel reader parses text files |
| Cells per direction | × 0.77, × 1.00, × 1.30 | three uniformly refined meshes (refinement ratio ≈ 1.29–1.30) |

### The injection is not constant

The tutorial uses `flowType flowRateAndDischarge`: the injection velocity follows a tabulated flow-rate history.
I reproduced the solver formula,
U(t) = massTotal · profile(t) / ∫profile dt / (ρ_l · C_d · A),
and drew it from the tutorial's own table:

![Mass flow rate and injection velocity over time](results/figures/02_injection.png)

*Figure 3. (a) Mass flow rate of the tutorial's injection table. (b) The resulting injection velocity (solid) and
the constant 305 m/s that I use in the correlation (dashed). The velocity peaks at 389 m/s and falls to about
200 m/s by 1 ms; its mean over 0–1 ms is 305.3 m/s. The liquid density of 662 kg/m³ is a literature estimate for
n-heptane at 320 K, not a value read from OpenFOAM.*

This matters for the comparison: **Hiroyasu–Arai assumes a constant velocity, the simulation does not.** I use the
time-mean velocity (305 m/s) and the pressure drop dp = ½ ρ_l (U / c_v)² with c_v = 0.9 (about 380 bar, see
[Velocity coefficient](#velocity-coefficient)). The deviation is largest at the start;
[Ramp-up check](#ramp-up-check) tests how much of this the injection ramp-up explains.

## 2. How penetration and angle are measured

| Item | Definition |
|---|---|
| Penetration `S99` | Axial distance from the nozzle containing 99 % of the liquid mass (parcel mass ∝ `nParticle · d³`). `S95` and `S_max` are also written to `results/metrics_*.csv`. |
| Spray angle | Linear fit of the 95th-percentile radial parcel position between 20 % and 80 % of the penetration; full angle = 2·atan(slope). |
| Correlation | Hiroyasu–Arai (1990) with the constant velocity, c_v = 0.9 and dp above; break-up time 75.8 µs, air density 59.5 kg/m³. |
| Deviation | (S99 − S_HA) / S_HA, averaged over 0.2–1.0 ms; "mean absolute" uses \|deviation\|. |

I use a mass percentile rather than the furthest parcel because the furthest parcel is a single fast droplet and is
noisy. The reasoning and the alternatives are in the comments of `analysis/spray_metrics.py`.

### Correlation inputs

`analysis/input_sensitivity.py` recalculates only the correlation and compares it with the saved parcel results, so it
needs no new simulation. I chose the ranges myself (`sensitivity` in `params.json`); they are **not measured
uncertainties**. The solver derives the velocity from the mass flow rate, so when I change the liquid density I also
scale the velocity with 1/ρ_l. Velocities in the table are values at the baseline density.

| One input changed | Coarse | Medium | Fine |
|---|---:|---:|---:|
| baseline (305 m/s, c_v = 0.9, 662 kg/m³) | 34.7 | 14.3 | 9.5 |
| velocity 274.5 m/s (−10 %) | 31.1 | 9.6 | 6.1 |
| velocity 389 m/s (peak of the injection table) | 42.1 | 24.1 | 19.8 |
| velocity coefficient c_v = 1 | 31.1 | 9.6 | 6.1 |
| liquid density 640 kg/m³ | 35.2 | 15.0 | 10.2 |
| liquid density 685 kg/m³ | 34.1 | 13.5 | 8.7 |

*Mean absolute deviation from the correlation over 0.2–1.0 ms, in %. Signed values are in
`results/input_sensitivity/summary.md`.*

![Penetration with the band of the correlation for the assumed input ranges](results/input_sensitivity/penetration_band.png)

*Correlation band from all combinations of the low, baseline and high inputs (32.4 to 41.4 mm at 1 ms, baseline
36.4 mm). It is not a confidence interval.*

- The choice of the velocity matters most, because the velocity is not constant (Figure 3). c_v from 0.9 to 1 changes
  the medium-mesh deviation from 14.3 % to 9.6 %. It has the same effect as a 10 % lower velocity, because only U / c_v
  enters the pressure drop. The liquid density hardly matters.
- The medium mesh is inside the band at the saved times from 0.65 ms, the fine mesh from 0.45 ms. Before that both are
  below it. The coarse mesh is never inside the band.

### Ramp-up check

The correlation assumes a constant velocity and the simulation does not (Figure 3), so I tested whether this explains
the gap. `analysis/ramp_up_check.py` uses the saved parcel results and the injection table of the tutorial (the same
table as the cases that were run), so it needs no new simulation. It tests the correlation with two velocities that
change with time. Both are my own heuristics and not part of the published correlation. The cumulative mean is the mean
velocity since the start of injection, which fits a tip position that depends on the history. The instantaneous velocity
ignores the history and only shows how much the late velocity matters.

| Correlation with | Coarse | Medium | Fine | Medium at 0.05 ms | Medium at 1 ms |
|---|---:|---:|---:|---:|---:|
| constant mean velocity (baseline) | 34.7 | 14.3 | 9.5 | −56.1 | −5.1 |
| cumulative-mean velocity | 36.9 | 17.2 | 12.6 | −10.9 | −5.2 |
| instantaneous velocity | 32.7 | 17.5 | 14.9 | −51.7 | +16.8 |

*Mean absolute deviation of S99 from the correlation over 0.2–1.0 ms, in %; the last two columns are the signed deviation.
Figure: `results/ramp_up_check/ramp_up_check.png`, numbers: `results/ramp_up_check/summary.md`.*

- **The ramp-up explains much of the start, not the window.** With the cumulative-mean velocity the deviation at the
  first saved time (50 µs) falls from −56 % to −11 %. In the window it is slightly worse than with the constant velocity.
- **The metric is not the reason.** S_max, the furthest parcel, differs from S99 by less than 1 % at 1 ms
  (medium mesh: 13.6 % against 14.3 %).
- **The shape differs, and this does not depend on c_v.** After break-up the correlation grows as t^0.5. The window
  values of S99 follow t^0.68 to t^0.74, so the simulation catches up with time.
- **Implied c_v.** The c_v that makes the second stage of the correlation equal to the simulation is 2.1 at 0.2 ms and
  1.0 at 1 ms on the medium mesh (fine: 1.75 and 0.94). It is a diagnostic and not a fit. A value above 1 is not
  physical for a nozzle, so the early part cannot be matched with any c_v.

### Velocity coefficient

The correlation needs a pressure drop. The tutorial gives no pressure, only a mass flow rate and a discharge
coefficient C_d = 0.9, from which the solver gets the velocity U = ṁ / (ρ_l C_d A). I convert U with
dp = ½ ρ_l (U / c_v)², where c_v is the velocity coefficient of the nozzle.

**Why c_v is between 0.9 and 1.**

- The discharge coefficient is the velocity coefficient times the area coefficient, C_d = C_v · C_a. The jet cannot be
  wider than the nozzle, so C_a ≤ 1 and therefore c_v ≥ C_d = 0.9.
- A nozzle cannot give more than the loss-free velocity, so c_v ≤ 1.
- The solver's pressure-driven injection option uses U = √(2 dp / ρ_l), which is c_v = 1.

I have no nozzle data to choose within this range. I use **c_v = 0.9** as the baseline, the end with the larger gap, and
give c_v = 1 next to it.

**Why not 0.39.** The correlation contains the number 0.39 in its first stage, S = 0.39 √(2 dp / ρ_l) t, and Arai's
review calls it a velocity coefficient. It was fitted to a jerk-type injection system. Using it a second time to get
dp from U is wrong for this injector:

- It would mean c_v = 0.39 < C_d = 0.9, which would need an area coefficient above 2.
- It gives dp ≈ 2000 bar for a 305 m/s injection, against 310–380 bar for c_v between 0.9 and 1.
- It stretches the correlation to 55 mm at 1 ms (36 mm with c_v = 0.9), and the medium-mesh deviation becomes 43.6 %.

The argument for 0.39 is that it is the published value and that it makes the tip speed before break-up equal to U.
It belongs to the injection system of the paper, not to this one. The constant 0.39 inside the formula stays unchanged.

**A limit of this choice.** For higher velocity coefficients (0.6 and 0.8, common-rail system) Arai's review also changes
the constant of the second stage from 2.95 to 3.36 (see [Correlation constants](#correlation-constants)). With 3.36 and
c_v = 0.9 the mean absolute deviation would be 24.7 % on the medium and 20.5 % on the fine mesh. I keep the original
constants; the figures above hold only for that set.

| Pressure drop from | dp (bar) | Break-up time (µs) | Coarse | Medium | Fine |
|---|---:|---:|---:|---:|---:|
| c_v = 0.9 (baseline) | 380 | 75.8 | 34.7 | 14.3 | 9.5 |
| c_v = 1 | 308 | 84.2 | 31.1 | 9.6 | 6.1 |
| c_v = 0.39 (not used) | 2024 | 32.8 | 57.0 | 43.6 | 40.4 |

*Mean absolute deviation over 0.2–1.0 ms, in %.*

### Correlation constants

I checked the three constants by eye against the original paper and against a later review:

- **Original paper.** H. Hiroyasu and M. Arai, SAE 900475 (1990), Eqs. 3–5, give 0.39, 2.95 and a break-up time
  constant of 28.65. These match the code.
- **Review.** M. Arai's 2022 [review](https://doi.org/10.3390/en15134926), Table 1, original column, gives 0.39,
  2.95 and 28.7. The 28.7 is 28.65 rounded. I recomputed the table from its own formulas, Kbt = Kbl/(√2·Kv) and
  Kp = 2^0.25·(Kbl·Kv)^0.5, and all entries reproduce (28.65, 2.95, 15.67, 3.36, 8.84, 3.36).
- **Continuity.** The two formulas should meet at the break-up time. With 0.39 and 2.95 they differ by 0.07 % if the
  break-up constant is 28.65, which the code uses, and by 0.7 % if it is 29.

**Which set, and what the other sets would do.** The review also lists modified sets from a common-rail system,
for a nearly constant injection velocity: Kv = 0.60 (Kbl 13.3, Kbt 15.7, Kp 3.36) and Kv = 0.80 (Kbl 10.0,
Kbt 8.84, Kp 3.36). For a jerk-pump experiment the review found the original set matched better. I keep the
original set because it is the published one and my injection velocity is not rectangular (peak 389 m/s, about
200 m/s at 1 ms). Neither set is shown to apply to this injector. With Kp = 3.36 and the same inputs the
correlation predicts about 14 % longer penetration in the evaluation window, which is further from the medium and
fine results on average. The input band above does not include this.

![Parcel clouds at 1 ms for the three meshes](results/figures/03_parcels.png)

*Figure 4. Side view of the parcels at 1 ms (up to 25,000 randomly drawn parcels, here about 10,000 per mesh),
coloured by diameter. Dashed lines: S99. All meshes show the same structure: a narrow jet followed by a wide
"mushroom" head. The coarse mesh produces a wider and shorter spray.*

![Animation of the spray growing over the first millisecond for the three meshes](results/figures/spray_growth.gif)

*Animation 1. The same view for every written time from 0.05 to 1 ms, made by `analysis/animate_spray.py`
from the parcel files. The dashed line is S99 at that time.*

### What moves the deviation

I ran the medium mesh again with one change at a time (`scripts/make_gap_cases.py`, `analysis/gap_study.py`).

| One change | Change of S99 (%) | Deviation, c_v = 0.9 (%) | Deviation, c_v = 1 (%) | Exponent n |
|---|---:|---:|---:|---:|
| none (baseline) | | −14.3 | −9.6 | 0.72 |
| k–ε with C1 = 1.55 (round-jet correction) | +19.8 | +2.6 | +8.1 | 0.74 |
| no break-up model | +18.4 | +2.5 | +8.1 | 0.61 |
| Kelvin–Helmholtz / Rayleigh–Taylor break-up | +9.9 | −5.6 | −0.5 | 0.70 |
| constant injection velocity of 305 m/s | −8.3 | −21.4 | −17.1 | 0.72 |
| a quarter of the Courant numbers (time step) | +6.2 | −8.4 | −3.5 | 0.66 |
| turbulent dispersion | −4.8 | −18.1 | −13.7 | 0.68 |
| four times as many parcels | +1.6 | −13.0 | −8.3 | 0.74 |
| a quarter of the parcels | −0.8 | −14.9 | −10.2 | 0.71 |

*Mean over 0.2–1.0 ms; deviations are signed. Details and figure: `results/gap_study/`.*

![Each changed case against the baseline and the correlation](results/gap_study/gap_study.png)

- **Turbulence and break-up modelling** have the largest effect. A case that lands closer to the correlation is not
  shown to be more correct: I tuned nothing, and the reference is not a measurement.
- **The number of parcels hardly matters.**
- **The time step does matter.** The results are not shown to be independent of it. I tried only one smaller step.
- **The faster growth is only partly explained.** The exponent is lower with the smaller time step (0.66) and without
  break-up (0.61), but no case reaches 0.5.
- **Start of injection** (output every 5 µs): the furthest parcel covers 87 % of the drag-free distance at 5 µs and
  24 % at 100 µs, so the drops lose their speed quickly.

## 3. Mesh convergence

![Mesh convergence, deviation from the correlation and spray angle](results/figures/05_mesh_convergence.png)

*Figure 5. (a) Window-mean S99 against relative cell size, with Richardson extrapolation to zero cell size for the
observed order p = 6.0 (dotted) and the formal order p = 2 (dashed); stars mark the extrapolated values. (b) Mean
deviation and mean absolute deviation from Hiroyasu–Arai per mesh. (c) Spray angle from the parcels against cell
count, with the injection cone angle (20°) and the Naber–Siebers estimate (18.3°).*

- **The results are monotone**: S99 grows as the mesh is refined (18.41 → 24.08 → 25.33 mm) and the change
  between the meshes shrinks (5.7 mm, then 1.3 mm).
- **The GCI procedure of Celik et al. (2008)** returns an observed order p = 6.05 and GCI(fine) = 1.6 %.
  **I do not use this number.** Only three meshes are available, and the Lagrangian models (injection, break-up,
  drag) carry modelling errors that do not scale with cell size, so an order of 6 for a method whose formal order is
  about 2 is almost certainly a coincidence of three data points. I report the conservative value that assumes
  p = 2: **GCI(fine) = 9.1 %**, and the extrapolated limit lies between 25.7 mm (p = 6) and 27.2 mm (p = 2).
  The script flags this automatically (`order_plausible` in `summary.json`).
- **The spray angle is not converged either**: 26.0°, 20.4°, 19.0° from coarse to fine, still decreasing.
  The nozzle (190 µm) is smaller than a cell (Figure 2e), so the initial spray width is set by the cell size.
- **Not mesh independent.** I would call the medium and fine penetration "converged to within about 5–10 %",
  not "grid independent". The next step would be a fourth, finer mesh and a study of the number of parcels.

## 4. Imaging pipeline

The pipeline in `analysis/image_pipeline.py` extracts penetration and spray angle from back-lit frames, the kind of
frame recorded in a high-speed shadowgraphy experiment. To develop and test it with a known answer, I render frames
from the medium-mesh parcels (`analysis/render_images.py`): the projected droplet cross-section (`nParticle · d²`)
attenuates a bright, uneven background (Beer–Lambert), plus 1.5 % sensor noise, stored as 16-bit PNG.

![Every step of the pipeline for one frame](results/figures/06_pipeline_steps.png)

*Figure 6. Pipeline on the frame at 1.0 ms. (a) Raw frame. (b) Background, the mean of 8 spray-free frames. (c)
Flat-field signal 1 − I/I₀ after Gaussian smoothing. (d) Mask after thresholding at 6 robust noise sigma (floor 2 %
contrast), morphological opening and selection of the component touching the nozzle edge; the solid line marks
the detected tip, the dashed lines the linear fit of the spray width over 20–80 % of its length.*

1. **Flat-field**: `signal = 1 − frame / background` removes the uneven illumination multiplicatively.
2. **Smooth** with a Gaussian (1.5 px).
3. **Threshold** at `max(6 σ_MAD, 0.02)`, with σ from the median absolute deviation of the whole frame.
4. **Opening** (3 × 3) and keep the **connected component** that touches the nozzle edge.
5. **Penetration** = furthest axial extent of that component; **angle** = 2·atan(slope/2) of a linear fit of the width.

![Four rendered frames with the detected mask and tip](results/figures/07_frame_sequence.png)

*Figure 7. Four of the 20 rendered frames (dark = liquid on a bright uneven background). Orange: detected mask,
dashed: detected tip with its position.*

![Image-based against parcel-based penetration and spray angle](results/figures/08_image_validation.png)

*Figure 8. (a) Image-based penetration against the parcel-based S99 (the diagonal is a perfect match, the band
±5 %). (b) Spray angle over time from parcels and from images, with the Naber–Siebers estimate.*

| Quantity (medium mesh, 17 frames in 0.2–1.0 ms of 20 rendered, 100 µm/pixel) | Result |
|---|---|
| Image penetration vs. parcel S99 | +2.9 % on average (image is longer) |
| Image penetration vs. parcel S_max | +2.0 % on average |
| Spray angle, images vs. parcels (window mean) | 21.2° vs. 20.4° |

The image-based penetration is slightly *longer* than S99 (and than S_max). I attribute this to the sparse leading
droplets and the blur of the rendering and smoothing, which push the detected edge outward; I did not separate the two. The image angle is about 1° *larger* than the parcel angle
in this run; the direction of this difference depends on the threshold and is not general, so I quote it only
together with the threshold. In (b) the angles disagree most before 0.2 ms, where few parcels make the parcel fit
noisy.

**Your own frames** (nozzle at the left edge, spray moving to the right; flip or rotate first):

```bash
python3 analysis/image_pipeline.py --images DIR --background bg.png --pixel-size 1e-4
```

To check the result, `--overlay-dir DIR` saves every frame with the detected outline and tip, and
`--threshold-factors 0.5 2` adds the lowest and highest length and angle with the threshold times 0.5, 1 and 2. This
range shows the dependence on the threshold; it is not a confidence interval. `--min-contrast`, `--n-sigma`,
`--smooth-px`, `--open-px` and `--nozzle-margin-px` change the settings (`--help` lists them).

If it warns about `threshold_inflated`, see [Robustness on drawn frames](#robustness-on-drawn-frames).

### Robustness on drawn frames

`analysis/image_study.py` tests the pipeline on drawn wedges whose length (150 and 350 px) and full angle (20°) are
set by construction. It needs no OpenFOAM or parcel data:

```bash
python3 analysis/image_study.py     # rewrites results/image_study/
```

A "sharp" wedge has uniform opacity; a "fading" wedge loses opacity along its second half, down to 0.05 at the tip.
Each value below is a mean over both lengths and 10 noise seeds. **These are not spray images, so the errors do not
describe the accuracy on camera frames.** One setting or defect is varied at a time.

![Length and angle error against four pipeline settings](results/image_study/sensitivity.png)

- **Smoothing** matters for both tips: from 0 to 4 px, the sharp-tip length error goes from 0.0 % to +3.8 % and the
  fading-tip error from −3.2 % to +1.2 %. The fading-tip angle error grows to −1.3°.
- **Contrast floor**: from 0.01 to 0.03 the length changes by 0.5 % or less. At 0.12 the fading tip is 4.4 % short.
- **Opening size** has no visible effect here. The wedges have no thin structures, so this study does not show that
  the setting is unimportant.

![Length error for eight kinds of image defect](results/image_study/stress.png)

| Defect (default settings) | Effect on length |
|---|---|
| Shadow beyond the liquid, opacity 0.03 or 0.06 | about +30 %, angle +8.5° to +9.9°: the shadow is above the 0.02 floor and is measured as spray |
| Last 20 % of the length at opacity 0.015 | −17 %: the faint tail is below the floor |
| Illumination gradient not present in the background, 10 %, fading tip | −14 % (see below) |
| Droplets 2–5 px ahead of the tip | up to +6 % on average when smoothing joins them to the spray |
| 10 % sensor noise, fading tip | −3.5 % |
| Blur of 4 px | up to +4.3 % |
| Uniform flicker up to 10 % | no visible change: the median subtraction removes it |

**A weakness of the noise estimate.** By default, σ is computed from the median absolute deviation of the *whole frame*,
so an uncorrected illumination gradient counts as noise. In one 350 px fading-tip frame with a 10 % gradient, the
threshold rose from 0.020 to 0.237 and the length was 14 % short. The pipeline now reports `threshold_inflated` when the
threshold is more than 1.5 times what the pixel-to-pixel noise would give (the command-line tool prints a warning). A
large spray can set this flag too, and the flag does not change any result.

**Optional correction (experimental, off by default).** `--correct-background`, or
`segment(..., correct_background=True)`, takes the noise from pixel-to-pixel differences and subtracts a fitted plane.
Both are needed: with the lower threshold alone, some gradients are segmented as spray. If the remaining background is
clearly negative somewhere, the frame falls back to the default method (`background_corrected = False`).
`results/image_study/lighting.csv` compares the two methods (fading tip, mean absolute errors):

| Illumination change missing from the background | Default | With correction |
|---|---|---|
| Linear gradient, 10 % (three directions) | length 11.6–14.1 % | length 0.5 % |
| Parabolic ("bowl"), 3–10 % | length 1.2–11.1 % | same as default (falls back) |
| Local dark patch, 5 % | length 0.1 %, angle 0.5° | length 7.9 %, angle 1.3° |
| Flat-centred bowl, 3 % and 5 % | angle 0.8–1.0° | **angle 53–91°, not flagged** |

The last row is why the correction is not the default: the default's error in these tests is moderate, while the
corrected method can be badly wrong with no warning. The fall-back check is a heuristic that I adjusted on drawn frames.
Use the correction only if the uneven illumination is close to a linear gradient, and inspect the masks. All other
results in this README use the default method.

## 5. Limitations

- **Not experimental validation.** The reference is an empirical correlation fitted to diesel sprays at much higher
  injection pressure and with other nozzles than this tutorial injector; the comparison is an extrapolation.
- **Velocity coefficient.** It is only known to lie between 0.9 and 1; this moves the medium-mesh deviation between
  14.3 % and 9.6 % (see [Velocity coefficient](#velocity-coefficient)).
- **Model and time-step dependence.** Single changes move the penetration by up to 20 %, and the results are not shown
  to be independent of the time step (see [What moves the deviation](#what-moves-the-deviation)).
- **Cold mode premise.** The spray is run at 293 K to suppress evaporation; I did not measure the evaporated fraction.
- **Lagrangian sprays do not converge like single-phase flow** (Section 3). The GCI must be quoted with p = 2.
- **Rendered frames are not optical measurements**: no refraction, scattering physics, vapour shadows or lens model.
  The pipeline's accuracy on real images is unknown and depends mainly on the threshold.
- **Software versions.** Developed and run with ESI OpenFOAM v2606 on WSL2. The parcel reader needs ASCII
  `positions` with `(x y z)` entries; Foundation OpenFOAM ≥ 7 writes barycentric coordinates and is rejected with a
  clear message.
- Single run per mesh, no repeat with other random seeds; the parcel injection is stochastic, so a repeat would give
  a small variation of the numbers above.

### Assumptions and their justification

Every choice below is an assumption of mine, not a measured fact. For each one I give why I made it, what it would
change, and whether I tested it. "Tested" means I ran it and the result is in this README; "not tested" means the
effect is unknown.

| # | Assumption | Why I made it | What it could change | Status |
|---|---|---|---|---|
| 1 | **The correlation is a fair reference.** Hiroyasu–Arai describes the penetration of a non-evaporating spray. | I need a published relation that needs only the pressure drop, the densities and the nozzle diameter. I have no measured penetration for this case. | If the correlation is wrong for this injector, every deviation in this README is wrong in the same way. It was fitted to diesel sprays at much higher injection pressure, so this is an extrapolation. | Not testable here. Only measured data (for example a matching ECN case) can settle it. |
| 2 | **Cold mode (293 K) gives a non-evaporating spray.** | At the tutorial's 800 K the liquid evaporates and the length saturates, which the correlation does not describe. | Some liquid may still evaporate, which would shorten the measured penetration. | Not tested. I did not measure the evaporated mass. |
| 3 | **Constant velocity of 305 m/s** (time mean over 0–1 ms) goes into the correlation. | The correlation needs one velocity. The mean of the tutorial's own table is the least arbitrary single value. | The true velocity peaks at 389 m/s and falls to about 200 m/s, so the correlation is too fast late and too slow early. | Tested: the [input study](#correlation-inputs) (274.5 and 389 m/s) and the [ramp-up check](#ramp-up-check). The shape difference remains. |
| 4 | **Velocity coefficient c_v = 0.9** converts U into the pressure drop, dp = ½ ρ_l (U / c_v)². | The discharge coefficient is C_d = 0.9 = C_v · C_a with C_a ≤ 1, so c_v ≥ 0.9, and c_v ≤ 1. I took the end of the range with the larger gap, so I do not flatter the simulation. | c_v = 1 lowers the medium-mesh deviation from 14.3 % to 9.6 %. A value of 0.39 would give 43.6 %. | Tested: [Velocity coefficient](#velocity-coefficient). I keep 0.9 as the baseline. I have no nozzle data to narrow the range. |
| 5 | **Original constants of the correlation** (0.39, 2.95, 28.65). | They are the published values of the original paper. | The modified set (Kp = 3.36) for common-rail systems would raise the correlation by about 14 %. | Tested for c_v = 0.9: the deviation would be 24.7 % (medium) and 20.5 % (fine). Not used. |
| 6 | **Liquid density 662 kg/m³** (n-heptane at 320 K). | It is a literature estimate, not a value read from OpenFOAM. | It scales the velocity and the pressure drop. | Tested over 640–685 kg/m³ in the [input study](#correlation-inputs): the effect is small. |
| 7 | **The input ranges** (velocity, c_v, density) of the sensitivity study. | I chose them from the injection table and from the argument for assumption 4. | The band is not a confidence interval. | The ranges are assumed. They are not measured uncertainties. |
| 8 | **S99 (99 % of the liquid mass) is the penetration length.** | The furthest parcel is a single fast droplet and is noisy. A mass percentile is stable. | S_max and S95 are written to the CSV files. | Tested: S_max differs from S99 by less than 1 % at 1 ms ([Ramp-up check](#ramp-up-check)). |
| 9 | **The evaluation window is 0.2–1.0 ms.** | Before 0.2 ms only a few parcels exist, so the metrics are noisy. | A different window changes the mean deviation. The deviation is largest at the start. | The window is a choice. The deviation at 1 ms is quoted next to the window mean. |
| 10 | **Tutorial models are unchanged** (k–ε, Reitz–Diwakar, no dispersion). | I want to test the tutorial as it is delivered and not tune it towards the correlation. | Single changes move S99 by 5–20 %. | Tested one at a time in [What moves the deviation](#what-moves-the-deviation). A case that lands closer is not shown to be more correct. |
| 11 | **Three meshes with a ratio of about 1.3** are enough to judge the mesh sensitivity. | Three meshes are the minimum for an order estimate, and the finest one is the longest run (100 min). | The nozzle is smaller than a cell, so the spray start depends on the cell size. | The observed order p = 6.05 is rejected. I quote the GCI for the formal order p = 2 (9.1 %). Not mesh independent. |
| 12 | **One run per mesh, one random seed.** | The runs are long and I did not repeat them. | The parcel injection is stochastic, so the numbers vary a little. | Not tested. The parcel-count study (a quarter and four times as many parcels) shows the effect of the parcel number only. |
| 13 | **Rendered frames can test the image pipeline.** | I have no real camera frames for this case. | The frames have no refraction, scattering or lens, so the accuracy on real images is unknown. | Tested on rendered frames only. The image result checks the pipeline against the parcels and is not an experimental result. |
| 14 | **The pipeline settings** (smoothing 1.5 px, threshold 6 σ with a 2 % floor, 3 × 3 opening). | I set them by hand on the rendered frames and did not tune them against the parcel result. | The threshold matters most for the penetration length. | Tested in the [robustness study](#robustness-on-drawn-frames). Opening has no visible effect on these frames. |

**How to read the agreement.** The medium and fine meshes come within 9.5–14.3 % of the correlation. Assumptions 3, 4
and 10 each move that number by an amount comparable to the whole gap. I therefore do not call it a validation. What the
results do support is narrower: the simulation is below the correlation early and approaches it late, and the
mesh, the model choice and the velocity coefficient each change the answer by amounts that are known and reported.

## 6. Reproduce

```bash
source /usr/lib/openfoam/openfoam2606/etc/bashrc        # ESI OpenFOAM v2306 or newer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                          # or requirements-lock.txt for exact versions

python3 scripts/make_cases.py    # copies and patches the tutorial into cases/{coarse,medium,fine}
# check injector values in params.json against the printed lines of constant/sprayCloudProperties
./Allrun                         # mesh + sprayFoam for all levels + analysis (about 2.5 h serial)
./Allclean                       # remove cases, test data and frames (keeps committed results)
```

Correlation input study and ramp-up check (use the saved `results/metrics_*.csv`, no OpenFOAM needed):
`python3 analysis/input_sensitivity.py` and `python3 analysis/ramp_up_check.py --injection-case $FOAM_TUTORIALS/lagrangian/sprayFoam/aachenBomb`
(the second one reads the injection table of a case or of the tutorial).

Study of single changes (about 4 h with six serial runs at a time, then the analysis):
`python3 scripts/make_gap_cases.py && ./scripts/run_gap_cases.sh && python3 analysis/gap_study.py`.

Analysis only (after a run): `python3 analysis/run_analysis.py` (5 s, rewrites `results/`).
The analysis refuses to run while `nozzle_diameter_m`, `injection_velocity_m_s`, `liquid_density_kg_m3` or `velocity_coefficient` in
`params.json` are null, so that a correlation built from guessed inputs cannot be produced by accident.

Tests (no OpenFOAM needed; they use synthetic parcels, whose numbers must never be quoted):

```bash
python3 tests/make_synthetic_cases.py && python3 -m pytest tests
```

They check the Hiroyasu–Arai continuity at break-up, the GCI against the worked example of Celik et al. (2008),
the mass percentile, the geometry, the parcel reader, the rejection of barycentric files and the scaling of the
correlation inputs. The image pipeline is tested
separately on drawn wedges with a known length and angle (`tests/test_image_pipeline.py`). GitHub Actions
(`.github/workflows/tests.yml`) runs the tests on pull requests and on pushes to `main`.

## 7. Repository layout

```
README.md
params.json                    all settings (mode, meshes, injector, metrics, image settings)
LICENSE                        MIT license
requirements.txt / requirements-lock.txt   minimum and exact package versions
.github/workflows/tests.yml    runs the tests on GitHub
Allrun / Allclean              run everything / remove generated data
scripts/make_cases.py          copies and patches the tutorial into cases/{coarse,medium,fine}
scripts/make_gap_cases.py      cases with one change each; run them with scripts/run_gap_cases.sh
analysis/
  cloudio.py                   reader for ASCII parcel files and the injector table
  spray_metrics.py             penetration (mass percentile) and spray angle from parcels
  correlations.py              Hiroyasu–Arai, Naber–Siebers, GCI
  render_images.py             parcels → synthetic back-lit frames
  image_pipeline.py            image processing (also a command-line tool for real frames)
  image_study.py               sensitivity and stress study of the image pipeline on drawn frames
  plotting.py                  figures of the spray study
  input_sensitivity.py         effect of the assumed inputs on the correlation comparison
  ramp_up_check.py             velocity history in the correlation, exponent and implied c_v
  gap_study.py                 compares the cases with one change each
  run_analysis.py              orchestrates the analysis, writes results/
tests/                         unit tests and a synthetic-data generator
results/                       summary.json, tables, per-mesh metrics, input_sensitivity/, ramp_up_check/, gap_study/, figures/ (frames/ is not versioned)
cases/                         generated by make_cases.py / sprayFoam (not versioned)
```

Each script starts with a docstring and comments that explain why I chose the method and what the alternatives are.

## License

The files in this repository are under the [MIT License](LICENSE). The license does not cover OpenFOAM or its
tutorials, which have their own license (GPL). They are not part of this repository: `scripts/make_cases.py` copies the
tutorial from your OpenFOAM installation into `cases/`, which is not versioned.

## References

- H. Hiroyasu, M. Arai, *Structures of fuel sprays in diesel engines*, SAE 900475 (1990).
- J. Naber, D. Siebers, *Effects of gas density and vaporization on penetration and dispersion of diesel sprays*, SAE 960034 (1996).
- I. Celik et al., *Procedure for estimation and reporting of uncertainty due to discretization in CFD applications*, J. Fluids Eng. 130 (2008).
