Check 1: velocity history. Mean absolute deviation (mean deviation) of S99 from the correlation over 0.2-1 ms, in %.

| Correlation with | coarse | medium | fine | medium, at the first saved time | medium, at the last time |
|---|---:|---:|---:|---:|---:|
| constant mean velocity (my baseline) | 34.7 (-34.7) | 14.3 (-14.3) | 9.5 (-9.5) | -56.1 | -5.1 |
| cumulative-mean velocity | 36.9 (-36.9) | 17.2 (-17.2) | 12.6 (-12.6) | -10.9 | -5.2 |
| instantaneous velocity (ignores the history) | 32.7 (-32.7) | 17.5 (-11.9) | 14.9 (-7.1) | -51.7 | +16.8 |

Check 2: shape and implied velocity coefficient (window only).

The correlation after break-up gives an exponent n = 0.50 in S ~ t^n.

The implied cv uses only the times in the second stage. Before break-up the formula does not apply.

| Mesh | exponent n of S99 | implied cv, mean | implied cv at first used time | implied cv at last used time | first used time (ms) | times in the second stage |
|---|---:|---:|---:|---:|---:|---:|
| coarse | 0.74 | 2.05 | 2.84 | 1.60 | 0.3 | 15 of 17 |
| medium | 0.72 | 1.27 | 2.09 | 1.00 | 0.2 | 17 of 17 |
| fine | 0.68 | 1.12 | 1.75 | 0.94 | 0.2 | 17 of 17 |

Stage before break-up: it ends at 75.8 us and the first saved time is 50 us. These data hardly resolve it; see results/gap_study for 5 us output.
