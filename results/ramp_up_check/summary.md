Check 1: velocity history. Mean absolute deviation (mean deviation) of S99 from the correlation over 0.2-1 ms, in %.

| Correlation with | coarse | medium | fine | medium, at the first saved time | medium, at the last time |
|---|---:|---:|---:|---:|---:|
| constant mean velocity (my baseline) | 57.0 (-57.0) | 43.6 (-43.6) | 40.4 (-40.4) | -76.5 | -37.5 |
| cumulative-mean velocity | 58.5 (-58.5) | 45.5 (-45.5) | 42.5 (-42.5) | -61.4 | -37.6 |
| instantaneous velocity (ignores the history) | 55.7 (-55.7) | 42.0 (-42.0) | 38.9 (-38.9) | -75.3 | -23.1 |

Check 2: shape and implied velocity coefficient (window only).

The correlation after break-up gives an exponent n = 0.50 in S ~ t^n.

The implied cv uses only the times in the second stage. Before break-up the formula does not apply.

| Mesh | exponent n of S99 | implied cv, mean | implied cv at first used time | implied cv at last used time | first used time (ms) | times in the second stage |
|---|---:|---:|---:|---:|---:|---:|
| coarse | 0.74 | 2.05 | 2.84 | 1.60 | 0.3 | 15 of 17 |
| medium | 0.72 | 1.27 | 2.09 | 1.00 | 0.2 | 17 of 17 |
| fine | 0.68 | 1.12 | 1.75 | 0.94 | 0.2 | 17 of 17 |

Stage before break-up (S = U t, no cv): it ends at 32.8 us and the first saved time is 50 us, so the saved data cannot test it.
