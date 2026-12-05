# Replogle joint-unseen test comparison

Five held-out splits. Values are mean ± sample SD across split scores.
Higher Pearson delta is better. Lower response MSE and similarity MAE are better.

| Model | K562 Pearson delta | RPE1 Pearson delta | K562 − RPE1 response MSE | Cross-line similarity MAE |
|---|---:|---:|---:|---:|
| GEARS A | 0.34432 ± 0.01288 | 0.72098 ± 0.01734 | 0.02764 ± 0.00018 | 0.65008 ± 0.01299 |
| GEARS B | 0.41737 ± 0.03102 | 0.72960 ± 0.02023 | 0.01596 ± 0.00126 | 0.40118 ± 0.05414 |
| GEARS C | 0.37265 ± 0.01660 | 0.71743 ± 0.01655 | 0.01664 ± 0.00037 | 0.42958 ± 0.04808 |
| DepMap ridge | 0.48034 ± 0.01869 | 0.75552 ± 0.02193 | 0.01415 ± 0.00045 | 0.16220 ± 0.00806 |

## Paired split differences

| Model minus reference | K562 Pearson delta | RPE1 Pearson delta | K562 − RPE1 response MSE | Cross-line similarity MAE |
|---|---:|---:|---:|---:|
| C − DepMap ridge | -0.10769 ± 0.00848 | -0.03809 ± 0.00817 | 0.00249 ± 0.00072 | 0.26738 ± 0.04920 |
| C − B | -0.04472 ± 0.03616 | -0.01218 ± 0.02342 | 0.00068 ± 0.00156 | 0.02840 ± 0.08611 |
| B − A | 0.07306 ± 0.02688 | 0.00862 ± 0.01165 | -0.01168 ± 0.00130 | -0.24890 ± 0.05476 |

## Targets with an exact DepMap match

Matched test targets across splits 1–5: 125, 124, 124, 126, 124.
The published GEARS export supplies split-level Pearson delta and per-target cross-line scores.

| Model | K562 Pearson delta | RPE1 Pearson delta | K562 − RPE1 response MSE | Cross-line similarity MAE |
|---|---:|---:|---:|---:|
| GEARS A | — | — | 0.02754 ± 0.00003 | 0.64986 ± 0.01313 |
| GEARS B | — | — | 0.01593 ± 0.00127 | 0.40116 ± 0.05392 |
| GEARS C | — | — | 0.01658 ± 0.00041 | 0.42890 ± 0.04811 |
| DepMap ridge | 0.48155 ± 0.01923 | 0.75499 ± 0.02260 | 0.01411 ± 0.00042 | 0.16042 ± 0.00858 |

## Provenance

GEARS scores come from the [published test export](https://github.com/zl3696/gears-settransformer-depmap/blob/8f1467476227252e49f9964bfb5b1d597af51bc3/results/replogle/joint-unseen/README.md).
The DepMap prior and evaluation code match the published run. The dataset archive hashes differ.
The audit checks every split’s target IDs, both cell counts, measured response similarities, and measured contrast magnitudes.
Local data bundle SHA256: `f7ed22d6676db98fd2d052d86192cc9932119b6c4f5d3f008f8ff6af8db95413`.
Published GEARS data bundle SHA256: `8f27751a4ae187f40b45b19fbf92b8f9ea980a70582e3fdbf5048befb42f7028`.
The five splits overlap, so the split SDs describe variability rather than independent biological replication.
