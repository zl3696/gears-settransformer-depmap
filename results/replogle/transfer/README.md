# Replogle transfer A/B/C: five-split final tests

| Direction | Report | Mean/variance/SD | Paired differences | Split scores |
|---|---|---|---|---|
| K562 → RPE1 | [report](k562-to-rpe1/test_summary/report.md) | [metrics](k562-to-rpe1/test_summary/metric_summary.csv) | [paired](k562-to-rpe1/test_summary/paired_difference_summary.csv) | [splits](k562-to-rpe1/test_summary/split_metrics.csv) |
| RPE1 → K562 | [report](rpe1-to-k562/test_summary/report.md) | [metrics](rpe1-to-k562/test_summary/metric_summary.csv) | [paired](rpe1-to-k562/test_summary/paired_difference_summary.csv) | [splits](rpe1-to-k562/test_summary/split_metrics.csv) |

All 30 transfer models (two directions × variants A/B/C × split seeds 1–5,
training seed 101) were trained on 28–29 November 2026 and evaluated with the
unchanged [evaluation workflow](../../../docs/replogle-evaluation.md), together
with the training-only Copy-effect baseline. Each split scores 126 held-out
targets in the destination line only. All 40 test outputs (30 neural, 10
Copy-effect) passed `replogle_test.py verify`; every reloaded checkpoint
reproduced its training validation score before test scoring.

## Main results (test, destination line, mean ± sample SD over five splits)

| Direction | Metric | A | B | C | Copy-effect |
|---|---|---:|---:|---:|---:|
| K562 → RPE1 | `mse_de` (lower better) | 0.136 ± 0.025 | **0.092 ± 0.023** | 0.100 ± 0.018 | 0.161 ± 0.006 |
| K562 → RPE1 | `response_pearson` | 0.689 ± 0.029 | **0.733 ± 0.035** | 0.718 ± 0.020 | 0.350 ± 0.013 |
| K562 → RPE1 | `pearson_de` | 0.754 ± 0.037 | 0.732 ± 0.037 | 0.723 ± 0.054 | **0.761 ± 0.034** |
| RPE1 → K562 | `mse_de` | 0.119 ± 0.012 | **0.104 ± 0.009** | 0.128 ± 0.005 | 0.127 ± 0.010 |
| RPE1 → K562 | `response_pearson` | 0.355 ± 0.012 | **0.459 ± 0.018** | 0.380 ± 0.019 | 0.350 ± 0.013 |
| RPE1 → K562 | `pearson_de` | 0.954 ± 0.008 | **0.959 ± 0.009** | 0.955 ± 0.008 | 0.952 ± 0.007 |

Paired differences (same split, model minus reference):

- **B − A**: `mse_de` −0.044 ± 0.021 (K562 → RPE1) and −0.015 ± 0.008
  (RPE1 → K562); `response_pearson` +0.044 ± 0.031 and +0.104 ± 0.011. Both
  directions favor B in all five splits. In K562 → RPE1, B has lower `pearson_de`
  than A in all five splits (−0.021 ± 0.011).
- **C − B**: RPE1 → K562 is consistently worse in all five splits: `mse_de`
  +0.024 ± 0.005, `response_pearson` −0.079 ± 0.008. In K562 → RPE1 the
  differences are mixed across splits (`mse_de` +0.008 ± 0.010). The linear
  DepMap projection gives no gain over B in either direction.
- **Neural vs Copy-effect**: B beats Copy-effect on `mse_de` and
  `response_pearson` in all five splits of both directions. C ties Copy-effect on
  RPE1 → K562 `mse_de` (+0.001 ± 0.007). In K562 → RPE1, Copy-effect has the
  highest `pearson_de` of all four models.

Copy-effect `mse` and `response_pearson` are identical in both directions by
construction: it predicts the destination control mean plus the source response,
so both metrics compare the same pair of measured K562 and RPE1 responses.
`mse_de` and `pearson_de` differ because DE genes are ranked in the destination.

Splits share targets and are not independent biological replicates; SDs are
descriptive, not significance tests.

## Source and protocol

Identical to the [joint-unseen results](../joint-unseen/README.md): commit
`938846bf2dde7502cf5dd722701a3fb51c7a0af2` with 10 epochs, bundle SHA256
`8f27751a4ae187f40b45b19fbf92b8f9ea980a70582e3fdbf5048befb42f7028`, DepMap prior
SHA256 `9223da67cae34929ff6780aa40e07052b4e92dde684c2c76fb633a87fd648507`,
shared `mean_absolute_within_line_pearson_v1` graphs, validation `mse_de`
selection, and GPU evaluation with only `device`/`threads` changed. The two
directions trained in parallel as separate processes on one RTX 3060; each task
has its own preprocessing cache.

Selected best epochs (validation `mse_de`), splits 1–5:

| Direction | A | B | C |
|---|---|---|---|
| K562 → RPE1 | 1/3/1/4/2 | 2/4/3/1/8 | 5/1/2/2/3 |
| RPE1 → K562 | 4/5/7/6/3 | 6/10/9/9/4 | 3/3/2/5/5 |

## Files

Each `test_summary/` is the evaluator's `summary` output copied unchanged;
`manifest.json` hashes every file, and `.gitattributes` keeps them byte-for-byte.
Transfer summaries have no cross-line similarity figures because only the
destination line is scored. Checkpoints, per-run arrays and logs stay external.
