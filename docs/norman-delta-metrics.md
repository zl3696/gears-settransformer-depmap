# Norman Pearson-delta and residual-from-additive metrics

`scripts/norman_delta_metrics.py` adds four test metrics to the unchanged
five-model Norman final tests (additive, fitted linear, corrected GEARS,
replacement and residual Set Transformer). The original four GEARS metrics are
kept and recomputed alongside them.

## Metrics

| Metric | Definition (per test pair, then averaged over the 26 pairs) |
|---|---|
| `pearson_delta` | corr(pred − ctrl, truth − ctrl) over all 5,045 genes |
| `pearson_delta_de` | the same on the pair's 20 DE genes |
| `residual_pearson` | corr(pred − additive, truth − additive) over all genes |
| `residual_pearson_de` | the same on the 20 DE genes |

- `ctrl` is the committed training-control mean
  (`results/norman/additive/predictions/predictions.npz`, `control_mean`),
  the same vector the additive baseline uses. No test cells enter it.
- `additive` is the committed additive prediction. Residual metrics measure
  whether a model captures the part of the double-perturbation response that
  additivity misses; they are not applicable to the additive model itself.
- Truth, DE indices, cells and control inputs are the verified additive test
  targets that every committed score uses.
- Undefined correlations (a constant vector) are kept missing and counted,
  unlike the GEARS scorer's zero substitution. None occurred on split 1.

## Validation

- Every prediction must reproduce its committed four-metric test score with the
  pinned scorer (`744668b5`) within 1e-6; additive and linear use the committed
  prediction files, neural models are re-inferred.
- Neural checkpoints are byte-checked against the Git blob pins in
  `configs/norman_corrected_neural_test.json` and loaded strictly, with the
  same CPU, batch-32, four-thread inference as the corrected-neural runner.
- New metrics are recomputed independently with `np.corrcoef`.
- The committed neural scores were computed with torch 2.2.2 /
  torch-geometric 2.5.3 (recorded in each `summary.json`). Under torch 2.11 on
  Windows, float32 CPU kernels differ: re-inference is deterministic but gaps of
  1e-7 to 2.7e-5 (largest on `mse_de`) appear, so two checkpoints fail the 1e-6
  check. Run `predict` in the committed scores' environment to keep the 1e-6 gate.
- Optional `gamma0.9` rows come from the
  [learning-rate sensitivity](norman-lr-sensitivity.md) split-1 outputs.

## Commands

Runtime outputs stay outside the checkout. The runtime root must already hold
verified additive test targets for all five splits
(`norman_additive.py test --split-seed N` plus `--action verify`). On Python 3.10
or Windows, run through a shim that backfills `hashlib.file_digest` and the Unix
`resource` module; no numerical path changes.

```bash
python scripts/norman_delta_metrics.py predict --runtime-root /abs/runtime \
  --source /abs/perturb_processed.h5ad --scorer /abs/pinned/gears/inference.py \
  [--models gears ...] [--seeds 1 2 ...]
python scripts/norman_delta_metrics.py score --runtime-root /abs/runtime \
  --scorer /abs/pinned/gears/inference.py [--sensitivity-dir /abs/runtime/outputs/norman-lr-sensitivity-test/split1]
python scripts/norman_delta_metrics.py summary --runtime-root /abs/runtime
```

`predict` skips existing predictions, so the three models can run in parallel
processes. CPU inference takes roughly 1–1.5 hours per checkpoint on the course
workstation. Outputs (`outputs/norman-delta-metrics/`): `predictions/`,
`per_condition/`, `split_metrics.csv`, `score_record.json`, `metric_summary.csv`,
`paired_difference_summary.csv` (each model vs additive, Set Transformer
variants vs GEARS) and `report.md`. Five splits are descriptive only.
