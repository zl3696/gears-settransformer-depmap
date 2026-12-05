# Norman learning-rate schedule sensitivity

The upstream GEARS trainer uses `StepLR(step_size=1, gamma=0.5)`, so over the
20-epoch budget the learning rate falls from 1e-3 to about 1e-9 and late epochs
barely update the weights. This sensitivity check retrains split 1 with a slower
decay and compares it with the published checkpoints under the same test.

## Setup

- `configs/norman_training_lr_sensitivity.json` is a versioned copy of
  `norman_training.json`; the only change is `scheduler_gamma = 0.9`
  (learning rate about 1.4e-4 at epoch 20). The value was fixed before training.
- `configs/norman_runs_lr_sensitivity.csv` plans two runs: GEARS and residual
  Set Transformer, split 1, training seed 101, under
  `outputs/norman-benchmark/lr_gamma0.9_v1/`.
- `GEARS.train(..., scheduler_gamma=0.5)` exposes the decay factor; the default
  keeps upstream behavior. `scripts/norman_train.py --protocol` selects a
  committed protocol and passes the gamma only when the protocol names one, so
  the original protocol's runs are unchanged. `results.json` records the
  protocol hash and `scheduler_gamma`.
- Graphs, controls, validation selection (`mse_de`) and all other settings are
  identical; the shared split-1 graphs reproduce the published hashes.

## Test scoring

`scripts/norman_lr_sensitivity_test.py` scores the published and gamma=0.9
checkpoints with the unchanged corrected-neural test contract (same cells,
frozen controls, 5,045 genes, 20 DE indices, CPU batch-32 inference, pinned
scorer). Published checkpoints must reproduce their committed test scores
within 1e-6 (observed 5.1e-7) before new scores are reported.

```bash
python scripts/norman_train.py gears_split1_train101 \
  --protocol configs/norman_training_lr_sensitivity.json \
  --data-path /abs/gears_data --output-root /abs/training --device cuda
python scripts/norman_lr_sensitivity_test.py --runtime-root /abs/runtime \
  --training-root /abs/training --source /abs/perturb_processed.h5ad \
  --scorer /abs/pinned/gears/inference.py
```

One split is descriptive only, and split-1 test outcomes were already exposed.
[Delta and residual metrics](norman-delta-metrics.md) can add the gamma=0.9 rows.

## Result (split 1, completed 4 December 2026)

| Model | Schedule | Best epoch | Val DE MSE | Test MSE | Test DE MSE | Test Pearson | Test DE Pearson |
|---|---|---:|---:|---:|---:|---:|---:|
| additive | - | - | - | 0.001867 | 0.055427 | 0.994668 | 0.987895 |
| GEARS | gamma 0.5 (published) | 16 | 0.1432 | 0.005615 | 0.109669 | 0.986520 | 0.956921 |
| GEARS | gamma 0.9 | 13 | 0.1471 | 0.005437 | 0.124420 | 0.986049 | 0.947324 |
| residual Set Transformer | gamma 0.5 (published) | 16 | 0.1361 | 0.004820 | 0.114178 | 0.987846 | 0.954069 |
| residual Set Transformer | gamma 0.9 | 2 | 0.1731 | 0.005615 | 0.145785 | 0.984663 | 0.943149 |

The slower decay did not help: test DE MSE and DE Pearson worsened for both
models. Validation DE MSE under gamma 0.9 was much noisier (GEARS 0.15–0.42
across epochs; the residual model's minimum was epoch 2), whereas the original
schedule converged smoothly by epochs 8–16. The fast upstream decay therefore
does not appear to limit these models. Checkpoints, logs and full outputs stay
in the external runtime root.
