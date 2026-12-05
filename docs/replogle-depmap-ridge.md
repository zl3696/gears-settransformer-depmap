# Replogle DepMap ridge baselines

This baseline compares simple use of the fixed DepMap prior with GEARS A/B/C
on the five frozen `joint_unseen` splits. Each split has 591 fit targets, 126
validation targets, and 126 held-out test targets in both K562 and RPE1. The
two cell lines share an ordered output panel of 2,832 expression genes. See the
[data contract](replogle-data.md) and [shared scoring rules](replogle-evaluation.md).

## Fit and score

- For each cell line, average the fit cells for every target and subtract that
  line's training-control mean. Fit separate linear response maps with an
  unpenalized intercept and a shared ridge penalty. The two maps share a matrix
  factorization and otherwise fit independent response coefficients.
- Use the exact fixed [MORPH DepMap prior](../priors/depmap/README.md) used by
  variant C. Fit feature means and scales on covered fit targets only. Constant
  features have scale one. Weight targets equally, and use the equal-target mean
  fit response for the same cell line when a target has no DepMap vector. There
  are 837 exact matches among the 843 paired targets.
- Check alpha values 0.1, 1, 10, 100, 1,000, and 10,000 on validation DE MSE with
  equal target and line weights. Select the first minimum. The sealed validation
  result stores coefficients, standardization, fallback means, candidate scores,
  exact coverage, and the scorer/data contracts. Test predictions reuse that fit
  and are computed before held-out expression is decoded. Run validation for all
  five splits before opening test outcomes.
- The shared evaluator scores within-line Pearson delta, cross-line similarity
  MAE, and MSE of the signed K562-minus-RPE1 response difference. It also saves
  the four historical expression metrics and each target's coverage flag.

## Compare with GEARS

Use the published [ten-epoch five-split A/B/C test summary](https://github.com/zl3696/gears-settransformer-depmap/blob/8f1467476227252e49f9964bfb5b1d597af51bc3/results/replogle/joint-unseen/README.md).
The comparison checks the manifest, scorer and DepMap hashes. The frozen bundle
hashes differ between the local and published runs. To verify agreement of the
evaluated panels, it checks all held-out target IDs, both per-target cell counts,
measured cross-line correlations, and the magnitude of the measured K562–RPE1
contrast. Variant A provides the reference for that magnitude because its
predicted control-relative response is shared across the two lines up to float32
inference roundoff. The comparison allows a one-millionth expression-unit
difference in contrast RMS. The paired report records the two bundle hashes
and maximum numerical discrepancies.

The comparison includes all targets and a DepMap-matched subset. The compact
publication contains per-target cross-line scores and split-level within-line
scores. This supports four-model matched-subset cross-line scoring and full-panel
within-line scoring. Matched-subset within-line Pearson delta is available for
ridge. GEARS would require the original per-condition evaluation rows for that
subset. Model-minus-reference differences are paired by split. Cross-line
differences also use common-valid targets. The published A/B/C test scores
predate this baseline. Ridge penalty selection uses the validation split only.

The [joint-unseen result export](../results/replogle/depmap-ridge/joint-unseen/report.md)
includes the audited comparison and the [four original figure metrics](../results/replogle/depmap-ridge/joint-unseen/original-metrics/README.md).

## Commands from any directory

Set these paths to the existing checkout, environment, and runtime inputs:

```bash
repo='/absolute/path/to/gears-settransformer-depmap'
python_bin='/absolute/path/to/gears-venv/bin/python'
data='/absolute/path/to/replogle-paired-singlecell-v1'
out='/absolute/path/to/replogle-depmap-ridge-v1'
published='/absolute/path/to/verified/joint-unseen/test_summary'

"$python_bin" "$repo/scripts/replogle_depmap_ridge.py" run --partition val --data-dir "$data" --output-root "$out"
"$python_bin" "$repo/scripts/replogle_depmap_ridge.py" run --partition test --data-dir "$data" --output-root "$out"
"$python_bin" "$repo/scripts/replogle_depmap_ridge.py" verify --partition test --output-root "$out"
"$python_bin" "$repo/scripts/replogle_depmap_ridge.py" compare --output-root "$out" --gears-summary "$published"
"$python_bin" -m unittest discover -s "$repo/tests" -p 'test_replogle*.py'
```

Use summary files with their original bytes from Git. The comparison reads the
published manifest, configuration, split scores, and five per-target similarity
tables. The runtime root contains sealed validation/test artifacts and a
`comparison/` report with split metrics, summary statistics, paired differences,
and provenance. Rerunning the same comparison verifies its saved artifacts.

## Cell-line transfer

`scripts/replogle_depmap_transfer.py` runs both frozen directions with five split
seeds each. For each split the source line supplies measured responses for all
843 targets. The destination supplies 591 training targets, with separate
validation and test panels of 126 targets each. The transfer baseline starts
from Copy-effect and adds a ridge prediction of the destination-minus-source
response difference. Fit that difference, feature standardization and the
fallback mean on paired training targets. Select the penalty on destination
validation DE MSE. The report follows the original transfer figure's metric
headings and order (MSE, DE MSE, Pearson, DE Pearson, Response Pearson).
The cross-line similarity metric applies to joint-unseen evaluation only.

Compare with the [published transfer test export](https://github.com/zl3696/gears-settransformer-depmap/tree/ce8c6af5a73f269a0525b4e139097b29038a2520/results/replogle/transfer).
The comparison checks both publication manifests, scorer and DepMap hashes,
all destination condition IDs, and agreement with all five published
Copy-effect scores in every split. Provenance records the separate archive
hashes and condition and score audits. The report includes A/B/C, ridge, and
Copy-effect. The [transfer result export](../results/replogle/depmap-ridge/transfer/report.md)
includes full-precision scores and paired split differences between ridge and
each reference. Its manifest records the SHA256 of each exported file.

Reuse the absolute `repo`, `python_bin` and `data` paths above. Set the transfer
runtime root and the parent of the two pinned GEARS test-summary folders:

```bash
transfer_out='/absolute/path/to/replogle-depmap-ridge-transfer-v1'
transfer_published='/absolute/path/to/published-gears'

"$python_bin" "$repo/scripts/replogle_depmap_transfer.py" run --partition val --data-dir "$data" --output-root "$transfer_out"
"$python_bin" "$repo/scripts/replogle_depmap_transfer.py" run --partition test --data-dir "$data" --output-root "$transfer_out"
"$python_bin" "$repo/scripts/replogle_depmap_transfer.py" verify --partition test --output-root "$transfer_out"
"$python_bin" "$repo/scripts/replogle_depmap_transfer.py" compare --output-root "$transfer_out" --gears-summary "$transfer_published"
```

Use the original `manifest.json`, `configuration.json`, `split_metrics.csv`, and
`paired_per_target_differences.csv` from each direction's `test_summary/`. Place
them under `k562-to-rpe1/` and `rpe1-to-k562/` in `transfer_published`.
