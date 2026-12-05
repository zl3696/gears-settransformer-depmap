# GEARS Set Transformer / DepMap project

## Overview
- `gears/` contains the GEARS model, data interface, training, and evaluation code.
- Run Replogle A/B/C from one checkout through `scripts/replogle_train.py`;
  `--variant` selects the model while graph preprocessing stays shared.
- The Set Transformer aggregation is enabled with `pert_agg="set_transformer"`;
  the default `"sum"` path is retained. A separate Replogle model provides pooled
  A/B/C label/DepMap training without changing historical checkpoint behavior.
- `splits/norman/` is the frozen shared condition-split protocol for all models.
- Paired Replogle single-cell preparation is independent of Norman: one shared
  expression panel, five gene splits, and separate joint/transfer dataset views.
- Additive and fitted linear baselines have five validation/test panels. Published
  historical and new corrected-batching GEARS/replacement/residual Set Transformer
  checkpoints have matched five-split final-test results. Norman DepMap comparisons
  remain pending.

## Development rules
- Preserve existing model behavior unless a requested change requires otherwise.
- Keep all aliases/cells of a condition together; every held-out pair retains
  both constituent singles in training. Fit preprocessing only on training data.
- Keep downloaded expression data, runtime caches, checkpoints, and new runtime
  outputs out of Git. In the local course workspace, write them under `Codex Outputs/`.
  The explicitly requested fixed prior in `priors/depmap/` is versioned for team use;
  see its [provenance and usage](priors/depmap/README.md).
  The explicitly requested `results/norman/additive/` and `results/norman/linear/`
  are curated results snapshots; keep future exports deliberate and documented.
- Preserve `scripts/norman_additive/`, `scripts/norman_linear/`, and their historical
  result hashes. Use portable entry points with external runtime roots; version
  numerical changes.
- Treat committed split metadata as immutable protocol source; version a changed
  protocol explicitly rather than editing frozen manifests in place.
- Keep annotations and technical documentation in English. Do not edit personal
  notebooks or assignment files without explicit authorization.

## Commands and documentation map
- [Paired Replogle data](docs/replogle-data.md): source pins, train/validation/test
  views, both transfer directions, controls, balancing, exports and integrity checks.
- `scripts/replogle_data.py {prepare,verify,export}` uses explicit external data paths.
- [Replogle training](docs/replogle-training.md): `scripts/replogle_train.py {train,plan}`
  launches main or either transfer task with A/B/C, training-only graphs,
  validation checkpoint selection, and portable saved models.
- [Replogle evaluation](docs/replogle-evaluation.md):
  `scripts/replogle_test.py {plan,run,verify,regenerate,summary}` evaluates frozen
  A/B/C checkpoints and transfer Copy-effect, with validation-first testing,
  explicit control-offset correction and matched response/similarity outputs.
- [Replogle DepMap ridge](docs/replogle-depmap-ridge.md): joint-unseen and transfer
  baselines, published GEARS comparisons, and reproduction commands.
- [Report figures](docs/report-figures.md): PowerPoint builders, three-significant-figure
  revisions, external inputs, and verification commands.
- [Norman splits](docs/norman-splits.md): split rules, provenance, file map,
  GEARS integration limits, and portable verify/generate/test commands.
- `scripts/norman_splits.py verify` audits hashes and reconstructs assignments.
- `scripts/norman_splits.py generate --output-dir /absolute/external/path`
  rebuilds a snapshot outside the checkout; add `--temp-dir` for local scratch.
- `python -m unittest discover -s /absolute/repository/tests -p 'test_norman_splits.py' -v`
  runs the split regression suite from any directory.
- [README](README.md): upstream GEARS installation and examples.
- [Norman additive baseline](docs/norman-additive.md): fitting/scoring rules,
  immutable source snapshot, portable verify/test/rerun commands, and dependencies.
- [Additive baseline results](results/norman/additive/README.md): five-split
  validation/test scores, sample statistics, artifacts, and exposure limitations.
- `python /absolute/repository/scripts/norman_additive.py verify` validates the
  committed export without reading expression outcomes.
- [Fitted linear workflow](docs/norman-linear.md): explicit pair adaptation,
  preserved sources, portable tests/verification, and full source-data reproduction.
- [Fitted linear results](results/norman/linear/README.md): five fitted models,
  predictions, training means, separate validation/test results, and paired comparisons.
- `python /absolute/repository/scripts/norman_linear.py verify` checks the compact
  linear export; `reproduce --runtime-root /absolute/external/path --source /absolute/data.h5ad`
  reconstructs the completed benchmark outside the checkout.
- [Matched neural final tests](docs/norman-neural-test.md): inference-only testing
  of pinned published GEARS/Set Transformer checkpoints against the unchanged
  baseline cells, targets, controls, genes and four-metric scorer. Runtime artifacts
  stay external; preserve the documented batch-dependent coexpression behavior.
- `scripts/norman_neural_test.py {download,run,verify,regenerate,summary}` takes an
  explicit external `--runtime-root`; no training or checkpoint reselection occurs.
- [Corrected neural final tests](docs/norman-corrected-neural-test.md): separate
  inference-only testing of the 15 new shared-batching GEARS, replacement and
  residual Set Transformer checkpoints. `scripts/norman_corrected_neural_test.py`
  uses the unchanged baseline contract and preserves the historical runner.
- [Corrected neural result export](results/norman/corrected-neural/README.md):
  compact per-pair metrics, configurations, five-model statistics, provenance
  and verification records; full inference arrays and checkpoints stay external.
