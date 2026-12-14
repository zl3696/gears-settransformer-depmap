# Report figure scripts

The four recipes in `scripts/report_figures/` reproduce the report graphics from
existing evaluation outputs or editable PowerPoint inputs. Each run uses a
separate external directory set by `REPORT_FIGURE_ROOT`. Copy the inputs into a
fresh directory for each run because several stages create exclusive output and
backup files. Keep source measurements, input decks, and generated files outside
Git.

## Figures 6 and 7 in the report

`scripts/figures/make_fig6_fig7.py` draws both figures from the committed summaries in
`results/replogle/depmap-ridge/`. It needs only matplotlib and Arial. Fonts are 9-10 pt
at the report's 6.5 in text width, and the metric names match Fig. 5 (Pearson delta,
DE MSE). It replaces the PowerPoint versions from recipes 2 and 3 below, which are kept
for provenance.

```bash
python scripts/figures/make_fig6_fig7.py --output-dir /absolute/external/path
```

## Figure A2 (data overview)

`scripts/figures/make_eda.py` draws cells per perturbation (Norman and Replogle) and the
K562-RPE1 correlation of measured responses for the 843 shared targets. The correlation
uses the same definition as `measured_similarity` in the joint-unseen evaluation. It needs
the external paired panel from `scripts/replogle_data.py prepare` and also writes the
per-target values to `replogle_target_similarity.csv`.

```bash
python scripts/figures/make_eda.py --expression /absolute/expression.h5ad --output-dir /absolute/external/path
```

## Runtime

Use the Codex bundled Node.js and Python environments with
`@oai/artifact-tool`, `@napi-rs/canvas`, `lxml`, and Arial. Set
`PRESENTATION_SKILL_TOOLS` to the installed Presentations skill's
`container_tools` directory. Set these paths before running the commands below
from any working directory.

```bash
figure_scripts='/absolute/repository/scripts/report_figures'
figure_node='/absolute/runtime/node/bin/node'
export RUNTIME_NODE_MODULES='/absolute/runtime/node/node_modules'
export RUNTIME_PYTHON='/absolute/runtime/python/bin/python3'
export PRESENTATION_SKILL_TOOLS='/absolute/presentations/container_tools'
export REPORT_FIGURE_ROOT='/absolute/external/figure-run'
```

The recipes use the following inputs from the corresponding bundles in the
course workspace's `Codex Outputs/outputs/` directory. All input paths below
are relative to the chosen figure run.

## 1. Norman response performance

Bundle `norman-response-performance-figure`. Copy
`norman_metric_summary.csv`, `split_scores.csv`, and `verification.json` into
`source/`. Create `deliverables/`. The final verification checks the 15 means,
whiskers, best-value labels, native charts, and embedded workbooks.

```bash
"$RUNTIME_PYTHON" "$figure_scripts/norman_response/prepare_source.py"
"$figure_node" "$figure_scripts/norman_response/build.mjs"
"$RUNTIME_PYTHON" "$figure_scripts/norman_response/native_layout.py"
"$figure_node" "$figure_scripts/norman_response/build.mjs" finalize
"$RUNTIME_PYTHON" "$figure_scripts/norman_response/verify.py"
```

## 2. Replogle performance with DepMap ridge

Bundle `replogle-depmap-ridge-performance-figure`. Copy
`source/figure_data.json`, `.build/clean-labels-verification.json`, and
`deliverables/Replogle performance with DepMap ridge (clean labels).pptx`.
The script verifies the input hash, formats the display labels from full-precision
means, and checks that all other chart content is preserved.

```bash
"$RUNTIME_PYTHON" "$figure_scripts/replogle_depmap_ridge/round_labels.py"
```

The output is `deliverables/Replogle performance with DepMap ridge (3 sigfigs).pptx`.

## 3. Replogle bidirectional transfer with DepMap ridge

Bundle `replogle-transfer-ridge-figure`. Copy `source/figure_data.json` and
`deliverables/replogle_transfer_performance_with_depmap_ridge.pptx`. The revision
verifies changes to label text across 10 charts. Finalization validates their
embedded workbooks and writes the three-significant-figure deck.

```bash
"$RUNTIME_PYTHON" "$figure_scripts/replogle_transfer_ridge/round_labels.py"
"$figure_node" "$figure_scripts/replogle_transfer_ridge/finalize.mjs"
```

The output is
`deliverables/replogle_transfer_performance_with_depmap_ridge_3sigfig.pptx`.
See [Replogle DepMap ridge](replogle-depmap-ridge.md) for the evaluation workflow.

## 4. Replogle cross-cell-line similarity and MAE

Bundle `replogle-report-figure`. Copy `source/metric_summary.csv` and
`source/similarity_split1.csv` through `source/similarity_split5.csv`. The builder
creates seven slides. Slide 1 contains the three scatter panels and the matched
split MAE comparison. Finalization writes the editable deck and previews, and
the verifier checks native chart coordinates against the source-derived audit.

```bash
"$figure_node" "$figure_scripts/replogle_similarity/build.mjs"
"$RUNTIME_PYTHON" "$figure_scripts/replogle_similarity/prepare_native.py"
"$figure_node" "$figure_scripts/replogle_similarity/finalize.mjs"
"$RUNTIME_PYTHON" "$figure_scripts/replogle_similarity/verify.py"
```

The `deliverables/` directory contains `replogle_correlation_report_final.pptx`
and `replogle_correlation_preview.png` for slide 1.
