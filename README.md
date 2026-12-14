# Extending GEARS with Set Transformer Aggregation and DepMap Embeddings for Multigene and Cross-Cell-Line Perturbation Prediction

Course project for ML for Functional Genomics (Barnard/Columbia, Fall 2026) by
Emily Li, Lilian He and Judy Zou. We build on
[GEARS](https://github.com/snap-stanford/GEARS) (Roohani et al., 2024) in two directions:

1. **Norman (K562 CRISPRa, gene pairs).** Replace the GEARS sum of perturbed-gene
   embeddings with a Set Transformer, or add a Set Transformer as a zero-initialized
   residual correction.
2. **Replogle (K562 and RPE1 CRISPRi, single genes).** Add learnable cell-line
   embeddings and fixed DepMap gene-effect profiles so that a single model can predict
   line-specific responses. This includes transfer from one line to the other.

We also found and fixed a batching error in the GEARS co-expression GNN. Every
reported model was retrained with the fix.

**Findings.** On Norman, the additive baseline remains the most accurate model, and
neither Set Transformer variant consistently beats corrected GEARS. On Replogle,
cell-line embeddings lower DE MSE by 11.5% and cross-cell-line similarity MAE by
38.3%. DepMap profiles inside GEARS give no further average gain.

<p align="center"><img src="docs/figures/figure1_overview.png" alt="Project overview" width="800px" /></p>

## What we changed in GEARS

**Norman: perturbation aggregation** (`gears/model.py`, `pert_agg`). Only the step that
combines the perturbed genes' embeddings changes. The GO and co-expression GNNs,
decoder and loss are unchanged.

| Variant | `pert_agg` | Aggregation |
|---|---|---|
| GEARS | `sum` | sum of the GO-updated embeddings, then a two-layer MLP (`pert_fuse`) |
| Set Transformer (replacement) | `set_transformer` | set attention block (SAB) + pooling by multihead attention (PMA), 4 heads, d = 64 |
| Residual Set Transformer | `residual_set_transformer` | `pert_fuse(sum(H)) + W · PMA(SAB(H)) + b`, with W and b initialized to zero |

**Replogle: context and prior** (`gears/replogle_model.py`, `gears/depmap.py`). All three
variants use the original sum fusion and the same training-only co-expression graph.

| Variant | Adds |
|---|---|
| A | nothing (GEARS baseline, pooled K562 + RPE1 training) |
| B | a zero-initialized learned embedding per cell line, added after fusion |
| C | B plus a zero-initialized linear projection of the MORPH DepMap gene-effect profile, added to the target embedding before fusion |

**Co-expression batching fix.** The original GEARS graph edges indexed only the first
cell of each batch, so the other cells received only self-loop updates. With
`coexpression_batching="shared"`, the graph is convolved once and the result is copied
to every cell. `"legacy"` reproduces the original behavior. The Replogle model always
uses the shared form. See [docs/model-variants.md](docs/model-variants.md).

## Where each report result comes from

| Report item | Code | Results / documentation |
|---|---|---|
| Fig. 1 project overview | `scripts/figures/make_fig1.py` | `docs/figures/figure1_overview.*` |
| Fig. 2 aggregation variants | (schematic) | `img/aggregation_variants.png` |
| Data splits (Methods) | `scripts/norman_splits.py`, `scripts/replogle_data.py` | `splits/norman/`, [docs/norman-splits.md](docs/norman-splits.md), [docs/replogle-data.md](docs/replogle-data.md) |
| Norman training | `scripts/norman_train.py`, `scripts/run_norman_all.py`, `configs/norman_training.json` | `results/norman/coexpression_shared_v1/`, `results/norman/residual_comparison_v1/` |
| Fig. 3–4 method schematics | (schematics, drawn by hand) | no source files in this repository |
| Fig. 5 Norman test metrics (Pearson delta, DE MSE) | `scripts/norman_delta_metrics.py`; plot: `scripts/report_figures/norman_response/` | [results/norman/response-test/](results/norman/response-test/README.md), [docs/norman-delta-metrics.md](docs/norman-delta-metrics.md), [docs/report-figures.md](docs/report-figures.md) |
| Table 1 non-additive responses | `scripts/norman_delta_metrics.py` | [results/norman/response-test/](results/norman/response-test/README.md), [docs/norman-delta-metrics.md](docs/norman-delta-metrics.md) |
| Additive and linear baselines | `scripts/norman_additive.py`, `scripts/norman_linear.py` | `results/norman/additive/`, `results/norman/linear/` |
| Table A1 initial vs corrected GEARS | `scripts/norman_neural_test.py`, `scripts/norman_corrected_neural_test.py` | `results/norman/corrected-neural/`, [docs/norman-corrected-neural-test.md](docs/norman-corrected-neural-test.md) |
| Table A2 learning-rate sensitivity | `scripts/norman_lr_sensitivity_test.py`, `configs/norman_training_lr_sensitivity.json` | [docs/norman-lr-sensitivity.md](docs/norman-lr-sensitivity.md) |
| Replogle training (A/B/C) | `scripts/replogle_train.py`, `configs/replogle_training.json` | [docs/replogle-training.md](docs/replogle-training.md) |
| Fig. 6 joint prediction | `scripts/replogle_test.py`; plot: `scripts/figures/make_fig6_fig7.py` | [results/replogle/joint-unseen/](results/replogle/joint-unseen/README.md) |
| Fig. 7 cross-cell-line transfer, Copy-effect | `scripts/replogle_test.py`; plot: `scripts/figures/make_fig6_fig7.py` | [results/replogle/transfer/](results/replogle/transfer/README.md) |
| DepMap ridge baseline (Fig. 6 and 7) | `scripts/replogle_depmap_ridge.py`, `scripts/replogle_depmap_transfer.py`, `scripts/replogle_ridge/` | [joint-unseen](results/replogle/depmap-ridge/joint-unseen/report.md) and [transfer](results/replogle/depmap-ridge/transfer/report.md) reports, [docs/replogle-depmap-ridge.md](docs/replogle-depmap-ridge.md) |
| Fig. A1 cross-line similarity and MAE | `scripts/replogle_test.py`; plot: `scripts/report_figures/replogle_similarity/` | [results/replogle/joint-unseen/](results/replogle/joint-unseen/README.md) |
| Fig. A2 data overview (cells per perturbation, K562–RPE1 response correlation) | `scripts/figures/make_eda.py` | `splits/norman/conditions.csv`; paired Replogle panel ([docs/replogle-data.md](docs/replogle-data.md)) |

The figure recipes in `scripts/report_figures/` are documented in
[docs/report-figures.md](docs/report-figures.md).

## Repository layout

| Path | Contents |
|---|---|
| `gears/` | GEARS with the aggregation modes, the batching fix, the Replogle model and DepMap alignment |
| `priors/depmap/` | fixed MORPH DepMap gene-effect bundle for Replogle variant C, with provenance |
| `splits/norman/` | five frozen 76/26/26 pair splits (seeds 1–5) and saved control assignments |
| `configs/` | training protocols, run plans and pinned test configurations for both datasets |
| `scripts/norman_*` | Norman training, baselines, test scoring, delta metrics and LR sensitivity |
| `scripts/replogle_*` | Replogle data preparation (`prepare`, `verify`, `export`), training (`train`, `plan`), evaluation (`plan`, `run`, `verify`, `summary`) and the DepMap ridge baseline |
| `scripts/figures/`, `scripts/report_figures/` | figure scripts (Fig. 1, 6, 7 and A2; Fig. 5 and A1) |
| `results/norman/` | training runs (validation history, selected epoch, `model.pt`, `config.pkl`), baseline outputs and test scores |
| `results/replogle/` | five-split joint and transfer test summaries, DepMap ridge baseline |
| `docs/` | one protocol note per workflow, linked above |
| `tests/` | unit and regression tests |

## Data availability

We use only public, already-processed datasets. Everything we derived from them is in
this repository or is regenerated deterministically by its scripts.

| Data | Source | Derived files |
|---|---|---|
| Norman et al. (2019), K562 CRISPRa | GEARS-processed release, [Harvard Dataverse file 6154020](https://dataverse.harvard.edu/api/access/datafile/6154020) (downloaded by the GEARS dataloader) | five pair splits and control assignments in `splits/norman/` |
| Replogle et al. (2022), K562 and RPE1 essential CRISPRi | GEARS-processed releases, Harvard Dataverse files [7458695](https://dataverse.harvard.edu/api/access/datafile/7458695) (K562) and [7458694](https://dataverse.harvard.edu/api/access/datafile/7458694) (RPE1), with hashes pinned in `configs/replogle_data.json` | paired panel and five target splits, rebuilt by `scripts/replogle_data.py prepare` and checked by `verify` (about 5 GB, so not committed) |
| GO annotations | GEARS `gene2go_all.pkl`, [Harvard Dataverse file 6153417](https://dataverse.harvard.edu/api/access/datafile/6153417) | GO graph built inside each training run |
| DepMap gene-effect profiles | MORPH processed matrix (He et al., 2025) | fixed 18,610 × 1,100 bundle in [`priors/depmap/`](priors/depmap/README.md), with source and bundle SHA256 |

Downloaded data, runtime outputs and new checkpoints are written outside the
checkout. Every command takes explicit external paths.

## Reproducing

Use Python 3.10 so that the pinned versions in `requirements.txt` install.

```bash
conda create -n gears python=3.10 -y && conda activate gears
pip install torch torch_geometric pytest
pip install -e .
python -m pytest tests -q
```

On Windows, clone with `git clone -c core.autocrlf=false …`. The split files are
verified by hash, and line-ending conversion breaks the check. The Norman test-scoring
tests (`tests/test_norman_*neural_test.py`) also need a POSIX system and Python 3.11+
(`resource`, `hashlib.file_digest`).

Train Norman runs (outputs must be outside the checkout):

```bash
python scripts/norman_train.py gears_split1_train101 \
    --data-path /path/to/data --output-root /path/to/runs --device cuda
python scripts/run_norman_all.py --data-path /path/to/data \
    --output-root /path/to/runs --models gears gears_set_transformer gears_residual_set_transformer
```

The full Replogle commands (prepare, train, evaluate) are in
[docs/replogle-data.md](docs/replogle-data.md),
[docs/replogle-training.md](docs/replogle-training.md) and
[docs/replogle-evaluation.md](docs/replogle-evaluation.md). Training never reads
test conditions, and checkpoints are selected on validation top-20 DE MSE.

**Known issue.** `scripts/norman_additive.py verify` and `scripts/norman_linear.py verify`
report `Source changed: gears/inference.py`. The baseline exports pinned the file
before the training protocol added two helper functions to it. The scoring function
`compute_metrics` is unchanged.

## Branches

`main` holds all of the above. The other branches are kept as history:
- Norman training rounds and fixes: `set-transformer`, `fix/coexpression-batching`,
  `feature/residual-set-transformer`.
- Norman data and baselines: `data-split-norman`, `additive-baseline-norman`,
  `linear-baseline-norman`.
- Norman test evaluations and sensitivity: `norman-neural-test`,
  `norman-corrected-residual_transformer-test`, `norman-lr-sensitivity`.
- Replogle: `replogle-training-dataset`, `replogle-10-epochs`, and the early
  prototypes `feature/cell-line-embedding` and `feature/depmap-residual`.

## References

- Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nat Biotechnol* 42, 927–935 (2024).
- Lee, J. et al. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 3744–3753 (2019).
- Norman, T. M. et al. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* 365, 786–793 (2019).
- Replogle, J. M. et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* 185, 2559–2575.e28 (2022).
- Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat Methods* 22, 1657–1661 (2025).
- He, C., Zhang, J., Dahleh, M. & Uhler, C. MORPH Predicts the Single-Cell Outcome of Genetic Perturbations Across Conditions and Data Modalities. Preprint at https://doi.org/10.1101/2025.06.27.661992 (2025).

GEARS is © 2022 Yusuf Roohani, Kexin Huang and Jure Leskovec, released under the
MIT License (see `LICENSE`). Our changes are released under the same license.
