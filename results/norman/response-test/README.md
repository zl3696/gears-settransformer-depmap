# Norman perturbation-response and non-additivity test results

This export rescores the five published models on the same five frozen test splits,
with 26 pairs per split and 5,045 ordered expression genes. See the
[corrected neural evaluation](../../../docs/norman-corrected-neural-test.md) and
[original test summary](../corrected-neural/test_summary/report.md).

## Perturbation response

Values are mean ± sample SD across splits. Within each split, each pair has equal weight.

| Model | Pearson delta ↑ | DE MSE ↓ | All-gene MSE ↓ |
|---|---:|---:|---:|
| Additive | 0.91260 ± 0.00969 | 0.08945 ± 0.02281 | 0.00189 ± 0.00047 |
| Fitted linear | 0.63909 ± 0.03535 | 0.40017 ± 0.07188 | 0.00481 ± 0.00093 |
| Corrected GEARS | 0.67513 ± 0.01774 | 0.13355 ± 0.00783 | 0.00511 ± 0.00118 |
| GEARS + Set Transformer | 0.60511 ± 0.07227 | 0.21440 ± 0.02679 | 0.00476 ± 0.00081 |
| GEARS + residual Set Transformer | 0.67180 ± 0.01652 | 0.13872 ± 0.01617 | 0.00496 ± 0.00112 |

- Pearson delta correlates prediction and observation after subtracting the shared training-control mean from each.
- DE MSE scores the 20 genes with the largest absolute observed change from control in each pair, with ties resolved in frozen gene order. The [earlier delta scorer](../../../docs/norman-delta-metrics.md) uses the archived DE indices.
- All-gene MSE uses the full expression panel and reproduces the original test scores.

## Non-additivity

- Residual Spearman is the within-split rank correlation of measured and predicted RMS deviations from the additive prediction across all 26 pairs. Additive predicts zero deviation and has an undefined rank correlation.
- MSE gain is additive MSE minus model MSE on the seven pairs with the largest observed residual RMS in each split. Positive values favor the fitted model. This subset is selected from measured test outcomes for exploratory analysis.

## Result files

- [Model summaries](norman_metric_summary.csv) and [split scores](split_scores.csv)
- [Non-additivity summary](nonadditivity_summary.csv) and [per-pair scores](pair_scores.csv)
- [Selected DE genes](selected_de_genes.csv) and [input and artifact verification](verification.json)

The verification record identifies the saved predictions, controls, gene order, frozen test panels, and artifact SHA256 hashes. The five panels overlap.
