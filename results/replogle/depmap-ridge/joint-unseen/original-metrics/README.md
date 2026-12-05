# Replogle joint-unseen comparison on the original figure metrics

Values are mean ± sample SD across five frozen splits. Each split holds out 126 targets in both cell lines.
The within-line metrics weight the two cell lines equally.

| Model | DE-gene MSE ↓ | Response Pearson ↑ | Cross-cell-line similarity MAE ↓ | DE-gene expression Pearson ↑ |
|---|---:|---:|---:|---:|
| GEARS | 0.1310 ± 0.0138 | 0.5327 ± 0.0148 | 0.6501 ± 0.0130 | 0.8538 ± 0.0163 |
| GEARS + cell line | 0.1159 ± 0.0132 | 0.5735 ± 0.0243 | 0.4012 ± 0.0541 | 0.8441 ± 0.0151 |
| GEARS + cell line + DepMap | 0.1184 ± 0.0127 | 0.5450 ± 0.0133 | 0.4296 ± 0.0481 | 0.8368 ± 0.0123 |
| DepMap ridge | 0.0888 ± 0.0114 | 0.6179 ± 0.0189 | 0.1622 ± 0.0081 | 0.8611 ± 0.0203 |

The [split scores](split_scores.csv) match the published A/B/C export and the saved ridge test summaries.
See the [audited comparison](../report.md) and [provenance](../provenance.json) for the matched targets and data hashes.
