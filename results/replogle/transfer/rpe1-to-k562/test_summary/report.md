# Replogle evaluation

Protocol: rpe1_to_k562; partition: test; split seeds: [1, 2, 3, 4, 5].

Each split weights perturbations equally, then available cell lines equally. SD is sample SD across splits; panels overlap and are not biological replicates.

Expression metrics use raw frozen-input predictions. Response/context metrics subtract the actual assigned-input mean for neural models and the destination training-control mean for Copy-effect. Measured responses subtract the same-line full training-control mean.

| Variant | Scope | Metric | Mean | Sample SD | Valid splits |
|---|---|---|---:|---:|---:|
| A | K562 | mse | 0.0161823 | 0.00188438 | 5 |
| A | K562 | mse_de | 0.118557 | 0.0115721 | 5 |
| A | K562 | pearson | 0.970378 | 0.00353367 | 5 |
| A | K562 | pearson_de | 0.954333 | 0.00748383 | 5 |
| A | K562 | response_pearson | 0.355256 | 0.0120575 | 5 |
| A | overall | mse | 0.0161823 | 0.00188438 | 5 |
| A | overall | mse_de | 0.118557 | 0.0115721 | 5 |
| A | overall | pearson | 0.970378 | 0.00353367 | 5 |
| A | overall | pearson_de | 0.954333 | 0.00748383 | 5 |
| A | overall | response_pearson | 0.355256 | 0.0120575 | 5 |
| B | K562 | mse | 0.00848438 | 0.000369946 | 5 |
| B | K562 | mse_de | 0.104086 | 0.00864845 | 5 |
| B | K562 | pearson | 0.985665 | 0.000445939 | 5 |
| B | K562 | pearson_de | 0.95896 | 0.00889766 | 5 |
| B | K562 | response_pearson | 0.45898 | 0.0177813 | 5 |
| B | overall | mse | 0.00848438 | 0.000369946 | 5 |
| B | overall | mse_de | 0.104086 | 0.00864845 | 5 |
| B | overall | pearson | 0.985665 | 0.000445939 | 5 |
| B | overall | pearson_de | 0.95896 | 0.00889766 | 5 |
| B | overall | response_pearson | 0.45898 | 0.0177813 | 5 |
| C | K562 | mse | 0.00976264 | 0.0009209 | 5 |
| C | K562 | mse_de | 0.12813 | 0.00534371 | 5 |
| C | K562 | pearson | 0.983388 | 0.00118838 | 5 |
| C | K562 | pearson_de | 0.954462 | 0.00844462 | 5 |
| C | K562 | response_pearson | 0.379757 | 0.0189211 | 5 |
| C | overall | mse | 0.00976264 | 0.0009209 | 5 |
| C | overall | mse_de | 0.12813 | 0.00534371 | 5 |
| C | overall | pearson | 0.983388 | 0.00118838 | 5 |
| C | overall | pearson_de | 0.954462 | 0.00844462 | 5 |
| C | overall | response_pearson | 0.379757 | 0.0189211 | 5 |
| Copy-effect | K562 | mse | 0.0276407 | 0.000181514 | 5 |
| Copy-effect | K562 | mse_de | 0.126805 | 0.0099356 | 5 |
| Copy-effect | K562 | pearson | 0.950837 | 0.00039061 | 5 |
| Copy-effect | K562 | pearson_de | 0.952075 | 0.00741016 | 5 |
| Copy-effect | K562 | response_pearson | 0.349917 | 0.0129928 | 5 |
| Copy-effect | overall | mse | 0.0276407 | 0.000181514 | 5 |
| Copy-effect | overall | mse_de | 0.126805 | 0.0099356 | 5 |
| Copy-effect | overall | pearson | 0.950837 | 0.00039061 | 5 |
| Copy-effect | overall | pearson_de | 0.952075 | 0.00741016 | 5 |
| Copy-effect | overall | response_pearson | 0.349917 | 0.0129928 | 5 |

Similarity figures: one point per held-out perturbation, measured versus predicted cross-line response Pearson, identity line, identical axes. Undefined pairs are omitted from the plot and counted in the panel title; CSV retains every target. No across-target correlation is required.

Paired response/similarity comparisons use common-valid targets. Within-line response correlations and cross-line similarity are descriptive; technical screen differences can contribute. Upstream HVG selection and previous full-data PCA exposure remain limitations.

Lower MSE/similarity error and higher Pearson are favorable. Difference tables are model minus reference. Copy-effect is a training-only source-response baseline for transfer tasks; source-line training observations are not held-out destination outcomes.
