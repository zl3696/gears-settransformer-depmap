# Replogle evaluation

Protocol: k562_to_rpe1; partition: test; split seeds: [1, 2, 3, 4, 5].

Each split weights perturbations equally, then available cell lines equally. SD is sample SD across splits; panels overlap and are not biological replicates.

Expression metrics use raw frozen-input predictions. Response/context metrics subtract the actual assigned-input mean for neural models and the destination training-control mean for Copy-effect. Measured responses subtract the same-line full training-control mean.

| Variant | Scope | Metric | Mean | Sample SD | Valid splits |
|---|---|---|---:|---:|---:|
| A | RPE1 | mse | 0.0201239 | 0.00102646 | 5 |
| A | RPE1 | mse_de | 0.136194 | 0.0248129 | 5 |
| A | RPE1 | pearson | 0.966693 | 0.00202169 | 5 |
| A | RPE1 | pearson_de | 0.75362 | 0.0364658 | 5 |
| A | RPE1 | response_pearson | 0.689008 | 0.0293659 | 5 |
| A | overall | mse | 0.0201239 | 0.00102646 | 5 |
| A | overall | mse_de | 0.136194 | 0.0248129 | 5 |
| A | overall | pearson | 0.966693 | 0.00202169 | 5 |
| A | overall | pearson_de | 0.75362 | 0.0364658 | 5 |
| A | overall | response_pearson | 0.689008 | 0.0293659 | 5 |
| B | RPE1 | mse | 0.0170249 | 0.00212363 | 5 |
| B | RPE1 | mse_de | 0.0922064 | 0.0224635 | 5 |
| B | RPE1 | pearson | 0.971647 | 0.00395858 | 5 |
| B | RPE1 | pearson_de | 0.732427 | 0.0368254 | 5 |
| B | RPE1 | response_pearson | 0.733229 | 0.0349096 | 5 |
| B | overall | mse | 0.0170249 | 0.00212363 | 5 |
| B | overall | mse_de | 0.0922064 | 0.0224635 | 5 |
| B | overall | pearson | 0.971647 | 0.00395858 | 5 |
| B | overall | pearson_de | 0.732427 | 0.0368254 | 5 |
| B | overall | response_pearson | 0.733229 | 0.0349096 | 5 |
| C | RPE1 | mse | 0.0184044 | 0.00113324 | 5 |
| C | RPE1 | mse_de | 0.100209 | 0.0176519 | 5 |
| C | RPE1 | pearson | 0.9692 | 0.00177591 | 5 |
| C | RPE1 | pearson_de | 0.723024 | 0.054096 | 5 |
| C | RPE1 | response_pearson | 0.717556 | 0.0202128 | 5 |
| C | overall | mse | 0.0184044 | 0.00113324 | 5 |
| C | overall | mse_de | 0.100209 | 0.0176519 | 5 |
| C | overall | pearson | 0.9692 | 0.00177591 | 5 |
| C | overall | pearson_de | 0.723024 | 0.054096 | 5 |
| C | overall | response_pearson | 0.717556 | 0.0202128 | 5 |
| Copy-effect | RPE1 | mse | 0.0276407 | 0.000181514 | 5 |
| Copy-effect | RPE1 | mse_de | 0.160934 | 0.00601896 | 5 |
| Copy-effect | RPE1 | pearson | 0.954702 | 0.000378242 | 5 |
| Copy-effect | RPE1 | pearson_de | 0.761104 | 0.0336322 | 5 |
| Copy-effect | RPE1 | response_pearson | 0.349917 | 0.0129928 | 5 |
| Copy-effect | overall | mse | 0.0276407 | 0.000181514 | 5 |
| Copy-effect | overall | mse_de | 0.160934 | 0.00601896 | 5 |
| Copy-effect | overall | pearson | 0.954702 | 0.000378242 | 5 |
| Copy-effect | overall | pearson_de | 0.761104 | 0.0336322 | 5 |
| Copy-effect | overall | response_pearson | 0.349917 | 0.0129928 | 5 |

Similarity figures: one point per held-out perturbation, measured versus predicted cross-line response Pearson, identity line, identical axes. Undefined pairs are omitted from the plot and counted in the panel title; CSV retains every target. No across-target correlation is required.

Paired response/similarity comparisons use common-valid targets. Within-line response correlations and cross-line similarity are descriptive; technical screen differences can contribute. Upstream HVG selection and previous full-data PCA exposure remain limitations.

Lower MSE/similarity error and higher Pearson are favorable. Difference tables are model minus reference. Copy-effect is a training-only source-response baseline for transfer tasks; source-line training observations are not held-out destination outcomes.
