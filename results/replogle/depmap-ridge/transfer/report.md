# Replogle DepMap ridge transfer comparison

Five held-out destination splits per direction. Values are mean ± sample SD across splits.
Copy-effect uses the measured source response and adds the destination control mean.
DepMap ridge adds a learned destination-minus-source response adjustment to the measured source response.

## K562 → RPE1

| Model | MSE ↓ | DE MSE ↓ | Pearson ↑ | DE Pearson ↑ | Response Pearson ↑ |
|---|---:|---:|---:|---:|---:|
| GEARS | 0.0201 ± 0.0010 | 0.1362 ± 0.0248 | 0.9667 ± 0.0020 | 0.7536 ± 0.0365 | 0.6890 ± 0.0294 |
| GEARS + cell line | 0.0170 ± 0.0021 | 0.0922 ± 0.0225 | 0.9716 ± 0.0040 | 0.7324 ± 0.0368 | 0.7332 ± 0.0349 |
| GEARS + cell line + DepMap | 0.0184 ± 0.0011 | 0.1002 ± 0.0177 | 0.9692 ± 0.0018 | 0.7230 ± 0.0541 | 0.7176 ± 0.0202 |
| Copy-effect | 0.0276 ± 0.0002 | 0.1609 ± 0.0060 | 0.9547 ± 0.0004 | **0.7611 ± 0.0336** | 0.3499 ± 0.0130 |
| DepMap ridge | **0.0136 ± 0.0006** | **0.0521 ± 0.0061** | **0.9771 ± 0.0008** | 0.7357 ± 0.0381 | **0.7374 ± 0.0133** |

## RPE1 → K562

| Model | MSE ↓ | DE MSE ↓ | Pearson ↑ | DE Pearson ↑ | Response Pearson ↑ |
|---|---:|---:|---:|---:|---:|
| GEARS | 0.0162 ± 0.0019 | 0.1186 ± 0.0116 | 0.9704 ± 0.0035 | 0.9543 ± 0.0075 | 0.3553 ± 0.0121 |
| GEARS + cell line | **0.0085 ± 0.0004** | 0.1041 ± 0.0086 | **0.9857 ± 0.0004** | 0.9590 ± 0.0089 | **0.4590 ± 0.0178** |
| GEARS + cell line + DepMap | 0.0098 ± 0.0009 | 0.1281 ± 0.0053 | 0.9834 ± 0.0012 | 0.9545 ± 0.0084 | 0.3798 ± 0.0189 |
| Copy-effect | 0.0276 ± 0.0002 | 0.1268 ± 0.0099 | 0.9508 ± 0.0004 | 0.9521 ± 0.0074 | 0.3499 ± 0.0130 |
| DepMap ridge | 0.0142 ± 0.0004 | **0.0741 ± 0.0084** | 0.9753 ± 0.0006 | **0.9662 ± 0.0072** | 0.3832 ± 0.0147 |

## Provenance

The A/B/C and Copy-effect scores come from the [published transfer study](https://github.com/zl3696/gears-settransformer-depmap/tree/ce8c6af5a73f269a0525b4e139097b29038a2520/results/replogle/transfer).
The local and published dataset archive hashes differ. The audit confirms destination target IDs for every split and reproduces the published Copy-effect scores on all five metrics.
Maximum absolute Copy-effect score discrepancy was 1.11e-16.
Split SD describes variability across overlapping splits.
