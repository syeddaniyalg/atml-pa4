| run | acc_mean_k16_far | acc_mean_k16_mixed | acc_mean_k16_near | acc_std_k16_far | acc_std_k16_mixed | acc_std_k16_near | prediction |
|---|---|---|---|---|---|---|---|
| dense_k16_mixed | 1 | 1 | 0.9999 | 0 | 3.524e-05 | 3.524e-05 |  |
| dilated_k16_mixed | 0.06187 | 0.0624 | 0.06663 | 0.001593 | 0.002074 | 0.00104 |  |
| linear_k16_mixed | 0.5232 | 0.5215 | 0.5196 | 0.4635 | 0.4638 | 0.4622 |  |
| topk_k16_mixed | 1 | 1 | 1 | 0 | 0 | 0 | Content-selected top-64 attention keeps the attended-position count of the W=64 window but selects positions by query-key score; predicted far-regime accuracy at K=16 well above the window model and close to dense, with higher runtime than dense because all scores are computed before selection. |
| window_k16_mixed | 0.01339 | 0.04132 | 0.07096 | 0.0006723 | 0.00185 | 0.002625 |  |
