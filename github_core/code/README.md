# Model Code and Configuration Notes (Anonymized, V8)

These files document the finalized two-branch regularized MLP ensemble and archived comparison runs for the 1,200-record DSC polyimide dataset (768 fit / 192 validation / 240 internal test).

## Ensemble Architecture

- Every subnetwork uses the 20-64-128-64-1 ReLU architecture (17,985 trainable parameters per network), trained with Huber loss, dropout, L2 weight decay, cosine-decayed Adam, and exponential moving average (EMA) weights.
- Direct branch (weight 0.75): 8 panels (D1-D8, 49 unique descriptors) x 5 seeds (42-46) = 40 networks.
- Difference branch (weight 0.25): 8 panels (P1-P8, 50 unique descriptors) x 5 seeds (42-46) = 40 networks. Six panels are shared between branches (`D1/P7`, `D2/P2`, `D3/P8`, `D4/P3`, `D5/P1`, `D8/P5`), yielding 10 distinct 20-descriptor sets across 16 branch-specific configurations and 53 distinct descriptors in union.
- Difference-branch training used 8 nearest neighbors per query for P1-P7 and 4 nearest neighbors for P8 (excluding self). Inference uniformly used the 6 nearest development references weighted proportionally to `exp(11 * similarity)`.
- Final refit durations used the median best validation epoch across seeds 42-46 on 768->192 selection, then refit on all 960 development structures with re-estimated scalers.

## Scope of Primary vs. Exploratory Runs

- Earlier exploratory iterations inspected the 240 internal test structures across development rounds (including direct, hybrid, and pairwise explorations). Test-240 metrics are therefore reported strictly as internal benchmark comparisons.
- Primary results in Table 1 report the two-branch MLP ensemble (`pair_blend`: R2 = 0.8814, RMSE = 22.53 K, MAE = 15.36 K), the 8-panel direct MLP (`mlp`: R2 = 0.8682), single-panel D1 (`common20`: R2 = 0.8573), and 960-refit comparators.
- Exploratory architectures (including KRR-assisted hybrid MLP, residual, and segment-graph variants) are documented separately in Table S1 and the full supplementary archive (`Supplementary_Data_1_V8.zip`) to maintain a single unified 53-descriptor space for SHAP attribution and transparent reporting.
- Legacy column `posthoc_view092_45` in `test_240_all_models.csv` records an exploratory single-member diagnostic retained solely for archive completeness and excluded from all reported models.

## Inference Interface

When paired with the extracted weights archive (`MLP_weights_V8.zip`), run from the weights directory:

```bash
python pair_infer.py data/test_features.csv data/anchors.json results/all_frozen.csv
```
