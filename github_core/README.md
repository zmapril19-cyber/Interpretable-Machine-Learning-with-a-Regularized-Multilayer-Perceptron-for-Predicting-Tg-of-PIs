# Polyimide Tg Prediction — Minimal Core Repository (V8)

Companion minimal reproducibility package for:
*Interpretable Machine Learning with a Regularized Multilayer Perceptron for Predicting Glass Transition Temperatures of Polyimides*

This anonymized repository contains **only the minimal core files**: curated dataset and repeat-unit SMILES, train/test split indices, reference anchors, 53-descriptor matrix, SMARTS definitions, locked model configurations, core scripts, saved predictions, and key analysis tables. Full frozen network weights (`MLP_weights_V8.zip`), exploratory architecture logs, intermediate diagnostic tables, and SHAP NPZ arrays are provided separately in the journal supplementary archives.

## Quick Verification

Requires Python 3.9+ (`verify_core.py` uses the standard library only; `recompute_bootstrap_v8.py` requires `numpy` and `pandas`). From the repository root:

```bash
python verify_core.py
python recompute_bootstrap_v8.py
```

- `verify_core.py`: read-only checks on counts, zero split overlap, unrounded `R2` / `RMSE` / `MAE` identity on the shared `n = 240` internal test vector (`population SD = 65.420643 K`), additional DSC (`n = 101`) and TMA (`n = 8`) records, benchmark isomer predictions (`12` inputs), SHAP summary (`53` descriptors), matched molecular pairs (`85`), and meta/para isomer shifts (`49`).
- `recompute_bootstrap_v8.py`: independent publication-group bootstrap resampling across the `148` test reference strings (`seed = 412`; first `5,000` draws for marginal 95% CIs and all `100,000` draws with Bonferroni tail `0.025/12` for simultaneous 95% CIs).

## Repository Contents

- `data/`
  - `dataset_1200_curated.csv` — 1,200 curated DSC polyimide homopolymers (SMILES, DSC `Tg`, source reference)
  - `development_960.csv` / `test_240.csv` — fixed 960/240 development and internal test split
  - `test_240_anchors.json` — six nearest development reference anchors per test polymer
  - `test_240_features_53union.csv` — 53-descriptor union matrix for the internal test set
  - `rdkit_smarts_definitions.json` — SMARTS pattern definitions
- `external_evaluation/`
  - `reserve_101_dsc_with_predictions.csv` — 101 additional DSC records evaluated without refitting
  - `tma_8films.csv` — 8 published TMA polyimide films
- `predictions/`
  - `comparison_960_test240.csv` — 960-refit model predictions on `test-240` (primary Table 1)
  - `test_240_all_models.csv` — consolidated 768-fit / baseline / ensemble `test-240` predictions
  - `benchmark_isomers_predictions.csv` — 11 benchmark polyimides (12 repeat-unit inputs, Table 3)
- `analysis/`
  - `shap_summary_pair_blend_53.csv` — global permutation SHAP summary (53 descriptors)
  - `shap_53_three_pearson_r.csv` — descriptor vs. SHAP / predicted `Tg` / measured `Tg` Pearson correlations (Table S2)
  - `matched_molecular_pairs.csv` — 85 matched molecular pairs (Table 2)
  - `bpda_4isomers_local_shap.csv` — local SHAP attributions (128 permutations/input) for BPDA–TFMB isomers
  - `merged_checks/paired_statistics_bonferroni.csv` — archived Table S3 bootstrap intervals
  - `merged_checks/isomer_shifts_49pairs.csv` — 49 meta/para isomer shift comparisons
- `code/`
  - `locked.json` / `pair_lock.json` — locked direct-branch (D1–D8) and difference-branch (P1–P8) panel definitions and hyperparameters
  - `calc.py`, `chemistry.py`, `common.py`, `raw_features.py`, `pair_infer.py`, `score.py`, `audit.py`, `README.md`

## Scope Notes

- Every MLP subnetwork uses a `20–64–128–64–1` ReLU architecture (17,985 parameters). Across 16 branch-specific panels (6 shared: `D1/P7`, `D2/P2`, `D3/P8`, `D4/P3`, `D5/P1`, `D8/P5`), 10 distinct 20-descriptor sets span 53 descriptors in union (5 seeds each, 80 networks total).
- Earlier exploratory descriptor development inspected the 240 internal test structures; accordingly, `test-240` metrics represent internal benchmark performance rather than a single-use external blind test.
- Full frozen weights (`MLP_weights_V8.zip`) and auxiliary diagnostic files (`Supplementary_Data_1_V8.zip`) accompany peer review as journal supplementary archives; persistent public DOI registration awaits author authorization upon acceptance.
