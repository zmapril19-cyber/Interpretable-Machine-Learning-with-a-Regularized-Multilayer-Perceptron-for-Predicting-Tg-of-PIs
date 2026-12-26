#!/usr/bin/env python3
"""Read-only verification script for the minimal GitHub core package (V8).
Uses Python standard library only (no third-party packages required).
"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def metrics(y: list[float], p: list[float]) -> tuple[float, float, float]:
    n = len(y)
    ym = sum(y) / n
    sse = sum((pi - yi) ** 2 for yi, pi in zip(y, p))
    sae = sum(abs(pi - yi) for yi, pi in zip(y, p))
    sst = sum((yi - ym) ** 2 for yi in y)
    return 1.0 - sse / sst, math.sqrt(sse / n), sae / n


def main() -> None:
    d12 = read_csv(ROOT / "data" / "dataset_1200_curated.csv")
    dev = read_csv(ROOT / "data" / "development_960.csv")
    tst = read_csv(ROOT / "data" / "test_240.csv")
    f53 = read_csv(ROOT / "data" / "test_240_features_53union.csv")
    with open(ROOT / "data" / "test_240_anchors.json", encoding="utf-8") as fh:
        anc = json.load(fh)
    with open(ROOT / "data" / "rdkit_smarts_definitions.json", encoding="utf-8") as fh:
        smarts = json.load(fh)
    with open(ROOT / "code" / "locked.json", encoding="utf-8") as fh:
        locked = json.load(fh)
    with open(ROOT / "code" / "pair_lock.json", encoding="utf-8") as fh:
        pair_lock = json.load(fh)

    d12_ids = {r["source_id"] for r in d12}
    dev_ids = {r["source_id"] for r in dev}
    tst_ids = {r["source_id"] for r in tst}
    assert len(d12) == 1200 and len(d12_ids) == 1200
    assert len(dev) == 960 and len(tst) == 240 and dev_ids.isdisjoint(tst_ids)
    assert len(f53) == 240 and len(anc["source_id"]) == 240 and len(anc["indices"]) == 240 and len(anc["weights"]) == 240
    assert isinstance(smarts, (dict, list)) and len(smarts) > 0
    assert isinstance(locked, dict) and isinstance(pair_lock, dict)
    print(f"[OK] data/: 1,200 unique curated PIs (960 dev / 240 test, 0 overlap); f53={len(f53)}x{len(f53[0])}; anchors={len(anc['source_id'])}")

    c960 = read_csv(ROOT / "predictions" / "comparison_960_test240.csv")
    assert len(c960) == 240
    y = [float(r["Tg_K"]) for r in c960]
    ym = sum(y) / len(y)
    sigma_y = math.sqrt(sum((yi - ym) ** 2 for yi in y) / len(y))
    assert abs(sigma_y - 65.420643) < 1e-5, f"Unexpected sigma_y={sigma_y}"
    print(f"[OK] shared test-240 target: n={len(y)}, population SD={sigma_y:.6f} K")

    expected_960 = {
        "MLP": (0.8814, 22.53, 15.36),
        "XGBoost": (0.8609, 24.40, 17.75),
        "CNN": (0.8363, 26.47, 19.46),
        "RF": (0.8333, 26.71, 20.43),
        "SVM": (0.8145, 28.18, 20.46),
    }
    for col, (er2, ermse, emae) in expected_960.items():
        r2, rmse, mae = metrics(y, [float(r[col]) for r in c960])
        assert abs(r2 - er2) < 1e-3 and abs(rmse - ermse) < 0.02 and abs(mae - emae) < 0.02, (col, r2, rmse, mae)
        assert abs(r2 - (1.0 - (rmse / sigma_y) ** 2)) < 1e-10
        print(f"  960-refit {col:<8}: R2={r2:.4f}, RMSE={rmse:.2f} K, MAE={mae:.2f} K [exact identity OK]")

    allm = read_csv(ROOT / "predictions" / "test_240_all_models.csv")
    iso = read_csv(ROOT / "predictions" / "benchmark_isomers_predictions.csv")
    r101 = read_csv(ROOT / "external_evaluation" / "reserve_101_dsc_with_predictions.csv")
    tma8 = read_csv(ROOT / "external_evaluation" / "tma_8films.csv")
    assert len(allm) == 240 and len(iso) == 12 and len(r101) == 101 and len(tma8) == 8
    print(f"[OK] predictions/ & external_evaluation/: all_models={len(allm)}, isomers={len(iso)}, reserve101={len(r101)}, tma={len(tma8)}")

    sh = read_csv(ROOT / "analysis" / "shap_summary_pair_blend_53.csv")
    s3 = read_csv(ROOT / "analysis" / "shap_53_three_pearson_r.csv")
    mmp = read_csv(ROOT / "analysis" / "matched_molecular_pairs.csv")
    bpda = read_csv(ROOT / "analysis" / "bpda_4isomers_local_shap.csv")
    bs = read_csv(ROOT / "analysis" / "merged_checks" / "paired_statistics_bonferroni.csv")
    i49 = read_csv(ROOT / "analysis" / "merged_checks" / "isomer_shifts_49pairs.csv")
    assert len(sh) == 53 and len(s3) == 53 and len(mmp) == 85 and len(i49) == 49
    assert len(bs) == 12 and len(bpda) == 53
    print(f"[OK] analysis/: shap53={len(sh)}, three_r={len(s3)}, mmp={len(mmp)}, bpda_local={len(bpda)}, bootstrap_rows={len(bs)}, isomer49={len(i49)}")
    print("[PASS] All minimal core verification checks succeeded.")


if __name__ == "__main__":
    main()
