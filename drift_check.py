"""
drift_check.py

A simple, dependency-light drift / data-quality check.

    python drift_check.py --baseline data/training_data.csv --recent incoming_batch.csv

WHAT IT CHECKS (per numeric feature):
  1. Null rate           -- has the % of missing values jumped vs. training?
  2. Out-of-range values -- any values outside the min/max observed in training?
  3. Mean / std drift    -- has the feature's mean or std shifted meaningfully?
     Uses a simple standardized shift score:
         drift_score = |mean_recent - mean_baseline| / std_baseline
     This is a lightweight stand-in for a proper PSI/KS test -- easy to
     reason about, cheap to compute, and good enough to catch an obvious
     regression (e.g. a unit change, a broken upstream join, a pricing
     change that shifts the whole customer base).

For categorical features, checks for brand-new category values not seen
in training (schema drift) and large swings in category proportions.

Prints a warning line for every issue found, and writes a structured JSON
report. Designed to be run as a step in the batch ingestion pipeline
(after ingest_pipeline.py, before the data is trusted for scoring/retraining).
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "NumAddOnServices", "AvgMonthlySpendToDate", "ChargeMomentum",
    "ContractRiskScore", "IsAutoPay", "ServiceValueRatio",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
    "TenureStage",
]

# Thresholds -- deliberately simple and explainable, not tuned to this dataset
MEAN_STD_DRIFT_WARN = 0.5       # |mean shift| > 0.5 standard deviations
NULL_RATE_INCREASE_WARN = 0.05  # +5 percentage points of nulls vs. baseline
CATEGORY_PROPORTION_SHIFT_WARN = 0.15  # a category's share moves by >15 points


def compute_baseline_stats(df: pd.DataFrame) -> dict:
    """Summary statistics computed once from the training table."""
    stats = {"numeric": {}, "categorical": {}}

    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(df[col], errors="coerce")
        stats["numeric"][col] = {
            "mean": float(series.mean()),
            "std": float(series.std()) or 1e-9,  # guard against zero-std features
            "min": float(series.min()),
            "max": float(series.max()),
            "null_rate": float(series.isnull().mean()),
        }

    for col in CATEGORICAL_FEATURES:
        counts = df[col].value_counts(normalize=True, dropna=False)
        stats["categorical"][col] = {
            "categories": counts.to_dict(),
            "null_rate": float(df[col].isnull().mean()),
        }

    return stats


def check_numeric_drift(recent_df: pd.DataFrame, baseline: dict) -> list:
    warnings = []
    for col, base in baseline["numeric"].items():
        if col not in recent_df.columns:
            warnings.append(f"[MISSING COLUMN] '{col}' not present in recent batch")
            continue

        series = pd.to_numeric(recent_df[col], errors="coerce")

        # 1. Null rate check
        null_rate = float(series.isnull().mean())
        if null_rate - base["null_rate"] > NULL_RATE_INCREASE_WARN:
            warnings.append(
                f"[NULL RATE] '{col}': {null_rate:.1%} null in recent batch "
                f"vs {base['null_rate']:.1%} at training time"
            )

        valid = series.dropna()
        if valid.empty:
            continue

        # 2. Out-of-range check
        out_of_range = ((valid < base["min"]) | (valid > base["max"])).mean()
        if out_of_range > 0:
            warnings.append(
                f"[OUT OF RANGE] '{col}': {out_of_range:.1%} of values fall outside "
                f"the training range [{base['min']:.2f}, {base['max']:.2f}]"
            )

        # 3. Mean/std drift check
        recent_mean = float(valid.mean())
        drift_score = abs(recent_mean - base["mean"]) / base["std"]
        if drift_score > MEAN_STD_DRIFT_WARN:
            warnings.append(
                f"[DRIFT] '{col}': mean shifted to {recent_mean:.2f} from "
                f"training mean {base['mean']:.2f} "
                f"({drift_score:.2f} standard deviations, threshold {MEAN_STD_DRIFT_WARN})"
            )

    return warnings


def check_categorical_drift(recent_df: pd.DataFrame, baseline: dict) -> list:
    warnings = []
    for col, base in baseline["categorical"].items():
        if col not in recent_df.columns:
            warnings.append(f"[MISSING COLUMN] '{col}' not present in recent batch")
            continue

        known_categories = set(base["categories"].keys())
        recent_counts = recent_df[col].value_counts(normalize=True, dropna=False)

        # New / unseen categories -> schema drift
        new_categories = set(recent_counts.index) - known_categories
        if new_categories:
            warnings.append(
                f"[NEW CATEGORY] '{col}': unseen value(s) {sorted(map(str, new_categories))} "
                f"not present during training"
            )

        # Large swings in an existing category's share
        for cat, recent_share in recent_counts.items():
            base_share = base["categories"].get(cat, 0.0)
            if abs(recent_share - base_share) > CATEGORY_PROPORTION_SHIFT_WARN:
                warnings.append(
                    f"[CATEGORY SHIFT] '{col}'='{cat}': share moved from "
                    f"{base_share:.1%} to {recent_share:.1%}"
                )

    return warnings


def run_check(baseline_path: str, recent_path: str, out_path: str) -> dict:
    baseline_df = pd.read_csv(baseline_path)
    recent_df = pd.read_csv(recent_path)

    baseline_stats = compute_baseline_stats(baseline_df)

    numeric_warnings = check_numeric_drift(recent_df, baseline_stats)
    categorical_warnings = check_categorical_drift(recent_df, baseline_stats)
    all_warnings = numeric_warnings + categorical_warnings

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "baseline_file": baseline_path,
        "recent_file": recent_path,
        "n_baseline_rows": len(baseline_df),
        "n_recent_rows": len(recent_df),
        "n_warnings": len(all_warnings),
        "warnings": all_warnings,
        "status": "FAIL" if all_warnings else "PASS",
    }

    print(f"Drift/quality check: {recent_path} ({len(recent_df)} rows) vs "
          f"baseline {baseline_path} ({len(baseline_df)} rows)")
    if all_warnings:
        print(f"\n*** {len(all_warnings)} issue(s) detected ***")
        for w in all_warnings:
            print(f"  WARNING: {w}")
    else:
        print("No drift or data quality issues detected.")

    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="data/training_data.csv")
    parser.add_argument("--recent", required=True)
    parser.add_argument("--out", default="artifacts/eval/drift_report.json")
    args = parser.parse_args()
    run_check(args.baseline, args.recent, args.out)


if __name__ == "__main__":
    main()
