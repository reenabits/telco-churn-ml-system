"""
benchmark_batch.py

Basic throughput measurement for the BATCH inference pattern (see
docs_inference_strategy.md) -- scoring the full customer base at once,
as a nightly/weekly job would.

    python benchmark_batch.py --n-rows 7043

Reports total wall time and rows/sec for the full DataFrame -> predict_proba
call, and repeats at a few batch sizes to show how throughput scales.
"""

import argparse
import json
import time

import joblib
import pandas as pd

from train_pipeline import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

MODEL_PATH = "models/production_model.joblib"
DATA_PATH = "data/training_data.csv"


def load_scoring_frame(n_rows: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df[TARGET] = (df["Churn"] == "Yes").astype(int)
    # sample with replacement if asked for more rows than exist, to simulate
    # a larger production customer base
    if n_rows > len(df):
        df = df.sample(n=n_rows, replace=True, random_state=42).reset_index(drop=True)
    else:
        df = df.sample(n=n_rows, random_state=42).reset_index(drop=True)
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def benchmark_batch_size(model, n_rows: int) -> dict:
    x = load_scoring_frame(n_rows)

    t0 = time.perf_counter()
    probabilities = model.predict_proba(x)[:, 1]
    t1 = time.perf_counter()

    elapsed = t1 - t0
    return {
        "n_rows": n_rows,
        "total_time_sec": round(elapsed, 4),
        "rows_per_sec": round(n_rows / elapsed, 1),
        "avg_ms_per_row": round((elapsed / n_rows) * 1000, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[100, 1000, 7043])
    parser.add_argument("--out", default="artifacts/eval/batch_throughput_report.json")
    args = parser.parse_args()

    print(f"Loading model from {MODEL_PATH} ...")
    model = joblib.load(MODEL_PATH)

    # warm-up call (excludes first-call import/JIT overhead from measurements)
    _ = benchmark_batch_size(model, 50)

    results = []
    for n in args.batch_sizes:
        print(f"Scoring {n} rows...")
        result = benchmark_batch_size(model, n)
        results.append(result)
        print(f"  -> {result['total_time_sec']}s total, "
              f"{result['rows_per_sec']} rows/sec, "
              f"{result['avg_ms_per_row']} ms/row")

    print("\n--- Full report ---")
    print(json.dumps(results, indent=2))

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
