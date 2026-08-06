"""
benchmark_api.py

Basic latency/throughput measurement for the online /predict endpoint.

Spins up the REAL FastAPI service as a subprocess (uvicorn), fires a batch
of requests against it over real HTTP (so measured latency includes network
+ serialization overhead, not just in-process Python calls), and reports:
  - sequential request latency: avg, p50, p95, p99, min, max
  - a concurrent-load throughput test: requests/sec at N parallel workers

    python benchmark_api.py --n-requests 200 --concurrency 10
"""

import argparse
import json
import random
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HOST = "127.0.0.1"
PORT = 8123
BASE_URL = f"http://{HOST}:{PORT}"

BASE_PAYLOAD = {
    "customerID": "0000-BENCH",
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.0, "TotalCharges": 900.0,
}


def random_payload() -> dict:
    """Vary a few fields per request so we're not just hitting one cached-ish path."""
    p = dict(BASE_PAYLOAD)
    p["customerID"] = f"BENCH-{random.randint(100000, 999999)}"
    p["tenure"] = random.randint(0, 72)
    p["MonthlyCharges"] = round(random.uniform(18.0, 120.0), 2)
    p["TotalCharges"] = round(p["MonthlyCharges"] * max(p["tenure"], 1), 2)
    p["Contract"] = random.choice(["Month-to-month", "One year", "Two year"])
    p["PaymentMethod"] = random.choice([
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    return p


def start_server() -> subprocess.Popen:
    proc = subprocess.Popen(
        ["uvicorn", "app:app", "--host", HOST, "--port", str(PORT), "--log-level", "warning"],
    )
    # wait for it to become healthy
    for _ in range(50):
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=1)
            if r.status_code == 200 and r.json().get("model_loaded"):
                return proc
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("Server did not become healthy in time")


def percentile(values, pct):
    values = sorted(values)
    k = (len(values) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def run_sequential(n_requests: int) -> list:
    latencies_ms = []
    for _ in range(n_requests):
        payload = random_payload()
        t0 = time.perf_counter()
        r = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
        t1 = time.perf_counter()
        r.raise_for_status()
        latencies_ms.append((t1 - t0) * 1000)
    return latencies_ms


def run_concurrent(n_requests: int, concurrency: int) -> tuple:
    """
    Fires n_requests total, `concurrency` at a time. Returns
    (total_wall_time_sec, per_request_latencies_ms) so we can see both
    throughput AND how individual request latency degrades under load --
    a single throughput number hides whether the server is queueing.
    """
    latencies_ms = [None] * n_requests

    def one_call(i):
        t0 = time.perf_counter()
        r = requests.post(f"{BASE_URL}/predict", json=random_payload(), timeout=10)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000
        r.raise_for_status()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one_call, range(n_requests)))
    t1 = time.perf_counter()
    return t1 - t0, latencies_ms


def run_concurrency_sweep(n_requests_per_level: int, concurrency_levels: list) -> list:
    """
    Repeats the concurrent test at several concurrency levels, so we get a
    latency-vs-load curve rather than a single throughput data point --
    this is what actually tells you where the service starts to queue
    under load, not just "is it fast right now."
    """
    results = []
    for level in concurrency_levels:
        wall_time, latencies = run_concurrent(n_requests_per_level, level)
        results.append({
            "concurrency": level,
            "n_requests": n_requests_per_level,
            "total_wall_time_sec": round(wall_time, 3),
            "throughput_req_per_sec": round(n_requests_per_level / wall_time, 2),
            "avg_latency_ms": round(statistics.mean(latencies), 2),
            "p95_latency_ms": round(percentile(latencies, 95), 2),
        })
        print(f"  concurrency={level:>3}: {results[-1]['throughput_req_per_sec']:>7} req/s, "
              f"avg={results[-1]['avg_latency_ms']:>7}ms, p95={results[-1]['p95_latency_ms']:>7}ms")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--sweep-n", type=int, default=60, help="requests per concurrency level in the sweep")
    parser.add_argument("--out", default="artifacts/eval/latency_report.json")
    args = parser.parse_args()

    print(f"Starting API server on {BASE_URL} ...")
    proc = start_server()
    print("Server healthy. Running benchmark...\n")

    try:
        # Warm-up (JIT caches, connection pool, first-call overhead) -- excluded from reported numbers
        run_sequential(5)

        print(f"Sequential run: {args.n_requests} requests, one at a time...")
        seq_latencies = run_sequential(args.n_requests)

        print(f"Concurrent run: {args.n_requests} requests, concurrency={args.concurrency}...")
        concurrent_wall_time, _ = run_concurrent(args.n_requests, args.concurrency)

        print(f"\nConcurrency sweep: {args.sweep_n} requests at each level...")
        sweep_levels = [1, 5, 10, 25, 50]
        sweep_results = run_concurrency_sweep(args.sweep_n, sweep_levels)

        report = {
            "sequential": {
                "n_requests": args.n_requests,
                "avg_ms": round(statistics.mean(seq_latencies), 2),
                "median_ms": round(statistics.median(seq_latencies), 2),
                "p95_ms": round(percentile(seq_latencies, 95), 2),
                "p99_ms": round(percentile(seq_latencies, 99), 2),
                "min_ms": round(min(seq_latencies), 2),
                "max_ms": round(max(seq_latencies), 2),
                "throughput_req_per_sec": round(1000 / statistics.mean(seq_latencies), 2),
            },
            "concurrent": {
                "n_requests": args.n_requests,
                "concurrency": args.concurrency,
                "total_wall_time_sec": round(concurrent_wall_time, 3),
                "throughput_req_per_sec": round(args.n_requests / concurrent_wall_time, 2),
            },
            "concurrency_sweep": sweep_results,
        }

        print("\n--- Results ---")
        print(json.dumps(report, indent=2))

        import os
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved to {args.out}")

    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
