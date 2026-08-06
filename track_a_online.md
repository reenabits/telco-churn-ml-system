# Track A: Online Scoring — SLOs, Alerting, and Capacity

This doc deepens the online-serving side of the system: concrete SLOs, how
they map to the live `/metrics` endpoint now instrumented in `app.py`, a
capacity finding from the concurrency sweep, and a canary rollout plan for
future model versions.

---

## 1. Service Level Objectives (SLOs)

| SLO | Target | Measured baseline | Source |
|---|---|---|---|
| p95 latency | < 150 ms | 24.4 ms (light load) | `benchmark_api.py` sequential run |
| p99 latency | < 300 ms | 30.4 ms (light load) | `benchmark_api.py` sequential run |
| Server error rate | < 1% over any 5-min window | 0% in test traffic | `/metrics` `error_rate_window.server_error_rate` |
| Availability | 99.9% (`/health` passing) | untested in this sandbox | container `HEALTHCHECK` in `Dockerfile` |

These targets are deliberately generous relative to the measured baseline —
there's roughly a 5-6x margin on latency before the SLO is at risk, which
matters given the capacity finding below.

## 2. Live monitoring is now instrumented, not just planned

`app.py` now has:
- **`metrics_middleware`** — times every request (any endpoint), recording
  latency and status code into a rolling window of the last 1,000 requests.
- **`GET /metrics`** — reports `avg/p50/p95/p99` latency, server/client error
  rates, total request count, and uptime, all computed from *actual recent
  traffic* rather than a synthetic benchmark. Example, after 60 live requests
  (4 deliberately malformed):

```json
{
  "uptime_sec": 1.2,
  "total_requests_since_start": 60,
  "latency_ms": {"avg": 19.44, "p50": 19.34, "p95": 22.34, "p99": 46.68, "max": 73.75},
  "error_rate_window": {"server_error_rate": 0.0, "client_error_rate": 0.0667},
  "model_version": "churn-rf-20260730-d0ad44f3"
}
```

In a real deployment, `/metrics` would be scraped by Prometheus (swapping
the plain-JSON response for `prometheus_client`'s text format is a small,
isolated change) and wired to the Infra dashboard from `monitoring_plan.md`.
The alert thresholds there (p95 > 150ms warn, error rate > 1% page) now have
a concrete field to evaluate against, not just a conceptual metric name.

## 3. Capacity finding: this dev server saturates around ~42 req/sec

The concurrency sweep (`benchmark_api.py --sweep-n`) tested concurrency
levels 1, 5, 10, 25, and 50:

| Concurrency | Throughput | Avg latency | p95 latency |
|---|---|---|---|
| 1 | 44.3 req/s | 22 ms | 24 ms |
| 5 | 41.5 req/s | 119 ms | 146 ms |
| 10 | 40.9 req/s | 237 ms | 332 ms |
| 25 | 41.2 req/s | 567 ms | 805 ms |
| 50 | 39.5 req/s | 1,053 ms | 1,243 ms |

Throughput is **flat at ~40-44 req/sec regardless of concurrency**, while
latency climbs almost linearly with load — a textbook single-process
saturation curve: the server isn't actually parallelizing anything, it's
queueing. This is expected: `uvicorn app:app --reload` runs one Python
process, and a Random Forest's `predict_proba` call is CPU-bound and holds
the GIL, so extra concurrent requests just wait in line rather than
executing in parallel.

**What this means for the SLOs above:** at any sustained load approaching
~40 req/sec, p95 latency would already be blowing past the 150ms target
(it hits 332ms at concurrency 10). **The capacity fix is horizontal, not
algorithmic** — running multiple worker processes
(`uvicorn app:app --workers 4`) or multiple container replicas behind a
load balancer would multiply the ~42 req/sec ceiling roughly by worker
count, since each worker gets its own GIL. This is a concrete, actionable
recommendation this benchmark surfaced that a single-request latency test
would have completely missed — the "is it fast?" question and the "does it
scale?" question have different answers here.

## 4. Canary rollout plan for future model versions

Given `train_pipeline.py` already distinguishes baseline/candidate/promoted
models with a guardrail, the natural next step for the *online* path
specifically is a staged rollout rather than an instant swap:

1. **Deploy candidate alongside production**, both loaded in the serving
   process (or as two container versions behind a router), with the
   candidate receiving a small traffic slice (e.g. 5%) chosen by a stable
   hash of `customerID` so a given customer consistently sees one version.
2. **Compare `/metrics`-style latency and error rate** between the two
   slices first — a candidate that regresses latency or throughput should
   be caught here before it ever gets judged on prediction quality.
3. **Compare prediction-quality proxies** available immediately (prediction
   distribution, risk-tier mix) plus, once labels arrive, the same rolling
   AUC signal `retrain_trigger.py` already tracks.
4. **Ramp or roll back**: increase the candidate's traffic share
   (5% → 25% → 100%) only if both the infra metrics and quality signals hold
   up at each step; an instant full rollback to the previous
   `production_model.joblib` is always one config change away, since the
   previous artifact is never deleted, only superseded.

This keeps the promotion decision from `train_pipeline.py` (offline,
AUC-guardrail-based) and the rollout decision (online, staged, reversible)
as two separate gates — a model can pass the offline guardrail and still get
caught by a canary if it behaves badly under real traffic patterns the
offline validation set didn't capture.
