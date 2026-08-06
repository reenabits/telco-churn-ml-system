# Monitoring Plan: Telco Churn Model

This plan covers three layers of monitoring for the deployed system (`app.py`
online API + the not-yet-built nightly batch scoring job), each with
different owners, review cadences, and alerting urgency.

---

## 1. Infra metrics

Answers: *is the service up and fast enough?* Applies mainly to the online
API; the batch job gets an analogous "job health" version.

| Metric | Definition | Threshold / alert |
|---|---|---|
| Avg latency | Mean `/predict` response time | Warn > 100ms, page > 500ms (baseline from `benchmark_api.py`: ~26ms avg) |
| p95 latency | 95th percentile response time | Warn > 150ms, page > 750ms (baseline: ~30ms) |
| p99 latency | 99th percentile response time | Warn > 300ms (baseline: ~36ms) |
| Error rate | % of requests returning 5xx | Page if > 1% over any 5-min window |
| Validation error rate | % of requests returning 422 | Warn if > 5% (may signal an upstream integration bug, e.g. a CRM sending malformed payloads — not the model's fault, but still needs a human) |
| Uptime / health-check pass rate | `/health` check success (matches the `HEALTHCHECK` in `Dockerfile`) | Page immediately on failure |
| Batch job: run duration | Wall time for the nightly scoring job | Warn if > 3x the `benchmark_batch.py` baseline for current customer count |
| Batch job: completion status | Did the job finish and write output? | Page if job fails or doesn't complete by a set SLA time (e.g. 6am) |

**Dashboard:** *Infra dashboard* — real-time (seconds-to-minutes refresh), standard APM-style panels (latency histogram, error rate over time, request volume, uptime).
**Audience:** on-call engineer / platform team.
**Alert channel:** PagerDuty (page) for uptime/error-rate breaches; Slack for latency warnings that aren't yet critical.

---

## 2. Data / feature metrics

Answers: *is the input data still what the model expects?* This is where
skew and drift actually get caught in production, tying back to the
`ingest_pipeline.py` and `feature_lib.py` design.

| Metric | Definition | Threshold / alert |
|---|---|---|
| Row counts | Rows ingested per batch run / requests per hour | Warn if daily count deviates > 30% from the trailing 7-day average (silent pipeline failures often first show up as "suspiciously few rows") |
| Missing value rate per feature | % null/blank in each of the 24 model features | Warn if any feature's missing rate jumps > 2x its training-time baseline |
| Rejected-row rate | From `ingest_pipeline.py`'s `rows_rejected` counter | Warn if > 1% of a batch is rejected (schema drift, bad upstream export) |
| Unseen categorical values | New values in `Contract`, `PaymentMethod`, `InternetService`, etc. not seen in training | Warn on any new category (the `OneHotEncoder(handle_unknown="ignore")` won't crash, but silently zeroes that signal — worth knowing) |
| Numeric feature drift | PSI or KS-test comparing today's distribution of `tenure`, `MonthlyCharges`, `ServiceValueRatio`, etc. vs. the training distribution | Warn if PSI > 0.1, page if PSI > 0.25 (standard industry thresholds) |
| Prediction distribution drift | Mean/variance of `churn_probability` output, batch-over-batch | Warn if mean shifts > 0.05 absolute from trailing baseline (could mean real churn-rate change, or model/data problem — worth a look either way) |

**Dashboard:** *Data/feature dashboard* — refreshed each batch cycle (daily), with historical trend lines per feature so drift is visible over weeks, not just a single threshold breach.
**Audience:** ML engineer / data scientist who owns `feature_lib.py` and the ingestion pipeline.
**Alert channel:** Slack `#ml-alerts` for warnings; escalate to the on-call ML engineer only for the page-level drift/rejection thresholds.

---

## 3. Model / business metrics

Answers: *is the model actually helping the business make good decisions?*
This is the slowest-moving layer, because churn labels arrive with a lag —
you only know if a customer actually churned after their next billing cycle
or contract decision point.

| Metric | Definition | Threshold / alert | Cadence |
|---|---|---|---|
| Rolling ROC AUC / recall on labeled feedback | Compare predictions made ~30-60 days ago to now-known actual churn outcomes | Page/retrain-trigger if rolling AUC drops below the promotion guardrail (0.80) or > 0.03 below the last training-time test AUC | Weekly (label lag means daily is too noisy) |
| Calibration | Do customers predicted at ~70% churn probability actually churn ~70% of the time? | Warn if calibration error exceeds a set band — matters because `risk_tier` bucketing in `app.py` assumes probabilities are roughly meaningful, not just well-ranked | Monthly |
| Business KPI: retention campaign save rate | % of flagged high-risk customers who did NOT churn after receiving a retention offer, vs. a control group | Reviewed, not alerted — this is the proxy for "is the model worth the infrastructure" | Monthly business review |
| Business KPI: precision in production | Of customers flagged high-risk, what fraction actually churned | Warn if this drops well below the validation-set precision (0.68 from `eval_report.md`) — a sign of drift the AUC/PSI checks might miss | Weekly |
| Cost-weighted outcome | (Retention offers given × cost) vs. (churners caught × customer LTV saved) | Reviewed, not alerted — informs whether the classification threshold (currently 0.5) should move | Quarterly |

**Dashboard:** *Model/business dashboard* — weekly/monthly refresh (label-lag-appropriate), framed in business terms (dollars, save rate, customers retained) rather than raw ML metrics for the business audience, with a separate ML-metrics tab (AUC, calibration, confusion matrix trend) for the data science team.
**Audience:** two different views of the same dashboard —
- **Data science team**: AUC/recall/calibration trend, model version history, drift correlation with performance drops.
- **Retention/marketing team + leadership**: save rate, revenue impact, customers-at-risk trend — no alerting needed here, just a recurring review.
**Alert channel:** Slack `#ml-alerts` (same as data team) for AUC/precision breaches, since those usually require a retraining decision; business KPIs go into a monthly report, not an alert.

---

## Summary: who gets what, and how urgently

| Layer | Dashboard refresh | Primary audience | Alert channel | Urgency |
|---|---|---|---|---|
| Infra | Real-time | On-call engineer | PagerDuty + Slack | Immediate |
| Data/feature | Daily (per batch cycle) | ML/data engineer | Slack `#ml-alerts` | Same-day |
| Model/business | Weekly / monthly | Data science + retention/business teams | Slack (DS team) / monthly report (business) | Days-to-weeks |

The three layers are deliberately staggered in urgency: infra problems are
usually simple and fast to fix (restart, rollback), so they page immediately;
data drift needs investigation before action, so it goes to Slack for triage;
model/business metrics move too slowly (label lag) to alert on in real time
at all — they're reviewed on a schedule instead.
