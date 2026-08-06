# Inference Strategy: Telco Churn Model

## Decision: Hybrid (batch precompute + online API for on-demand cases)

The primary production workload is a **nightly/weekly batch scoring job** that
scores the entire customer base and writes results to a table consumed by
retention/marketing tooling. The **online `/predict` API** (already built)
is kept as a secondary path for on-demand, ad hoc scoring rather than the
main serving mechanism.

This is not an arbitrary "build both" hedge — it falls out directly from
asking the three framing questions below of the *actual* consumers of a
churn score.

---

## 1. Is a human waiting?

**For the primary use case: no.** The main consumer of churn scores is a
retention/marketing team assembling next month's outreach list, or a
dashboard a manager checks periodically. Nobody is sitting at a screen
watching a spinner for their own churn probability — the score is an input
to a planning process (who gets a retention call, who gets a discount offer),
not a synchronous interaction with the customer being scored.

**For a secondary use case: sometimes, yes.** Two scenarios genuinely have a
human in the loop expecting a fast answer:
- A **call-center agent** on a live call with a customer, checking a churn
  risk badge in the CRM before deciding whether to escalate to a retention
  offer.
- A **"what-if" simulation**: an agent wants to see how the score changes if
  they offer the customer a different contract or add-on, before committing
  to the offer — needs a live model call, not last night's precomputed score.

These are lower-volume, genuinely interactive, and justify keeping the online
API around — but they are not the bulk of the traffic.

## 2. What latency is acceptable?

| Consumer | Acceptable latency | Why |
|---|---|---|
| Nightly retention list generation | Hours | Feeds a campaign planned days in advance; no one notices if it finishes at 2am vs 4am |
| Dashboard / BI tool | Minutes to a day-old | Business review cadence is daily/weekly, not real-time |
| CRM live-call lookup | Sub-second | An agent won't wait on hold with a customer for a model response |
| What-if simulation | Sub-second to ~1s | Needs to feel interactive in a UI |

The stark difference between "hours is fine" (dominant case) and "sub-second
required" (minority case) is itself the argument for two different serving
paths rather than forcing everything through one.

## 3. Is this naturally batch or streaming?

**Naturally batch.** The underlying signal changes slowly:
- `tenure`, `AvgMonthlySpendToDate`, and most engineered features only update
  meaningfully on a monthly billing cycle, not multiple times a day.
- There's no continuous event stream to react to in real time the way fraud
  detection reacts to each transaction or ad systems react to each impression.
  A customer's churn risk doesn't need re-evaluating the instant a single
  event occurs; it needs re-evaluating "since their situation last changed,"
  which is naturally a periodic recomputation.
- The consuming workflows (campaign planning, discount budget allocation)
  are themselves batch/periodic processes, not event-driven ones.

The only place this stops being true is exactly the two interactive
scenarios above — a live call, or a simulation — and those are naturally
request/response, not streaming either (no ongoing stream, just an
occasional one-off call).

---

## What this means concretely

| Component | Pattern | Already built? |
|---|---|---|
| Full customer base scoring | **Batch** — nightly/weekly job loads `training_data.csv`-equivalent table, runs `production_model.joblib` over all rows, writes scores to a `churn_scores` table for BI/CRM consumption | Not yet — natural extension of `train_pipeline.py`'s evaluation logic, swapped to inference-only over the full active customer base |
| Live agent lookup / what-if simulation | **Online API, request-response** — `POST /predict` | Yes — `app.py` |
| Cold-start (brand-new signup, day 0) | **Online API** — no batch-computed row exists yet, so this has to be a live call | Yes — `app.py` already handles `TotalCharges=None` for this case |

The FastAPI service built earlier isn't wasted effort or the wrong choice —
it's correctly scoped to the ~5% of requests that are genuinely interactive,
while the batch job (not yet built) will handle the ~95% of scoring volume
that has no human waiting on it at all.
