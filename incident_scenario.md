# Incident Scenario: Upstream Payment Method Schema Change

## The failure

The billing team migrates to a new payment processor. As part of the
migration, the `PaymentMethod` field in the source system changes:
`"Electronic check"` is renamed to `"Digital check (ACH)"`, and a brand new
value, `"Wallet (Apple Pay/Google Pay)"`, starts appearing for new signups.
Nobody tells the ML team — from the billing team's side, this is just an
internal rename plus a normal new-payment-option launch, not something that
looks like it should involve a model.

This is exactly the kind of failure that's dangerous because **nothing
crashes**. `ingest_pipeline.py`'s schema check only validates that expected
*columns* exist (`REQUIRED_COLUMNS`), not that categorical *values* are the
ones seen in training. `feature_lib.is_autopay()` does a substring check
(`"automatic" in payment_method.lower()`) which still works fine on the new
values coincidentally. Downstream, `OneHotEncoder(handle_unknown="ignore")`
in the model pipeline silently encodes any unseen category as all-zeros —
no error, no warning, just quietly wrong.

The practical effect: every customer using the new payment values gets
scored using a `PaymentMethod` signal that's effectively blank, when in
reality `IsAutoPay`-style behavior may have shifted (e.g. wallet payments
are typically auto-pay-like and low-churn, similar to the old "automatic"
categories) — so the model's risk estimates for a growing slice of the
customer base quietly drift away from reality, and nobody notices until it
shows up in outcomes.

## How the monitoring stack would catch it (timeline)

**T+0 (same batch cycle the new values first appear):**
`drift_check.py` runs after `ingest_pipeline.py` as part of the batch
cycle. `check_categorical_drift()` compares the recent batch's
`PaymentMethod` values against the training-time baseline and immediately
flags:
```
[NEW CATEGORY] 'PaymentMethod': unseen value(s) ['Digital check (ACH)', 'Wallet (Apple Pay/Google Pay)'] not present during training
```
This lands in `artifacts/eval/drift_report.json` with `n_warnings ≥ 1`,
surfaces on the *Data/feature dashboard*, and posts to Slack `#ml-alerts`
per the monitoring plan — same-day visibility, not a page, but a human
looks at it that day.

**T+0 to T+ a few days:**
As the new payment values become a larger share of traffic, the *old*
`"Electronic check"` category's proportion drops sharply.
`check_categorical_drift()`'s category-proportion-shift check
(`CATEGORY_PROPORTION_SHIFT_WARN`) fires too, once the share moves by more
than 15 points — a second, independent confirmation that something
structural changed, not just a one-off anomaly.

**T+ (once `retrain_trigger.py` runs on this cycle's drift report):**
`n_warnings` from this batch clears `DRIFT_WARNING_COUNT_THRESHOLD = 2`
(new-category warning + proportion-shift warning), so **Signal 3 fires**:
`retrain_recommended: true`, with the specific warnings included in the
reason string — the on-call ML engineer doesn't have to go dig, the
recommendation comes with its own evidence attached.

**T+ weeks (label lag catches up):**
Once enough time passes for actual churn outcomes to be known for
customers scored during the affected window, the *Model/business
dashboard*'s rolling AUC (Signal 2 in `retrain_trigger.py`) would likely
also start degrading for that customer segment — a slower, independent
confirmation arriving after the fact. In a well-functioning system, this
should never be the *first* signal to catch the problem — by design, drift
detection (T+0) should already have triggered a response weeks before
performance decay would even be measurable.

## What I'd actually do

1. **Immediate (T+0, same day as the alert):** Don't panic-rollback yet —
   the model hasn't necessarily gotten *worse* yet, just riskier. Check the
   *Infra dashboard* and error rate first (unrelated, should be unaffected,
   this is a silent-degradation case, not a crash). Then check what fraction
   of live traffic is hitting the new categories via the drift report's
   proportion numbers — if it's still a small trickle, there's a little room
   to fix this properly rather than react in a hurry.

2. **Short-term mitigation (pipeline fix, within days):** Patch
   `feature_lib.py`'s `is_autopay()` and any hardcoded category lists (there
   aren't any in the current design beyond `CONTRACT_RISK_MAP`, which is
   unaffected here — but `PaymentMethod` itself isn't in the model's
   categorical feature list directly, only via `IsAutoPay`, which limits the
   blast radius). Add an explicit mapping for the new payment values so
   `IsAutoPay` reflects them correctly rather than relying on a substring
   match that happens to still work. This is a same-day code fix, not a
   retrain.

3. **Decide: rollback, retrain, or hold:**
   - **Rollback** would mean reverting `production_model.joblib` to the
     previously saved `baseline_model.joblib` (or a prior promoted version,
     if versions were kept) — appropriate if the *Model/business dashboard*
     already shows measurable precision/recall degradation by this point.
     In this scenario, since the fix is a pipeline patch rather than a
     modeling problem, rollback isn't really the right tool — the model
     itself didn't get worse, its input got corrupted.
   - **Retrain** (which is what `retrain_trigger.py` actually recommended)
     is the right call here, and *after* the pipeline fix, not before —
     retraining on data where `IsAutoPay` is still wrong for the new
     categories would just bake the same blind spot into the new model.
     So the sequence is: fix `feature_lib.py` first, re-run
     `ingest_pipeline.py` to backfill corrected features for the affected
     window if feasible, *then* retrain via `train_pipeline.py`, and only
     promote the new candidate if it clears the existing guardrail
     (AUC ≥ 0.80, not worse than baseline by more than 0.01).
   - **Hold** (do nothing beyond the pipeline fix) would be reasonable if
     the new payment values are still a tiny fraction of traffic and the
     drift/performance dashboards show no measurable business impact —
     worth explicitly deciding this rather than reflexively retraining every
     time a warning fires.

4. **Follow-up:** Add a lightweight process fix, not just a code fix — this
   incident happened because a schema change shipped with no
   cross-team heads-up. The realistic long-term prevention isn't a smarter
   drift check (it already worked), it's getting the billing team to treat
   `PaymentMethod` and similar fields as a contract with downstream
   consumers, or at minimum, subscribing the ML team to their schema-change
   notifications.

## Why this scenario, specifically

I picked a schema change (rather than a data drop or a training bug)
because it's the failure mode where a good monitoring plan matters *most* —
a data drop causes an obvious, loud symptom (row counts crash, everyone
notices within hours). A silent categorical schema change like this one
produces **no errors, no crashes, no missing rows** — the pipeline runs
green, the API keeps returning 200s, and the only way to catch it before it
shows up in bad business outcomes weeks later is exactly the kind of
proactive schema/category check `drift_check.py` already does. This is the
realistic argument for why Signal 3 (drift) exists as an *independent*
trigger from Signal 2 (performance decay) in `retrain_trigger.py`, rather
than just waiting for the AUC to eventually tell you something's wrong.
