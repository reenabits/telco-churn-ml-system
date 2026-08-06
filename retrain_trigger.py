"""
retrain_trigger.py

Retraining trigger logic: combines three independent signals into a single
"should we retrain?" decision. Not wired to a scheduler -- this would run as
a step at the end of each batch cycle (after ingest_pipeline.py and
drift_check.py), and either no-op or kick off train_pipeline.py.

PSEUDO-CODE (the core idea, before the real implementation below):

    function should_retrain(state):
        reasons = []

        # Signal 1: scheduled refresh -- enough new data has piled up
        if state.rows_ingested_since_last_training >= ROW_COUNT_THRESHOLD
           or state.days_since_last_training >= DAYS_THRESHOLD:
            reasons.append("scheduled refresh due")

        # Signal 2: performance decay -- the model is getting worse in the wild
        if state.last_promoted_auc - state.rolling_auc_on_recent_feedback >= AUC_DROP_THRESHOLD:
            reasons.append("performance decay")

        # Signal 3: drift -- the input data has moved away from training conditions
        if state.drift_report.n_warnings >= DRIFT_WARNING_COUNT_THRESHOLD:
            reasons.append("data drift")

        return (len(reasons) > 0), reasons

The real function below follows exactly this shape, using the actual
artifacts already produced elsewhere in this project (eval_report.json,
drift_report.json, ingestion_log.csv) as its inputs.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

# --- Thresholds: three independent signals, any one of which is sufficient ---
ROW_COUNT_THRESHOLD = 2000        # Signal 1a: this many new rows since last training
DAYS_THRESHOLD = 30               # Signal 1b: OR this many days since last training
AUC_DROP_THRESHOLD = 0.03         # Signal 2: rolling AUC falls this far below last promoted AUC
DRIFT_WARNING_COUNT_THRESHOLD = 2 # Signal 3: this many drift/quality warnings in the latest check


@dataclass
class RetrainingState:
    """Everything the trigger needs to know, gathered from existing artifacts."""
    rows_ingested_since_last_training: int
    days_since_last_training: int
    last_promoted_auc: float
    rolling_auc_on_recent_feedback: Optional[float]  # None if no labeled feedback yet (label lag)
    drift_report: dict  # the JSON dict produced by drift_check.py


def should_retrain(state: RetrainingState) -> dict:
    """
    Evaluates the three signals independently. Any single signal firing is
    sufficient to recommend retraining -- these are OR'd, not AND'd, because
    each one catches a different failure mode the others can miss:
      - Signal 1 catches slow, silent staleness with no obvious symptom yet.
      - Signal 2 catches the case that actually matters most (the model is
        wrong in production) but is only observable with a label-lag delay.
      - Signal 3 catches problems *before* they show up in Signal 2's
        delayed feedback -- an early warning the other two can't give.
    """
    reasons = []

    # --- Signal 1: scheduled refresh (data volume / time-based) ---
    if state.rows_ingested_since_last_training >= ROW_COUNT_THRESHOLD:
        reasons.append(
            f"Scheduled refresh: {state.rows_ingested_since_last_training} new rows "
            f"ingested since last training (threshold: {ROW_COUNT_THRESHOLD})"
        )
    if state.days_since_last_training >= DAYS_THRESHOLD:
        reasons.append(
            f"Scheduled refresh: {state.days_since_last_training} days since last "
            f"training (threshold: {DAYS_THRESHOLD})"
        )

    # --- Signal 2: performance decay on labeled feedback ---
    if state.rolling_auc_on_recent_feedback is not None:
        auc_drop = state.last_promoted_auc - state.rolling_auc_on_recent_feedback
        if auc_drop >= AUC_DROP_THRESHOLD:
            reasons.append(
                f"Performance decay: rolling AUC {state.rolling_auc_on_recent_feedback:.4f} "
                f"is {auc_drop:.4f} below last promoted AUC "
                f"{state.last_promoted_auc:.4f} (threshold: {AUC_DROP_THRESHOLD})"
            )
    else:
        reasons.append("Note: no labeled feedback available yet (label lag) -- "
                        "Signal 2 skipped this cycle, relying on Signals 1 and 3")

    # --- Signal 3: data/feature drift ---
    n_warnings = state.drift_report.get("n_warnings", 0)
    if n_warnings >= DRIFT_WARNING_COUNT_THRESHOLD:
        reasons.append(
            f"Data drift: {n_warnings} drift/quality warning(s) in the latest "
            f"check (threshold: {DRIFT_WARNING_COUNT_THRESHOLD}) -- "
            f"{'; '.join(state.drift_report.get('warnings', [])[:2])}"
        )

    # A reason that's just the "no feedback yet" note doesn't count as a trigger
    firing_reasons = [r for r in reasons if not r.startswith("Note:")]

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "retrain_recommended": len(firing_reasons) > 0,
        "signals_fired": firing_reasons,
        "notes": [r for r in reasons if r.startswith("Note:")],
        "thresholds": {
            "row_count_threshold": ROW_COUNT_THRESHOLD,
            "days_threshold": DAYS_THRESHOLD,
            "auc_drop_threshold": AUC_DROP_THRESHOLD,
            "drift_warning_count_threshold": DRIFT_WARNING_COUNT_THRESHOLD,
        },
    }


def load_state_from_artifacts(
    rows_ingested_since_last_training: int,
    days_since_last_training: int,
    rolling_auc_on_recent_feedback: Optional[float],
    eval_report_path: str = "artifacts/eval/eval_report.json",
    drift_report_path: str = "artifacts/eval/drift_report.json",
) -> RetrainingState:
    """
    Convenience loader wiring this up to the actual files this project
    already produces -- eval_report.json (train_pipeline.py) and
    drift_report.json (drift_check.py). Volume/label-lag figures still have
    to come from outside (an ingestion counter, a labeled-feedback join) so
    they're passed in directly rather than read from a file here.
    """
    with open(eval_report_path) as f:
        eval_report = json.load(f)
    promoted = eval_report["promoted_model"]
    last_promoted_auc = eval_report[promoted]["val"]["roc_auc"]

    with open(drift_report_path) as f:
        drift_report = json.load(f)

    return RetrainingState(
        rows_ingested_since_last_training=rows_ingested_since_last_training,
        days_since_last_training=days_since_last_training,
        last_promoted_auc=last_promoted_auc,
        rolling_auc_on_recent_feedback=rolling_auc_on_recent_feedback,
        drift_report=drift_report,
    )


if __name__ == "__main__":
    # --- Demo: three scenarios exercising each signal independently ---

    print("Scenario A: everything nominal, no signal should fire\n")
    state_a = load_state_from_artifacts(
        rows_ingested_since_last_training=200,
        days_since_last_training=5,
        rolling_auc_on_recent_feedback=0.845,  # close to last_promoted_auc
        drift_report_path="artifacts/eval/drift_report_clean.json",
    )
    print(json.dumps(should_retrain(state_a), indent=2))

    print("\nScenario B: drift signal fires (using the drifted batch report)\n")
    state_b = load_state_from_artifacts(
        rows_ingested_since_last_training=200,
        days_since_last_training=5,
        rolling_auc_on_recent_feedback=0.845,
        drift_report_path="artifacts/eval/drift_report_drifted.json",
    )
    print(json.dumps(should_retrain(state_b), indent=2))

    print("\nScenario C: performance decay + scheduled refresh both fire\n")
    state_c = load_state_from_artifacts(
        rows_ingested_since_last_training=3500,
        days_since_last_training=35,
        rolling_auc_on_recent_feedback=0.79,  # well below last_promoted_auc
        drift_report_path="artifacts/eval/drift_report_clean.json",
    )
    print(json.dumps(should_retrain(state_c), indent=2))
