"""
train_pipeline.py

Repeatable offline training pipeline for the telco churn model.

    python train_pipeline.py

STAGES (each is its own function, called in order by main()):
  1. load_data          -- read the master training table produced by
                            ingest_pipeline.py
  2. split_data         -- stratified train / val / test split
  3. build_preprocessor -- ColumnTransformer (impute + scale numeric,
                            impute + one-hot categorical). This exact fitted
                            object is what gets serialized inside each saved
                            model pipeline, so serving reuses the identical
                            transform -- no separate re-implementation of
                            encoding/scaling logic on the serving side.
  4. train_models       -- fit a baseline (Logistic Regression) and a
                            candidate (Random Forest) model
  5. evaluate_model      -- compute metrics on a given split
  6. decide_promotion   -- guardrail rule comparing candidate vs baseline
  7. save_artifacts      -- write models/ and artifacts/eval/

Uses only the features/target present in data/training_data.csv, which was
built by ingest_pipeline.py using the shared feature_lib.py module.
"""

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/training_data.csv"
MODELS_DIR = "models"
EVAL_DIR = "artifacts/eval"
RANDOM_STATE = 42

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
# NOTE: raw `Contract` and `PaymentMethod` are deliberately excluded here --
# they are superseded by the engineered ContractRiskScore (ordinal) and
# IsAutoPay (binary), avoiding redundant/duplicated signal in the model.

TARGET = "Churn_flag"

# Promotion guardrail: candidate must clear an absolute bar AND not
# meaningfully regress vs. the baseline.
MIN_AUC = 0.80
MAX_AUC_REGRESSION = 0.01


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TARGET] = (df["Churn"] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. Split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """70 / 15 / 15 stratified train / val / test split."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[TARGET], random_state=RANDOM_STATE
    )
    return train_df, val_df, test_df


def xy(df: pd.DataFrame):
    x = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return x, y


# ---------------------------------------------------------------------------
# 3. Preprocessor
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


# ---------------------------------------------------------------------------
# 4. Train
# ---------------------------------------------------------------------------
def train_models(train_df: pd.DataFrame):
    x_train, y_train = xy(train_df)

    baseline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    ])

    candidate = Pipeline([
        ("preprocess", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20,
            class_weight="balanced_subsample", random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    baseline.fit(x_train, y_train)
    candidate.fit(x_train, y_train)
    return {"baseline": baseline, "candidate": candidate}


# ---------------------------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------------------------
def evaluate_model(model, df: pd.DataFrame) -> dict:
    x, y_true = xy(df)
    y_prob = model.predict_proba(x)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "n_rows": int(len(df)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),  # [[tn, fp], [fn, tp]]
    }


# ---------------------------------------------------------------------------
# 6. Promotion decision
# ---------------------------------------------------------------------------
def decide_promotion(baseline_val: dict, candidate_val: dict) -> dict:
    candidate_auc = candidate_val["roc_auc"]
    baseline_auc = baseline_val["roc_auc"]
    delta = candidate_auc - baseline_auc

    meets_min_bar = candidate_auc >= MIN_AUC
    not_worse_than_baseline = delta >= -MAX_AUC_REGRESSION

    promote = meets_min_bar and not_worse_than_baseline

    reasons = []
    reasons.append(
        f"Candidate val AUC {candidate_auc:.4f} {'>=' if meets_min_bar else '<'} "
        f"minimum bar {MIN_AUC}"
    )
    reasons.append(
        f"Candidate vs baseline delta {delta:+.4f} "
        f"{'within' if not_worse_than_baseline else 'exceeds'} "
        f"allowed regression of {MAX_AUC_REGRESSION}"
    )

    return {
        "promote_candidate": bool(promote),
        "candidate_val_auc": candidate_auc,
        "baseline_val_auc": baseline_auc,
        "auc_delta": delta,
        "rule": f"promote if candidate_auc >= {MIN_AUC} AND delta >= -{MAX_AUC_REGRESSION}",
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 7. Save artifacts
# ---------------------------------------------------------------------------
def plot_curves(models: dict, test_df: pd.DataFrame, out_path: str):
    import matplotlib.pyplot as plt

    x_test, y_test = xy(test_df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for name, model in models.items():
        y_prob = model.predict_proba(x_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_prob):.3f})")
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, y_prob):.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_title("ROC Curve (test set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].set_title("Precision-Recall Curve (test set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def write_markdown_report(report: dict, path: str):
    b_val, c_val = report["baseline"]["val"], report["candidate"]["val"]
    b_test, c_test = report["baseline"]["test"], report["candidate"]["test"]
    decision = report["promotion_decision"]

    lines = [
        f"# Churn Model Evaluation Report",
        f"",
        f"Generated: {report['generated_at']}",
        f"",
        f"## Data split",
        f"- Train: {report['split_sizes']['train']} rows",
        f"- Validation: {report['split_sizes']['val']} rows",
        f"- Test: {report['split_sizes']['test']} rows",
        f"",
        f"## Validation metrics (used for promotion decision)",
        f"",
        f"| Metric | Baseline (LogReg) | Candidate (RandForest) |",
        f"|---|---|---|",
        f"| ROC AUC | {b_val['roc_auc']:.4f} | {c_val['roc_auc']:.4f} |",
        f"| PR AUC | {b_val['pr_auc']:.4f} | {c_val['pr_auc']:.4f} |",
        f"| Accuracy | {b_val['accuracy']:.4f} | {c_val['accuracy']:.4f} |",
        f"| Precision | {b_val['precision']:.4f} | {c_val['precision']:.4f} |",
        f"| Recall | {b_val['recall']:.4f} | {c_val['recall']:.4f} |",
        f"| F1 | {b_val['f1']:.4f} | {c_val['f1']:.4f} |",
        f"| Log Loss | {b_val['log_loss']:.4f} | {c_val['log_loss']:.4f} |",
        f"",
        f"## Held-out test metrics (reported, not used for the decision)",
        f"",
        f"| Metric | Baseline (LogReg) | Candidate (RandForest) |",
        f"|---|---|---|",
        f"| ROC AUC | {b_test['roc_auc']:.4f} | {c_test['roc_auc']:.4f} |",
        f"| PR AUC | {b_test['pr_auc']:.4f} | {c_test['pr_auc']:.4f} |",
        f"| Accuracy | {b_test['accuracy']:.4f} | {c_test['accuracy']:.4f} |",
        f"| Precision | {b_test['precision']:.4f} | {c_test['precision']:.4f} |",
        f"| Recall | {b_test['recall']:.4f} | {c_test['recall']:.4f} |",
        f"| F1 | {b_test['f1']:.4f} | {c_test['f1']:.4f} |",
        f"",
        f"## Promotion decision",
        f"",
        f"**Rule:** `{decision['rule']}`",
        f"",
        f"- Candidate validation AUC: {decision['candidate_val_auc']:.4f}",
        f"- Baseline validation AUC: {decision['baseline_val_auc']:.4f}",
        f"- Delta: {decision['auc_delta']:+.4f}",
        f"",
        *[f"- {r}" for r in decision["reasons"]],
        f"",
        f"**Decision: {'PROMOTE candidate to production' if decision['promote_candidate'] else 'DO NOT promote candidate -- keep baseline'}**",
        f"",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def save_artifacts(models: dict, report: dict):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    joblib.dump(models["baseline"], os.path.join(MODELS_DIR, "baseline_model.joblib"))
    joblib.dump(models["candidate"], os.path.join(MODELS_DIR, "candidate_model.joblib"))

    # whichever model wins promotion is also saved under a stable
    # "production_model.joblib" name for the serving layer to load
    promoted_name = "candidate" if report["promotion_decision"]["promote_candidate"] else "baseline"
    joblib.dump(models[promoted_name], os.path.join(MODELS_DIR, "production_model.joblib"))
    report["promoted_model"] = promoted_name

    with open(os.path.join(EVAL_DIR, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    write_markdown_report(report, os.path.join(EVAL_DIR, "eval_report.md"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    train_df, val_df, test_df = split_data(df)
    print(f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    models = train_models(train_df)
    print("Trained baseline (Logistic Regression) and candidate (Random Forest).")

    baseline_val = evaluate_model(models["baseline"], val_df)
    candidate_val = evaluate_model(models["candidate"], val_df)
    baseline_test = evaluate_model(models["baseline"], test_df)
    candidate_test = evaluate_model(models["candidate"], test_df)

    decision = decide_promotion(baseline_val, candidate_val)

    print(f"\nValidation ROC AUC -- baseline: {baseline_val['roc_auc']:.4f}, "
          f"candidate: {candidate_val['roc_auc']:.4f}")
    print(f"Promotion decision: {decision['promote_candidate']}")
    for r in decision["reasons"]:
        print(f"  - {r}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "baseline": {"val": baseline_val, "test": baseline_test},
        "candidate": {"val": candidate_val, "test": candidate_test},
        "promotion_decision": decision,
    }

    save_artifacts(models, report)
    plot_curves(models, test_df, os.path.join(EVAL_DIR, "roc_pr_curves.png"))

    print(f"\nArtifacts saved:")
    print(f"  {MODELS_DIR}/baseline_model.joblib")
    print(f"  {MODELS_DIR}/candidate_model.joblib")
    print(f"  {MODELS_DIR}/production_model.joblib  (-> {report['promoted_model']})")
    print(f"  {EVAL_DIR}/eval_report.json")
    print(f"  {EVAL_DIR}/eval_report.md")
    print(f"  {EVAL_DIR}/roc_pr_curves.png")


if __name__ == "__main__":
    main()
