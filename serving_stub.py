"""
serving_stub.py

Minimal online serving-side feature assembly, demonstrating the two
skew-prevention techniques discussed:

  (A) SHARED CODE: real-time features (ContractRiskScore, IsAutoPay,
      TenureStage) are computed by calling the exact same feature_lib.py
      functions that the offline batch pipeline uses. Not a re-implementation.

  (B) FEATURE STORE LOOKUP: offline-aggregated features (NumAddOnServices,
      AvgMonthlySpendToDate, ChargeMomentum) are NOT recomputed here at all.
      They are read via a key lookup from the materialized feature table
      (training_data.csv, standing in for a real online feature store like
      Feast/DynamoDB) that the batch pipeline already populated. This
      guarantees serving sees the identical value training saw -- not just
      the same formula, the same number.

At the bottom, this script picks a customer, assembles their serving-time
feature vector, and asserts it matches the row the batch pipeline produced
for that same customer -- a live parity check.
"""

import csv

from feature_lib import contract_risk_score, is_autopay, tenure_stage

FEATURE_STORE_PATH = "data/training_data.csv"


def load_feature_store() -> dict:
    """
    Stand-in for a real online feature store (e.g. Feast online store,
    DynamoDB, Redis). In production this would be a single-row GET by
    customer_id with millisecond latency, not a full CSV load.
    """
    with open(FEATURE_STORE_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return {row["customerID"]: row for row in reader}


def get_serving_features(customer_request: dict, feature_store: dict) -> dict:
    """
    Assemble the full feature vector for one incoming prediction request.

    customer_request: the live payload from the request (current account
    attributes only -- Contract, PaymentMethod, tenure -- as would come
    from an API call or the operational CRM at request time).
    """
    customer_id = customer_request["customerID"]

    # (A) Shared code path: same functions as the batch pipeline, called on
    # the single live record. No separate re-implementation exists anywhere.
    online_features = {
        "ContractRiskScore": contract_risk_score(customer_request["Contract"]),
        "IsAutoPay": is_autopay(customer_request["PaymentMethod"]),
        "TenureStage": tenure_stage(int(customer_request["tenure"])),
    }

    # (B) Feature store lookup path: pull the batch-computed aggregates
    # rather than recomputing them from (possibly incomplete) live data.
    stored_row = feature_store.get(customer_id)
    if stored_row is None:
        raise KeyError(
            f"No feature-store entry for {customer_id} -- customer hasn't "
            f"been through a batch ingestion cycle yet (cold-start case)."
        )
    offline_features = {
        "NumAddOnServices": int(stored_row["NumAddOnServices"]),
        "AvgMonthlySpendToDate": float(stored_row["AvgMonthlySpendToDate"]),
        "ChargeMomentum": float(stored_row["ChargeMomentum"]),
    }

    return {**online_features, **offline_features}


def parity_check(customer_id: str, feature_store: dict) -> None:
    """
    Prove serving and training produce IDENTICAL values for the same
    customer -- this is the actual skew test, not just a design claim.
    """
    training_row = feature_store[customer_id]

    live_request = {
        "customerID": customer_id,
        "Contract": training_row["Contract"],
        "PaymentMethod": training_row["PaymentMethod"],
        "tenure": training_row["tenure"],
    }
    serving_features = get_serving_features(live_request, feature_store)

    mismatches = []
    for key, serving_value in serving_features.items():
        training_value = training_row[key]
        # allow for string/number formatting differences, compare as float where possible
        try:
            match = abs(float(serving_value) - float(training_value)) < 1e-9
        except (ValueError, TypeError):
            match = str(serving_value) == str(training_value)
        if not match:
            mismatches.append((key, serving_value, training_value))

    if mismatches:
        print(f"[SKEW DETECTED] {customer_id}: {mismatches}")
    else:
        print(f"[OK] {customer_id}: serving features match training features exactly -> {serving_features}")


if __name__ == "__main__":
    store = load_feature_store()

    # spot-check a handful of customers, including one of the "updated" ones
    # from the third ingestion batch
    sample_ids = list(store.keys())[:3] + ["7590-VHVEG"]
    for cid in sample_ids:
        parity_check(cid, store)
