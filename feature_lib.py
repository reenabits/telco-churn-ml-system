"""
feature_lib.py

Shared feature-computation module.

This module is the SINGLE SOURCE OF TRUTH for feature logic. It is designed
to be imported by:
  1. The offline batch ingestion pipeline (this exercise) — applied row-wise
     over a whole CSV/DataFrame.
  2. A future online serving service — applied to a single customer record
     at inference time.

Every function here is a pure function: given the same inputs, it always
returns the same output, with no hidden dependency on global state, wall-clock
time, or file I/O. That purity is what makes it safe to reuse verbatim in both
a batch job and a low-latency request path without behavior drifting apart.

OFFLINE vs ONLINE classification is documented per function.
"""

from typing import Optional


ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

CONTRACT_RISK_MAP = {"Month-to-month": 2, "One year": 1, "Two year": 0}


def clean_total_charges(total_charges_raw: str, tenure: int, monthly_charges: float) -> float:
    """
    Parse TotalCharges, which arrives as a string and is blank for brand-new
    customers (tenure == 0) who haven't been billed yet.

    OFFLINE: applied during batch ingestion over the raw CSV.
    ONLINE:  not needed online — a live customer record already has a
             numeric TotalCharges field maintained by the billing system.
    """
    try:
        value = float(str(total_charges_raw).strip())
        return value
    except (ValueError, TypeError):
        return 0.0 if tenure == 0 else monthly_charges


def num_addon_services(row: dict) -> int:
    """
    Count of subscribed value-add services (of 6 possible).

    OFFLINE: batch-computed nightly from the current service subscription
             table and materialized into the offline feature table.
    ONLINE:  same function, called on a single row fetched from the
             operational subscriptions DB at request time. Cheap enough
             to compute live rather than requiring a stored lookup.
    """
    return sum(1 for col in ADDON_SERVICE_COLUMNS if row.get(col) == "Yes")


def avg_monthly_spend_to_date(total_charges: float, tenure: int, monthly_charges: float) -> float:
    """
    Realized average monthly spend over the customer's lifetime.

    OFFLINE ONLY: this is a genuine historical aggregate (total billed /
    months active). It requires the full billing history, so it must be
    computed in the nightly batch job and written to the offline+online
    feature store tables. Serving must NOT recompute this from a partial
    or live-only view — it reads the materialized value via key lookup.
    """
    if tenure > 0:
        return total_charges / tenure
    return monthly_charges


def charge_momentum(monthly_charges: float, avg_monthly_spend: float) -> float:
    """
    Relative change of current bill vs historical average spend.
    Positive => recent price increase/upsell. Negative => discount/downgrade.

    OFFLINE ONLY (same reasoning as avg_monthly_spend_to_date): depends on
    a historical aggregate, so it is computed once per batch cycle and
    stored. Should be recomputed via an event-triggered incremental job
    immediately after any plan/price change, not just on the nightly cadence.
    """
    if avg_monthly_spend <= 0:
        return 0.0
    return (monthly_charges - avg_monthly_spend) / avg_monthly_spend


def contract_risk_score(contract: str) -> Optional[int]:
    """
    Ordinal encoding of contract commitment (0=lowest risk, 2=highest).

    ONLINE: contract type is a live account attribute — fetch directly from
    the operational CRM at request time. No batch dependency at all.
    """
    return CONTRACT_RISK_MAP.get(contract)


def is_autopay(payment_method: str) -> int:
    """
    Whether payment method is automatic (bank transfer / credit card) vs
    manual (checks).

    ONLINE: current payment method is a live operational-DB field — single
    row lookup, always fresh, no batch job needed.
    """
    return int("automatic" in str(payment_method).lower())


def tenure_stage(tenure: int) -> str:
    """
    Lifecycle bucket derived purely from tenure.

    ONLINE: tenure itself is just (today - signup_date), and this bucketing
    is a pure function of that single number — computable on the fly with
    zero aggregation and zero batch dependency.
    """
    if tenure <= 6:
        return "New"
    elif tenure <= 24:
        return "Growing"
    elif tenure <= 48:
        return "Established"
    return "Loyal"


def service_value_ratio(monthly_charges: float, num_addons: int) -> float:
    """
    Price paid per service used ("value for money" proxy).

    HYBRID: combines an offline aggregate (num_addons, from the feature
    store) with an online live value (monthly_charges). Computed at
    serving time by the model-serving layer once both inputs are in hand.
    """
    return monthly_charges / (1 + num_addons)


def compute_all_features(row: dict) -> dict:
    """
    Convenience wrapper: compute every engineered feature for one row/record.
    Used identically by the batch pipeline (looped over all rows) and by a
    future serving endpoint (called once per prediction request).
    """
    total_charges = clean_total_charges(row.get("TotalCharges"), int(row["tenure"]), float(row["MonthlyCharges"]))
    addons = num_addon_services(row)
    avg_spend = avg_monthly_spend_to_date(total_charges, int(row["tenure"]), float(row["MonthlyCharges"]))

    return {
        "TotalCharges": total_charges,
        "NumAddOnServices": addons,
        "AvgMonthlySpendToDate": avg_spend,
        "ChargeMomentum": charge_momentum(float(row["MonthlyCharges"]), avg_spend),
        "ContractRiskScore": contract_risk_score(row.get("Contract")),
        "IsAutoPay": is_autopay(row.get("PaymentMethod")),
        "TenureStage": tenure_stage(int(row["tenure"])),
        "ServiceValueRatio": service_value_ratio(float(row["MonthlyCharges"]), addons),
    }
