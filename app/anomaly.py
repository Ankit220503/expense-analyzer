"""
Anomaly detection using per-category z-scores rather than a single global
threshold — a $500 transaction is normal for "Rent" but wildly anomalous
for "Food & Dining". This is the same principle real fraud systems use:
context-aware thresholds beat one-size-fits-all rules.

Two checks:
1. Point anomaly: is this single transaction unusually large for its category?
2. Trend anomaly: did total spend in a category this month jump vs. the
   trailing average of prior months?
"""
import pandas as pd
import numpy as np

Z_SCORE_THRESHOLD = 2.5
MIN_SAMPLES_FOR_STATS = 3
MONTHLY_JUMP_THRESHOLD = 1.5  # 50% above trailing average triggers a flag


def flag_point_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have columns: category, amount (only positive/expense rows —
    filter out income/credits before calling this).
    Returns df with added columns: is_anomaly, anomaly_reason.
    """
    df = df.copy()
    df["is_anomaly"] = False
    df["anomaly_reason"] = None

    for category, group in df.groupby("category"):
        if len(group) < MIN_SAMPLES_FOR_STATS:
            continue  # not enough history to judge what's "normal" yet
        mean = group["amount"].mean()
        std = group["amount"].std()
        if std == 0 or np.isnan(std):
            continue
        z_scores = (group["amount"] - mean) / std
        anomalous_idx = group.index[z_scores.abs() > Z_SCORE_THRESHOLD]
        df.loc[anomalous_idx, "is_anomaly"] = True
        df.loc[anomalous_idx, "anomaly_reason"] = (
            f"Unusual amount for {category} (avg ~{mean:.2f}, this is {group.loc[anomalous_idx, 'amount'].round(2).to_dict()})"
        )
    return df


def flag_monthly_trend_anomalies(df: pd.DataFrame) -> list[dict]:
    """
    df must have columns: date, category, amount.
    Compares each category's most recent month spend to the trailing
    average of prior months. Returns a list of anomaly dicts (not tied to
    a single transaction row — this is a category-level signal).
    """
    df = df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    monthly = df.groupby(["category", "month"])["amount"].sum().reset_index()

    findings = []
    for category, group in monthly.groupby("category"):
        group = group.sort_values("month")
        if len(group) < 2:
            continue
        *prior, latest = group.itertuples()
        prior_avg = np.mean([p.amount for p in prior]) if prior else None
        if prior_avg and prior_avg > 0 and latest.amount > prior_avg * MONTHLY_JUMP_THRESHOLD:
            pct_increase = ((latest.amount - prior_avg) / prior_avg) * 100
            findings.append(
                {
                    "category": category,
                    "month": str(latest.month),
                    "amount": round(latest.amount, 2),
                    "prior_average": round(prior_avg, 2),
                    "percent_increase": round(pct_increase, 1),
                }
            )
    return findings
