"""
Turns categorized transaction data + anomaly findings into a natural-language
digest using Claude. This is intentionally decoupled from the categorization
logic above — the LLM never sees raw uncategorized data or does the math
itself; it only narrates numbers we've already computed deterministically.
This avoids the classic failure mode of asking an LLM to "do the arithmetic"
and getting confidently wrong totals.
"""
import os
import json
import pandas as pd

MODEL = "claude-sonnet-4-6"
_client = None


def _get_client():
    """Lazy import + init so the app can start even if the SDK/key isn't set up yet."""
    global _client
    if _client is None:
        from anthropic import Anthropic
        _client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return _client


def _build_summary(df: pd.DataFrame, trend_anomalies: list[dict]) -> dict:
    expenses = df[df["amount"] > 0]
    by_category = (
        expenses.groupby("category")["amount"].sum().sort_values(ascending=False).round(2).to_dict()
    )
    point_anomalies = df[df.get("is_anomaly", False) == True][
        ["date", "description", "amount", "category"]
    ].to_dict(orient="records")

    return {
        "total_spend": round(expenses["amount"].sum(), 2),
        "spend_by_category": by_category,
        "point_anomalies": point_anomalies,
        "trend_anomalies": trend_anomalies,
        "transaction_count": len(df),
    }


def generate_insights(df: pd.DataFrame, trend_anomalies: list[dict]) -> str:
    summary = _build_summary(df, trend_anomalies)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return (
            "[No ANTHROPIC_API_KEY set — showing raw summary instead of LLM narrative]\n"
            + json.dumps(summary, indent=2, default=str)
        )

    prompt = f"""You are a personal finance assistant. Here is a user's spending
data for the period, already computed — do not recalculate any numbers,
just narrate and interpret them:

{json.dumps(summary, indent=2, default=str)}

Write a short, friendly spending digest (150-200 words) covering:
1. Total spend and top 2-3 categories driving it
2. Any anomalies worth flagging, explained in plain language
3. One concrete, specific suggestion for next month

Do not invent numbers not present in the data above."""

    response = _get_client().messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")
