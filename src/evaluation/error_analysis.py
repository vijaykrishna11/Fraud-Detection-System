"""
Error analysis and root-cause grouping.

An aggregate metric tells you how much the model is wrong. It does not tell
you *what kind* of wrong, and only the second one suggests a fix. Three
failure modes need different responses:

  * a fraud pattern the features cannot express   -> build a feature
  * a pattern with too few labelled examples      -> rebalance or relabel
  * a pattern with no signal in principle         -> accept and stop tuning

Confusing the third for the first is the usual way effort gets wasted. This
module exists to tell them apart, and it is deliberately blunt about the
third: the generator injects a share of fraud with no learnable signature, and
the correct engineering conclusion about those rows is to leave them alone.

False positives get equal weight here. In payments they are the expensive
half of the confusion matrix -- a declined legitimate transaction is visible
to a customer in a way that a missed fraud is not -- and they are also where
the model's most misleading features show up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.behavioral import FEATURE_COLUMNS


def classify_errors(
    df: pd.DataFrame, scores: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Attach score, alert decision and error class to each row."""
    out = df.copy()
    out["score"] = scores
    out["alerted"] = (scores >= threshold).astype(int)
    conditions = [
        (out["is_fraud"] == 1) & (out["alerted"] == 1),
        (out["is_fraud"] == 1) & (out["alerted"] == 0),
        (out["is_fraud"] == 0) & (out["alerted"] == 1),
    ]
    out["error_class"] = np.select(
        conditions, ["true_positive", "false_negative", "false_positive"],
        default="true_negative",
    )
    return out


def error_breakdown(errors: pd.DataFrame, by: str) -> pd.DataFrame:
    """Confusion counts and recall within each level of a grouping column."""
    pivot = (
        errors.pivot_table(
            index=by, columns="error_class", values="transaction_id",
            aggfunc="count", fill_value=0, observed=True,
        )
        .reindex(columns=["true_positive", "false_negative", "false_positive",
                          "true_negative"], fill_value=0)
    )
    pivot["fraud_total"] = pivot["true_positive"] + pivot["false_negative"]
    pivot["recall"] = (
        pivot["true_positive"] / pivot["fraud_total"].replace(0, np.nan)
    ).round(4)
    return pivot.sort_values("fraud_total", ascending=False)


def missed_fraud_profile(errors: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Compare feature values on missed fraud against caught fraud.

    A feature whose value on false negatives looks like the legitimate
    population is the feature that failed to fire. Reading this table is how
    you decide which signal is missing, rather than guessing.
    """
    caught = errors[errors["error_class"] == "true_positive"]
    missed = errors[errors["error_class"] == "false_negative"]
    legit = errors[errors["error_class"].isin(["true_negative", "false_positive"])]
    if missed.empty or caught.empty:
        return pd.DataFrame()

    rows = []
    for f in FEATURE_COLUMNS:
        m, c, l = (
            float(missed[f].median()),
            float(caught[f].median()),
            float(legit[f].median()),
        )
        spread = abs(c - l)
        # How far the missed rows sit along the legit -> caught axis. Near 0
        # means the feature did not distinguish them at all.
        position = (m - l) / spread if spread > 1e-9 else 0.0
        rows.append(
            {
                "feature": f,
                "median_legit": round(l, 4),
                "median_missed_fraud": round(m, 4),
                "median_caught_fraud": round(c, 4),
                "signal_recovered": round(float(position), 3),
            }
        )
    out = pd.DataFrame(rows)
    return out.reindex(
        out["signal_recovered"].abs().sort_values().index
    ).head(top_n).reset_index(drop=True)


def false_positive_drivers(errors: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Which feature values are over-represented among false positives.

    Expressed as a standardised difference against true negatives, so the
    comparison is between rows the model alerted on wrongly and rows it
    correctly left alone.
    """
    fp = errors[errors["error_class"] == "false_positive"]
    tn = errors[errors["error_class"] == "true_negative"]
    if fp.empty or tn.empty:
        return pd.DataFrame()

    rows = []
    for f in FEATURE_COLUMNS:
        a, b = fp[f].astype(float), tn[f].astype(float)
        pooled = np.sqrt((a.var() + b.var()) / 2)
        if pooled < 1e-9:
            continue
        rows.append(
            {
                "feature": f,
                "mean_false_positive": round(float(a.mean()), 4),
                "mean_true_negative": round(float(b.mean()), 4),
                "standardised_diff": round(float((a.mean() - b.mean()) / pooled), 3),
            }
        )
    out = pd.DataFrame(rows)
    return out.reindex(
        out["standardised_diff"].abs().sort_values(ascending=False).index
    ).head(top_n).reset_index(drop=True)


def root_cause_summary(errors: pd.DataFrame) -> list[dict]:
    """Turn the breakdown into stated conclusions per fraud pattern.

    The judgement rule is explicit rather than implied:

      recall >= 0.80                     -> working
      recall in [0.40, 0.80)             -> partial; look for a missing feature
      recall <  0.40, pattern has signal -> under-served; worth engineering
      recall ~  0,    pattern is noise   -> irreducible; stop

    The last case is distinguished by construction, not inferred: the
    generator labels unpatterned fraud, so the dataset knows which rows carry
    no signature. On a real dataset this line is a hypothesis and has to be
    argued, not asserted.
    """
    if "fraud_pattern" not in errors.columns:
        return []

    table = error_breakdown(errors[errors["is_fraud"] == 1], "fraud_pattern")
    findings = []
    for pattern, row in table.iterrows():
        recall = row["recall"]
        if pd.isna(recall):
            continue
        if pattern == "unpatterned":
            verdict = "irreducible"
            action = (
                "Injected with no learnable signature. Low recall here is the "
                "designed floor, not a defect. Chasing it would mean fitting noise."
            )
        elif recall >= 0.80:
            verdict = "working"
            action = "Features express this pattern. No action."
        elif recall >= 0.40:
            verdict = "partial"
            action = (
                "Caught about half. Check missed_fraud_profile for the feature "
                "that failed to fire before adding model capacity."
            )
        else:
            verdict = "under-served"
            action = (
                "Mostly missed despite having a signature. This is a feature "
                "gap, not a tuning problem."
            )
        findings.append(
            {
                "pattern": str(pattern),
                "fraud_count": int(row["fraud_total"]),
                "recall": float(recall),
                "verdict": verdict,
                "action": action,
            }
        )
    return findings
