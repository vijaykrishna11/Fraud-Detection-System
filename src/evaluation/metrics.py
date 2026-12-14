"""
Ranking and detection metrics.

Why PR-AUC and not ROC-AUC
--------------------------
At a 1.4% base rate, ROC-AUC is dominated by the 98.6% of rows that are
negative. Moving a thousand true negatives around barely changes the false
positive rate, so ROC-AUC stays high and comfortable even when precision at a
usable alert volume is poor. PR-AUC conditions on the positive class and
therefore moves when the thing you care about moves.

ROC-AUC is still reported, because it is comparable across datasets with
different base rates and because reviewers expect it. It just is not the
number any decision is made on.

Why precision/recall are always reported *at a volume*
------------------------------------------------------
A fraud team can review a fixed number of alerts per day. "Precision 0.62" is
meaningless without saying at what alert rate, and a model that is better at
the top 0.1% can be worse at the top 2%. Every operating point here is
expressed as "review the top k% of traffic", which is the quantity an
operations manager actually controls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Threshold-free summary of how well the score ranks fraud."""
    y_true = np.asarray(y_true).astype(int)
    out = {
        "n": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
        "base_rate_pct": round(float(y_true.mean() * 100), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
    }
    # ROC-AUC is undefined when a fold contains a single class.
    out["roc_auc"] = (
        round(float(roc_auc_score(y_true, scores)), 4)
        if 0 < y_true.sum() < len(y_true)
        else None
    )
    # Lift against a random reviewer: how many times the base rate you catch
    # in the top decile. The number a business stakeholder understands fastest.
    out["lift_top_decile"] = round(float(_lift_at(y_true, scores, 0.10)), 3)
    out["lift_top_1pct"] = round(float(_lift_at(y_true, scores, 0.01)), 3)
    return out


def _lift_at(y_true: np.ndarray, scores: np.ndarray, frac: float) -> float:
    k = max(1, int(np.ceil(len(scores) * frac)))
    top = np.argsort(-scores, kind="stable")[:k]
    base = y_true.mean()
    return float(y_true[top].mean() / base) if base > 0 else float("nan")


def operating_points(
    y_true: np.ndarray,
    scores: np.ndarray,
    review_rates: tuple[float, ...] = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10),
) -> pd.DataFrame:
    """Precision, recall and alert counts at fixed review volumes."""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-scores, kind="stable")
    y_sorted = y_true[order]
    total_fraud = int(y_true.sum())

    rows = []
    for rate in review_rates:
        k = max(1, int(np.ceil(len(scores) * rate)))
        caught = int(y_sorted[:k].sum())
        rows.append(
            {
                "review_rate_pct": round(rate * 100, 3),
                "alerts": k,
                "threshold": float(np.sort(scores)[::-1][k - 1]),
                "true_positives": caught,
                "false_positives": k - caught,
                "precision": round(caught / k, 4),
                "recall": round(caught / total_fraud, 4) if total_fraud else None,
                # How many alerts an analyst clears per fraud found. The
                # number that determines whether a queue is workable.
                "alerts_per_catch": round(k / caught, 2) if caught else None,
            }
        )
    return pd.DataFrame(rows)


def recall_by_group(
    df: pd.DataFrame, scores: np.ndarray, group: str, review_rate: float = 0.01
) -> pd.DataFrame:
    """Recall within each group at a fixed global review volume.

    Aggregate recall hides which *kinds* of fraud a model misses. Splitting it
    by attack pattern is what turns a metric into a finding.
    """
    work = df.copy()
    work["_score"] = scores
    k = max(1, int(np.ceil(len(work) * review_rate)))
    threshold = np.sort(scores)[::-1][k - 1]
    work["_alerted"] = work["_score"] >= threshold

    fraud = work[work["is_fraud"] == 1]
    out = fraud.groupby(group, observed=True).agg(
        fraud_count=("_alerted", "size"),
        caught=("_alerted", "sum"),
    )
    out["recall"] = (out["caught"] / out["fraud_count"]).round(4)
    out["median_score_pctile"] = (
        fraud.groupby(group, observed=True)["_score"]
        .median()
        .map(lambda v: round(float((scores < v).mean()), 4))
    )
    return out.sort_values("recall")


def amount_weighted_recall(
    y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray, review_rate: float = 0.01
) -> dict:
    """Recall weighted by transaction value.

    Catching 60% of fraud *by count* while missing the largest cases is a
    different outcome from catching 60% by value, and only the second one
    shows up in a loss report. Both are reported because optimising for value
    alone pushes a model toward ignoring high-volume low-value attacks such as
    card testing, which are the early warning for everything else.
    """
    y_true = np.asarray(y_true).astype(int)
    k = max(1, int(np.ceil(len(scores) * review_rate)))
    threshold = np.sort(scores)[::-1][k - 1]
    alerted = scores >= threshold

    fraud_value = float(amounts[y_true == 1].sum())
    caught_value = float(amounts[(y_true == 1) & alerted].sum())
    return {
        "review_rate_pct": round(review_rate * 100, 3),
        "fraud_value": round(fraud_value, 2),
        "fraud_value_caught": round(caught_value, 2),
        "value_recall": round(caught_value / fraud_value, 4) if fraud_value else None,
        "count_recall": round(
            float(((y_true == 1) & alerted).sum() / max(y_true.sum(), 1)), 4
        ),
    }
