"""
Batch scoring job.

Real-time scoring decides whether to approve a transaction. Batch scoring
does the things real-time cannot:

  * re-score recent history when a new model ships, so the alert queue
    reflects the current model rather than a mix of model versions
  * score with features that need a longer lookback than the authorisation
    latency budget allows
  * produce the daily analyst work queue, ranked and capped at review capacity

The queue cap is the operationally important part. Ranking by score and
cutting at capacity is better than applying a fixed probability threshold,
because capacity is the fixed quantity and the score distribution moves.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.behavioral import build_features, feature_matrix

logger = logging.getLogger(__name__)


def score_batch(model, ledger: pd.DataFrame, calibrator=None, encoder=None) -> pd.DataFrame:
    """Score a ledger and return per-transaction scores.

    ``encoder`` is the fitted ``IEEEFeatureEncoder`` for models trained on
    IEEE-CIS raw columns; leave it out for the behavioural-only model.
    """
    base = ledger
    if encoder is not None:
        from ..data.loaders import CANONICAL_COLUMNS

        base = ledger[CANONICAL_COLUMNS]
    features = build_features(base)
    if encoder is not None:
        features = pd.concat([features, encoder.transform(ledger)], axis=1)
    X = feature_matrix(features, getattr(model, "feature_names", None))
    raw = model.predict_proba(X)

    out = features[["transaction_id", "timestamp", "card_id", "merchant_id", "amount"]].copy()
    out["score"] = raw
    if calibrator is not None:
        out["probability"] = calibrator.transform(raw)
    if "is_fraud" in features.columns:
        out["is_fraud"] = features["is_fraud"].to_numpy()
    return out


def build_review_queue(
    scored: pd.DataFrame, daily_capacity: int, date_column: str = "timestamp"
) -> pd.DataFrame:
    """Rank alerts per day and cap at review capacity.

    Capacity is applied per day rather than across the whole batch, so one
    busy day cannot consume the entire period's review budget.
    """
    work = scored.copy()
    work["review_date"] = work[date_column].dt.date
    work["rank_in_day"] = (
        work.groupby("review_date")["score"].rank(method="first", ascending=False)
    )
    queue = work[work["rank_in_day"] <= daily_capacity].copy()
    return queue.sort_values(["review_date", "score"], ascending=[True, False])


def queue_summary(queue: pd.DataFrame, scored: pd.DataFrame) -> dict:
    """What the queue would have caught, when labels are available."""
    summary = {
        "days": int(queue["review_date"].nunique()),
        "alerts": int(len(queue)),
        "alerts_per_day": round(float(len(queue) / max(queue["review_date"].nunique(), 1)), 1),
        "scored_rows": int(len(scored)),
        "alert_rate_pct": round(float(len(queue) / max(len(scored), 1) * 100), 4),
    }
    if "is_fraud" in queue.columns:
        caught = int(queue["is_fraud"].sum())
        total = int(scored["is_fraud"].sum())
        summary |= {
            "fraud_caught": caught,
            "fraud_total": total,
            "recall": round(caught / total, 4) if total else None,
            "precision": round(caught / max(len(queue), 1), 4),
            "value_caught": round(float(queue.loc[queue["is_fraud"] == 1, "amount"].sum()), 2),
            "value_total": round(float(scored.loc[scored["is_fraud"] == 1, "amount"].sum()), 2),
        }
    return summary


def write_queue(queue: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(path, index=False)
    logger.info("wrote %d alerts to %s", len(queue), path)
    return path
