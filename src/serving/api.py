"""
Real-time scoring service.

The hard part of real-time fraud scoring is not the model call
---------------------------------------------------------------
Running a GBDT on 32 features takes well under a millisecond. The difficulty
is that most of those 32 features are *stateful*: "transactions on this card
in the last hour" cannot be computed from the incoming request. It requires
the card's recent history, at authorisation time, inside a latency budget that
is typically 50-100ms end to end.

That is a feature-store problem, and it is where training/serving skew comes
from. If the batch pipeline computes a 24-hour window with pandas and the
service computes it from a Redis sorted set, the two will disagree at the
edges -- inclusive vs exclusive bounds, timezone handling, late-arriving
records -- and the model silently sees different inputs in production than it
saw in training.

``FeatureState`` below is an in-process stand-in for that store, written so
the skew question is visible rather than hidden. It reuses the same
definitions as the batch path and is explicit about the two places they can
still diverge. In a real deployment this is Redis, DynamoDB or an actual
feature store, and the right engineering answer is to compute the features
*once* in a shared library that both paths call -- which is what
``src/features/behavioral.py`` is structured to allow.

Run with:
    uvicorn src.serving.api:app --reload
"""

from __future__ import annotations

import os
import pickle
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ..features.behavioral import FEATURE_COLUMNS, ZSCORE_REL_TOL


# ----------------------------------------------------------------------
# Online feature state
# ----------------------------------------------------------------------
@dataclass
class CardState:
    """Rolling per-card state needed to build features at authorisation."""

    events: deque = field(default_factory=lambda: deque(maxlen=512))  # (ts, amount, merchant, category)
    merchants: set = field(default_factory=set)
    categories: set = field(default_factory=set)
    devices: set = field(default_factory=set)
    countries: set = field(default_factory=set)
    last_country: str | None = None
    last_state: str | None = None
    last_ts: float | None = None
    amount_sum: float = 0.0
    amount_sumsq: float = 0.0
    count: int = 0


class FeatureState:
    """In-process stand-in for a production feature store.

    Known divergences from the batch pipeline, stated rather than discovered
    in production:

    1. ``events`` is capped at 512 per card. The batch path has unbounded
       history, so the 7-day window can differ for an extremely active card.
       Sized so the cap is unreachable for ordinary traffic; a real store
       would use a TTL instead.
    2. Out-of-order arrivals are appended, not inserted. The batch path sorts.
       A late authorisation therefore produces a slightly different window
       here. Reconciling this needs event-time processing, not wall-clock.

    Merchant lifetime count and mean are kept as running totals rather than
    read off the bounded event deque. An earlier version derived them from a
    4,096-event deque, which would silently cap ``merchant_txn_count_prior``
    for busy merchants. ``tests/test_serving.py`` replays a ledger through
    this class and asserts it reproduces the batch features exactly.
    Naive timestamps are read as UTC, matching the batch path.
    """

    def __init__(self):
        self.cards: dict[str, CardState] = defaultdict(CardState)
        self.merchant_events: dict[str, deque] = defaultdict(lambda: deque(maxlen=4096))
        self.merchant_count: dict[str, int] = defaultdict(int)
        self.merchant_amount_sum: dict[str, float] = defaultdict(float)

    def build(self, txn: dict[str, Any]) -> np.ndarray:
        """Build the feature vector for an incoming transaction.

        Reads state before updating it, matching the batch path's rule that a
        transaction never contributes to its own features.
        """
        when = txn["timestamp"]
        if isinstance(when, datetime) and when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
            txn = {**txn, "timestamp": when}
        ts = when.timestamp() if isinstance(when, datetime) else float(when)
        card = self.cards[txn["card_id"]]
        amount = float(txn["amount"])

        def window_stats(window: float) -> tuple[int, float]:
            cut = ts - window
            cnt, total = 0, 0.0
            for e_ts, e_amt, _, _ in reversed(card.events):
                if e_ts < cut:
                    break
                cnt += 1
                total += e_amt
            return cnt, total

        c1h, s1h = window_stats(3_600)
        c24h, s24h = window_stats(86_400)
        c7d, s7d = window_stats(7 * 86_400)

        mean_prior = card.amount_sum / card.count if card.count else np.nan
        if card.count > 1:
            var = (card.amount_sumsq - card.count * mean_prior**2) / (card.count - 1)
            std_prior = float(np.sqrt(max(var, 0.0)))
        else:
            std_prior = 0.0
        tol = ZSCORE_REL_TOL * max(abs(mean_prior) if card.count else 0.0, 1.0)
        z = (amount - mean_prior) / std_prior if std_prior > tol else 0.0

        cut24 = ts - 86_400
        recent = [e for e in card.events if e[0] >= cut24]
        m_events = self.merchant_events[txn["merchant_id"]]
        m_recent = [e for e in m_events if e[0] >= cut24]
        m_count = self.merchant_count[txn["merchant_id"]]
        m_mean = self.merchant_amount_sum[txn["merchant_id"]] / m_count if m_count else 0.0

        values = {
            "amount": amount,
            "amount_log": float(np.log1p(amount)),
            "amount_zscore_card": float(np.nan_to_num(z)),
            "amount_ratio_card_median": float(
                amount / mean_prior if mean_prior and mean_prior > 1e-9 else 1.0
            ),
            "amount_ratio_merchant_median": float(
                amount / m_mean if m_mean > 1e-9 else 1.0
            ),
            "card_txn_count_1h": c1h,
            "card_txn_count_24h": c24h,
            "card_txn_count_7d": c7d,
            "card_amount_sum_1h": s1h,
            "card_amount_sum_24h": s24h,
            "card_amount_sum_7d": s7d,
            "seconds_since_last_card_txn": (
                ts - card.last_ts if card.last_ts is not None else -1.0
            ),
            "card_txn_count_prior": card.count,
            "is_new_merchant_for_card": int(txn["merchant_id"] not in card.merchants),
            "is_new_category_for_card": int(txn["merchant_category"] not in card.categories),
            "is_new_device_for_card": int(
                bool(txn.get("device_id")) and txn["device_id"] not in card.devices
            ),
            "is_new_country_for_card": int(txn["country"] not in card.countries),
            "country_changed_from_last": int(
                card.last_country is not None and card.last_country != txn["country"]
            ),
            "state_changed_from_last": int(
                card.last_state is not None and card.last_state != txn.get("state")
            ),
            "distinct_merchants_card_24h": len({e[2] for e in recent}),
            "distinct_categories_card_24h": len({e[3] for e in recent}),
            "merchant_txn_count_24h": len(m_recent),
            "merchant_distinct_cards_24h": len({e[2] for e in m_recent}),
            "merchant_txn_count_prior": m_count,
            "hour": txn["timestamp"].hour if isinstance(txn["timestamp"], datetime) else 12,
            "is_night": 0,
            "day_of_week": txn["timestamp"].weekday() if isinstance(txn["timestamp"], datetime) else 0,
            "is_weekend": 0,
            "tenure_days": float(txn.get("tenure_days") or 0.0),
            "is_online": int(txn.get("channel") == "online"),
            "is_atm": int(txn.get("channel") == "atm"),
            "is_foreign": int(txn["country"] != "US"),
        }
        values["is_night"] = int(values["hour"] < 6 or values["hour"] >= 23)
        values["is_weekend"] = int(values["day_of_week"] >= 5)

        vector = np.array([values[c] for c in FEATURE_COLUMNS], dtype=float)
        self._update(txn, ts, amount)
        return vector

    def _update(self, txn: dict[str, Any], ts: float, amount: float) -> None:
        card = self.cards[txn["card_id"]]
        card.events.append((ts, amount, txn["merchant_id"], txn["merchant_category"]))
        card.merchants.add(txn["merchant_id"])
        card.categories.add(txn["merchant_category"])
        card.countries.add(txn["country"])
        if txn.get("device_id"):
            card.devices.add(txn["device_id"])
        card.last_country = txn["country"]
        card.last_state = txn.get("state")
        card.last_ts = ts
        card.amount_sum += amount
        card.amount_sumsq += amount * amount
        card.count += 1
        self.merchant_events[txn["merchant_id"]].append((ts, amount, txn["card_id"]))
        self.merchant_count[txn["merchant_id"]] += 1
        self.merchant_amount_sum[txn["merchant_id"]] += amount


# ----------------------------------------------------------------------
# HTTP layer
# ----------------------------------------------------------------------
# Request and response schemas live at module level. With
# ``from __future__ import annotations`` every annotation is a string, and
# FastAPI resolves an endpoint's parameter types against the *module*
# namespace -- so classes defined inside ``create_app`` cannot be found, the
# request body is read as a query parameter, and every valid POST is rejected
# with 422. The test suite's /score tests are what caught it.
try:
    from pydantic import BaseModel, Field

    class Transaction(BaseModel):
        transaction_id: str
        card_id: str
        merchant_id: str
        merchant_category: str
        amount: float = Field(gt=0)
        country: str = "US"
        state: str | None = None
        channel: str = "online"
        device_id: str | None = None
        tenure_days: float | None = None
        timestamp: datetime | None = None

    class Decision(BaseModel):
        transaction_id: str
        score: float
        calibrated_probability: float | None
        decision: str
        threshold: float
        reason_codes: list[str]
        latency_ms: float
        model_backend: str | None
except ImportError:  # pragma: no cover - serving layer is optional
    Transaction = Decision = None


def create_app(model=None, calibrator=None, threshold: float = 0.5):
    """Build the FastAPI app. Imported lazily so the package works without it."""
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "FastAPI and pydantic are required for the serving layer: "
            "pip install fastapi uvicorn pydantic"
        ) from exc

    app = FastAPI(title="Fraud Decision Service", version="1.0.0")
    state = FeatureState()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": model is not None}

    @app.post("/score", response_model=Decision)
    def score(txn: Transaction) -> Decision:
        if model is None:
            raise HTTPException(503, "no model loaded")
        t0 = time.perf_counter()

        payload = txn.model_dump()
        payload["timestamp"] = txn.timestamp or datetime.now(timezone.utc)
        vector = state.build(payload)

        import pandas as pd

        frame = pd.DataFrame([vector], columns=FEATURE_COLUMNS)
        raw = float(model.predict_proba(frame)[0])
        prob = float(calibrator.transform(np.array([raw]))[0]) if calibrator else None

        decisive = prob if prob is not None else raw
        if decisive >= threshold:
            decision = "review"
        elif decisive >= threshold * 0.6:
            decision = "step_up_auth"
        else:
            decision = "approve"

        # Reason codes come from the feature vector, not from the model, so a
        # decline can always be explained even if the explainer is unavailable.
        reasons = []
        named = dict(zip(FEATURE_COLUMNS, vector))
        if named["card_txn_count_1h"] >= 5:
            reasons.append("high transaction velocity in the last hour")
        if abs(named["amount_zscore_card"]) > 3:
            reasons.append("amount unusual for this card")
        if named["is_new_device_for_card"]:
            reasons.append("unrecognised device")
        if named["country_changed_from_last"]:
            reasons.append("country changed since last transaction")
        if named["merchant_distinct_cards_24h"] > 100:
            reasons.append("elevated activity at this merchant")
        if not reasons:
            reasons.append("no individual signal dominant")

        return Decision(
            transaction_id=txn.transaction_id,
            score=round(raw, 6),
            calibrated_probability=round(prob, 6) if prob is not None else None,
            decision=decision,
            threshold=threshold,
            reason_codes=reasons,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            model_backend=getattr(model, "backend", None),
        )

    return app


def load_artifact(path: str | os.PathLike | None = None) -> dict | None:
    """Load the model bundle written by ``pipelines/run_training.py``.

    Returns ``None`` when no bundle exists, so the service still starts (and
    reports ``model_loaded: false`` on ``/health``) before a model is trained.
    Only load a bundle you produced yourself: pickle executes code on load.
    """
    path = path or os.environ.get(
        "FRAUD_MODEL_PATH",
        os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "model.pkl"),
    )
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        bundle = pickle.load(fh)
    # The online store computes the 32 behavioural features only. A model
    # trained on IEEE-CIS raw columns needs inputs this service never sees.
    if list(bundle.get("features", FEATURE_COLUMNS)) != list(FEATURE_COLUMNS):
        raise ValueError(
            f"{path} was trained on {len(bundle['features'])} features "
            f"(source={bundle.get('source', '?')}); this service serves the "
            f"{len(FEATURE_COLUMNS)} behavioural features. Train with "
            "--source synthetic for the API."
        )
    return bundle


def _app_from_artifact():
    bundle = load_artifact()
    if bundle is None:
        return create_app()
    return create_app(
        model=bundle["model"],
        calibrator=bundle.get("calibrator"),
        threshold=float(bundle.get("threshold", 0.5)),
    )


app = _app_from_artifact()
