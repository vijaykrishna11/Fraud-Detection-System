"""
Real-time serving tests.

Training/serving skew is the failure that offline metrics cannot see: the
model is evaluated on features from ``build_features`` but scored in
production on features from the online ``FeatureState``. If the two disagree,
the reported PR-AUC describes a model nobody is running.

``test_online_features_match_batch`` replays a ledger through the online
state one transaction at a time and asserts it reproduces the batch features
exactly. It caught two skews when first written: device-less transactions
were flagged as a "new device" in batch but not online, and the batch
z-score exploded on cards whose prior amounts were all identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_transactions  # noqa: E402
from src.features.behavioral import FEATURE_COLUMNS, build_features  # noqa: E402
from src.serving.api import FeatureState, create_app  # noqa: E402


def _as_request(row: dict) -> dict:
    out = dict(row)
    out["device_id"] = None if pd.isna(out.get("device_id")) else out["device_id"]
    out["state"] = None if pd.isna(out.get("state")) else out["state"]
    out["timestamp"] = pd.Timestamp(out["timestamp"]).to_pydatetime()
    return out


@pytest.fixture(scope="module")
def ledger() -> pd.DataFrame:
    return load_transactions("synthetic", n_cards=300, n_days=30, seed=7)


def test_online_features_match_batch(ledger: pd.DataFrame):
    batch = build_features(ledger)[FEATURE_COLUMNS].astype(float)
    state = FeatureState()
    online = np.vstack([state.build(_as_request(r)) for r in ledger.to_dict("records")])
    online = pd.DataFrame(online, columns=FEATURE_COLUMNS, index=batch.index)

    mismatched = {
        c: int((~np.isclose(online[c], batch[c], rtol=1e-6, atol=1e-6)).sum())
        for c in FEATURE_COLUMNS
    }
    mismatched = {c: n for c, n in mismatched.items() if n}
    assert not mismatched, f"online/batch skew in {mismatched}"


def test_missing_device_is_not_new(ledger: pd.DataFrame):
    feats = build_features(ledger)
    no_device = feats["device_id"].isna()
    assert no_device.any()
    assert feats.loc[no_device, "is_new_device_for_card"].sum() == 0


class _ConstantModel:
    backend = "test"

    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, X):
        return np.full(len(X), self.value)


def _client(model, threshold=0.5):
    fastapi = pytest.importorskip("fastapi")  # noqa: F841
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    return TestClient(create_app(model=model, threshold=threshold))


TXN = {
    "transaction_id": "t1", "card_id": "C1", "merchant_id": "M1",
    "merchant_category": "grocery", "amount": 42.0, "country": "US",
    "state": "TX", "channel": "online", "device_id": "D1",
    "timestamp": "2025-03-01T12:00:00Z",
}


def test_health_reports_missing_model():
    client = _client(model=None)
    assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
    assert client.post("/score", json=TXN).status_code == 503


@pytest.mark.parametrize("score,decision", [(0.9, "review"), (0.35, "step_up_auth"), (0.1, "approve")])
def test_score_decisions(score, decision):
    body = _client(_ConstantModel(score)).post("/score", json=TXN).json()
    assert body["decision"] == decision
    assert body["model_backend"] == "test"
    assert body["reason_codes"]


def test_service_state_updates_between_requests():
    client = _client(_ConstantModel(0.1))
    client.post("/score", json=TXN)
    second = client.post("/score", json={**TXN, "transaction_id": "t2", "device_id": "D2"}).json()
    assert "unrecognised device" in second["reason_codes"]


def test_rejects_non_positive_amount():
    assert _client(_ConstantModel(0.1)).post("/score", json={**TXN, "amount": 0}).status_code == 422
