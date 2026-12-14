"""
Leakage tests.

The central test is ``test_features_are_truncation_invariant``. Every other
check here is a special case of it.

The property: if a feature for row *i* is built only from rows before *i*,
then deleting every row after *i* must not change it. Any dependence on the
future -- a transform over the whole frame, a window that includes the current
row, a statistic fitted on all the data -- breaks this immediately.

This is worth more than inspecting the code, because leakage in pandas tends
to come from a default argument rather than from a visibly wrong line, and a
reviewer reading `groupby().transform('mean')` has to remember what it does
rather than being told.

Run with:  pytest tests/ -v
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
from src.models.supervised import temporal_split  # noqa: E402


@pytest.fixture(scope="module")
def ledger() -> pd.DataFrame:
    return load_transactions("synthetic", n_cards=300, n_days=30, seed=7)


@pytest.fixture(scope="module")
def features(ledger: pd.DataFrame) -> pd.DataFrame:
    return build_features(ledger)


# ----------------------------------------------------------------------
def test_features_are_truncation_invariant(ledger: pd.DataFrame):
    """Features must not change when future rows are deleted.

    Checked at several cut points so a leak confined to one region of the
    frame cannot slip through.
    """
    full = build_features(ledger)

    for frac in (0.35, 0.60, 0.85):
        cut = int(len(ledger) * frac)
        truncated = build_features(ledger.iloc[:cut].copy())

        for col in FEATURE_COLUMNS:
            a = full[col].iloc[:cut].to_numpy(dtype=float)
            b = truncated[col].to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True):
                bad = int(np.flatnonzero(~np.isclose(a, b, rtol=1e-9, atol=1e-9))[0])
                pytest.fail(
                    f"{col!r} depends on future rows: at cut={frac:.0%} row {bad} "
                    f"is {a[bad]!r} with full data but {b[bad]!r} when later rows "
                    f"are removed. A window or transform is including the future."
                )


def test_first_transaction_has_no_history(features: pd.DataFrame):
    """A card's first transaction must have empty prior aggregates."""
    first = features.groupby("card_id", observed=True).head(1)

    assert (first["card_txn_count_prior"] == 0).all()
    assert (first["card_txn_count_1h"] == 0).all()
    assert (first["card_txn_count_24h"] == 0).all()
    assert (first["card_amount_sum_24h"] == 0).all()
    assert (first["distinct_merchants_card_24h"] == 0).all()
    # No previous transaction to measure a gap from.
    assert (first["seconds_since_last_card_txn"] == -1).all()
    # Nothing has been seen before, so everything is new.
    assert (first["is_new_merchant_for_card"] == 1).all()
    assert (first["is_new_category_for_card"] == 1).all()
    # And there is no previous row to have changed from.
    assert (first["country_changed_from_last"] == 0).all()
    assert (first["state_changed_from_last"] == 0).all()


def test_zscore_excludes_own_value(features: pd.DataFrame):
    """The amount z-score must not contain the amount it standardises.

    If the current row were inside its own mean and standard deviation, a card
    with two transactions would give exactly +/-0.707 every time -- the
    signature of self-inclusion.
    """
    second = features.groupby("card_id", observed=True).nth(1)
    if len(second):
        # With one prior observation the standard deviation is undefined, so
        # the convention in this codebase is 0.
        assert (second["amount_zscore_card"] == 0).all()


def test_novelty_flags_fire_once(features: pd.DataFrame):
    """A (card, merchant) pair is new on its first appearance and not after."""
    sample = features["card_id"].drop_duplicates().head(40)
    subset = features[features["card_id"].isin(sample)]

    flags = subset.groupby(["card_id", "merchant_id"], observed=True)[
        "is_new_merchant_for_card"
    ]
    # Exactly one "new" per pair.
    assert (flags.sum() == 1).all()
    # And it is the first occurrence, not a later one.
    assert (flags.first() == 1).all()


def test_window_counts_match_a_direct_recount(features: pd.DataFrame):
    """Recompute the 24h count by brute force on a sample of rows."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(features), 200, replace=False)

    ts = features["timestamp"].to_numpy()
    card = features["card_id"].to_numpy()

    for i in idx:
        window_start = ts[i] - np.timedelta64(24, "h")
        # Strictly earlier rows for the same card inside the window.
        expected = int(
            ((card == card[i]) & (ts >= window_start) & (ts < ts[i])).sum()
        )
        actual = int(features["card_txn_count_24h"].iloc[i])
        assert actual == expected, (
            f"row {i}: 24h count is {actual}, direct recount gives {expected}"
        )


def test_fraud_pattern_is_not_a_feature():
    """The analysis-only label must never reach the model."""
    assert "fraud_pattern" not in FEATURE_COLUMNS
    assert "is_fraud" not in FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        assert "fraud" not in col.lower(), f"{col!r} looks label-derived"


# ----------------------------------------------------------------------
def test_temporal_split_does_not_overlap(features: pd.DataFrame):
    """Folds must be disjoint, ordered in time, and cover every row."""
    split = temporal_split(features)
    train, val, test = split.train, split.val, split.test

    assert not (train & val).any()
    assert not (val & test).any()
    assert not (train & test).any()
    assert (train | val | test).all()

    ts = features["timestamp"]
    assert ts[train].max() <= ts[val].min()
    assert ts[val].max() <= ts[test].min()


def test_every_fold_contains_fraud(features: pd.DataFrame):
    """A fold with no positives makes its metrics undefined.

    This caught a real defect: fraud injected with a delay after its source
    transaction extended past the end of the generated window, leaving a tail
    of pure fraud and a test fold that scored a meaningless PR-AUC of 1.0.
    """
    split = temporal_split(features)
    for name, mask in [("train", split.train), ("val", split.val), ("test", split.test)]:
        fold = features.loc[mask]
        assert len(fold) > 0, f"{name} fold is empty"
        rate = fold["is_fraud"].mean()
        assert 0 < rate < 0.5, (
            f"{name} fold fraud rate is {rate:.3f}; expected a small positive "
            "share. A rate of 0 or 1 means the window boundaries are wrong."
        )


def test_fraud_rate_is_stable_across_the_window(ledger: pd.DataFrame):
    """No systematic drift in the base rate from generation artefacts."""
    weekly = ledger.groupby(ledger["timestamp"].dt.to_period("W"))["is_fraud"].mean()
    # Ignore partial weeks at either end.
    interior = weekly.iloc[1:-1]
    assert interior.max() / max(interior.min(), 1e-9) < 3.0, (
        f"weekly fraud rate varies more than 3x across the window:\n{weekly}"
    )
