"""
Behavioural feature engineering.

The single most important property of this module
------------------------------------------------
Every feature for a transaction at time *t* is computed from transactions
strictly *before* t. Nothing uses the current row's own value, and nothing
uses the future.

This is not a stylistic preference. Fraud features are overwhelmingly
entity-aggregates ("how much has this card spent today"), and the natural
pandas idioms for them -- ``groupby().transform('mean')``,
``groupby().rolling()`` with the default ``closed='right'`` -- all include the
current row. On a fraud dataset that leak is catastrophic and quiet: a burst
of 15 card-testing transactions makes every member of the burst look anomalous
*because the other 14 are in its own window*, and offline PR-AUC jumps while
production performance does not move at all.

The guards used here:

  * time-window aggregates use ``closed='left'``, which excludes the current
    observation
  * cumulative statistics are built from ``cumsum() - current_value`` and
    ``cumcount()``, so the current row is arithmetically removed
  * "first seen" flags are computed with a forward single pass that updates
    its state *after* emitting each row

``tests/test_no_leakage.py`` asserts these properties directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A prior-amount std below this fraction of the prior mean is treated as zero.
# Shared by the batch, Spark and online paths so all three agree.
ZSCORE_REL_TOL = 1e-6

# Windows used for velocity features, as pandas offset strings.
VELOCITY_WINDOWS = {"1h": "1h", "24h": "24h", "7d": "7D"}

# Numeric features consumed by the models. Kept explicit rather than
# "everything that is not the label", so a new column cannot silently become
# a predictor.
FEATURE_COLUMNS = [
    # amount, in context
    "amount",
    "amount_log",
    "amount_zscore_card",
    "amount_ratio_card_median",
    "amount_ratio_merchant_median",
    # velocity
    "card_txn_count_1h",
    "card_txn_count_24h",
    "card_txn_count_7d",
    "card_amount_sum_1h",
    "card_amount_sum_24h",
    "card_amount_sum_7d",
    "seconds_since_last_card_txn",
    "card_txn_count_prior",
    # novelty / behavioural change
    "is_new_merchant_for_card",
    "is_new_category_for_card",
    "is_new_device_for_card",
    "is_new_country_for_card",
    "country_changed_from_last",
    "state_changed_from_last",
    "distinct_merchants_card_24h",
    "distinct_categories_card_24h",
    # merchant-side
    "merchant_txn_count_24h",
    "merchant_distinct_cards_24h",
    "merchant_txn_count_prior",
    # temporal
    "hour",
    "is_night",
    "day_of_week",
    "is_weekend",
    "tenure_days",
    # channel / geography, encoded
    "is_online",
    "is_atm",
    "is_foreign",
]


# ----------------------------------------------------------------------
# Window aggregates
# ----------------------------------------------------------------------
def _window_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Per-card and per-merchant rolling counts and sums."""
    out = pd.DataFrame(index=df.index)

    work = df[["timestamp", "card_id", "merchant_id", "amount"]].copy()
    work["_pos"] = np.arange(len(work))

    # --- card-level --------------------------------------------------
    by_card = work.sort_values(["card_id", "timestamp"], kind="mergesort")
    idx_card = by_card["_pos"].to_numpy()
    g = by_card.set_index("timestamp").groupby("card_id", observed=True)["amount"]

    for name, win in VELOCITY_WINDOWS.items():
        cnt = g.rolling(win, closed="left").count().to_numpy()
        tot = g.rolling(win, closed="left").sum().to_numpy()
        col_c = np.empty(len(df)); col_c[idx_card] = np.nan_to_num(cnt, nan=0.0)
        col_s = np.empty(len(df)); col_s[idx_card] = np.nan_to_num(tot, nan=0.0)
        out[f"card_txn_count_{name}"] = col_c
        out[f"card_amount_sum_{name}"] = col_s

    # --- merchant-level ----------------------------------------------
    by_m = work.sort_values(["merchant_id", "timestamp"], kind="mergesort")
    idx_m = by_m["_pos"].to_numpy()
    gm = by_m.set_index("timestamp").groupby("merchant_id", observed=True)["amount"]
    mcnt = gm.rolling("24h", closed="left").count().to_numpy()
    col = np.empty(len(df)); col[idx_m] = np.nan_to_num(mcnt, nan=0.0)
    out["merchant_txn_count_24h"] = col

    return out


# ----------------------------------------------------------------------
# Cumulative (expanding) statistics
# ----------------------------------------------------------------------
def _expanding_card_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-card mean/std/median of prior amounts, current row excluded.

    Built from cumulative sums minus the current value, which is exact and
    far cheaper than an expanding apply.
    """
    out = pd.DataFrame(index=df.index)
    g = df.groupby("card_id", observed=True)["amount"]

    n_prior = g.cumcount().astype(float)
    sum_prior = g.cumsum() - df["amount"]
    sumsq_prior = (df["amount"] ** 2).groupby(df["card_id"], observed=True).cumsum() \
        - df["amount"] ** 2

    mean_prior = np.where(n_prior > 0, sum_prior / n_prior.replace(0, np.nan), np.nan)
    var_prior = np.where(
        n_prior > 1,
        (sumsq_prior - n_prior * (mean_prior ** 2)) / (n_prior - 1).replace(0, np.nan),
        np.nan,
    )
    std_prior = np.sqrt(np.clip(var_prior, 0, None))
    # The running-sums variance suffers catastrophic cancellation when a
    # card's prior amounts are all identical: the true std is 0, but float
    # error leaves a residue of ~1e-7 that a fixed 1e-9 cut-off lets through,
    # turning one ordinary amount into a z-score in the tens of millions.
    # Treat any std below a relative tolerance of the mean as zero.
    std_prior = np.where(
        std_prior > ZSCORE_REL_TOL * np.maximum(np.abs(np.nan_to_num(mean_prior)), 1.0),
        std_prior, 0.0,
    )

    # A card with no history gets 0, not a silently-imputed population value:
    # "unknown" and "typical" are different states and the model should be
    # able to tell them apart via card_txn_count_prior.
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (df["amount"].to_numpy() - mean_prior) / np.where(
            std_prior > 1e-9, std_prior, np.nan
        )
    out["amount_zscore_card"] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    out["amount_ratio_card_median"] = np.nan_to_num(
        df["amount"].to_numpy() / np.where(mean_prior > 1e-9, mean_prior, np.nan),
        nan=1.0, posinf=1.0, neginf=1.0,
    )
    out["card_txn_count_prior"] = n_prior.to_numpy()
    return out


def _expanding_merchant_stats(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df.groupby("merchant_id", observed=True)["amount"]
    n_prior = g.cumcount().astype(float)
    sum_prior = g.cumsum() - df["amount"]
    mean_prior = np.where(n_prior > 0, sum_prior / n_prior.replace(0, np.nan), np.nan)
    out["amount_ratio_merchant_median"] = np.nan_to_num(
        df["amount"].to_numpy() / np.where(mean_prior > 1e-9, mean_prior, np.nan),
        nan=1.0, posinf=1.0, neginf=1.0,
    )
    out["merchant_txn_count_prior"] = n_prior.to_numpy()
    return out


# ----------------------------------------------------------------------
# First-seen flags and windowed distinct counts
# ----------------------------------------------------------------------
def _novelty_and_distinct(df: pd.DataFrame) -> pd.DataFrame:
    """Single forward pass computing novelty flags and 24h distinct counts.

    State is read to emit the row, then updated -- so a value appearing for
    the first time is flagged as new, and is not new on its next appearance.
    """
    n = len(df)
    card = df["card_id"].to_numpy()
    merch = df["merchant_id"].to_numpy()
    cat = df["merchant_category"].to_numpy()
    dev = df["device_id"].to_numpy()
    ctry = df["country"].to_numpy()
    state = df["state"].to_numpy()
    ts = df["timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64)

    new_merchant = np.zeros(n, dtype=np.int8)
    new_category = np.zeros(n, dtype=np.int8)
    new_device = np.zeros(n, dtype=np.int8)
    new_country = np.zeros(n, dtype=np.int8)
    country_changed = np.zeros(n, dtype=np.int8)
    state_changed = np.zeros(n, dtype=np.int8)
    secs_since = np.full(n, -1.0)
    distinct_merch_24h = np.zeros(n, dtype=np.int32)
    distinct_cat_24h = np.zeros(n, dtype=np.int32)

    seen_merchant: dict = {}
    seen_category: dict = {}
    seen_device: dict = {}
    seen_country: dict = {}
    last_txn: dict = {}
    last_country: dict = {}
    last_state: dict = {}
    # card -> list of (timestamp, merchant, category) within the trailing window
    history: dict = {}

    WINDOW = 86_400

    for i in range(n):
        c = card[i]
        t = ts[i]

        sm = seen_merchant.setdefault(c, set())
        sc = seen_category.setdefault(c, set())
        sd = seen_device.setdefault(c, set())
        sy = seen_country.setdefault(c, set())

        new_merchant[i] = 0 if merch[i] in sm else 1
        new_category[i] = 0 if cat[i] in sc else 1
        # A transaction with no device (a card-present swipe, an ATM) is not
        # a "new device". The ledger stores a missing device as NaN, not None,
        # so test with pd.isna -- an `is None` check lets NaN through and
        # flags the first device-less transaction on every card as new.
        has_device = not pd.isna(dev[i])
        new_device[i] = 1 if (has_device and dev[i] not in sd) else 0
        new_country[i] = 0 if ctry[i] in sy else 1

        if c in last_country:
            country_changed[i] = int(last_country[c] != ctry[i])
            state_changed[i] = int(last_state[c] != state[i])
        if c in last_txn:
            secs_since[i] = float(t - last_txn[c])

        # Trailing-window distinct counts, prior rows only.
        h = history.setdefault(c, [])
        cut = t - WINDOW
        while h and h[0][0] < cut:
            h.pop(0)
        if h:
            distinct_merch_24h[i] = len({r[1] for r in h})
            distinct_cat_24h[i] = len({r[2] for r in h})

        # --- update state only after emitting ---
        sm.add(merch[i]); sc.add(cat[i]); sy.add(ctry[i])
        if has_device:
            sd.add(dev[i])
        last_txn[c] = t
        last_country[c] = ctry[i]
        last_state[c] = state[i]
        h.append((t, merch[i], cat[i]))

    return pd.DataFrame(
        {
            "is_new_merchant_for_card": new_merchant,
            "is_new_category_for_card": new_category,
            "is_new_device_for_card": new_device,
            "is_new_country_for_card": new_country,
            "country_changed_from_last": country_changed,
            "state_changed_from_last": state_changed,
            "seconds_since_last_card_txn": secs_since,
            "distinct_merchants_card_24h": distinct_merch_24h,
            "distinct_categories_card_24h": distinct_cat_24h,
        },
        index=df.index,
    )


def _merchant_distinct_cards(df: pd.DataFrame) -> pd.Series:
    """Distinct cards seen at a merchant in the trailing 24h, prior rows only.

    A spike here is the clearest card-independent signal of a compromised
    merchant, which is the one fraud pattern card-level features miss.
    """
    order = np.argsort(df["merchant_id"].to_numpy(), kind="stable")
    merch = df["merchant_id"].to_numpy()[order]
    card = df["card_id"].to_numpy()[order]
    ts = df["timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64)[order]

    out = np.zeros(len(df), dtype=np.int32)
    start = 0
    WINDOW = 86_400
    for end in range(1, len(df) + 1):
        if end == len(df) or merch[end] != merch[start]:
            seg = slice(start, end)
            seg_ts, seg_card = ts[seg], card[seg]
            left = 0
            for k in range(end - start):
                while seg_ts[left] < seg_ts[k] - WINDOW:
                    left += 1
                out[start + k] = len(set(seg_card[left:k])) if k > left else 0
            start = end
    result = np.empty(len(df), dtype=np.int32)
    result[order] = out
    return pd.Series(result, index=df.index)


# ----------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the ledger with all model features attached.

    Input must be sorted by timestamp ascending.
    """
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("build_features requires a timestamp-sorted ledger")

    out = df.copy()
    out["amount_log"] = np.log1p(out["amount"])

    out = pd.concat(
        [
            out,
            _window_aggregates(out),
            _expanding_card_stats(out),
            _expanding_merchant_stats(out),
            _novelty_and_distinct(out),
        ],
        axis=1,
    )
    out["merchant_distinct_cards_24h"] = _merchant_distinct_cards(df)

    ts = out["timestamp"].dt
    out["hour"] = ts.hour
    out["day_of_week"] = ts.dayofweek
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 23)).astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)

    out["is_online"] = (out["channel"] == "online").astype(np.int8)
    out["is_atm"] = (out["channel"] == "atm").astype(np.int8)
    out["is_foreign"] = (out["country"] != "US").astype(np.int8)
    out["tenure_days"] = out["tenure_days"].fillna(0).astype(float)

    missing = [c for c in FEATURE_COLUMNS if c not in out.columns]
    if missing:
        raise RuntimeError(f"feature build produced no {missing}")
    return out


def feature_matrix(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Just the model-input columns, in a fixed order.

    With ``columns`` given (the IEEE-CIS path), the behavioural columns are
    prepared as usual and any extra columns are passed through as float32
    with their missing values intact, for the GBDT to route.
    """
    base = df[FEATURE_COLUMNS].astype(float).fillna(0.0)
    if columns is None or list(columns) == FEATURE_COLUMNS:
        return base
    extra = [c for c in columns if c not in FEATURE_COLUMNS]
    return pd.concat([base, df[extra].astype(np.float32)], axis=1)[list(columns)]
