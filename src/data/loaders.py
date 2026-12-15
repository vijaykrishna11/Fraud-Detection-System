"""
Pluggable dataset loaders.

Every loader returns a frame with the same canonical schema, so the rest of
the pipeline is dataset-agnostic:

    transaction_id, timestamp, card_id, merchant_id, merchant_category,
    amount, country, state, channel, device_id, tenure_days, home_state,
    is_fraud, fraud_pattern

``fraud_pattern`` is analysis metadata, not a feature. Real datasets do not
carry it, so loaders fill it with "unknown".

Sources
-------
synthetic : generated locally, no download required (default)
ieee      : IEEE-CIS Fraud Detection (Kaggle competition ``ieee-fraud-detection``)
ulb       : ULB credit-card fraud dataset (``creditcardfraud``, creditcard.csv)

The two real datasets need a manual download; see README.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import GeneratorConfig, generate_transactions

CANONICAL_COLUMNS = [
    "transaction_id", "timestamp", "card_id", "merchant_id", "merchant_category",
    "amount", "country", "state", "channel", "device_id", "tenure_days",
    "home_state", "is_fraud", "fraud_pattern",
]


def _load_synthetic(**kwargs) -> pd.DataFrame:
    cfg = GeneratorConfig(**{k: v for k, v in kwargs.items()
                             if k in GeneratorConfig.__dataclass_fields__})
    return generate_transactions(cfg)


def _load_ieee(data_dir: Path) -> pd.DataFrame:
    """Map IEEE-CIS onto the canonical schema.

    IEEE-CIS has no real card identifier. ``card1`` is the closest proxy and
    is what the community conventionally uses for entity-level aggregation.
    Treat per-card features built on it as approximate.
    """
    # train_transaction.csv has ~390 columns, most of them anonymised V-features
    # this pipeline does not use. Reading only the mapped columns keeps memory
    # under 1 GB instead of several.
    wanted = {"TransactionID", "TransactionDT", "TransactionAmt", "ProductCD",
              "card1", "addr1", "D1", "P_emaildomain", "isFraud"}
    tx = pd.read_csv(data_dir / "train_transaction.csv", usecols=lambda c: c in wanted)
    ident_path = data_dir / "train_identity.csv"
    if ident_path.exists():
        ident = pd.read_csv(ident_path, usecols=["TransactionID", "DeviceInfo"])
        tx = tx.merge(ident, on="TransactionID", how="left")

    # TransactionDT is seconds from an unstated reference point.
    origin = pd.Timestamp("2017-12-01")
    out = pd.DataFrame(
        {
            "transaction_id": tx["TransactionID"].astype(str),
            "timestamp": origin + pd.to_timedelta(tx["TransactionDT"], unit="s"),
            "card_id": "C" + tx["card1"].astype("Int64").astype(str),
            "merchant_id": tx.get("P_emaildomain", pd.Series(index=tx.index)).fillna("unknown"),
            "merchant_category": tx["ProductCD"].fillna("unknown"),
            "amount": tx["TransactionAmt"].astype(float),
            "country": "US",
            "state": tx.get("addr1", pd.Series(index=tx.index)).fillna(-1).astype(int).astype(str),
            "channel": "online",
            # Missing stays missing: filling it with "unknown" would make every
            # identity-less transaction share one "device" per card.
            # DeviceInfo is a device *model* string, not a device ID, so
            # is_new_device_for_card means "new device type" on this dataset.
            "device_id": tx.get("DeviceInfo", pd.Series(index=tx.index, dtype=object))
                .astype(object).where(lambda s: s.notna(), None),
            "tenure_days": tx.get("D1", pd.Series(index=tx.index)).fillna(0).astype(float),
            "home_state": tx.get("addr1", pd.Series(index=tx.index)).fillna(-1).astype(int).astype(str),
            "is_fraud": tx["isFraud"].astype(int),
            "fraud_pattern": "unknown",
        }
    )
    return out.sort_values("timestamp").reset_index(drop=True)


def _load_ulb(data_dir: Path) -> pd.DataFrame:
    """Map the ULB creditcard.csv onto the canonical schema.

    This dataset is PCA-anonymised: there is no card, merchant or geography.
    Entity-level behavioural features are therefore meaningless on it, and the
    pipeline will skip them. It is useful only as a sanity check of the
    supervised and anomaly components.
    """
    df = pd.read_csv(data_dir / "creditcard.csv")
    origin = pd.Timestamp("2013-09-01")
    out = pd.DataFrame(
        {
            "transaction_id": [f"T{i:08d}" for i in range(len(df))],
            "timestamp": origin + pd.to_timedelta(df["Time"], unit="s"),
            "card_id": "UNKNOWN",
            "merchant_id": "UNKNOWN",
            "merchant_category": "unknown",
            "amount": df["Amount"].astype(float),
            "country": "US",
            "state": "--",
            "channel": "unknown",
            "device_id": None,
            "tenure_days": np.nan,
            "home_state": "--",
            "is_fraud": df["Class"].astype(int),
            "fraud_pattern": "unknown",
        }
    )
    # Keep the PCA components; they are the only real signal available.
    for c in [c for c in df.columns if c.startswith("V")]:
        out[c] = df[c]
    return out.sort_values("timestamp").reset_index(drop=True)


def load_transactions(
    source: str = "synthetic",
    data_dir: str | Path = "data",
    **kwargs,
) -> pd.DataFrame:
    """Load a transaction ledger in the canonical schema."""
    data_dir = Path(data_dir)
    if source == "synthetic":
        df = _load_synthetic(**kwargs)
    elif source == "ieee":
        df = _load_ieee(data_dir)
    elif source == "ulb":
        df = _load_ulb(data_dir)
    else:
        raise ValueError(f"unknown source {source!r}; expected synthetic|ieee|ulb")

    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"loader for {source!r} produced no {missing}")
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("ledger must be sorted by timestamp")
    return df
