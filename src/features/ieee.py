"""
IEEE-CIS feature set.

The behavioural features in ``behavioral.py`` are built for a ledger that has
real card, merchant and device identifiers. IEEE-CIS has none of those: what
it has instead is ~430 raw columns (card attributes, email domains, counting
features C1-C14, time deltas D1-D15, match flags M1-M9, Vesta's engineered
V1-V339, and browser/device identity id_01-id_38). Mapping it onto the
canonical schema alone throws almost all of that away, which is why a run on
the nine mapped columns scores far below what the data supports.

This module adds those columns back, under three rules:

1. **Explicit allow-list.** Only columns matching ``RAW_COLUMN_PATTERN`` are
   used, so an unexpected column in the file cannot silently become a
   predictor. ``TransactionDT`` is excluded: it is a clock, and a tree split
   on it learns "when", which does not carry into a later test period.

2. **Encodings are fitted on the training fold only.** Category codes and
   frequency encodings are learned from the rows before the training cut-off
   and applied unchanged to validation and test. A category first seen in
   test gets code -1 and frequency 0, exactly as it would in production.
   (Kaggle solutions usually fit frequencies on train+test combined; that
   uses the test period's distribution and is not done here.)

3. **Missing stays missing.** Raw values keep their NaNs; all three GBDT
   backends route missing values natively, and "this field is absent" is
   itself informative on this dataset (identity rows exist for ~24% of
   transactions).

Two derived features carry most of the community's lift on this data:

* ``D{n}_norm = day - D{n}``: the raw D columns are "days since X" and grow
  with calendar time; subtracting turns them into "the day X happened", which
  is stable per account. ``D1_norm`` approximates the account-open day.
* The loader builds ``card_id`` from ``card1 + addr1 + D1_norm`` (see
  ``src/data/loaders.py``), the closest thing to a real customer id here, so
  the behavioural velocity and novelty features aggregate over something more
  specific than ``card1`` alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RAW_COLUMN_PATTERN = re.compile(
    r"^(TransactionAmt|ProductCD|card[1-6]|addr[12]|dist[12]|[PR]_emaildomain"
    r"|C\d{1,2}|D\d{1,2}|M[1-9]|V\d{1,3}|id_\d{2}|DeviceType|DeviceInfo)$"
)

# Identifier-like numeric columns whose *frequency* matters as much as value.
FREQUENCY_NUMERIC = ["card1", "card2", "card3", "card5", "addr1", "addr2"]

# D columns that are "days since an event" (D9 is a time-of-day fraction).
D_NORMALISE = [f"D{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15)]

SECONDS_PER_DAY = 86_400


def raw_columns(columns, include_v: bool = True) -> list[str]:
    """The allow-listed raw IEEE-CIS columns present in ``columns``."""
    out = [c for c in columns if RAW_COLUMN_PATTERN.match(c)]
    if not include_v:
        out = [c for c in out if not re.match(r"^V\d", c)]
    return out


@dataclass
class IEEEFeatureEncoder:
    """Fit on the training fold, then transform any fold.

    ``transform`` returns only the new columns, as float32, aligned on the
    input's index; join them onto the behavioural feature frame.
    """

    include_v: bool = True
    numeric_: list[str] = field(default_factory=list)
    categorical_: list[str] = field(default_factory=list)
    codes_: dict[str, dict] = field(default_factory=dict)
    freqs_: dict[str, dict] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame) -> "IEEEFeatureEncoder":
        cols = raw_columns(train.columns, include_v=self.include_v)
        self.categorical_ = [c for c in cols if not pd.api.types.is_numeric_dtype(train[c])]
        self.numeric_ = [c for c in cols if c not in self.categorical_]

        n = len(train)
        for c in self.categorical_:
            counts = train[c].value_counts(dropna=True)
            # Most frequent category gets code 0; ties broken by value so the
            # coding is deterministic across runs.
            order = sorted(counts.index, key=lambda v: (-counts[v], str(v)))
            self.codes_[c] = {v: i for i, v in enumerate(order)}
            self.freqs_[c] = (counts / n).to_dict()
        for c in [c for c in FREQUENCY_NUMERIC if c in self.numeric_] + ["card_id"]:
            if c in train.columns:
                self.freqs_[c] = (train[c].value_counts(dropna=True) / n).to_dict()

        self.feature_names_ = list(self.transform(train.head(0)).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new: dict[str, np.ndarray] = {}
        d_norm = set(D_NORMALISE)
        day = None
        if "timestamp" in df.columns:
            # The loader's timestamp is origin + TransactionDT seconds, so whole
            # days since the origin are recoverable without the raw clock column.
            origin = pd.Timestamp("2017-12-01")
            day = ((df["timestamp"] - origin).dt.total_seconds() // SECONDS_PER_DAY).to_numpy()

        for c in self.numeric_:
            # float32 throughout: ~450 columns x 590k rows is ~1 GB at float32
            # and twice that at float64.
            values = df[c].to_numpy(dtype=np.float32)
            if c in d_norm and day is not None:
                new[f"{c}_norm"] = (day - values).astype(np.float32)
            else:
                new[c] = values
        if "TransactionAmt" in self.numeric_:
            amt = df["TransactionAmt"].to_numpy(dtype=np.float64)
            new["amt_cents"] = np.round(amt - np.floor(amt), 3)

        for c in self.categorical_:
            s = df[c]
            missing = s.isna().to_numpy()
            code = s.map(self.codes_[c]).astype(float).fillna(-1.0).to_numpy(copy=True)
            code[missing] = np.nan
            new[f"{c}_code"] = code
            freq = s.map(self.freqs_[c]).astype(float).fillna(0.0).to_numpy(copy=True)
            freq[missing] = np.nan
            new[f"{c}_freq"] = freq

        for c in [c for c in FREQUENCY_NUMERIC if c in self.numeric_] + ["card_id"]:
            if c in self.freqs_ and c in df.columns:
                new[f"{c}_freq"] = df[c].map(self.freqs_[c]).astype(float).fillna(0.0).to_numpy()

        if {"P_emaildomain", "R_emaildomain"} <= set(df.columns):
            p, r = df["P_emaildomain"], df["R_emaildomain"]
            match = (p == r).astype(float).to_numpy(copy=True)
            match[(p.isna() | r.isna()).to_numpy()] = np.nan
            new["email_domains_match"] = match

        out = pd.DataFrame(
            {k: np.asarray(v, dtype=np.float32) for k, v in new.items()}, index=df.index
        )
        if self.feature_names_:
            out = out[self.feature_names_]
        return out
