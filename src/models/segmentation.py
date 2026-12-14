"""
Behavioural segmentation with K-Means.

What segmentation is for here
-----------------------------
Not prediction. Clustering cardholders by *how they spend* answers an
operational question the classifier cannot: a single global decision threshold
treats a card that transacts 40 times a week the same as one that transacts
twice a month, and those two populations have very different base rates of
looking unusual. Segments let you (a) read per-segment performance instead of
one aggregate number that hides it, and (b) set per-segment thresholds.

It also gives the anomaly layer a reference population: "unusual for this
segment" is a stronger statement than "unusual overall".

On choosing k
-------------
Silhouette score and inertia are both reported. Neither is an oracle --
silhouette rewards spherical, equally-sized clusters, which spending data is
not, and inertia falls monotonically with k by construction. They are used to
narrow the range; the final choice also has to produce segments that are big
enough to set a threshold on and that describe something a human recognises.
That last criterion is judgement, and it is stated rather than hidden.

Profiles are built from the *training window only*, then applied forward --
same reason as the anomaly models.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Card-level descriptors. Deliberately about *behaviour*, not about any single
# transaction, so a card keeps a stable segment over time.
PROFILE_FEATURES = [
    "txn_count",
    "amount_median",
    "amount_iqr",
    "txns_per_active_day",
    "online_share",
    "night_share",
    "distinct_categories",
    "distinct_merchants",
    "mean_inter_arrival_hours",
]


def build_card_profiles(features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a transaction frame into one row per card."""
    g = features.groupby("card_id", observed=True)

    profiles = pd.DataFrame(
        {
            "txn_count": g.size(),
            "amount_median": g["amount"].median(),
            "amount_iqr": g["amount"].quantile(0.75) - g["amount"].quantile(0.25),
            "online_share": g["is_online"].mean(),
            "night_share": g["is_night"].mean(),
            "distinct_categories": g["merchant_category"].nunique(),
            "distinct_merchants": g["merchant_id"].nunique(),
        }
    )

    span_days = (g["timestamp"].max() - g["timestamp"].min()).dt.total_seconds() / 86_400
    profiles["txns_per_active_day"] = profiles["txn_count"] / span_days.clip(lower=1.0)

    inter = g["seconds_since_last_card_txn"].apply(lambda s: s[s >= 0].mean())
    profiles["mean_inter_arrival_hours"] = (inter / 3600).fillna(0.0)

    return profiles[PROFILE_FEATURES].fillna(0.0)


class BehavioralSegmenter:
    """K-Means over log-scaled, standardised card profiles."""

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        self.profile_columns = list(PROFILE_FEATURES)

    def _prepare(self, profiles: pd.DataFrame, fit: bool) -> np.ndarray:
        X = profiles[self.profile_columns].astype(float).copy()
        # Counts and amounts are heavy-tailed; K-Means minimises squared
        # Euclidean distance, so without a log the top 1% of spenders define
        # their own cluster and everyone else lands in one undifferentiated
        # blob.
        for c in ["txn_count", "amount_median", "amount_iqr",
                  "distinct_merchants", "mean_inter_arrival_hours"]:
            X[c] = np.log1p(X[c].clip(lower=0))
        return self.scaler.fit_transform(X) if fit else self.scaler.transform(X)

    def fit(self, profiles: pd.DataFrame) -> "BehavioralSegmenter":
        X = self._prepare(profiles, fit=True)
        self.model.fit(X)
        return self

    def predict(self, profiles: pd.DataFrame) -> pd.Series:
        X = self._prepare(profiles, fit=False)
        return pd.Series(self.model.predict(X), index=profiles.index, name="segment")

    def describe(self, profiles: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
        """Readable per-segment summary, in original units."""
        d = profiles.copy()
        d["segment"] = labels
        summary = d.groupby("segment").agg(
            cards=("txn_count", "size"),
            median_txns=("txn_count", "median"),
            median_amount=("amount_median", "median"),
            txns_per_day=("txns_per_active_day", "median"),
            online_share=("online_share", "median"),
            night_share=("night_share", "median"),
            distinct_merchants=("distinct_merchants", "median"),
        )
        return summary.round(3)


def choose_k(profiles: pd.DataFrame, k_range=range(2, 9), sample: int = 5000,
             random_state: int = 42) -> pd.DataFrame:
    """Report inertia and silhouette across k.

    Silhouette is computed on a subsample because it is O(n^2) in memory.
    """
    rng = np.random.default_rng(random_state)
    rows = []
    for k in k_range:
        seg = BehavioralSegmenter(n_clusters=k, random_state=random_state).fit(profiles)
        X = seg._prepare(profiles, fit=False)
        labels = seg.model.predict(X)
        if len(X) > sample:
            idx = rng.choice(len(X), sample, replace=False)
            sil = silhouette_score(X[idx], labels[idx])
        else:
            sil = silhouette_score(X, labels)
        rows.append({"k": k, "inertia": float(seg.model.inertia_),
                     "silhouette": round(float(sil), 4)})
    return pd.DataFrame(rows)
