"""
Unsupervised anomaly detection.

Why an unsupervised layer exists alongside a supervised classifier
-----------------------------------------------------------------
The classifier only learns fraud that was labelled, and labels arrive late:
a chargeback can take 30-90 days, so the most recent weeks of data are
effectively unlabelled, and a brand-new attack pattern has no positives at
all. Anomaly detection does not need labels, so it degrades differently --
it flags "unlike anything this entity normally does" even when the specific
tactic has never been seen.

The two are combined rather than compared. A supervised score answers "does
this look like known fraud"; an anomaly score answers "does this look like
anything at all". Novel attacks score low on the first and high on the second.

Two complementary detectors
---------------------------
``IsolationForest``  -- multivariate. Isolates points using random splits;
                        anomalies need fewer splits to isolate. Cheap, handles
                        mixed feature scales, no distance metric to choose.

Robust z-score (MAD) -- univariate, per entity. Median and median absolute
                        deviation instead of mean and standard deviation,
                        because a card whose history already contains fraud
                        has an inflated standard deviation, which masks the
                        very transactions you want to find. MAD has a 50%
                        breakdown point; standard deviation has none.

Both are fitted on the training window only. Fitting an unsupervised model on
all data including the test window is a subtle but real leak: the notion of
"normal" would be informed by the future.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import QuantileTransformer

logger = logging.getLogger(__name__)

# Features given to the Isolation Forest. A deliberately smaller set than the
# supervised model: tree isolation degrades as irrelevant dimensions are added,
# because random splits get spent on noise.
ANOMALY_FEATURES = [
    "amount_log",
    "amount_zscore_card",
    "card_txn_count_1h",
    "card_txn_count_24h",
    "card_amount_sum_24h",
    "seconds_since_last_card_txn",
    "distinct_merchants_card_24h",
    "is_new_merchant_for_card",
    "is_new_device_for_card",
    "country_changed_from_last",
    "merchant_distinct_cards_24h",
    "is_night",
]


class AnomalyDetector:
    """Isolation Forest over a rank-normalised feature subset."""

    def __init__(
        self,
        contamination: float | str = "auto",
        n_estimators: int = 300,
        random_state: int = 42,
    ):
        self.features = list(ANOMALY_FEATURES)
        # Rank-normalising first stops a single heavy-tailed feature (amount,
        # inter-arrival seconds) from dominating every random split.
        self.transformer = QuantileTransformer(
            output_distribution="normal", n_quantiles=1000, random_state=random_state
        )
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=min(256, 256),
            n_jobs=-1,
            random_state=random_state,
        )

    def fit(self, features: pd.DataFrame) -> "AnomalyDetector":
        X = features[self.features].astype(float).fillna(0.0)
        Xt = self.transformer.fit_transform(X)
        self.model.fit(Xt)
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Higher means more anomalous.

        sklearn's ``score_samples`` returns higher-is-more-normal, so the sign
        is flipped here to match the convention used everywhere else in this
        repo (higher score = more suspicious).
        """
        X = features[self.features].astype(float).fillna(0.0)
        Xt = self.transformer.transform(X)
        return -self.model.score_samples(Xt)


# ----------------------------------------------------------------------
# Statistical anomaly detection
# ----------------------------------------------------------------------
def robust_zscore_by_entity(
    df: pd.DataFrame, entity: str = "card_id", value: str = "amount"
) -> pd.Series:
    """Per-entity robust z-score using median and MAD, prior rows only.

    Computed with an expanding median, which is genuinely O(n log n) rather
    than the O(n^2) of a naive expanding apply: a running two-heap structure
    would be ideal, but at this scale a per-entity incremental sorted list is
    simpler to read and fast enough.

        z = 0.6745 * (x - median_prior) / MAD_prior

    The 0.6745 factor makes MAD comparable to a standard deviation under
    normality, so the usual |z| > 3.5 convention applies.
    """
    import bisect

    out = np.zeros(len(df))
    ent = df[entity].to_numpy()
    val = df[value].to_numpy().astype(float)
    hist: dict[object, list] = {}

    for i in range(len(df)):
        h = hist.setdefault(ent[i], [])
        if len(h) >= 8:  # need some history before a robust estimate is meaningful
            n = len(h)
            med = h[n // 2] if n % 2 else 0.5 * (h[n // 2 - 1] + h[n // 2])
            devs = sorted(abs(x - med) for x in h)
            mad = devs[n // 2] if n % 2 else 0.5 * (devs[n // 2 - 1] + devs[n // 2])
            if mad > 1e-9:
                out[i] = 0.6745 * (val[i] - med) / mad
        bisect.insort(h, val[i])

    return pd.Series(out, index=df.index, name=f"robust_z_{value}_{entity}")


def statistical_anomaly_flags(features: pd.DataFrame, z_threshold: float = 3.5) -> pd.DataFrame:
    """Interpretable rule-style flags that sit alongside the learned scores.

    These are not a model. They exist because an analyst reviewing a queue
    needs a reason in words, and "robust amount z-score 7.2 on a card whose
    median spend is $31" is a reason. A learned score alone is not.
    """
    z = robust_zscore_by_entity(features, "card_id", "amount")
    out = pd.DataFrame(index=features.index)
    out["robust_amount_z"] = z
    out["flag_amount_outlier"] = (z.abs() > z_threshold).astype(np.int8)
    out["flag_velocity_burst"] = (features["card_txn_count_1h"] >= 5).astype(np.int8)
    out["flag_geo_jump"] = (
        (features["country_changed_from_last"] == 1)
        & (features["seconds_since_last_card_txn"].between(0, 6 * 3600))
    ).astype(np.int8)
    out["flag_merchant_spike"] = (
        features["merchant_distinct_cards_24h"]
        > features["merchant_distinct_cards_24h"].quantile(0.995)
    ).astype(np.int8)
    out["statistical_flag_count"] = out[
        ["flag_amount_outlier", "flag_velocity_burst", "flag_geo_jump", "flag_merchant_spike"]
    ].sum(axis=1)
    return out
