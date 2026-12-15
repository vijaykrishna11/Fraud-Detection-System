"""
Supervised fraud classifier.

Two decisions in here matter more than the model choice.

1. The split is *temporal*, not random
---------------------------------------
Fraud is adversarial and non-stationary: tactics change, and a compromised
merchant produces a cluster of correlated fraud inside a narrow time window.
A random split puts transactions from the same attack episode on both sides
of the boundary, so the model is scored on episodes it has partly memorised.
The resulting PR-AUC is optimistic and does not survive deployment.

Splitting on time reproduces the only situation that matters in production:
train on the past, score the future.

2. Imbalance is handled by reweighting, not resampling
------------------------------------------------------
At ~1.5% positives, SMOTE and random oversampling both fabricate or duplicate
minority rows. With entity-aggregate features that are correlated within an
attack episode, synthetic minority points land *between* real fraud rows and
make the decision boundary look cleaner than it is. Reweighting changes the
loss, not the data, and leaves calibration recoverable.

Note on probability calibration: a reweighted model is deliberately
mis-calibrated -- its scores are not posterior probabilities. That is fine
for *ranking* (PR-AUC, lift) and for threshold selection on a held-out set,
but any downstream expected-loss arithmetic needs calibration first. See
``src/evaluation/thresholds.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.behavioral import FEATURE_COLUMNS, feature_matrix

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Backend selection
# ----------------------------------------------------------------------
def _select_backend(preferred: str = "auto"):
    """Pick a gradient-boosting implementation from what is installed.

    XGBoost and LightGBM are the usual choices and are listed in
    requirements.txt. scikit-learn's HistGradientBoostingClassifier is a
    histogram-based GBDT of the same family and is always available, so the
    pipeline runs in a bare environment rather than failing at import.

    Whichever backend is used is recorded in the run metadata, so reported
    metrics are never attributed to a library that did not produce them.
    """
    order = ["xgboost", "lightgbm", "sklearn"] if preferred == "auto" else [preferred]
    for name in order:
        if name == "xgboost":
            try:
                import xgboost  # noqa: F401
                return "xgboost"
            except ImportError:
                continue
        if name == "lightgbm":
            try:
                import lightgbm  # noqa: F401
                return "lightgbm"
            except ImportError:
                continue
        if name == "sklearn":
            return "sklearn"
    raise ImportError(f"no usable backend among {order}")


@dataclass
class SplitIndex:
    """Row masks for a chronological three-way split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_end: pd.Timestamp
    val_end: pd.Timestamp

    def describe(self, df: pd.DataFrame) -> dict:
        def part(mask, name):
            sub = df.loc[mask]
            return {
                "split": name,
                "rows": int(len(sub)),
                "fraud": int(sub["is_fraud"].sum()),
                "fraud_rate_pct": round(float(sub["is_fraud"].mean() * 100), 4),
                "from": str(sub["timestamp"].min()),
                "to": str(sub["timestamp"].max()),
            }

        return {
            "parts": [
                part(self.train, "train"),
                part(self.val, "val"),
                part(self.test, "test"),
            ]
        }


def temporal_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> SplitIndex:
    """Split chronologically by transaction timestamp.

    An embargo is not applied between folds because features look only
    backwards; a transaction at the start of the test period legitimately
    uses training-period history, exactly as it would in production.
    """
    ts = df["timestamp"]
    t_start, t_end = ts.min(), ts.max()
    span = t_end - t_start
    train_end = t_start + span * train_frac
    val_end = t_start + span * (train_frac + val_frac)

    return SplitIndex(
        train=(ts <= train_end).to_numpy(),
        val=((ts > train_end) & (ts <= val_end)).to_numpy(),
        test=(ts > val_end).to_numpy(),
        train_end=train_end,
        val_end=val_end,
    )


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class FraudClassifier:
    """Gradient-boosted decision trees over the behavioural feature set."""

    def __init__(self, backend: str = "auto", random_state: int = 42,
                 feature_names: list[str] | None = None, **params):
        self.backend = _select_backend(backend)
        self.random_state = random_state
        self.params = params
        self.model = None
        self.feature_names = list(feature_names) if feature_names else list(FEATURE_COLUMNS)

    def _build(self, pos_weight: float):
        rs = self.random_state
        if self.backend == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=self.params.get("n_estimators", 400),
                max_depth=self.params.get("max_depth", 6),
                learning_rate=self.params.get("learning_rate", 0.06),
                subsample=0.8,
                colsample_bytree=self.params.get("colsample_bytree", 0.8),
                reg_lambda=1.0,
                scale_pos_weight=pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=rs,
            )
        if self.backend == "lightgbm":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=self.params.get("n_estimators", 400),
                num_leaves=self.params.get("num_leaves", 63),
                learning_rate=self.params.get("learning_rate", 0.06),
                subsample=0.8,
                colsample_bytree=self.params.get("colsample_bytree", 0.8),
                scale_pos_weight=pos_weight,
                n_jobs=-1,
                random_state=rs,
                verbose=-1,
            )
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=self.params.get("n_estimators", 400),
            max_depth=self.params.get("max_depth", 6),
            learning_rate=self.params.get("learning_rate", 0.06),
            l2_regularization=1.0,
            class_weight={0: 1.0, 1: pos_weight},
            early_stopping=False,
            random_state=rs,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FraudClassifier":
        y = np.asarray(y).astype(int)
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        if n_pos == 0:
            raise ValueError("training fold contains no fraud examples")

        # Reweight the positive class by the imbalance ratio. This is the
        # textbook starting point, not a tuned value; the decision threshold
        # is what actually gets optimised later, on the validation fold.
        pos_weight = n_neg / max(n_pos, 1)
        logger.info(
            "fitting %s on %d rows (%d fraud, pos_weight=%.1f)",
            self.backend, len(y), n_pos, pos_weight,
        )
        self.model = self._build(pos_weight)
        self.model.fit(X[self.feature_names], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model is not fitted")
        return self.model.predict_proba(X[self.feature_names])[:, 1]

    # -- introspection ------------------------------------------------
    def native_importance(self) -> pd.Series:
        """Backend-native importance. Useful, but not an explanation.

        Impurity and split-count importances are biased toward
        high-cardinality features and say nothing about the direction of an
        effect. ``src/explainability`` carries the honest version.
        """
        if self.model is None:
            raise RuntimeError("model is not fitted")
        if hasattr(self.model, "feature_importances_"):
            vals = self.model.feature_importances_
        else:
            return pd.Series(dtype=float)
        return pd.Series(vals, index=self.feature_names).sort_values(ascending=False)


def train_from_frame(
    features: pd.DataFrame, split: SplitIndex, backend: str = "auto",
    feature_cols: list[str] | None = None, X: pd.DataFrame | None = None, **params
) -> tuple[FraudClassifier, dict[str, np.ndarray]]:
    """Fit on the train fold and score every fold.

    Returns the fitted model and a dict of fold -> predicted probability.
    ``feature_cols`` defaults to the behavioural set. Pass a prebuilt model
    matrix as ``X`` to avoid building a second copy of a wide one.
    """
    if X is None:
        X = feature_matrix(features, feature_cols)
    y = features["is_fraud"].to_numpy().astype(int)

    clf = FraudClassifier(backend=backend, feature_names=feature_cols, **params).fit(
        X[split.train], y[split.train]
    )
    scores = {
        "train": clf.predict_proba(X[split.train]),
        "val": clf.predict_proba(X[split.val]),
        "test": clf.predict_proba(X[split.test]),
    }
    return clf, scores
