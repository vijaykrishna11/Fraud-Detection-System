"""
Model explainability.

Two different audiences need two different things, and conflating them is a
common mistake.

**Global** -- "what does this model rely on?" Needed for review, for spotting
a feature that is a proxy for the label, and for deciding what to build next.

**Local** -- "why was *this* transaction flagged?" Needed by the analyst
working the queue and by whoever answers the customer. A global importance
ranking cannot answer it.

Why not tree feature_importances_
---------------------------------
Impurity-based importance is biased toward high-cardinality and continuous
features regardless of predictive value, is computed on training data so it
rewards overfitting, and carries no direction. It is reported for reference
and relied on for nothing.

SHAP, and the fallback
----------------------
SHAP values are used where the library is installed: they are additive, give
direction, and decompose an individual prediction. Where it is not installed,
this module falls back to **permutation importance** for the global view and
to a **feature-deviation reason code** for the local view, and says which one
produced the output.

The fallback is weaker, and specifically: permutation importance splits credit
arbitrarily between correlated features, and this feature set is full of
correlated pairs (``card_txn_count_1h`` and ``card_amount_sum_1h`` move
together). Read it as "this group of features matters", not as a per-feature
ranking.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..features.behavioral import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def _shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------
# Global
# ----------------------------------------------------------------------
def global_importance(
    model, X: pd.DataFrame, y: np.ndarray | None = None, sample: int = 5_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Global feature importance. Returns (table, method_used)."""
    rng = np.random.default_rng(random_state)
    idx = (
        rng.choice(len(X), sample, replace=False) if len(X) > sample
        else np.arange(len(X))
    )
    Xs = X.iloc[idx]
    cols = getattr(model, "feature_names", FEATURE_COLUMNS)

    if _shap_available():
        try:
            import shap

            explainer = shap.TreeExplainer(model.model)
            values = explainer.shap_values(Xs[cols])
            if isinstance(values, list):      # older API: one array per class
                values = values[1]
            table = (
                pd.DataFrame(
                    {
                        "feature": cols,
                        "mean_abs_shap": np.abs(values).mean(axis=0),
                        # Sign of the average effect: does a higher value push
                        # the score up or down.
                        "mean_shap": values.mean(axis=0),
                    }
                )
                .sort_values("mean_abs_shap", ascending=False)
                .reset_index(drop=True)
            )
            return table, "shap_tree_explainer"
        except Exception as exc:  # noqa: BLE001 - fall back rather than fail a run
            logger.warning("SHAP failed (%s); falling back to permutation", exc)

    if y is None:
        imp = model.native_importance()
        if imp.empty:
            return pd.DataFrame(), "unavailable"
        return (
            imp.rename("native_importance").reset_index(names="feature"),
            "native_impurity_biased",
        )

    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score

    ys = np.asarray(y)[idx]
    result = permutation_importance(
        model.model, Xs[cols], ys,
        scoring=lambda est, Xv, yv: average_precision_score(
            yv, est.predict_proba(Xv)[:, 1]
        ),
        n_repeats=5, random_state=random_state, n_jobs=1,
    )
    table = (
        pd.DataFrame(
            {
                "feature": cols,
                "pr_auc_drop": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("pr_auc_drop", ascending=False)
        .reset_index(drop=True)
    )
    return table, "permutation_importance_pr_auc"


# ----------------------------------------------------------------------
# Local
# ----------------------------------------------------------------------
def explain_transaction(
    model, X: pd.DataFrame, row_index: int, top_n: int = 5
) -> tuple[pd.DataFrame, str]:
    """Per-prediction attribution for a single transaction."""
    cols = getattr(model, "feature_names", FEATURE_COLUMNS)
    row = X.iloc[[row_index]][cols]

    if _shap_available():
        try:
            import shap

            explainer = shap.TreeExplainer(model.model)
            values = explainer.shap_values(row)
            if isinstance(values, list):
                values = values[1]
            contrib = np.asarray(values).reshape(-1)
            table = pd.DataFrame(
                {
                    "feature": cols,
                    "value": row.to_numpy().reshape(-1),
                    "contribution": contrib,
                }
            )
            table = table.reindex(
                table["contribution"].abs().sort_values(ascending=False).index
            ).head(top_n).reset_index(drop=True)
            return table, "shap"
        except Exception as exc:  # noqa: BLE001
            logger.warning("SHAP local explain failed (%s); using deviation", exc)

    # Fallback: how far each feature sits from the population median, in
    # robust units. Not an attribution -- it does not use the model at all --
    # so it is labelled honestly. It still answers "what is unusual here",
    # which is most of what a reviewer needs.
    med = X[cols].median()
    mad = (X[cols] - med).abs().median().replace(0, np.nan)
    dev = ((row.iloc[0] - med) / mad).fillna(0.0)
    table = pd.DataFrame(
        {"feature": cols, "value": row.to_numpy().reshape(-1),
         "robust_deviation": dev.to_numpy()}
    )
    table = table.reindex(
        table["robust_deviation"].abs().sort_values(ascending=False).index
    ).head(top_n).reset_index(drop=True)
    return table, "robust_deviation_not_model_attribution"


def reason_codes(explanation: pd.DataFrame, method: str) -> list[str]:
    """Render an attribution table as short analyst-readable strings."""
    col = "contribution" if "contribution" in explanation.columns else "robust_deviation"
    phrasing = {
        "amount_zscore_card": "amount unusual for this card",
        "card_txn_count_1h": "high transaction count in the last hour",
        "card_txn_count_24h": "high transaction count in the last day",
        "seconds_since_last_card_txn": "very short gap since previous transaction",
        "is_new_device_for_card": "unrecognised device",
        "is_new_merchant_for_card": "first purchase at this merchant",
        "country_changed_from_last": "country changed since last transaction",
        "is_foreign": "foreign transaction",
        "merchant_distinct_cards_24h": "unusual activity at this merchant",
        "distinct_merchants_card_24h": "many distinct merchants in a short window",
        "is_night": "overnight transaction",
        "amount_ratio_card_median": "amount far from this card's usual spend",
    }
    codes = []
    for _, r in explanation.iterrows():
        direction = "raises" if r[col] > 0 else "lowers"
        label = phrasing.get(r["feature"], r["feature"].replace("_", " "))
        codes.append(f"{label} ({direction} risk, value={r['value']:.3g})")
    if method.startswith("robust_deviation"):
        codes.append(
            "[note: deviation-based reasons, not model attribution -- install shap]"
        )
    return codes
