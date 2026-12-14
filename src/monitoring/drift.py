"""
Production monitoring: drift and performance decay.

Fraud models degrade faster than almost any other kind, for a reason that is
specific to the domain: the data generating process is an adversary. A
population shift in a demand-forecasting model is weather or seasonality. A
population shift in a fraud model may be an attacker who has worked out what
the current rules catch and changed tactics. The monitoring has to assume
the second.

What is measured, and in what order of usefulness
------------------------------------------------
1. **Score distribution drift.** Available immediately, no labels needed. If
   the score distribution moves, something changed -- in the traffic, the
   feature pipeline, or the attack mix. This is the first alarm.

2. **Feature drift (PSI and KS).** Localises the change to specific inputs.
   Distinguishes "attackers changed" from "an upstream field started arriving
   null", which look identical in a score histogram and need opposite
   responses.

3. **Performance decay.** The thing you actually care about, and the thing you
   cannot see for 30-90 days because chargebacks are slow. By the time
   measured PR-AUC drops, the losses are already booked. This is why 1 and 2
   exist.

On PSI thresholds
-----------------
The conventional bands (<0.1 stable, 0.1-0.25 moderate, >0.25 significant)
are a rule of thumb from credit scoring, not a statistical test. They are
reported because they are the shared vocabulary, with the caveat that PSI
scales with bin count and sample size, so a large monitoring window will show
"significant" drift for commercially irrelevant shifts. Treat a PSI alert as
a prompt to look, never as a decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PSI_BANDS = [(0.10, "stable"), (0.25, "moderate"), (float("inf"), "significant")]


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, n_bins: int = 10
) -> float:
    """PSI between a reference and a current sample.

    Bins come from the *reference* quantiles, which is the point: bins
    recomputed on the current sample would move with the distribution and
    report no drift. Empty bins are floored at a small epsilon so a category
    that vanished produces a large finite PSI rather than infinity.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    eps = 1e-6
    e_pct = np.maximum(e_counts / max(e_counts.sum(), 1), eps)
    a_pct = np.maximum(a_counts / max(a_counts.sum(), 1), eps)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def _band(psi: float) -> str:
    for limit, name in PSI_BANDS:
        if psi < limit:
            return name
    return "significant"


def feature_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """PSI and a KS test per feature.

    Both are reported because they disagree usefully: KS is sensitive to a
    shift anywhere in the distribution and, at these sample sizes, will flag
    almost everything; PSI weights by mass and stays quieter. A feature that
    moves on PSI *and* KS is worth investigating. KS alone is usually noise.
    """
    rows = []
    for f in features:
        ref = reference[f].astype(float).to_numpy()
        cur = current[f].astype(float).to_numpy()
        if len(ref) < 50 or len(cur) < 50:
            continue
        psi = population_stability_index(ref, cur)
        ks_stat, ks_p = stats.ks_2samp(ref, cur)
        rows.append(
            {
                "feature": f,
                "psi": round(psi, 4),
                "psi_band": _band(psi),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": float(ks_p),
                "ref_median": round(float(np.median(ref)), 4),
                "cur_median": round(float(np.median(cur)), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_drift(reference_scores: np.ndarray, current_scores: np.ndarray) -> dict:
    """Drift in the model's own output distribution.

    The cheapest and earliest signal available, because it needs no labels.
    """
    psi = population_stability_index(reference_scores, current_scores)
    ks_stat, ks_p = stats.ks_2samp(reference_scores, current_scores)
    return {
        "score_psi": round(psi, 4),
        "psi_band": _band(psi),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": float(ks_p),
        "ref_mean": round(float(np.mean(reference_scores)), 6),
        "cur_mean": round(float(np.mean(current_scores)), 6),
        "ref_p99": round(float(np.quantile(reference_scores, 0.99)), 6),
        "cur_p99": round(float(np.quantile(current_scores, 0.99)), 6),
    }


def performance_over_time(
    df: pd.DataFrame, scores: np.ndarray, freq: str = "W", min_fraud: int = 20
) -> pd.DataFrame:
    """PR-AUC and alert-rate by time bucket.

    Buckets with too few positives are reported with a null metric rather than
    a number: PR-AUC on eight positives is not a measurement, and publishing
    it invites a retraining decision based on noise.
    """
    from sklearn.metrics import average_precision_score

    work = df[["timestamp", "is_fraud"]].copy()
    work["score"] = scores
    work["bucket"] = work["timestamp"].dt.to_period(freq)

    rows = []
    for bucket, g in work.groupby("bucket", observed=True):
        n_fraud = int(g["is_fraud"].sum())
        enough = n_fraud >= min_fraud
        rows.append(
            {
                "bucket": str(bucket),
                "rows": int(len(g)),
                "fraud": n_fraud,
                "fraud_rate_pct": round(float(g["is_fraud"].mean() * 100), 4),
                "pr_auc": round(
                    float(average_precision_score(g["is_fraud"], g["score"])), 4
                ) if enough else None,
                "note": None if enough else f"only {n_fraud} positives; metric withheld",
            }
        )
    return pd.DataFrame(rows)


def monitoring_summary(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    reference_scores: np.ndarray,
    current_scores: np.ndarray,
    features: list[str],
) -> dict:
    """One structured payload for a monitoring dashboard."""
    drift = feature_drift_report(reference, current, features)
    moved = drift[(drift["psi"] >= 0.10) & (drift["ks_p_value"] < 0.01)]
    return {
        "score_drift": score_drift(reference_scores, current_scores),
        "features_flagged": int(len(moved)),
        "top_drifting_features": moved.head(5).to_dict("records"),
        "feature_drift_table": drift.to_dict("records"),
    }
