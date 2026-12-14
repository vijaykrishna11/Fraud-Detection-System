"""
Hypothesis testing on model and feature behaviour.

Why a fraud project needs significance testing at all
-----------------------------------------------------
Fraud analysis generates a constant stream of claims: "fraud rate is higher on
foreign transactions", "segment 3 is worse than segment 1", "this week's
precision dropped". With a 1.4% base rate, the positive counts inside any
slice are small, and small counts produce large swings for no reason. Acting on
an unexamined swing means retraining against noise, and in an adversarial
setting that is how a model gets chased in circles.

Three deliberate choices
------------------------
1. **Mann-Whitney U rather than a t-test** for comparing amount distributions.
   Transaction amounts are strongly right-skewed; a t-test compares means,
   and a single $20,000 transaction moves a mean far more than it should move
   a conclusion. Mann-Whitney compares stochastic ordering and is
   distribution-free.

2. **Multiple-comparison correction.** Testing twelve features against the
   label at alpha = 0.05 yields an expected 0.6 false positives even when
   nothing is real; across a few dozen slices, spurious findings are
   guaranteed. Benjamini-Hochberg controls the false discovery rate, which is
   the right target for screening -- Bonferroni controls family-wise error
   and is too conservative when you expect several genuine effects.

3. **Effect size alongside every p-value.** At n = 150,000 almost everything
   is significant. A p-value says an effect is probably not zero; it says
   nothing about whether the effect is worth a change in code. Rank-biserial
   correlation and the rate ratio are reported so the two questions stay
   separate.

Implemented against scipy only, so there is no statsmodels dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------
# Multiple-comparison control
# ----------------------------------------------------------------------
def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg FDR control.

    Returns, per test, the adjusted p-value (q-value) and whether it is
    rejected at the given FDR level.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]

    # Step-up: q_i = min over j >= i of (n/j) * p_j, enforced monotone.
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)

    out_q = np.empty(n)
    out_q[order] = q
    return pd.DataFrame({"p_value": p, "q_value": out_q, "reject": out_q <= alpha})


# ----------------------------------------------------------------------
# Feature-vs-label screening
# ----------------------------------------------------------------------
def _rank_biserial(x: np.ndarray, y: np.ndarray, u_stat: float) -> float:
    """Effect size for Mann-Whitney U, on [-1, 1].

    Interpretable directly: the probability that a random fraud row exceeds a
    random legitimate row, rescaled. 0 means no separation.
    """
    n1, n2 = len(x), len(y)
    return float(2 * u_stat / (n1 * n2) - 1) if n1 and n2 else float("nan")


def compare_distributions(
    df: pd.DataFrame, features: list[str], label: str = "is_fraud", alpha: float = 0.05
) -> pd.DataFrame:
    """Test each feature's distribution in fraud vs non-fraud rows."""
    fraud_mask = df[label] == 1
    rows = []
    for f in features:
        a = df.loc[fraud_mask, f].astype(float).to_numpy()
        b = df.loc[~fraud_mask, f].astype(float).to_numpy()
        if len(a) < 10 or len(b) < 10 or (np.ptp(a) == 0 and np.ptp(b) == 0):
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "feature": f,
                "median_fraud": round(float(np.median(a)), 4),
                "median_legit": round(float(np.median(b)), 4),
                "rank_biserial": round(_rank_biserial(a, b, u), 4),
                "p_value": float(p),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    adj = benjamini_hochberg(out["p_value"].to_numpy(), alpha=alpha)
    out["q_value"] = adj["q_value"].to_numpy()
    out["significant"] = adj["reject"].to_numpy()
    # Sorted by effect size, not by p-value: with this much data, p-value
    # ordering is close to meaningless.
    return out.reindex(
        out["rank_biserial"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)


# ----------------------------------------------------------------------
# Rate comparisons
# ----------------------------------------------------------------------
def two_proportion_test(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> dict:
    """Two-sided test that two rates differ, with a CI on the difference.

    Pooled variance for the test statistic (correct under the null), unpooled
    for the confidence interval (correct for estimation). Mixing these up is a
    common and quiet error.
    """
    if n_a == 0 or n_b == 0:
        return {"p_value": None, "note": "empty group"}
    p_a, p_b = successes_a / n_a, successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)

    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_a - p_b) / se_pool if se_pool > 0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(z))))

    se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_a - p_b
    return {
        "rate_a_pct": round(p_a * 100, 4),
        "rate_b_pct": round(p_b * 100, 4),
        "difference_pct": round(diff * 100, 4),
        "ci95_low_pct": round((diff - 1.96 * se_unpooled) * 100, 4),
        "ci95_high_pct": round((diff + 1.96 * se_unpooled) * 100, 4),
        "rate_ratio": round(p_a / p_b, 3) if p_b > 0 else None,
        "z": round(float(z), 3),
        "p_value": p_value,
    }


def fraud_rate_by_group(
    df: pd.DataFrame, group: str, label: str = "is_fraud", alpha: float = 0.05
) -> pd.DataFrame:
    """Per-group fraud rate, each tested against the pooled remainder."""
    totals = df.groupby(group, observed=True)[label].agg(["size", "sum"])
    grand_n, grand_k = int(len(df)), int(df[label].sum())

    rows = []
    for g, (n, k) in totals.iterrows():
        rest_n, rest_k = grand_n - int(n), grand_k - int(k)
        res = two_proportion_test(int(k), int(n), rest_k, rest_n)
        rows.append(
            {
                "group": g,
                "n": int(n),
                "fraud": int(k),
                "fraud_rate_pct": res.get("rate_a_pct"),
                "rest_rate_pct": res.get("rate_b_pct"),
                "rate_ratio": res.get("rate_ratio"),
                "p_value": res.get("p_value"),
            }
        )

    out = pd.DataFrame(rows)
    valid = out["p_value"].notna()
    if valid.any():
        adj = benjamini_hochberg(out.loc[valid, "p_value"].to_numpy(), alpha=alpha)
        out.loc[valid, "q_value"] = adj["q_value"].to_numpy()
        out.loc[valid, "significant"] = adj["reject"].to_numpy()
    return out.sort_values("fraud_rate_pct", ascending=False).reset_index(drop=True)


def chi_square_independence(df: pd.DataFrame, a: str, b: str) -> dict:
    """Chi-square test of independence, with Cramer's V as effect size."""
    table = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    min_dim = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else float("nan")
    return {
        "variables": [a, b],
        "chi2": round(float(chi2), 3),
        "dof": int(dof),
        "p_value": float(p),
        "cramers_v": round(cramers_v, 4),
        "table_shape": list(table.shape),
    }


# ----------------------------------------------------------------------
# Uncertainty on the headline metric
# ----------------------------------------------------------------------
def bootstrap_metric_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn,
    n_boot: int = 300,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict:
    """Percentile bootstrap CI for a ranking metric.

    A single PR-AUC figure invites comparison with a second figure that may
    differ only by sampling noise. On a test fold with ~320 positives the
    interval is wide, and showing it prevents a 0.02 difference being read as
    an improvement.

    Caveat worth stating: this resamples rows independently, which understates
    uncertainty when fraud arrives in correlated episodes. A block bootstrap
    over time would be stricter.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)

    stats_out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        stats_out.append(metric_fn(y_true[idx], scores[idx]))

    arr = np.asarray(stats_out, dtype=float)
    return {
        "point_estimate": round(float(metric_fn(y_true, scores)), 4),
        "ci95_low": round(float(np.quantile(arr, alpha / 2)), 4),
        "ci95_high": round(float(np.quantile(arr, 1 - alpha / 2)), 4),
        "n_bootstrap": int(len(arr)),
        "note": "row-level bootstrap; episode correlation makes this an optimistic interval",
    }
