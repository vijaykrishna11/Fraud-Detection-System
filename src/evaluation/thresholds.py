"""
Decision-threshold selection.

The model outputs a score; the business needs a decision. The threshold is
where that conversion happens, and it is an economic choice rather than a
statistical one. Picking it by maximising F1 -- the common default -- quietly
asserts that a false positive and a false negative cost the same amount, which
in payments is never true and is usually wrong by an order of magnitude.

The asymmetry
-------------
A false negative costs the fraud loss: roughly the transaction amount, so the
cost is *per-transaction* and varies hugely across rows.

A false positive costs analyst review time plus customer friction. A declined
legitimate transaction is not a rounding error -- it is a customer whose card
stopped working in a shop, and a share of those customers reduce their usage
afterwards. That cost is real, hard to measure, and worth stating as an
assumption rather than burying it.

Because the false-negative cost is per-row, the optimal threshold cannot be
read off a PR curve. Expected cost has to be evaluated row by row.

Calibration
-----------
The classifier is trained with a reweighted loss, so its outputs rank well but
are not probabilities -- they are systematically inflated toward the positive
class. Expected-cost arithmetic multiplies a probability by an amount, so it
needs calibrated inputs or the economics are nonsense. Isotonic regression is
fitted on the validation fold for that reason.

Isotonic is chosen over Platt scaling because the distortion from reweighting
is monotone but not sigmoid-shaped; isotonic makes no parametric assumption.
It needs a few thousand rows and enough positives to be stable, which the
validation fold has. With less data, Platt is the safer choice.

Two selection modes
-------------------
``minimise_expected_cost`` -- the economically correct answer when the cost
                              assumptions hold.
``capacity_constrained``   -- the answer when the review team can clear N
                              alerts a day regardless of what the economics
                              say. This is usually the binding constraint in
                              practice, and pretending otherwise produces a
                              threshold that floods a queue nobody can staff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


@dataclass
class CostModel:
    """Economic assumptions behind the threshold. Stated, not hidden.

    Defaults are illustrative placeholders for a mid-size card portfolio.
    Replace them with your own figures before quoting any saving.
    """

    # Share of a missed fraudulent transaction that is actually lost, after
    # recovery, insurance and network liability shift.
    fraud_loss_rate: float = 0.85
    # Fully-loaded cost of a human reviewing one alert.
    review_cost: float = 4.50
    # Expected cost of wrongly declining a good transaction: support contact
    # plus a share of reduced future usage. The softest number here, and the
    # one most worth sensitivity-testing.
    false_decline_cost: float = 22.00
    # Share of alerts that result in a decline rather than a silent review.
    decline_rate_on_alert: float = 0.60

    def as_dict(self) -> dict:
        return {
            "fraud_loss_rate": self.fraud_loss_rate,
            "review_cost": self.review_cost,
            "false_decline_cost": self.false_decline_cost,
            "decline_rate_on_alert": self.decline_rate_on_alert,
        }


class ScoreCalibrator:
    """Isotonic calibration of reweighted classifier scores."""

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.fitted = False

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> "ScoreCalibrator":
        y_true = np.asarray(y_true).astype(int)
        if y_true.sum() < 50:
            # Too few positives for isotonic to be stable; refusing is better
            # than returning a confidently wrong calibration curve.
            raise ValueError(
                f"only {int(y_true.sum())} positives; need >=50 to calibrate. "
                "Use a larger validation fold or Platt scaling."
            )
        self.iso.fit(scores, y_true)
        self.fitted = True
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("calibrator is not fitted")
        return self.iso.predict(scores)


def calibration_report(probabilities: np.ndarray, y_true: np.ndarray,
                       n_bins: int = 10) -> pd.DataFrame:
    """Reliability table: predicted probability vs observed frequency.

    Quantile bins rather than equal-width, because at a 1.4% base rate almost
    every row sits in the lowest equal-width bin and the table says nothing.
    """
    y_true = np.asarray(y_true).astype(int)
    df = pd.DataFrame({"p": probabilities, "y": y_true})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    out = df.groupby("bin").agg(
        n=("y", "size"),
        mean_predicted=("p", "mean"),
        observed_rate=("y", "mean"),
    )
    out["gap"] = (out["mean_predicted"] - out["observed_rate"]).round(5)
    return out.round(5)


def expected_cost_curve(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    cost: CostModel,
    n_thresholds: int = 200,
) -> pd.DataFrame:
    """Total realised cost at each candidate threshold.

    Evaluated against the *actual* labels on a held-out fold, so this is a
    realised cost, not an expectation under the model's own beliefs. A model
    that is confidently wrong cannot flatter itself here.
    """
    y_true = np.asarray(y_true).astype(int)
    amounts = np.asarray(amounts, dtype=float)

    # Candidate thresholds at score quantiles: uniform thresholds waste almost
    # all their resolution on the empty top of the range.
    grid = np.unique(np.quantile(probabilities, np.linspace(0.80, 0.9999, n_thresholds)))

    rows = []
    for t in grid:
        alerted = probabilities >= t
        tp = int((alerted & (y_true == 1)).sum())
        fp = int((alerted & (y_true == 0)).sum())
        fn_value = float(amounts[(~alerted) & (y_true == 1)].sum())

        missed_fraud_cost = fn_value * cost.fraud_loss_rate
        review = (tp + fp) * cost.review_cost
        false_declines = fp * cost.decline_rate_on_alert * cost.false_decline_cost
        rows.append(
            {
                "threshold": float(t),
                "alert_rate_pct": round(float(alerted.mean() * 100), 4),
                "true_positives": tp,
                "false_positives": fp,
                "recall": round(tp / max(int(y_true.sum()), 1), 4),
                "precision": round(tp / max(tp + fp, 1), 4),
                "missed_fraud_cost": round(missed_fraud_cost, 2),
                "review_cost": round(review, 2),
                "false_decline_cost": round(false_declines, 2),
                "total_cost": round(missed_fraud_cost + review + false_declines, 2),
            }
        )
    return pd.DataFrame(rows)


def minimise_expected_cost(curve: pd.DataFrame) -> dict:
    """Threshold with the lowest realised total cost."""
    best = curve.loc[curve["total_cost"].idxmin()]
    no_model = curve["missed_fraud_cost"].max()  # alert on nothing
    return {
        "mode": "minimise_expected_cost",
        "threshold": float(best["threshold"]),
        "alert_rate_pct": float(best["alert_rate_pct"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "total_cost": float(best["total_cost"]),
        "cost_if_no_model": round(float(no_model), 2),
        "cost_reduction_pct": round(
            float((no_model - best["total_cost"]) / no_model * 100), 2
        ) if no_model else None,
    }


def capacity_constrained(curve: pd.DataFrame, max_alert_rate_pct: float) -> dict:
    """Best achievable threshold given a fixed review capacity."""
    feasible = curve[curve["alert_rate_pct"] <= max_alert_rate_pct]
    if feasible.empty:
        raise ValueError(f"no threshold meets an alert rate <= {max_alert_rate_pct}%")
    best = feasible.loc[feasible["total_cost"].idxmin()]
    return {
        "mode": "capacity_constrained",
        "max_alert_rate_pct": max_alert_rate_pct,
        "threshold": float(best["threshold"]),
        "alert_rate_pct": float(best["alert_rate_pct"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "total_cost": float(best["total_cost"]),
    }


def sensitivity_to_cost_assumptions(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    base: CostModel,
    multipliers: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> pd.DataFrame:
    """How far the chosen threshold moves when the softest input is wrong.

    ``false_decline_cost`` is an estimate with wide error bars. If the optimal
    threshold is stable across a plausible range, the choice is defensible; if
    it swings, the honest answer is that the data does not determine the
    threshold and the business has to supply the number.
    """
    rows = []
    for m in multipliers:
        cost = CostModel(
            fraud_loss_rate=base.fraud_loss_rate,
            review_cost=base.review_cost,
            false_decline_cost=base.false_decline_cost * m,
            decline_rate_on_alert=base.decline_rate_on_alert,
        )
        curve = expected_cost_curve(probabilities, y_true, amounts, cost)
        best = minimise_expected_cost(curve)
        rows.append(
            {
                "false_decline_cost": round(cost.false_decline_cost, 2),
                "multiplier": m,
                "threshold": round(best["threshold"], 6),
                "alert_rate_pct": best["alert_rate_pct"],
                "precision": best["precision"],
                "recall": best["recall"],
            }
        )
    return pd.DataFrame(rows)
