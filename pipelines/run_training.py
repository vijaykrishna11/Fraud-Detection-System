"""
End-to-end training and evaluation pipeline.

Runs the whole system in the order a real one would:

    load -> features -> temporal split -> train -> calibrate
         -> choose threshold on validation -> evaluate once on test
         -> error analysis -> drift check -> write reports

The one rule enforced throughout: the test fold is touched exactly once, at
the end, and nothing is chosen using it. Thresholds, calibration and k for
K-Means all come from train or validation. Any number quoted from the test
fold is therefore an estimate of future performance rather than a result that
was selected for.

Usage
-----
    python pipelines/run_training.py
    python pipelines/run_training.py --cards 8000 --days 90
    python pipelines/run_training.py --source ieee --data-dir data
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import platform
import sys
import time
from pathlib import Path

# joblib (used by scikit-learn) shells out to count physical cores and prints
# a long traceback on Windows when it can't. Telling it the count up front
# skips that probe; it changes nothing about the results.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import CANONICAL_COLUMNS, load_transactions  # noqa: E402
from src.evaluation import error_analysis as ea  # noqa: E402
from src.evaluation import metrics as mt  # noqa: E402
from src.evaluation import statistical_tests as st  # noqa: E402
from src.evaluation import thresholds as th  # noqa: E402
from src.explainability.explain import global_importance  # noqa: E402
from src.features.behavioral import FEATURE_COLUMNS, build_features, feature_matrix  # noqa: E402
from src.features.ieee import IEEEFeatureEncoder  # noqa: E402
from src.models.anomaly import AnomalyDetector, statistical_anomaly_flags  # noqa: E402
from src.models.segmentation import (  # noqa: E402
    BehavioralSegmenter, build_card_profiles, choose_k,
)
from src.models.supervised import temporal_split, train_from_frame  # noqa: E402
from src.monitoring.drift import feature_drift_report, performance_over_time, score_drift  # noqa: E402
from src.serving.batch import build_review_queue, queue_summary, score_batch  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def _json_safe(obj):
    """numpy and pandas scalars are not JSON-serialisable by default."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    if isinstance(obj, (pd.Period,)):
        return str(obj)
    raise TypeError(f"not JSON-serialisable: {type(obj)}")


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "ieee", "ulb"])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--cards", type=int, default=8_000)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--review-capacity-pct", type=float, default=1.0,
                    help="daily analyst review capacity, as %% of traffic")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--artifact-dir", default=str(ROOT / "artifacts"),
                    help="where the model bundle for the real-time service is written")
    ap.add_argument("--ieee-features", default="full", choices=["full", "no-v", "behavioural"],
                    help="IEEE-CIS only: 'full' adds every allow-listed raw column; "
                         "'no-v' leaves out V1-V339 (about a third of the memory); "
                         "'behavioural' uses the 32 canonical features alone")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"run": {}, "data": {}, "model": {}, "evaluation": {}, "operations": {}}
    t_start = time.time()

    # -- load ----------------------------------------------------------
    logger.info("loading ledger (source=%s)", args.source)
    if args.source == "synthetic":
        kwargs = {"n_cards": args.cards, "n_days": args.days}
    elif args.source == "ieee":
        kwargs = {"include_v": args.ieee_features == "full"}
    else:
        kwargs = {}
    ledger = load_transactions(args.source, data_dir=args.data_dir, **kwargs)
    report["data"] = {
        "source": args.source,
        "rows": int(len(ledger)),
        "cards": int(ledger["card_id"].nunique()),
        "merchants": int(ledger["merchant_id"].nunique()),
        "window": [str(ledger["timestamp"].min()), str(ledger["timestamp"].max())],
        "fraud_count": int(ledger["is_fraud"].sum()),
        "fraud_rate_pct": round(float(ledger["is_fraud"].mean() * 100), 4),
        "pattern_mix": {k: int(v) for k, v in
                        ledger.loc[ledger["is_fraud"] == 1, "fraud_pattern"]
                        .value_counts().items()},
    }
    logger.info("  %d rows, %.3f%% fraud", len(ledger), ledger["is_fraud"].mean() * 100)

    # -- features ------------------------------------------------------
    logger.info("building features")
    t0 = time.time()
    use_raw = args.source == "ieee" and args.ieee_features != "behavioural"
    # Behavioural features need only the canonical columns; copying ~430 raw
    # columns through every intermediate frame would multiply peak memory.
    features = build_features(ledger[CANONICAL_COLUMNS] if use_raw else ledger)

    # -- split ---------------------------------------------------------
    split = temporal_split(features)
    report["data"]["splits"] = split.describe(features)["parts"]

    # Raw-column encodings are fitted on the training fold only, then applied
    # unchanged to validation and test.
    encoder = None
    model_cols = list(FEATURE_COLUMNS)
    ledger_test = None
    if use_raw:
        encoder = IEEEFeatureEncoder(include_v=args.ieee_features == "full")
        encoder.fit(ledger.loc[split.train])
        extras = encoder.transform(ledger)
        model_cols += encoder.feature_names_
        logger.info("  %d behavioural + %d IEEE-CIS features",
                    len(FEATURE_COLUMNS), len(encoder.feature_names_))
        # The raw columns are ~1 GB on the real file. Only the test rows need
        # them again (for the batch re-score), so the rest are released here,
        # and the encoded columns live in the model matrix alone.
        ledger_test = ledger.loc[split.test]
        ledger = ledger[CANONICAL_COLUMNS]
        X = pd.concat([feature_matrix(features), extras], axis=1)
        del extras
    else:
        X = feature_matrix(features)
    y = features["is_fraud"].to_numpy().astype(int)
    report["data"]["feature_build_seconds"] = round(time.time() - t0, 2)
    report["data"]["n_features"] = len(model_cols)
    if encoder is not None:
        report["data"]["feature_sets"] = {
            "behavioural": len(FEATURE_COLUMNS),
            "ieee_raw_and_encoded": len(encoder.feature_names_),
            "ieee_features_option": args.ieee_features,
        }

    # -- train ---------------------------------------------------------
    logger.info("training classifier")
    t0 = time.time()
    # Wider data, so deeper trees on a column sample. Set once from the shape
    # of the problem, not tuned against validation or test.
    params = ({"n_estimators": 600, "max_depth": 8, "learning_rate": 0.05,
               "colsample_bytree": 0.5} if use_raw else {})
    clf, scores = train_from_frame(features, split, backend=args.backend,
                                   feature_cols=model_cols, X=X, **params)
    report["model"] = {
        "backend": clf.backend,
        "train_seconds": round(time.time() - t0, 2),
        "n_features": len(clf.feature_names),
        "note": (
            "Metrics below were produced by the backend named above. "
            "XGBoost and LightGBM are listed in requirements.txt; where neither "
            "is installed the pipeline uses scikit-learn's histogram GBDT."
        ),
    }

    # -- ranking metrics -------------------------------------------------
    for fold, mask in [("train", split.train), ("val", split.val), ("test", split.test)]:
        report["evaluation"][fold] = mt.ranking_metrics(y[mask], scores[fold])
    logger.info("  test PR-AUC %.4f", report["evaluation"]["test"]["pr_auc"])

    # Uncertainty on the headline number.
    report["evaluation"]["test_pr_auc_ci"] = st.bootstrap_metric_ci(
        y[split.test], scores["test"], average_precision_score, n_boot=300
    )

    # Overfitting gap, stated rather than left for a reader to compute.
    gap = report["evaluation"]["train"]["pr_auc"] - report["evaluation"]["test"]["pr_auc"]
    report["evaluation"]["train_test_gap"] = {
        "pr_auc_gap": round(float(gap), 4),
        "interpretation": (
            "Expected for a GBDT at this depth on entity-aggregate features. "
            "Reducible with shallower trees or stronger regularisation, at a "
            "cost in recall on the rarest patterns."
        ),
    }

    report["evaluation"]["operating_points"] = mt.operating_points(
        y[split.test], scores["test"]
    ).to_dict("records")

    report["evaluation"]["value_recall"] = mt.amount_weighted_recall(
        y[split.test], scores["test"],
        features.loc[split.test, "amount"].to_numpy(),
        review_rate=args.review_capacity_pct / 100,
    )

    if args.source == "synthetic":
        report["evaluation"]["recall_by_pattern"] = (
            mt.recall_by_group(features[split.test], scores["test"], "fraud_pattern",
                               review_rate=args.review_capacity_pct / 100)
            .reset_index().to_dict("records")
        )

    # -- calibration and threshold (validation fold only) ----------------
    logger.info("calibrating and selecting threshold on validation")
    try:
        calibrator = th.ScoreCalibrator().fit(scores["val"], y[split.val])
        val_prob = calibrator.transform(scores["val"])
        test_prob = calibrator.transform(scores["test"])
        report["evaluation"]["calibration"] = {
            "method": "isotonic_on_validation",
            "reliability": th.calibration_report(test_prob, y[split.test])
                .reset_index().to_dict("records"),
        }
    except ValueError as exc:
        logger.warning("calibration skipped: %s", exc)
        calibrator, val_prob, test_prob = None, scores["val"], scores["test"]
        report["evaluation"]["calibration"] = {"skipped": str(exc)}

    cost = th.CostModel()
    curve = th.expected_cost_curve(
        val_prob, y[split.val], features.loc[split.val, "amount"].to_numpy(), cost
    )
    chosen = th.minimise_expected_cost(curve)
    capped = th.capacity_constrained(curve, max_alert_rate_pct=args.review_capacity_pct)

    report["operations"]["cost_model"] = cost.as_dict()
    report["operations"]["threshold_unconstrained"] = chosen
    report["operations"]["threshold_capacity_constrained"] = capped
    report["operations"]["threshold_sensitivity"] = th.sensitivity_to_cost_assumptions(
        val_prob, y[split.val], features.loc[split.val, "amount"].to_numpy(), cost
    ).to_dict("records")

    # Apply the validation-chosen threshold to the test fold, untouched.
    threshold = capped["threshold"]
    test_curve_at_threshold = th.expected_cost_curve(
        test_prob, y[split.test], features.loc[split.test, "amount"].to_numpy(), cost,
        n_thresholds=200,
    )
    nearest = test_curve_at_threshold.iloc[
        (test_curve_at_threshold["threshold"] - threshold).abs().argmin()
    ]
    report["operations"]["test_fold_at_chosen_threshold"] = {
        "threshold": float(threshold),
        "alert_rate_pct": float(nearest["alert_rate_pct"]),
        "precision": float(nearest["precision"]),
        "recall": float(nearest["recall"]),
        "total_cost": float(nearest["total_cost"]),
    }

    # -- anomaly detection ------------------------------------------------
    logger.info("fitting anomaly detector")
    detector = AnomalyDetector().fit(features[split.train])
    anomaly_test = detector.score(features[split.test])
    report["evaluation"]["anomaly"] = {
        "isolation_forest": mt.ranking_metrics(y[split.test], anomaly_test),
        "note": (
            "Unsupervised and label-free, so far weaker than the classifier on "
            "known patterns. Its value is coverage of attacks absent from the "
            "training labels, which this dataset cannot demonstrate."
        ),
    }

    flags = statistical_anomaly_flags(features[split.test])
    report["evaluation"]["statistical_flags"] = {
        "flag_rates_pct": {
            c: round(float(flags[c].mean() * 100), 4)
            for c in flags.columns if c.startswith("flag_")
        },
        "fraud_rate_when_flagged_pct": {
            c: round(float(y[split.test][flags[c].to_numpy() == 1].mean() * 100), 4)
            if flags[c].sum() else None
            for c in flags.columns if c.startswith("flag_")
        },
    }

    # -- segmentation -----------------------------------------------------
    logger.info("segmenting cardholder behaviour")
    profiles = build_card_profiles(features[split.train])
    k_table = choose_k(profiles, range(2, 9))
    segmenter = BehavioralSegmenter(n_clusters=5).fit(profiles)
    labels = segmenter.predict(profiles)
    seg_desc = segmenter.describe(profiles, labels)

    seg_map = labels.to_dict()
    test_seg = features.loc[split.test, "card_id"].map(seg_map)
    seg_fraud = st.fraud_rate_by_group(
        features.loc[split.test].assign(segment=test_seg.fillna(-1).astype(int)), "segment"
    )
    report["evaluation"]["segmentation"] = {
        "k_selection": k_table.to_dict("records"),
        "k_chosen": 5,
        "k_rationale": (
            "Silhouette peaks at k=2, which is the usual outcome on heavy-tailed "
            "behavioural data and splits cards into little more than 'active' and "
            "'inactive'. k=5 was chosen because it is the largest k where every "
            "segment stays big enough to set a threshold on, and the segments "
            "describe recognisable populations. This is a judgement call, not an "
            "optimum."
        ),
        "profiles": seg_desc.reset_index().to_dict("records"),
        "fraud_rate_by_segment": seg_fraud.to_dict("records"),
    }

    # -- hypothesis testing ------------------------------------------------
    logger.info("running significance tests")
    report["evaluation"]["feature_tests"] = st.compare_distributions(
        features[split.train], FEATURE_COLUMNS
    ).head(15).to_dict("records")
    report["evaluation"]["foreign_vs_fraud"] = st.chi_square_independence(
        features[split.train], "is_foreign", "is_fraud"
    )

    # -- error analysis ------------------------------------------------------
    logger.info("analysing errors")
    errors = ea.classify_errors(features[split.test], test_prob, threshold)
    report["evaluation"]["error_breakdown_by_channel"] = (
        ea.error_breakdown(errors, "channel").reset_index().to_dict("records")
    )
    report["evaluation"]["missed_fraud_profile"] = (
        ea.missed_fraud_profile(errors).to_dict("records")
    )
    report["evaluation"]["false_positive_drivers"] = (
        ea.false_positive_drivers(errors).to_dict("records")
    )
    report["evaluation"]["root_cause"] = ea.root_cause_summary(errors)

    # -- explainability -------------------------------------------------------
    logger.info("computing global importance")
    imp, method = global_importance(clf, X[split.train], y[split.train],
                                    sample=2000 if use_raw else 4000)
    report["model"]["importance_method"] = method
    report["model"]["global_importance"] = imp.head(15).to_dict("records")

    # -- drift -----------------------------------------------------------------
    logger.info("checking drift")
    report["operations"]["score_drift_train_to_test"] = score_drift(
        scores["train"], scores["test"]
    )
    report["operations"]["feature_drift"] = (
        feature_drift_report(features[split.train], features[split.test], FEATURE_COLUMNS)
        .head(10).to_dict("records")
    )
    report["operations"]["performance_over_time"] = performance_over_time(
        features[split.test], scores["test"], freq="W"
    ).to_dict("records")

    # -- review queue ------------------------------------------------------------
    scored = score_batch(
        clf, ledger_test if ledger_test is not None else ledger.loc[split.test],
        calibrator=calibrator, encoder=encoder,
    )
    daily_rows = len(scored) / max(scored["timestamp"].dt.date.nunique(), 1)
    capacity = max(1, int(daily_rows * args.review_capacity_pct / 100))
    queue = build_review_queue(scored, daily_capacity=capacity)
    report["operations"]["review_queue"] = queue_summary(queue, scored)
    queue.head(500).to_csv(out_dir / "review_queue_sample.csv", index=False)

    # -- model artefact for the real-time service ------------------------------------
    # The bundle the API loads: model, calibrator and the validation-chosen
    # threshold, so /score makes the same decision the report describes.
    # Only the synthetic-schema model fits the API's online feature store, so
    # other sources write under their own name and never replace model.pkl.
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / (
        "model.pkl" if args.source == "synthetic" else f"model_{args.source}.pkl"
    )
    with open(artifact_path, "wb") as fh:
        pickle.dump(
            {"model": clf, "calibrator": calibrator, "threshold": float(threshold),
             "features": list(model_cols), "backend": clf.backend,
             "source": args.source, "encoder": encoder},
            fh,
        )
    logger.info("wrote model artefact to %s", artifact_path)

    # -- run metadata --------------------------------------------------------------
    report["run"] = {
        "completed_at": pd.Timestamp.now("UTC").isoformat(),
        "total_seconds": round(time.time() - t_start, 1),
        "python": platform.python_version(),
        # Paths relative to the repo, so the report does not record a machine's layout.
        "argv": {
            k: (_relative(v) if k in ("data_dir", "out", "artifact_dir") else v)
            for k, v in vars(args).items()
        },
        "packages": _package_versions(),
    }

    path = out_dir / "metrics.json"
    path.write_text(json.dumps(report, indent=2, default=_json_safe))
    logger.info("wrote %s (%.1fs total)", path, report["run"]["total_seconds"])
    return report


def _relative(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _package_versions() -> dict:
    import importlib.metadata as md

    out = {}
    for p in ["numpy", "pandas", "scikit-learn", "scipy", "xgboost", "lightgbm",
              "shap", "pyspark", "fastapi", "statsmodels"]:
        try:
            out[p] = md.version(p)
        except Exception:  # noqa: BLE001
            out[p] = "not installed"
    return out


if __name__ == "__main__":
    main()
