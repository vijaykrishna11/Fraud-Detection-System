"""
Spark / pandas feature parity.

The Spark path in ``src/features/spark_features.py`` exists so the feature
definitions survive the move to a cluster. That is only true if it computes
the *same* features, and window-boundary or calendar differences between the
two engines are silent: both run, both look plausible, only metrics move.

This test builds one ledger both ways and asserts every model feature agrees
row by row. It found two real bugs when first written: ``day_of_week`` was
offset by a day (Spark counts Sunday as 1), which made ``is_weekend`` fire on
Fridays, and the pandas z-score blew up on cards with constant prior amounts.

Skipped when PySpark or a Java runtime is unavailable.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pyspark = pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("no Java runtime for Spark", allow_module_level=True)

from src.data.loaders import load_transactions  # noqa: E402
from src.features.behavioral import FEATURE_COLUMNS, build_features  # noqa: E402
from src.features.spark_features import build_spark_features  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("feature-parity")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def both(spark):
    ledger = load_transactions("synthetic", n_cards=300, n_days=30, seed=7)
    pandas_feats = build_features(ledger).set_index("transaction_id")

    # Spark wants real nulls, not float NaN, in string columns.
    sdf_in = ledger.copy()
    for col in sdf_in.columns:
        if col != "timestamp" and not pd.api.types.is_numeric_dtype(sdf_in[col]):
            sdf_in[col] = sdf_in[col].astype(object).where(sdf_in[col].notna(), None)
    spark_feats = (
        build_spark_features(spark.createDataFrame(sdf_in))
        .select("transaction_id", *FEATURE_COLUMNS)
        .toPandas()
        .set_index("transaction_id")
        .loc[pandas_feats.index]
    )
    return pandas_feats[FEATURE_COLUMNS].astype(float), spark_feats.astype(float)


@pytest.mark.parametrize("column", FEATURE_COLUMNS)
def test_feature_matches(both, column):
    pandas_feats, spark_feats = both
    a, b = pandas_feats[column].to_numpy(), spark_feats[column].to_numpy()
    bad = ~np.isclose(a, b, rtol=1e-6, atol=1e-6)
    assert not bad.any(), (
        f"{column}: {bad.sum()} of {len(a)} rows differ, "
        f"e.g. pandas={a[bad][:3].tolist()} spark={b[bad][:3].tolist()}"
    )


def test_weekend_is_saturday_and_sunday(both):
    pandas_feats, spark_feats = both
    for feats in (pandas_feats, spark_feats):
        weekend_days = set(feats.loc[feats["is_weekend"] == 1, "day_of_week"].unique())
        assert weekend_days <= {5.0, 6.0}
