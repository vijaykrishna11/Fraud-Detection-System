"""IEEE-CIS path: loader on a small IEEE-shaped file, and encoder hygiene.

The real dataset needs a Kaggle download, so these tests build a tiny file
with the real column names and dtypes. They check plumbing and leakage, not
model quality.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import CANONICAL_COLUMNS, load_transactions  # noqa: E402
from src.features.behavioral import FEATURE_COLUMNS, build_features, feature_matrix  # noqa: E402
from src.features.ieee import IEEEFeatureEncoder, raw_columns  # noqa: E402


def _write_ieee(dirpath: Path, n: int = 600, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    dt = np.sort(rng.integers(86_400, 86_400 * 30, n))
    tx = pd.DataFrame({
        "TransactionID": np.arange(3_000_000, 3_000_000 + n),
        "isFraud": (rng.random(n) < 0.05).astype(int),
        "TransactionDT": dt,
        "TransactionAmt": np.round(rng.lognormal(4, 1, n), 3),
        "ProductCD": rng.choice(list("WCR"), n),
        "card1": rng.integers(1000, 1030, n),
        "card4": rng.choice(["visa", "mastercard", None], n),
        "addr1": np.where(rng.random(n) < 0.2, np.nan, rng.integers(100, 110, n)),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
        "R_emaildomain": rng.choice(["gmail.com", None], n),
        "C1": rng.poisson(1, n),
        "D1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 200, n)),
        "D15": rng.integers(0, 200, n),
        "M4": rng.choice(["M0", "M2", None], n),
        "V1": rng.random(n),
        "V2": rng.random(n),
        "not_an_ieee_column": rng.random(n),
    })
    tx.to_csv(dirpath / "train_transaction.csv", index=False)
    ident = tx[["TransactionID"]].sample(frac=0.3, random_state=1).sort_values("TransactionID")
    ident["id_01"] = rng.normal(size=len(ident))
    ident["id_12"] = rng.choice(["Found", "NotFound"], len(ident))
    ident["DeviceType"] = rng.choice(["desktop", "mobile", None], len(ident))
    ident["DeviceInfo"] = rng.choice(["Windows", "iOS Device", None], len(ident))
    ident.to_csv(dirpath / "train_identity.csv", index=False)


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    d = tmp_path_factory.mktemp("ieee")
    _write_ieee(d)
    return load_transactions("ieee", data_dir=d)


def test_loader_keeps_canonical_and_allow_listed_raw_columns(ledger):
    assert set(CANONICAL_COLUMNS) <= set(ledger.columns)
    assert "not_an_ieee_column" not in ledger.columns
    assert "TransactionDT" not in ledger.columns  # a clock, not a feature
    for c in ["C1", "D1", "M4", "V1", "id_01", "id_12", "DeviceType", "R_emaildomain"]:
        assert c in ledger.columns
    assert ledger["timestamp"].is_monotonic_increasing


def test_card_key_never_missing(ledger):
    # A missing addr1 or D1 must not turn the whole key into NaN, which
    # groupby would silently drop from every behavioural aggregate.
    assert ledger["card_id"].notna().all()
    assert ledger["card_id"].str.contains("_NA").any()
    build_features(ledger[CANONICAL_COLUMNS])  # must not raise


def test_loader_can_leave_out_v_columns(tmp_path):
    _write_ieee(tmp_path)
    df = load_transactions("ieee", data_dir=tmp_path, include_v=False)
    assert not [c for c in df.columns if c.startswith("V")]


def test_encoder_is_fitted_on_training_rows_only(ledger):
    train = ledger.iloc[:300]
    enc = IEEEFeatureEncoder().fit(train)
    later = ledger.iloc[300:].copy()
    later["P_emaildomain"] = "first-seen-in-test.com"
    out = enc.transform(later)
    # Unseen category: code -1, frequency 0, as it would be in production.
    assert (out["P_emaildomain_code"] == -1).all()
    assert (out["P_emaildomain_freq"] == 0).all()
    # Frequencies are training-fold shares, not recomputed on the new rows.
    expected = train["card1"].value_counts(normalize=True)
    got = enc.transform(train)["card1_freq"].to_numpy()
    np.testing.assert_allclose(got, train["card1"].map(expected).to_numpy(), rtol=1e-6)


def test_encoder_keeps_missing_values_missing(ledger):
    enc = IEEEFeatureEncoder().fit(ledger)
    out = enc.transform(ledger)
    miss = ledger["card4"].isna().to_numpy()
    assert np.isnan(out["card4_code"].to_numpy()[miss]).all()
    assert not np.isnan(out["card4_code"].to_numpy()[~miss]).any()


def test_encoder_output_is_row_local(ledger):
    """Transforming a prefix gives the same rows as transforming everything."""
    enc = IEEEFeatureEncoder().fit(ledger.iloc[:300])
    full = enc.transform(ledger)
    part = enc.transform(ledger.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[:200], part)


def test_d_columns_are_normalised_to_event_day(ledger):
    enc = IEEEFeatureEncoder().fit(ledger)
    out = enc.transform(ledger)
    assert "D15_norm" in out.columns and "D15" not in out.columns
    day = ((ledger["timestamp"] - pd.Timestamp("2017-12-01")).dt.total_seconds() // 86_400)
    np.testing.assert_allclose(out["D15_norm"], day - ledger["D15"], rtol=1e-5)


def test_feature_matrix_keeps_behavioural_columns_unchanged(ledger):
    feats = build_features(ledger[CANONICAL_COLUMNS])
    enc = IEEEFeatureEncoder().fit(ledger)
    wide = pd.concat([feats, enc.transform(ledger)], axis=1)
    cols = FEATURE_COLUMNS + enc.feature_names_
    X = feature_matrix(wide, cols)
    assert list(X.columns) == cols
    pd.testing.assert_frame_equal(X[FEATURE_COLUMNS], feature_matrix(feats))
    assert X[enc.feature_names_].isna().any().any()  # NaNs passed through


def test_raw_column_allow_list():
    cols = ["TransactionAmt", "card1", "C14", "D9", "M9", "V339", "id_38", "DeviceInfo",
            "TransactionDT", "isFraud", "card7", "V", "extra"]
    assert raw_columns(cols) == ["TransactionAmt", "card1", "C14", "D9", "M9", "V339",
                                 "id_38", "DeviceInfo"]


def test_training_path_imports_without_pyspark():
    """PySpark is optional: the loader and the pipeline must not need it."""
    code = (
        "import sys; sys.modules['pyspark'] = None; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import src.data.loaders, src.features.ieee, src.serving.batch; "
        "import runpy; runpy.run_path("
        f"{str(ROOT / 'pipelines' / 'run_training.py')!r}, run_name='not_main')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_api_refuses_a_model_trained_on_raw_columns(tmp_path):
    import pickle

    from src.serving.api import load_artifact

    path = tmp_path / "model_ieee.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"model": None, "features": FEATURE_COLUMNS + ["C1"], "source": "ieee"}, fh)
    with pytest.raises(ValueError, match="behavioural features"):
        load_artifact(path)
