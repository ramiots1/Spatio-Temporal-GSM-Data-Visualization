"""Model explanations: forecast contributions are additive and exact, anomaly top-k reasons extend the main reason."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import explain as X
from src import ml_anomaly as A
from src.ml_forecast import FEATURES


def _toy_model():
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    df.loc[rng.random(400) < 0.1, "lag1"] = np.nan                        # NaN features, as in the panel
    y = 2 * df.roll7.fillna(0) + df.nb_lag1 - 0.5 * df.weekend + rng.normal(scale=0.1, size=400)
    return lgb.LGBMRegressor(n_estimators=60, num_leaves=15, random_state=0, verbose=-1).fit(df, y), df


def test_forecast_contributions_plus_bias_sum_to_the_prediction():
    m, df = _toy_model()
    contrib, bias = X.contributions(m, df)
    assert contrib.shape == (len(df), len(FEATURES))
    assert np.allclose(contrib.sum(axis=1) + bias, m.predict(df), atol=1e-9)
    assert np.allclose(bias, bias[0])                                       # the bias is the model's average output


def test_saved_forecast_contributions_reconcile_with_forecast_parquet():
    p = C.PROCESSED_DIR / "forecast_contrib.parquet"
    if not p.exists():
        pytest.skip("pipeline output not built")
    ct = pd.read_parquet(p)
    fc = pd.read_parquet(C.PROCESSED_DIR / "forecast.parquet", columns=["h3_int", "date", "is_future", "predicted"])
    assert len(ct) == len(fc)
    s = ct[[f"c_{f}" for f in FEATURES]].sum(axis=1) + ct.bias
    assert np.allclose(s, ct.raw, atol=1e-4)                                # float32 storage
    j = ct.merge(fc, on=["h3_int", "date", "is_future"])
    assert len(j) == len(fc)
    assert np.allclose(np.maximum(j.raw, 0), j.predicted, atol=1e-5)        # predicted = max(raw, 0)


def test_top_contributions_phrases():
    c = pd.Series({"roll7": 0.84, "nb_lag1": 0.3, "weekday": -0.1, "lag1": 0.001})
    v = pd.Series({"roll7": 3.1, "nb_lag1": 0.5, "weekday": 4.0, "lag1": 2.0})
    top = X.top_contributions(c, v, k=3)
    assert [f for f, *_ in top] == ["roll7", "nb_lag1", "weekday"]
    assert top[0][2] == "7-day mean share 3.10% (+0.84 pp)"
    assert top[2][2] == "weekday Fri (-0.10 pp)"
    assert X.fmt_value("weekday", 4.5) == ""                                # an averaged weekday has no single value
    assert X.pp(0.001) == "+0.001 pp"


def test_anomaly_top_k_reasons_extend_the_main_reason():
    rng = np.random.default_rng(1)
    cols = ["log_duration", "log_displacement", "speed", "log_cell_density"]
    df = pd.DataFrame(rng.normal(size=(200, 4)), columns=cols)
    df.iloc[5, 2] = np.nan
    med, scale = A.robust_stats(df.fillna(0), cols)
    r1, z1 = A.main_reason(df, cols, med, scale)
    r, z = X.top_k_reasons(df, cols, med, scale, k=3)
    assert (r[:, 0] == r1).all() and np.allclose(z[:, 0], z1)
    assert (np.abs(z[:, 0]) >= np.abs(z[:, 1])).all() and (np.abs(np.nan_to_num(z[:, 1])) >= np.abs(np.nan_to_num(z[:, 2]))).all()
    assert "speed" not in r[5]                                               # a NaN feature ranks last (4th of 4)
