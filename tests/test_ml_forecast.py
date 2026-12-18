"""ML step B: forecast features use only past days, keep missing days missing, and the panel table lines up."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import ml_forecast as F


def _grid(n_cells=5, n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.poisson(20, (n_cells, n_days)).astype(float)
    has = np.ones(n_days, bool)
    has[[20, 21, 35]] = False                                   # days without a file
    E[:, ~has] = np.nan
    total = np.where(has, np.nansum(E, axis=0), np.nan)
    return E, has, total


def test_share_is_nan_without_file_and_sums_to_100():
    E, has, total = _grid()
    S = F.share_matrix(E, total)
    assert np.isnan(S[:, ~has]).all()
    assert np.allclose(np.nansum(S[:, has], axis=0), 100)


def test_features_never_look_at_the_target_day_or_later():
    E, has, total = _grid()
    S = F.share_matrix(E, total)
    nb = [np.array([j for j in range(5) if j != i]) for i in range(5)]
    a = F.feature_cube(S, E, nb)
    S2, E2 = S.copy(), E.copy()
    t = 40
    S2[:, t:] = 99.0                                            # change day t and every later day
    E2[:, t:] = 0.0
    b = F.feature_cube(S2, E2, nb)
    for k in a:
        np.testing.assert_array_equal(a[k][:, :t + 1], b[k][:, :t + 1], err_msg=k)   # column t uses days < t only


def test_missing_days_propagate_as_nan_not_zero():
    E, has, total = _grid()
    S = F.share_matrix(E, total)
    f = F.feature_cube(S, E, [np.array([1]), np.array([0]), np.array([0]), np.array([0]), np.array([0])])
    assert np.isnan(f["lag1"][:, 21]).all() and np.isnan(f["lag1"][:, 22]).all()     # day 20 / 21 had no file
    assert np.isnan(f["lag7"][:, 27]).all()
    assert np.isnan(f["nb_lag1"][:, 22]).all()
    # a rolling mean skips missing days instead of counting them as 0
    t = 22
    win = S[:, t - 7:t]
    np.testing.assert_allclose(f["roll7"][:, t], np.nanmean(win, axis=1))


def test_rolling_mean_needs_minimum_days_with_a_file():
    S = np.full((1, 20), np.nan)
    S[0, [10, 11]] = 1.0                                        # only 2 days with data in the window
    r = F._roll(S, 7, C.FC_ROLL_MIN[7], "mean")
    assert np.isnan(r[0, 12])


def test_days_since_last_event():
    E = np.array([[0, 3, 0, 0, np.nan, 0, 2, 0]], float)
    d = F.days_since(E)
    assert np.isnan(d[0, 0]) and np.isnan(d[0, 1])
    assert d[0, 2] == 1 and d[0, 5] == 4 and d[0, 7] == 1


def test_calendar_flags():
    cal = F.calendar(pd.date_range("2024-03-08", "2024-03-12"))
    assert cal.loc["2024-03-08", "weekend"] == 1 and cal.loc["2024-03-10", "weekend"] == 0
    assert cal.loc["2024-03-11", "ramadan"] == 1 and cal.loc["2024-03-10", "ramadan"] == 0
    assert F.calendar(pd.DatetimeIndex(["2024-01-01"])).holiday.iloc[0] == 1


def test_precision_at_k():
    df = pd.DataFrame({"date": ["d"] * 4, "cell_i": [0, 1, 2, 3], "target": [4, 3, 2, 1], "pred": [1, 3, 2, 4]})
    assert F.precision_at_k(df, "pred", 2) == 0.5


needs = pytest.mark.skipif(not (C.PROCESSED_DIR / "forecast.parquet").exists(), reason="run src.ml_forecast first")


@needs
def test_forecast_output_shape_and_split():
    f = pd.read_parquet(C.PROCESSED_DIR / "forecast.parquet")
    assert f[~f.is_future].date.min() >= pd.Timestamp(C.FC_TEST_START)
    assert f[f.is_future].actual.isna().all() and f[f.is_future].horizon.max() == C.FC_HORIZON
    assert (f.p10 <= f.p90 + 1e-9).all() and (f.predicted >= 0).all()


@needs
def test_forecast_layer_and_inspector_curve():
    from dashboard import app as A
    day = str(A.FC_DAYS[0])[:10]
    tr, n = A.fc_traces(day)
    assert n > 1000 and tr[0]["colorscale"] == A.viz.seq_colorscale()
    assert "model estimate" in tr[0]["hovertemplate"]
    # no sparse cell is forecast on the map
    conf = A.DATA[C.FC_RES].set_index("h3").confidence
    assert not conf.reindex(tr[0]["locations"]).eq("sparse").any()
    top = A.fc_top10()
    assert len(top) == C.TOP_FC_N
    fig = A.fc_figure(int(top.h3_int.iloc[0]))
    assert {t["name"] for t in fig["data"]} == {"p10-p90", "predicted", "actual"}


def test_inspector_selects_derived_resolutions_through_children():
    import h3.api.basic_int as h3i
    from dashboard import inspector
    c9 = h3i.latlng_to_cell(36.75, 3.05, 9)
    c6, c8 = h3i.cell_to_parent(c9, 6), h3i.cell_to_parent(c9, 8)
    w6, w8 = inspector.cell_condition(6, c6), inspector.cell_condition(8, c8)
    assert w6.startswith("h3_r9 IN") and str(c9) in w6 and w6.count(",") == 342
    assert w8.startswith("h3_r9 IN") and str(c9) in w8
    assert inspector.cell_condition(7, h3i.cell_to_parent(c9, 7)).startswith("h3_r7 =")
