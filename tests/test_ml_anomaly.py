"""ML step A: anomaly features handle missing coordinates / durations, never read segment_class, and rank a planted outlier."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import ml_anomaly as A


def _events(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    dur = rng.lognormal(4.5, 1.0, n).round()
    disp = rng.lognormal(6, 1.5, n)
    d = pd.DataFrame({
        "event_id": np.arange(n), "start_dt": pd.Timestamp("2023-05-01") + pd.to_timedelta(rng.integers(0, 86400 * 30, n), "s"),
        "duration_s": dur, "duration_check_s": dur, "displacement_m": disp,
        "implied_speed_kmh": disp / 1000 / (np.maximum(dur, 1) / 3600), "h3_r7": rng.integers(1, 50, n),
        "flag_duplicate": False, "flag_hotspot": False})
    d.loc[:499, ["displacement_m", "implied_speed_kmh"]] = np.nan          # one coordinate only -> non-spatial
    d.loc[500, "duration_s"] = np.nan                                       # no TotalDuration -> not scored
    return d


def test_split_masks_partition_scored_events():
    d = _events()
    sp, ns = A.split_mask(d)
    assert not (sp & ns).any()
    assert ns[:500].all() and not sp[:500].any()
    assert not sp[500] and not ns[500]                                      # no duration: in neither model
    assert (sp | ns).sum() == len(d) - 1


def test_features_nan_only_where_undefined():
    d = _events()
    dens = pd.Series(np.arange(1, 50) * 10.0, index=np.arange(1, 50))
    X = A.build_features(d, dens, speed_clip=500)
    sp, ns = A.split_mask(d)
    assert not X.loc[sp, A.SPATIAL].isna().any().any()
    assert not X.loc[ns, A.NONSPATIAL].isna().any().any()
    assert X.loc[ns, ["log_displacement", "speed", "log_cell_density", "cls_stationary"]].isna().all().all()
    assert X.speed.max() <= 500
    # one-hot classes partition the located events
    assert (X.loc[sp, [f"cls_{c}" for c in A.CLASSES]].sum(axis=1) == 1).all()


def test_unknown_cell_gets_zero_density_not_nan():
    d = _events(50)
    X = A.build_features(d, pd.Series(dtype=float), speed_clip=500)
    sp, _ = A.split_mask(d)
    assert (X.loc[sp, "log_cell_density"] == 0).all()


def test_features_do_not_use_rule_based_class():
    d = _events(200)
    a = A.build_features(d.assign(segment_class="stationary"), pd.Series(dtype=float), 500)
    b = A.build_features(d.assign(segment_class="anomalous"), pd.Series(dtype=float), 500)
    pd.testing.assert_frame_equal(a, b)
    assert "segment_class" not in A.READ_COLS


def test_features_are_per_event_no_cross_row_leakage():
    d = _events(300)
    dens = pd.Series(5.0, index=np.arange(1, 50))
    full = A.build_features(d, dens, 500)
    head = A.build_features(d.iloc[:100], dens, 500)
    pd.testing.assert_frame_equal(full.iloc[:100], head)


def test_reason_and_isolation_forest_flag_planted_outlier():
    from sklearn.ensemble import IsolationForest
    d = _events()
    d.loc[1000, ["displacement_m", "implied_speed_kmh", "duration_s", "duration_check_s"]] = [600_000, 43_200, 50, 50]
    dens = pd.Series(100.0, index=np.arange(1, 50))
    X = A.build_features(d, dens, speed_clip=float(d.implied_speed_kmh.quantile(0.9999)))
    sp, _ = A.split_mask(d)
    Xs = X.loc[sp, A.SPATIAL]
    m = IsolationForest(n_estimators=100, random_state=C.SEED).fit(Xs.to_numpy(np.float32))
    s = pd.Series(-m.score_samples(Xs.to_numpy(np.float32)), index=Xs.index)
    assert s.rank(ascending=False)[1000] <= 0.01 * len(s)               # in the top 1 %
    rc = [c for c in A.SPATIAL if c in A.REASON_FEATURES]
    med, sc = A.robust_stats(Xs, rc)
    name, z = A.main_reason(Xs.loc[[1000]], rc, med, sc)
    assert name[0] in ("speed", "log_displacement") and z[0] > 3


needs_scores = pytest.mark.skipif(not (C.PROCESSED_DIR / "anomaly_points.parquet").exists(), reason="run src.ml_anomaly first")


@needs_scores
def test_model_layer_respects_slider_and_time_filter():
    from dashboard import app as App
    sel = {"rng": None, "hw": None, "n": 0}
    view = ("all",)
    fl = App.parse_filters(list(C.SEGMENT_CLASSES), list(C.DURATION_CLASSES_ALL), ["sparse"])
    t0, i0 = App.layer_traces(None, view, fl, ["ml"], 0)
    t3, i3 = App.layer_traces(None, view, fl, ["ml"], 3)
    assert i0["ml"]["n"] > i3["ml"]["n"] > 0
    # 1 % of each model, located analysis-set events only -> about 1 % of the located events
    assert 0.5 * 0.01 * 16e6 < i0["ml"]["n"] < 1.5 * 0.01 * 16e6
    colors = {t["marker"]["color"] for t in t0}
    assert colors <= set(C.ANOMALY_COLORS) and not colors & set(App.viz.SEQ7)
    assert all("model estimate" in t["text"][0] for t in t0)
