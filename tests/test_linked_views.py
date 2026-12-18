"""Filter engine + chart builders (need data/processed from `python -m src.aggregate`; skipped otherwise)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from dashboard import viz
from src import config as C

pytestmark = pytest.mark.skipif(not (C.PROCESSED_DIR / "timeline_hourly.parquet").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def cube():
    from dashboard.query import Cube
    return Cube()


def test_full_totals_match_daily(cube):
    d = pd.read_parquet(C.PROCESSED_DIR / "daily.parquet")
    t = cube.totals(None)
    assert t["events"] == d.n_events.sum()
    assert t["unlocated"] == d.n_events_unlocated.sum()
    assert t["days_data"] == int(d.has_file.sum()) and t["days_total"] == len(d)
    assert t["outage_h"] * 60 == pytest.approx(d.outage_minutes.sum())


def test_days_without_file_are_no_data_not_zero(cube):
    d = pd.read_parquet(C.PROCESSED_DIR / "daily.parquet")
    miss = np.where(~d.has_file.to_numpy())[0][0]
    t = cube.totals((miss * 24, miss * 24 + 24))
    assert t["days_data"] == 0 and t["data_hours"] == 0          # no hours with data: unknown
    ser = cube.hourly_series(miss * 24, miss * 24 + 24)
    assert not ser["has"].any()


def test_weekday_hour_filter_partitions_the_total(cube):
    full = cube.totals(None)["events"]
    parts = sum(cube.totals(None, {(w, h)})["events"] for w, h in itertools.product(range(7), range(24)))
    assert parts == full


def test_range_filter_is_additive(cube):
    a, b, c = 24 * 40, 24 * 100, 24 * 200
    assert cube.totals((a, b))["events"] + cube.totals((b, c))["events"] == cube.totals((a, c))["events"]


def test_window_cells_reconcile():
    import dashboard.app as app
    cube = app.CUBE
    full = cube.window(None, None, 7)
    assert full["n"].sum() == app.DATA[7].event_count.sum()
    r5 = cube.window(None, None, 5)
    assert r5["n"].sum() == app.DATA[5].event_count.sum()
    assert (full["days"] <= app.DATA[7].distinct_active_days.to_numpy()).all()
    w = cube.window((24 * 60, 24 * 70), {(1, 8), (1, 9)}, 7)
    assert w["n"].sum() <= w["total"] + 1e-9


def test_confidence_cap_for_short_windows():
    from dashboard.query import confidence
    # 1 day of data: a cell with 30 events on that day is "high" (the 10-day rule cannot apply); few events stay sparse
    assert list(confidence([30, 12, 2], [1, 1, 1], 1)) == ["high", "medium", "sparse"]
    assert list(confidence([30], [3], 334)) == ["medium"]


def test_charts_build_and_show_gaps(cube):
    from dashboard import charts
    ov = charts.overview(cube, (24 * 10, 24 * 20), None, None, "t")
    assert any(t["name"] == "no data" and len(t["x"]) == 62 for t in ov["data"])           # 62 missing days, hatched
    dt, grain = charts.detail(cube, (24 * 60, 24 * 61), None, None, "t")
    assert grain == "hourly" and len(dt["data"][0]["x"]) == 24
    dt, grain = charts.detail(cube, (24 * 60, 24 * 60 + 100), None, None, "t")
    assert grain == "daily"
    cal = charts.calendar(cube, None, None, None, "ev", "t")
    assert np.nansum(np.array(cal["data"][1]["z"], dtype=float)) == 62                      # grey "no data" cells
    hm = charts.heatmap(cube, None, {(1, 8)}, None, "share", "t")
    assert hm["data"][2]["x"] == [8] and hm["data"][1]["selectedpoints"] == [2 * 24 + 8]    # rows: Sun, Mon, Tue ... so Tue = row 2
    assert charts.hw_label({(0, 8), (0, 9), (1, 8), (1, 9)}) == "Mon, Tue · 08-09 h"


def test_compare_shares_are_normalised():
    # a period with twice the fleet activity but the same spatial pattern must show NO change
    a, b = np.array([10, 30, 60]), np.array([20, 60, 120])
    l2 = viz.log2_share_ratio(a, b, a.sum(), b.sum(), pseudo=0)
    assert np.allclose(l2, 0)
    assert (viz.diverging_class(l2) == 3).all()                                             # the grey middle class
    # raw counts would have said "x2 everywhere"
    assert np.allclose(np.log2(b / a), 1)


def test_diverging_palette_is_cvd_separable():
    d = viz.DIVERGING
    for mode in ("normal", "protan", "deutan", "tritan"):
        assert min(viz.delta_e(d[i], d[i + 1], mode) for i in range(6)) >= 8
    lightness = [viz._lab(c, "normal")[0] for c in d]
    assert lightness[0] > lightness[1] > lightness[2] > lightness[3] < lightness[4] < lightness[5] < lightness[6]  # dark UI: bigger change = brighter


def test_map_views_window_compare_and_empty():
    import dashboard.app as app
    win = ("win", (24 * 60, 24 * 90), frozenset({(1, 8), (1, 9)}), None)
    fig, res, n, note, breaks, extra = app.make_figure(9, None, win)          # r9 has no per-hour data -> r7
    assert res == 7 and "down to r7" in note and n > 0 and breaks is not None
    cmp_ = ("cmp", (0, 24 * 30), (24 * 365, 24 * 395), None, None)
    fig, res, n, note, breaks, extra = app.make_figure(7, None, cmp_)
    assert n == extra["drawn"] > 0 and all(t["marker"]["opacity"] > 0.85 for t in fig["data"] if t["type"] == "choroplethmap")
    empty = ("win", (24 * 240, 24 * 250), None, None)                               # Oct 2023: no files
    fig, res, n, *_ = app.make_figure(5, None, empty)
    assert n == 0                                                            # nothing drawn: unknown, not zero
