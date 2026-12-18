"""Time views: partial days, rolling mean, 'vs typical day', weekday alignment, weekday x hour normalisation, horizon."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.time_stats import day_quality


def test_day_quality_flags_partial_days_never_missing_ones():
    dates = pd.date_range("2024-01-07", periods=35, freq="D")                    # 5 weeks, Sunday first
    rows = np.where(np.isin(dates.weekday, C.WEEKEND_DAYS), 20_000, 60_000).astype(float)
    rows[3] = 6_000                                                               # Wednesday at 10% of a typical Wednesday
    rows[5] = 3_000                                                               # Friday at 15% of a typical Friday
    has = np.ones(35, bool)
    has[10] = False                                                               # no file: "no data", never "partial"
    d = pd.DataFrame({"date": dates, "has_file": has, "n_raw_rows": np.where(has, rows, np.nan)})
    q = day_quality(d)
    assert q.is_partial.tolist() == [i in (3, 5) for i in range(35)]
    assert np.isnan(q.row_ratio.iloc[10]) and q.row_ratio.iloc[3] == pytest.approx(0.1)


processed = pytest.mark.skipif(not (C.PROCESSED_DIR / "day_quality.parquet").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def cube():
    from dashboard.query import Cube
    return Cube()


@processed
def test_partial_days_and_duration_tables_reconcile(cube):
    assert cube.partial_day.sum() == 14 and not (cube.partial_day & ~cube.day_has).any()
    # durations: the same events as the timeline, minus the 107 without a TotalDuration
    assert cube.ev.sum() - cube.dur_n.sum() == 107


@processed
def test_rolling_mean_skips_missing_and_partial_days(cube):
    ev = cube.daily_series()["ev"]
    r = cube.rolling_mean(ev)
    i = int(np.where(cube.day_ok)[0][100])
    win = np.arange(i - C.ROLLING_DAYS + 1, i + 1)
    assert r[i] == pytest.approx(ev[win][cube.day_ok[win]].mean())
    oct1 = (pd.Timestamp("2023-10-08") - cube.origin).days                       # inside the Oct-Nov gap
    assert np.isnan(r[oct1])                                                       # a gap, never a mean of zeros
    dec14 = (pd.Timestamp("2023-12-14") - cube.origin).days                       # 7 days of the December hole
    assert np.isnan(r[dec14 + 2])                                                  # < ROLLING_MIN_DAYS usable days
    hw = {(w, h) for w in (6, 0, 1, 2) for h in range(7, 13)}                      # Sun-Wed 07-12 h
    evh = cube.daily_series(hw)["ev"]
    rh = cube.rolling_mean(evh, hw=hw)
    j = int(np.where(cube.day_ok & cube.day_in_hw(hw))[0][100])
    win = np.arange(j - C.ROLLING_DAYS + 1, j + 1)
    use = cube.day_ok[win] & cube.day_in_hw(hw)[win]
    assert rh[j] == pytest.approx(evh[win][use].mean())                            # unselected weekdays are not zeros


@processed
def test_typical_ratio_uses_the_past_only_and_skips_partial(cube):
    ev = cube.daily_series()["ev"]
    ratio, exp = cube.typical_ratio(ev)
    assert np.isnan(ratio[cube.partial_day]).all() and np.isnan(ratio[~cube.day_has]).all()
    ev2 = ev.copy()
    ev2[300:] *= 10                                                                # change the future only
    r2, _ = cube.typical_ratio(ev2)
    np.testing.assert_array_equal(np.isnan(ratio[:300]), np.isnan(r2[:300]))
    assert np.allclose(ratio[:300][np.isfinite(ratio[:300])], r2[:300][np.isfinite(r2[:300])])
    assert 0.9 < np.nanmedian(ratio) < 1.1


@processed
def test_period_b_is_aligned_to_a_by_weekday(cube):
    A = (cube.hour_of("2023-03-01"), cube.hour_of("2023-03-30") + 24)            # Wed -> Thu, 30 days
    B = cube.align_weekday(A, (cube.hour_of("2024-03-01"), cube.hour_of("2024-03-30") + 24))
    assert cube.ts(B[0]).weekday() == cube.ts(A[0]).weekday() and B[1] - B[0] == A[1] - A[0]
    wd = lambda P: np.bincount(cube.wd[P[0]:P[1]:24], minlength=7)
    np.testing.assert_array_equal(wd(A), wd(B))                                    # same weekdays in both periods
    assert B[1] <= cube.n_hours
    end = cube.align_weekday(A, (cube.n_hours - 24 * 3, cube.n_hours))             # would run past the last file
    assert end[1] <= cube.n_hours and end[1] - end[0] == A[1] - A[0]


@processed
def test_comparison_totals_leave_partial_days_out(cube):
    dec = (cube.hour_of("2023-12-03"), cube.hour_of("2023-12-23") + 24)
    a, b = cube.totals(dec), cube.totals(dec, skip_partial=True)
    assert a["days_partial"] == 7 and a["days_data"] - b["days_data"] == 7 and b["events"] < a["events"]


@processed
def test_weekday_hour_share_rows_sum_to_one_and_exclude_partial(cube):
    from dashboard import charts
    f = charts.heatmap(cube, None, None, None, "share", "t")
    z = np.array(f["data"][0]["z"], dtype=float)
    assert z.shape == (7, 24) and np.allclose(np.nansum(z, axis=1), 1)
    assert f["layout"]["xaxis"]["tickvals"] == list(range(24))                      # all 24 hours labelled
    n = cube.heat(None)["n"]
    assert n.sum() == cube.ok.sum() < cube.has.sum()                                # partial-day hours not in the denominators
    d = charts.heatmap(cube, None, None, None, "dur", "t")
    assert 1 < np.nanmedian(np.array(d["data"][0]["z"], dtype=float)) < 10           # minutes per event


@processed
def test_calendar_default_is_diverging_ratio(cube):
    from dashboard import charts, viz
    f = charts.calendar(cube, None, None, None, "typ", "t")
    hm = f["data"][0]
    assert hm["zmin"] == -hm["zmax"] and hm["colorscale"][3][1] == viz.DIVERGING[3]   # centred on x1 = neutral grey
    assert np.nansum(np.array(f["data"][1]["z"], dtype=float)) == 62                  # no-data cells
    z = np.array(hm["z"], dtype=float)
    assert np.isfinite(z).sum() == 278                                               # the days with a baseline (= surge step)


@processed
def test_detail_has_rolling_mean_and_minutes_per_event(cube):
    from dashboard import charts
    f, grain = charts.detail(cube, None, None, None, "t")
    names = [t["name"] for t in f["data"]]
    assert grain == "daily" and "7-day mean" in names and "mean min / event" in names and "partial day" in names
    assert not any("outage" in n for n in names)                                     # minutes/day panel replaced
    A = (cube.hour_of("2023-03-01"), cube.hour_of("2023-03-30") + 24)
    B = cube.align_weekday(A, (cube.hour_of("2024-03-01"), cube.hour_of("2024-03-30") + 24))
    f, grain = charts.detail(cube, None, None, {"A": A, "B": B}, "t")
    assert "aligned by weekday" in grain and f["layout"]["xaxis2"]["ticktext"][0].startswith("day 1 · Wed")


@processed
def test_horizon_rows_relative_to_own_median(cube):
    from dashboard import charts
    counts = np.where(cube.day_has, 10.0, 0.0)
    counts[cube.day_ok.nonzero()[0][:5]] = 40.0                                    # 4x the median on 5 days
    v, med = charts.horizon_values(counts, cube.day_ok)
    assert med == 10 and np.nanmax(v) == 2 and np.isnan(v[~cube.day_ok]).all()
    f = charts.horizon(cube, [{"h3": "87abc", "label": "1. Somewhere", "counts": counts}], None, "t")
    hit = f["data"][-1]
    assert hit["customdata"][0] == "87abc" and len(hit["x"]) == cube.n_days          # one click target per day
    assert any(t["name"] == "no data" for t in f["data"]) and any(t["name"] == "partial day" for t in f["data"])
