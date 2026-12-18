"""ML step C: weekday baseline has no leakage, keeps missing days missing, and finds an injected surge."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import ml_surges as S


def _daily(n=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-03-01", periods=n, freq="D")
    wd = dates.weekday
    base = np.where(np.isin(wd, C.WEEKEND_DAYS), 20_000.0, 200_000.0)        # weekend: far fewer vehicles
    minutes = base * rng.normal(1, 0.03, n)
    events = minutes / 4 * rng.normal(1, 0.02, n)
    return pd.DataFrame({"date": dates, "has_file": True, "outage_minutes": minutes, "n_events": events, "activity_index": 1.0,
                         "n_raw_rows": events})


def test_no_leakage_future_values_do_not_change_past_baseline():
    v = pd.Series(np.arange(100, dtype=float))
    a = S.weekday_baseline(v)
    w = v.copy()
    w.iloc[60:] = 1e9                                       # change the future only
    b = S.weekday_baseline(w)
    pd.testing.assert_frame_equal(a.iloc[:60], b.iloc[:60])
    # and a day's own value never enters its own expectation
    w2 = v.copy()
    w2.iloc[50] = 1e9
    assert S.weekday_baseline(w2).expected.iloc[50] == a.expected.iloc[50]


def test_uses_same_weekday_only():
    v = pd.Series(np.tile([1, 1, 1, 1, 50, 50, 1], 10), dtype=float)       # weekdays 4, 5 are different
    b = S.weekday_baseline(v)
    assert b.expected.iloc[60] == v.iloc[60 - 7]
    assert b.expected.iloc[60] == 50 and b.expected.iloc[61] == 50 and b.expected.iloc[62] == 1   # 60 % 7 == 4


def test_missing_days_stay_missing_and_need_min_history():
    v = pd.Series(np.full(70, 10.0))
    v.iloc[[21, 28, 35, 42, 49]] = np.nan                     # one weekday mostly missing
    b = S.weekday_baseline(v)
    assert np.isnan(b.z.iloc[21])                             # no data -> no score (never 0)
    assert b.n_history.iloc[56] == 1                          # 49, 42, 35, 28, 21 missing; 14 is there; 7 too far back
    assert np.isnan(b.expected.iloc[56])                      # < SURGE_MIN_HISTORY values -> no expectation
    assert b.expected.iloc[55] == 10.0
    assert np.isnan(S.weekday_baseline(pd.Series(np.full(20, 5.0))).expected.iloc[:7 * C.SURGE_MIN_HISTORY]).all()


def test_reference_mask_excludes_holidays_from_history():
    v = pd.Series(np.full(70, 100.0))
    v.iloc[[35, 42]] = 1.0                                    # two "holidays" on the same weekday
    ref = pd.Series(True, index=v.index)
    ref.iloc[[35, 42]] = False
    with_mask = S.weekday_baseline(v, reference=ref)
    assert with_mask.expected.iloc[49] == 100.0
    assert with_mask.z.iloc[42] < -3                          # the holiday itself is still scored


def test_partial_days_are_neither_scored_nor_reference():
    d = _daily()
    d.loc[70, ["n_raw_rows", "n_events", "outage_minutes"]] = d.loc[70, ["n_raw_rows", "n_events", "outage_minutes"]] * 0.05
    d.loc[71, ["n_raw_rows", "n_events", "outage_minutes"]] = d.loc[71, ["n_raw_rows", "n_events", "outage_minutes"]] * 50
    s = S.detect(d)
    assert s.loc[70, "is_partial"] and np.isnan(s.loc[70, "z"]) and not s.loc[70, "is_surge"]
    assert not s.loc[71, "is_partial"] and s.loc[71, "is_surge"]               # a big day is a surge, never "partial"
    gone = _daily()
    gone.loc[70, ["has_file", "outage_minutes", "n_events"]] = [False, np.nan, np.nan]
    assert s.loc[77, "expected_minutes"] == S.detect(gone).loc[77, "expected_minutes"]   # = as if day 70 had no file


def test_detect_finds_injected_surge_and_types_it():
    d = _daily()
    d.loc[100, "n_events"] *= 2.0                             # twice the events, same duration each
    d.loc[100, "outage_minutes"] *= 2.0
    d.loc[90, "outage_minutes"] *= 2.0                        # same events, twice as long
    d.loc[[60, 61, 62], ["has_file", "outage_minutes", "n_events"]] = [False, np.nan, np.nan]
    s = S.detect(d)
    assert s.loc[100, "is_surge"] and s.loc[100, "surge_type"] == "more events"
    assert s.loc[90, "is_surge"] and s.loc[90, "surge_type"] == "longer events"
    assert not s.loc[[60, 61, 62], "is_surge"].any() and s.loc[[60, 61, 62], "z"].isna().all()
    assert s.is_surge.sum() == 2
    assert s.loc[100, "pct_above"] == pytest.approx(100, abs=10)


def test_calendar_gap_rows_are_inserted():
    d = _daily(30).drop(index=[10, 11])                       # a day missing from the table entirely
    full = S.full_calendar(d)
    assert len(full) == 30 and full.outage_minutes.iloc[10:12].isna().all()


def test_surge_type_rule():
    assert S.surge_type(5, 5) == "both"
    assert S.surge_type(5, 0) == "more events"
    assert S.surge_type(0.5, 2.5) == "longer events"
    assert S.surge_type(1.5, 1.0) == "more events"            # neither clear: the larger driver
