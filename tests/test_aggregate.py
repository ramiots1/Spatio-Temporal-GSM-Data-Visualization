import duckdb
import h3.api.basic_int as h3i
import numpy as np
import pandas as pd
import pytest

from src import aggregate as A


def con():
    c = duckdb.connect()
    return c


def events(tmp_path, rows):
    cols = ["event_id", "start_dt", "duration_s"]
    df = pd.DataFrame(rows, columns=cols + ["flag_duplicate", "flag_hotspot"])
    df["start_dt"] = pd.to_datetime(df.start_dt)
    df["duration_s"] = df.duration_s.astype("Int64")
    cell = h3i.latlng_to_cell(36.75, 3.05, 9)
    df["h3_r9"], df["h3_r7"], df["h3_r5"] = cell, h3i.cell_to_parent(cell, 7), h3i.cell_to_parent(cell, 5)
    df["segment_class"] = "mobile_brief"
    p = tmp_path / "events.parquet"
    df.to_parquet(p, index=False)
    return p


def hourly(tmp_path, rows):
    p = events(tmp_path, rows)
    out = tmp_path / "hourly.parquet"
    A.build_hourly(con(), p, out)
    return pd.read_parquet(out)


def test_midnight_crossing_is_split_across_days(tmp_path):
    h = hourly(tmp_path, [[1, "2023-03-01 23:50:00", 1800, False, False]])
    assert h.hour_start.tolist() == [pd.Timestamp("2023-03-01 23:00"), pd.Timestamp("2023-03-02 00:00")]
    assert np.allclose(h.minutes_in_hour, [10, 20])
    assert h.is_start_hour.tolist() == [True, False]


def test_event_ending_exactly_on_the_hour_has_no_empty_row(tmp_path):
    h = hourly(tmp_path, [[1, "2023-03-01 10:00:00", 3600, False, False]])
    assert len(h) == 1 and h.minutes_in_hour[0] == 60


def test_zero_or_missing_duration_is_one_zero_minute_row(tmp_path):
    h = hourly(tmp_path, [[1, "2023-03-01 10:15:00", 0, False, False], [2, "2023-03-01 11:15:00", None, False, False]])
    assert len(h) == 2 and (h.minutes_in_hour == 0).all() and h.is_start_hour.all()


def test_multi_day_event_conserves_minutes(tmp_path):
    h = hourly(tmp_path, [[1, "2023-03-01 10:30:00", 49 * 3600, False, False]])
    assert np.isclose(h.minutes_in_hour.sum(), 49 * 60)
    assert len(h) == 50 and h.is_start_hour.sum() == 1 and h.minutes_in_hour.iloc[0] == 30
    assert (h.minutes_in_hour <= 60).all()


def test_duplicates_are_excluded_but_hotspots_kept_and_flagged(tmp_path):
    h = hourly(tmp_path, [[1, "2023-03-01 10:00:00", 60, False, False], [2, "2023-03-01 10:00:00", 60, True, False],
                          [3, "2023-03-01 10:00:00", 60, False, True]])
    assert sorted(h.event_id) == [1, 3] and h.set_index("event_id").flag_hotspot.to_dict() == {1: False, 3: True}


def test_hex_id_matches_h3_string():
    c = duckdb.connect()
    for lat, lon in [(36.75, 3.05), (35.7, -0.63), (26.5, 8.47)]:
        cell = h3i.latlng_to_cell(lat, lon, 9)
        assert c.execute(f"SELECT {A.hexid(str(cell))}").fetchone()[0] == h3i.int_to_str(cell)


def test_cells_counts_days_confidence_and_hotspot_exclusion(tmp_path):
    cell = h3i.latlng_to_cell(36.75, 3.05, 9)
    rows = []
    for i, day in enumerate(["2023-03-01", "2023-03-01", "2023-03-02", "2023-03-03"]):
        rows.append(dict(event_id=i, file_date=pd.Timestamp(day), start_dt=pd.Timestamp(day + " 10:00"), duration_s=60 * (i + 1),
                         loc_source="start", segment_class="stationary", flag_duplicate=False, flag_hotspot=False,
                         flag_zero_coords=False, flag_outside_bbox=False, flag_swapped_latlon=False,
                         flag_duration_mismatch=False, flag_end_before_start=False, flag_speed_gt_max=False,
                         flag_value_ge_30=False, h3_r9=cell))
    rows[3]["flag_hotspot"] = True                                   # excluded from counts, counted separately
    rows.append({**rows[0], "event_id": 9, "flag_duplicate": True})   # duplicate: ignored entirely
    rows[2]["flag_speed_gt_max"] = True                               # one anomalous event
    p = tmp_path / "e.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    df = A.build_cells(duckdb.connect(), p, 9, tmp_path / "c.parquet")
    r = df.iloc[0]
    assert len(df) == 1 and r.event_count == 3 and r.n_hotspot_events == 1 and r.distinct_active_days == 2
    assert r.total_duration_s == 60 + 120 + 180 and r.median_duration_s == 120
    assert r.confidence == "sparse" and np.isclose(r.anomaly_share, 1 / 3)
    assert np.isclose(r.share_stationary, 1.0) and r.h3 == h3i.int_to_str(cell)
