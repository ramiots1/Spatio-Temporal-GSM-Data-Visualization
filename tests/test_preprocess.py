import numpy as np
import pandas as pd

from src.preprocess import process_day


def raw(rows):
    cols = ["EventStartDate", "EventStartTime", "EventEndDate", "EventEndTime", "EventValue", "TotalDuration",
            "StartLongLat", "EndLongLat"]
    df = pd.DataFrame(rows, columns=cols)
    df["file_date"] = pd.Timestamp("2023-03-01")
    return df


D = "01/03/2023"


def one(**kw):
    base = dict(s="3.0 , 36.0", e="3.0 , 36.0", dur="00:01:00", st="10:00:00", en="10:01:00", end_date=D, val="26.0")
    base.update(kw)
    r = raw([[D, base["st"], base["end_date"], base["en"], base["val"], base["dur"], base["s"], base["e"]]])
    out, _ = process_day(r)
    return out.iloc[0]


def test_stationary_brief():
    r = one()
    assert r.segment_class == "stationary" and r.displacement_m == 0 and r.loc_source == "start"
    assert r.duration_class == "1-5min" and r.duration_s == 60 and r.duration_check_s == 60
    assert not r.flag_duplicate and not r.flag_duration_mismatch


def test_mobile_brief_and_long():
    brief = one(e="3.0 , 36.01", dur="00:02:00", en="10:02:00")           # ~1.1 km in 2 min
    assert brief.segment_class == "mobile_brief" and 1000 < brief.displacement_m < 1200
    assert 30 < brief.implied_speed_kmh < 40
    long_ = one(e="3.0 , 36.01", dur="00:10:00", en="10:10:00")
    assert long_.segment_class == "mobile_long" and long_.duration_class == "5-30min"


def test_missing_start_falls_back_to_end_and_is_unknown():
    r = one(s=None)
    assert r.loc_source == "end" and r.loc_lon == 3.0 and r.flag_missing_coords and r.segment_class == "unknown"
    assert not pd.isna(r.h3_r9)


def test_no_coordinates_at_all():
    r = one(s=None, e=None)
    assert r.loc_source == "none" and r.flag_no_location and pd.isna(r.h3_r9) and pd.isna(r.loc_lon)


def test_outside_bbox_is_anomalous_and_not_used_as_location():
    r = one(s="143.02 , 44.83", e="3.0 , 36.0")
    assert r.flag_outside_bbox and r.segment_class == "anomalous" and r.loc_source == "end"


def test_zero_coords_and_swapped():
    assert one(s="0 , 0").flag_zero_coords
    r = one(s="36.0 , 3.0", e="36.0 , 3.0")
    assert r.flag_swapped_latlon and r.start_lon == 3.0 and r.start_lat == 36.0 and r.loc_source == "start"


def test_duration_mismatch_and_end_before_start():
    r = one(dur="00:04:04", st="16:19:54", en="16:15:50")
    assert r.flag_end_before_start and r.flag_duration_mismatch and r.segment_class == "anomalous"


def test_speed_flag():
    r = one(s="2.0 , 36.0", e="5.0 , 36.0", dur="00:01:00", en="10:01:00")   # ~270 km in 1 min
    assert r.flag_speed_gt_max and r.segment_class == "anomalous"


def test_value_flag_and_open_event():
    assert one(val="30.0").flag_value_ge_30 and not one(val="29.0").flag_value_ge_30
    r = one(dur=None, en=None, end_date=None)
    assert r.flag_open_event and pd.isna(r.duration_class) and r.segment_class == "unknown"


def test_midnight_and_multiday():
    r = one(end_date="03/03/2023", en="01:00:00", dur="39:00:00")
    assert r.crosses_midnight and r.n_days_spanned == 3 and r.duration_s == 39 * 3600


def test_duplicate_marks_only_later_copies():
    row = [D, "10:00:00", D, "10:01:00", "26.0", "00:01:00", "3.0 , 36.0", "3.0 , 36.0"]
    out, _ = process_day(raw([row, row, row[:1] + ["10:00:01"] + row[2:]]))
    assert out.flag_duplicate.tolist() == [False, True, False]


def test_event_ids_unique_and_h3_hierarchy():
    out, _ = process_day(raw([[D, "10:00:00", D, "10:01:00", "26", "00:01:00", "3.0 , 36.0", "3.0 , 36.0"]] * 3))
    assert out.event_id.is_unique and out.event_id.iloc[0] == 20230301000001
    assert out.h3_r9.notna().all() and out.h3_r5.iloc[0] != out.h3_r9.iloc[0]
