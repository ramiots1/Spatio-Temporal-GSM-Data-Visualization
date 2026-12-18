import numpy as np
import pandas as pd

from src import parsers as P
from src.geo import haversine_m


# ---------------------------------------------------------------- dates
def test_datetime_is_day_first():
    out = P.parse_datetime(pd.Series(["01/02/2023", "13/01/2023"]), pd.Series(["00:01:12", "23:59:59"]))
    assert out[0] == pd.Timestamp("2023-02-01 00:01:12")      # 1 February, NOT 2 January
    assert out[1] == pd.Timestamp("2023-01-13 23:59:59")


def test_datetime_invalid_and_missing_become_nat():
    out = P.parse_datetime(pd.Series(["31/02/2023", None, "01/02/2023", "02/13/2023"]),
                           pd.Series(["10:00:00", "10:00:00", None, "10:00:00"]))
    assert out.isna().all()                                    # bad day, null date, null time, month 13


def test_datetime_midnight_and_leap_day():
    out = P.parse_datetime(pd.Series(["29/02/2024", "01/03/2024"]), pd.Series(["00:00:00", "00:00:00"]))
    assert list(out) == [pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-01")]


# ---------------------------------------------------------------- durations
def test_duration_basic_and_over_24h():
    out = P.parse_duration(pd.Series(["00:00:00", "00:01:46", "01:00:00", "24:00:00", "765:50:28"]))
    assert list(out) == [0, 106, 3600, 86400, 765 * 3600 + 50 * 60 + 28]


def test_duration_unparseable_is_na():
    out = P.parse_duration(pd.Series([None, "", "abc", "1:2", "00:61:00", "00:00:75", "-00:01:00", "00:01:46 "]))
    assert out.isna().tolist() == [True, True, True, True, True, True, True, False]
    assert out.iloc[-1] == 106                                  # surrounding spaces tolerated


def test_duration_dtype_is_nullable_int():
    assert str(P.parse_duration(pd.Series(["00:00:05", None])).dtype) == "Int64"


# ---------------------------------------------------------------- coordinates
def test_lonlat_is_first_number_first():
    out = P.parse_lonlat(pd.Series(["3.26144 , 36.79319", "-0.64703 , 35.70553"]))
    assert out.a.tolist() == [3.26144, -0.64703]               # a = longitude
    assert out.b.tolist() == [36.79319, 35.70553]


def test_lonlat_missing_and_garbage_are_nan():
    out = P.parse_lonlat(pd.Series([None, "", "nan", "3.2", "a , b", "1 , 2 , 3"]))
    assert out.isna().all().all()


def test_lonlat_decimal_comma_and_separators():
    out = P.parse_lonlat(pd.Series(["3,26144 ; 36,79319", "3.26144,36.79319", " 3.26144 , 36.79319 "]))
    assert np.allclose(out.a, 3.26144) and np.allclose(out.b, 36.79319)


def test_lonlat_scientific_notation_from_excel():
    out = P.parse_lonlat(pd.Series(["8E-05 , 35.6065", "-8E-05 , 35.60603"]))
    assert np.allclose(out.a, [8e-05, -8e-05]) and np.allclose(out.b, [35.6065, 35.60603])


def test_normalize_keeps_correct_order():
    lon, lat, swapped, inside = P.normalize_lonlat([3.26144], [36.79319])
    assert (lon[0], lat[0]) == (3.26144, 36.79319) and not swapped[0] and inside[0]


def test_normalize_swaps_when_only_swapped_reading_fits():
    lon, lat, swapped, inside = P.normalize_lonlat([36.79319], [3.26144])
    assert (lon[0], lat[0]) == (3.26144, 36.79319) and swapped[0] and inside[0]


def test_normalize_flags_outside_zero_and_nan():
    lon, lat, swapped, inside = P.normalize_lonlat([0.0, 143.02, np.nan, -32.31], [0.0, 44.83, np.nan, -26.31])
    assert inside.tolist() == [False, False, False, False] and not swapped.any()
    assert np.isnan(lon[2])


# ---------------------------------------------------------------- geometry
def test_haversine():
    assert haversine_m(3.0, 36.0, 3.0, 36.0) == 0
    d = haversine_m(3.0, 36.0, 3.0, 37.0)                       # 1 degree of latitude ~ 111.2 km
    assert abs(d - 111_195) < 300
    assert np.isnan(haversine_m(np.nan, 36, 3, 36))
