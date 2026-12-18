"""Pure, vectorised parsers for the raw text columns. Tested in tests/test_parsers.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

_DURATION_RE = r"^\s*(\d+):(\d{1,2}):(\d{1,2})\s*$"
_NUM = r"([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)"  # also scientific notation (Excel: "8E-05")
_LONLAT_RE = rf"^\s*{_NUM}\s*[,;]\s*{_NUM}\s*$"


def parse_datetime(date: pd.Series, time: pd.Series) -> pd.Series:
    """'01/08/2023' + '00:01:12' -> Timestamp, DAY FIRST. Anything unparseable -> NaT."""
    s = date.astype("string").str.strip() + " " + time.astype("string").str.strip()
    return pd.to_datetime(s, format=C.DATE_FORMAT, errors="coerce")


def parse_duration(s: pd.Series) -> pd.Series:
    """'HH:MM:SS' (HH may be >= 24 or > 99) -> integer seconds (Int64). Invalid / minutes or seconds >= 60 -> <NA>."""
    ext = s.astype("string").str.extract(_DURATION_RE)
    h, m, sec = (pd.to_numeric(ext[i], errors="coerce").astype("float64") for i in range(3))
    total = h * 3600 + m * 60 + sec
    total = total.where((m < 60) & (sec < 60))
    return total.round().astype("Int64")


def parse_lonlat(s: pd.Series) -> pd.DataFrame:
    """'lon , lat' -> DataFrame(a, b) as floats, FIRST number first (= longitude in this dataset).
    Accepts ',' or ';' as separator and a decimal comma. Null / unparseable -> NaN."""
    ext = s.astype("string").str.extract(_LONLAT_RE)
    out = pd.DataFrame({"a": ext[0], "b": ext[1]})
    for c in out:
        out[c] = pd.to_numeric(out[c].str.replace(",", ".", regex=False), errors="coerce").astype("float64")
    return out


def normalize_lonlat(a, b, bbox=C.ALGERIA_BBOX):
    """Interpret (a, b) as (lon, lat). If that falls outside `bbox` but the swapped reading falls inside,
    swap. Returns lon, lat, swapped, inside (numpy arrays); `inside` refers to the corrected values."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    lon0, lat0, lon1, lat1 = bbox

    def ok(lo, la):
        return (lo >= lon0) & (lo <= lon1) & (la >= lat0) & (la <= lat1)

    straight, swapped = ok(a, b), ok(b, a) & ~ok(a, b)
    lon = np.where(swapped, b, a)
    lat = np.where(swapped, a, b)
    return lon, lat, swapped, straight | swapped
