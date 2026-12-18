"""ML step C - duration surge detection.   Run: python -m src.ml_surges

A day is a "surge" when its total outage minutes are far above what is normal for that WEEKDAY in the recent past.

  expected(d) = median of the same weekday over the previous SURGE_LOOKBACK_WEEKS weeks (d-7, d-14, ..., d-42),
                days without a file ignored; at least SURGE_MIN_HISTORY valid values, otherwise no expectation
  z(d)        = (actual - expected) / (SURGE_MAD_SCALE * MAD of those same values)
  surge       = z > SURGE_Z

Only PAST days enter the expectation (no leakage), and days without a file stay NaN: they are never a surge, never a
"quiet" reference value. The same robust z is computed for the event count and for minutes per event, which says what
drove a surge: "more events", "longer events" or "both".

Partial days (a file with < PARTIAL_DAY_FRAC of the typical same-weekday raw rows: public holidays and the near-empty
files of 9-16 Dec 2023, see src/time_stats.day_quality) are neither scored nor used as reference days: a reference
would make the following normal weeks look like surges, and a score would only say "this file is nearly empty".

Reads daily.parquet, writes surges.parquet.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import config as C
from src.time_stats import day_quality

P = C.PROCESSED_DIR


def full_calendar(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day (missing days inserted as NaN), so that a shift of 7 rows is exactly one week."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    idx = pd.date_range(d.date.min(), d.date.max(), freq="D")
    return d.set_index("date").reindex(idx).rename_axis("date").reset_index()


def weekday_baseline(values: pd.Series, weeks: int = C.SURGE_LOOKBACK_WEEKS, min_history: int = C.SURGE_MIN_HISTORY,
                     floor_frac: float = C.SURGE_MAD_FLOOR_FRAC, reference: pd.Series | None = None) -> pd.DataFrame:
    """Expected value, robust sigma and z for a DAILY series on a contiguous calendar (NaN = no data).

    Row d only looks at rows d-7k (k = 1..weeks): the value of day d itself never enters its own baseline.
    `reference` (bool per row): rows that may serve as history; the others are still scored."""
    v = values.to_numpy(dtype=float)
    h = v if reference is None else np.where(np.asarray(reference, bool), v, np.nan)
    past = np.column_stack([np.r_[np.full(7 * k, np.nan), h[:-7 * k]] if 7 * k < len(v) else np.full(len(v), np.nan)
                            for k in range(1, weeks + 1)])
    n_valid = np.sum(~np.isnan(past), axis=1)
    with np.errstate(all="ignore"), _quiet():
        med = np.nanmedian(past, axis=1)
        mad = np.nanmedian(np.abs(past - med[:, None]), axis=1)
    ok = n_valid >= min_history
    med = np.where(ok, med, np.nan)
    sigma = C.SURGE_MAD_SCALE * np.maximum(mad, floor_frac * np.abs(med))
    sigma = np.where(ok & (sigma > 0), sigma, np.nan)
    z = (v - med) / sigma
    return pd.DataFrame({"expected": med, "sigma": sigma, "z": z, "n_history": n_valid}, index=values.index)


class _quiet:
    """np.nanmedian warns on all-NaN rows (no history yet); that is expected here."""
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def surge_type(z_events: float, z_mpe: float, thr: float = C.SURGE_TYPE_Z) -> str:
    """What drove the extra outage time: more events, longer events, or both (else the larger of the two)."""
    e, m = (z_events > thr), (z_mpe > thr)
    if e and m:
        return "both"
    if e:
        return "more events"
    if m:
        return "longer events"
    if np.isnan(z_events) and np.isnan(z_mpe):
        return "unknown"
    return "more events" if np.nan_to_num(z_events, nan=-np.inf) >= np.nan_to_num(z_mpe, nan=-np.inf) else "longer events"


def detect(daily: pd.DataFrame) -> pd.DataFrame:
    d = full_calendar(daily)
    has = d["has_file"].fillna(False).astype(bool)
    minutes = d["outage_minutes"].where(has)                     # no file => NaN, never 0
    events = d["n_events"].where(has)
    mpe = (minutes / events).where(events > 0)
    q = day_quality(daily).set_index("date").reindex(d["date"])
    partial = q["is_partial"].fillna(False).to_numpy(bool)
    ref = ~partial                                               # holidays / partial files never become reference days ...
    minutes, events, mpe = (x.where(~partial) for x in (minutes, events, mpe))   # ... and are not scored either
    bm, be, bp = (weekday_baseline(x, reference=ref) for x in (minutes, events, mpe))
    out = pd.DataFrame({
        "date": d["date"], "has_file": has, "is_partial": partial,
        "actual_minutes": minutes, "expected_minutes": bm["expected"], "z": bm["z"], "n_history": bm["n_history"],
        "actual_events": events, "expected_events": be["expected"], "z_events": be["z"],
        "minutes_per_event": mpe, "expected_minutes_per_event": bp["expected"], "z_minutes_per_event": bp["z"],
    })
    out["pct_above"] = 100 * (out.actual_minutes / out.expected_minutes - 1)
    out["is_surge"] = (out["z"] > C.SURGE_Z).fillna(False).astype(bool)
    out["surge_type"] = [surge_type(a, b) if s else None for s, a, b in zip(out.is_surge, out.z_events, out.z_minutes_per_event)]
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    s = detect(pd.read_parquet(P / "daily.parquet"))
    s.to_parquet(P / "surges.parquet", index=False)
    scored = s.z.notna()
    print(f"surges.parquet: {len(s)} days, {int(s.has_file.sum())} with a file, {int(scored.sum())} with an expectation "
          f"({int((s.has_file & ~scored & ~s.is_partial).sum())} non-partial days with a file lack >= {C.SURGE_MIN_HISTORY} same-weekday days in the "
          f"previous {C.SURGE_LOOKBACK_WEEKS} weeks)")
    print(f"partial days (not scored, never a reference): {int(s.is_partial.sum())}: "
          f"{', '.join(str(x.date()) for x in s.date[s.is_partial])}")
    print(f"surges (z > {C.SURGE_Z}): {int(s.is_surge.sum())}   by type: {s[s.is_surge].surge_type.value_counts().to_dict()}")
    top = s[s.is_surge].nlargest(10, "z")
    pd.set_option("display.width", 200)
    print(top[["date", "actual_minutes", "expected_minutes", "pct_above", "z", "actual_events", "expected_events",
               "z_events", "minutes_per_event", "expected_minutes_per_event", "z_minutes_per_event", "surge_type"]]
          .round(1).to_string(index=False))
    print("\nz quantiles (scored days):", s.z[scored].quantile([.01, .05, .5, .95, .99]).round(2).to_dict())


if __name__ == "__main__":
    main()
