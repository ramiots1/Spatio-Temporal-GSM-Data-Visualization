"""Time-view tables: partial days and event-duration statistics per day / per hour.   Run: python -m src.time_stats

day_quality.parquet   one row per calendar day: has_file, n_raw_rows, typical_rows (median raw rows of the same weekday
                      over the days with a file), row_ratio and is_partial (a file with < PARTIAL_DAY_FRAC of the typical
                      rows: a near-empty file or a public holiday). Partial days are drawn with a light hatch and are
                      left out of every baseline (rolling mean, "vs typical day", surges) and of period comparisons.
duration_daily.parquet / duration_hourly.parquet
                      per day / per clock hour of the START of the event: n (events with a duration), sum_s, mean_s and
                      the p25 / p50 / p75 of TotalDuration. Same event set as the timelines (analysis set: no duplicates,
                      no depot hotspots). Quantiles cannot be added up, so they are computed here from events.parquet.

Reads daily.parquet and events.parquet; runs after src.aggregate and leaves its outputs untouched.
"""
from __future__ import annotations

import sys

import duckdb
import numpy as np
import pandas as pd

from src import config as C

P = C.PROCESSED_DIR


def day_quality(daily: pd.DataFrame, frac: float = C.PARTIAL_DAY_FRAC) -> pd.DataFrame:
    """Partial-day flag. Days without a file are never partial (they are 'no data'), and their ratio stays NaN."""
    d = daily[["date", "has_file", "n_raw_rows"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["has_file"] = d["has_file"].fillna(False).astype(bool)
    wd = d["date"].dt.weekday
    typical = d[d.has_file].groupby(wd[d.has_file])["n_raw_rows"].median()
    d["typical_rows"] = wd.map(typical).astype(float)
    d["row_ratio"] = (d["n_raw_rows"] / d["typical_rows"]).where(d.has_file)
    d["is_partial"] = (d.has_file & (d["row_ratio"] < frac)).astype(bool)
    return d


def duration_stats(con, events: str, grain: str) -> pd.DataFrame:
    key = "CAST(start_dt AS DATE)" if grain == "day" else "date_trunc('hour', start_dt)"
    name = "date" if grain == "day" else "hour_start"
    return con.execute(f"""
        SELECT {key} AS {name}, count(*) AS n, sum(duration_s) AS sum_s, avg(duration_s) AS mean_s,
               quantile_cont(duration_s, 0.25) AS p25_s, quantile_cont(duration_s, 0.5) AS p50_s,
               quantile_cont(duration_s, 0.75) AS p75_s
        FROM '{events}'
        WHERE NOT flag_duplicate AND NOT flag_hotspot AND start_dt IS NOT NULL AND duration_s IS NOT NULL
        GROUP BY 1 ORDER BY 1""").df()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    daily = pd.read_parquet(P / "daily.parquet")
    q = day_quality(daily)
    q.to_parquet(P / "day_quality.parquet", index=False)
    p = q[q.is_partial]
    print(f"day_quality.parquet: {len(q)} days, {int(q.has_file.sum())} with a file, {len(p)} partial "
          f"(< {C.PARTIAL_DAY_FRAC:.0%} of the typical same-weekday rows):")
    for r in p.itertuples():
        print(f"  {r.date:%Y-%m-%d %a}  {r.n_raw_rows:>6,} rows  {r.row_ratio:6.1%} of typical {r.typical_rows:,.0f}")

    con = duckdb.connect()
    ev = (P / "events.parquet").as_posix()
    dd, dh = duration_stats(con, ev, "day"), duration_stats(con, ev, "hour")
    dd.to_parquet(P / "duration_daily.parquet", index=False)
    dh.to_parquet(P / "duration_hourly.parquet", index=False)
    # reconciliation: same events as daily.n_events, minus the events without a duration
    no_dur = con.execute(f"SELECT count(*) FROM '{ev}' WHERE NOT flag_duplicate AND NOT flag_hotspot AND duration_s IS NULL").fetchone()[0]
    n_daily = int(np.nansum(daily.n_events))
    print(f"duration_daily.parquet: {len(dd)} days, {int(dd.n.sum()):,} events with a duration "
          f"(daily.n_events {n_daily:,} - {no_dur} without duration = {n_daily - no_dur:,}); hourly rows {len(dh):,}, "
          f"events {int(dh.n.sum()):,}")
    assert int(dd.n.sum()) == int(dh.n.sum()) == n_daily - no_dur, "duration tables do not reconcile with daily.parquet"
    print(f"mean duration {dd.sum_s.sum() / dd.n.sum() / 60:.2f} min/event; daily mean range "
          f"{dd.mean_s.min() / 60:.2f}-{dd.mean_s.max() / 60:.2f} min; median daily p25-p75 "
          f"{dd.p25_s.median() / 60:.2f}-{dd.p75_s.median() / 60:.2f} min")


if __name__ == "__main__":
    main()
