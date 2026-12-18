"""Step 3 - precompute everything the dashboard needs.   Run: python -m src.aggregate

Reads events.parquet + coverage_calendar.parquet, writes to data/processed/:
  hourly.parquet        events split at hour boundaries (minutes_in_hour); h3 as int64 ids
  cells_r5/r7/r9        per-cell statistics + confidence; `h3` = hex string, `h3_int` = int64
  daily.parquet         per calendar day (days without a file are NaN, never 0)
  cell_daily_r7.parquet per (r7 cell, day): counts, outage minutes, share of the day's located events
  segments.parquet      start->end lines of mobile_long events
  timeline_hourly.parquet  per clock hour of every day WITH a file: events, outage minutes, unlocated, anomalous
  cell_hour_r7.parquet  per (r7 cell, hour): events starting then + their total duration (map under time filters)
Analysis set (cells/daily/cell_daily/segments): NOT flag_duplicate AND NOT flag_hotspot (see config).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import h3.api.basic_int as h3i
import numpy as np
import pandas as pd

from src import config as C

P = C.PROCESSED_DIR


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    tmp = (P / "_duck_tmp").as_posix()
    con.execute(f"SET temp_directory='{tmp}'")
    return con


def pq(path) -> str:
    return f"read_parquet('{Path(path).as_posix()}')"


def hexid(col: str) -> str:
    """int64 H3 index -> the standard lower-case hex string (e.g. 8928308280fffff)."""
    return f"lower(hex({col}))"


# --------------------------------------------------------------------------- 1. hourly
def build_hourly(con, events, out) -> None:
    """One row per (event, hour touched). minutes_in_hour sums to duration_s/60 per event.
    The interval is [start_dt, start_dt + duration_s): TotalDuration is the authoritative length (it equals
    end - start for all but 5 rows). Events without duration become a single 0-minute row in their start hour."""
    con.execute(f"""
    COPY (
      WITH b AS (
        SELECT event_id, start_dt, h3_r5, h3_r7, h3_r9, segment_class, flag_hotspot,
               date_trunc('hour', start_dt) AS h0,
               start_dt + coalesce(duration_s, 0) * INTERVAL 1 SECOND AS e,
               coalesce(duration_s, 0) AS d
        FROM {pq(events)} WHERE NOT flag_duplicate AND start_dt IS NOT NULL),
      s AS (
        SELECT *, CASE WHEN d >= 1 THEN date_trunc('hour', e - INTERVAL 1 SECOND) ELSE h0 END AS h1 FROM b),
      x AS (
        SELECT event_id, start_dt, e, h0, h3_r5, h3_r7, h3_r9, segment_class, flag_hotspot,
               unnest(generate_series(h0, h1, INTERVAL 1 HOUR)) AS hour_start FROM s)
      SELECT event_id, hour_start,
             CAST((epoch(least(e, hour_start + INTERVAL 1 HOUR)) - epoch(greatest(start_dt, hour_start))) / 60.0 AS FLOAT)
               AS minutes_in_hour,
             (hour_start = h0) AS is_start_hour,
             h3_r5, h3_r7, h3_r9, segment_class, flag_hotspot
      FROM x ORDER BY hour_start, event_id
    ) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


# --------------------------------------------------------------------------- 2. cells
def derived_res_view(con, events) -> str:
    """events.parquet carries h3_r5/r7/r9. r6 and r8 are the parents of each event's r9 cell: a tiny (r9 -> r8, r6)
    lookup joined on the fly. Returns the relation to read events from."""
    r9 = con.execute(f"SELECT DISTINCT h3_r9 FROM {pq(events)} WHERE h3_r9 IS NOT NULL").df().h3_r9.to_numpy()
    m = pd.DataFrame({"h3_r9": r9, "h3_r8": [h3i.cell_to_parent(int(c), 8) for c in r9],
                      "h3_r6": [h3i.cell_to_parent(int(c), 6) for c in r9]})
    con.register("r9_parents", m)
    con.execute(f"CREATE OR REPLACE VIEW ev_res AS SELECT e.*, p.h3_r8, p.h3_r6 FROM {pq(events)} e LEFT JOIN r9_parents p ON e.h3_r9 = p.h3_r9")
    return "ev_res"


def build_cells(con, events, res: int, out, src: str | None = None) -> pd.DataFrame:
    col = f"h3_r{res}"
    seg = ",\n".join(f"count(*) FILTER (WHERE {a} AND segment_class='{c}') * 1.0 / nullif(count(*) FILTER (WHERE {a}),0) AS share_{c}"
                     for c in C.SEGMENT_CLASSES for a in ["NOT flag_hotspot"])
    anomaly = " OR ".join(C.ANOMALY_ANY_FLAGS)
    hi, me = C.CONF_HIGH, C.CONF_MEDIUM
    df = con.execute(f"""
      SELECT {col} AS h3_int,
        count(*) FILTER (WHERE NOT flag_hotspot) AS event_count,
        count(*) FILTER (WHERE flag_hotspot) AS n_hotspot_events,
        sum(duration_s) FILTER (WHERE NOT flag_hotspot) AS total_duration_s,
        median(duration_s) FILTER (WHERE NOT flag_hotspot) AS median_duration_s,
        quantile_cont(duration_s, 0.9) FILTER (WHERE NOT flag_hotspot) AS p90_duration_s,
        count(DISTINCT file_date) FILTER (WHERE NOT flag_hotspot) AS distinct_active_days,
        min(start_dt) FILTER (WHERE NOT flag_hotspot) AS first_seen,
        max(start_dt) FILTER (WHERE NOT flag_hotspot) AS last_seen,
        {seg},
        count(*) FILTER (WHERE NOT flag_hotspot AND ({anomaly})) * 1.0 / nullif(count(*) FILTER (WHERE NOT flag_hotspot),0) AS anomaly_share,
        count(*) FILTER (WHERE NOT flag_hotspot AND loc_source='end') * 1.0 / nullif(count(*) FILTER (WHERE NOT flag_hotspot),0) AS end_fallback_share
      FROM {src or pq(events)} WHERE NOT flag_duplicate AND {col} IS NOT NULL GROUP BY 1""").df()
    df["h3"] = [h3i.int_to_str(int(c)) if hasattr(h3i, "int_to_str") else format(int(c), "x") for c in df.h3_int]
    ll = np.array([h3i.cell_to_latlng(int(c)) for c in df.h3_int])
    df["lat"], df["lon"] = ll[:, 0], ll[:, 1]
    df["res"] = res
    df["outage_minutes"] = df.total_duration_s.fillna(0) / 60.0
    ok = lambda t: (df.event_count >= t[0]) & (df.distinct_active_days >= t[1])
    df["confidence"] = np.where(ok(hi), "high", np.where(ok(me), "medium", "sparse"))
    first = ["h3", "h3_int", "res", "lat", "lon", "event_count", "outage_minutes", "distinct_active_days", "confidence"]
    df = df[first + [c for c in df.columns if c not in first]].sort_values("h3_int").reset_index(drop=True)
    df.to_parquet(out, index=False)
    return df


# --------------------------------------------------------------------------- 3. daily
def build_daily(con, events, hourly, calendar, out) -> pd.DataFrame:
    cal = pd.read_parquet(calendar)
    cal["date"] = pd.to_datetime(cal.date)
    d = con.execute(f"""
      SELECT file_date AS date,
        count(*) FILTER (WHERE NOT flag_duplicate AND NOT flag_hotspot) AS n_events,
        count(*) FILTER (WHERE NOT flag_duplicate AND NOT flag_hotspot AND loc_source <> 'none') AS n_events_located,
        count(*) FILTER (WHERE NOT flag_duplicate AND NOT flag_hotspot AND loc_source = 'none') AS n_events_unlocated,
        count(*) FILTER (WHERE NOT flag_duplicate AND flag_hotspot) AS n_hotspot_events,
        count(*) FILTER (WHERE flag_duplicate) AS n_duplicate_rows,
        count(*) FILTER (WHERE NOT flag_duplicate AND NOT flag_hotspot AND segment_class='anomalous') AS n_anomalous_events
      FROM {pq(events)} GROUP BY 1""").df()
    m = con.execute(f"""
      SELECT CAST(hour_start AS DATE) AS date, sum(minutes_in_hour) AS outage_minutes
      FROM {pq(hourly)} WHERE NOT flag_hotspot GROUP BY 1""").df()
    c = con.execute(f"""
      WITH t AS (SELECT file_date AS date, h3_r7, count(*) n FROM {pq(events)}
                 WHERE NOT flag_duplicate AND NOT flag_hotspot AND h3_r7 IS NOT NULL GROUP BY 1,2)
      SELECT date, count(*) AS n_cells_r7, max(n) * 1.0 / sum(n) AS top_cell_share FROM t GROUP BY 1""").df()
    for x in (d, m, c):
        x["date"] = pd.to_datetime(x["date"])
    df = cal.rename(columns={"n_rows": "n_raw_rows"}).merge(d, on="date", how="left").merge(m, on="date", how="left").merge(c, on="date", how="left")
    measures = [x for x in df.columns if x not in ("date", "has_file", "weekday", "weekday_name", "is_weekend")]
    df.loc[~df.has_file, measures] = np.nan                     # no file => unknown, NEVER zero
    df["located_share"] = df.n_events_located / df.n_events
    ref = df[df.has_file].groupby("weekday").n_events.median()
    df["activity_index"] = df.n_events / df.weekday.map(ref)    # 1.0 = a typical day of the same weekday
    df.to_parquet(out, index=False)
    return df


# --------------------------------------------------------------------------- 4. cell x day
def build_cell_daily(con, events, hourly, calendar, out) -> None:
    res = C.CELL_DAILY_RES
    col = f"h3_r{res}"
    con.execute(f"""
    COPY (
      WITH ev AS (
        SELECT {col} AS h, file_date AS date, count(*) AS n_events, median(duration_s) AS median_duration_s,
               count(*) FILTER (WHERE segment_class='stationary') AS n_stationary,
               count(*) FILTER (WHERE segment_class='mobile_brief') AS n_mobile_brief,
               count(*) FILTER (WHERE segment_class='mobile_long') AS n_mobile_long,
               count(*) FILTER (WHERE segment_class='anomalous') AS n_anomalous
        FROM {pq(events)} WHERE NOT flag_duplicate AND NOT flag_hotspot AND {col} IS NOT NULL GROUP BY 1,2),
      mi AS (
        SELECT {col} AS h, CAST(hour_start AS DATE) AS date, sum(minutes_in_hour) AS outage_minutes
        FROM {pq(hourly)} WHERE NOT flag_hotspot AND {col} IS NOT NULL GROUP BY 1,2),
      j AS (
        SELECT coalesce(ev.h, mi.h) AS h, coalesce(ev.date, mi.date) AS date,
               coalesce(n_events, 0) AS n_events, median_duration_s,
               coalesce(n_stationary,0) AS n_stationary, coalesce(n_mobile_brief,0) AS n_mobile_brief,
               coalesce(n_mobile_long,0) AS n_mobile_long, coalesce(n_anomalous,0) AS n_anomalous,
               coalesce(outage_minutes, 0) AS outage_minutes
        FROM ev FULL JOIN mi ON ev.h = mi.h AND ev.date = mi.date),
      cal AS (SELECT CAST(date AS DATE) AS date FROM read_parquet('{Path(calendar).as_posix()}') WHERE has_file)
      SELECT {hexid('h')} AS h3, h AS h3_int, j.date, n_events, outage_minutes, median_duration_s,
             n_stationary, n_mobile_brief, n_mobile_long, n_anomalous,
             n_events * 1.0 / nullif(sum(n_events) OVER (PARTITION BY j.date), 0) AS share_of_day_events
      FROM j JOIN cal ON j.date = cal.date
      ORDER BY j.date, h
    ) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


# --------------------------------------------------------------------------- 5. segments
def build_segments(con, events, out) -> None:
    con.execute(f"""
    COPY (SELECT event_id, file_date, start_dt, end_dt, duration_s, start_lon, start_lat, end_lon, end_lat,
                 displacement_m, implied_speed_kmh, h3_r7, h3_r9
          FROM {pq(events)}
          WHERE segment_class = 'mobile_long' AND NOT flag_duplicate AND NOT flag_hotspot
          ORDER BY event_id) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


# --------------------------------------------------------------------------- 6. timeline + cell x hour (linked views)
def build_timeline_hourly(con, hourly, calendar, out) -> None:
    """One row per clock hour of every day that has a file (24 rows/day, zero-event hours included as 0), so the
    dashboard can tell "no events in this hour" (a row with 0) from "no data" (no row: the day has no file).
    n_events counts events by their START hour; outage_minutes is the time actually spent below 30% in that hour."""
    con.execute(f"""
    COPY (
      WITH cal AS (SELECT CAST(date AS DATE) AS d FROM read_parquet('{Path(calendar).as_posix()}') WHERE has_file),
      grid AS (SELECT d + h * INTERVAL 1 HOUR AS hour_start FROM cal, range(0, 24) t(h)),
      agg AS (
        SELECT hour_start,
               count(*) FILTER (WHERE is_start_hour) AS n_events,
               count(*) FILTER (WHERE is_start_hour AND h3_r7 IS NULL) AS n_unlocated,
               count(*) FILTER (WHERE is_start_hour AND segment_class = 'anomalous') AS n_anomalous,
               count(*) FILTER (WHERE is_start_hour AND segment_class = 'stationary') AS n_stationary,
               count(*) FILTER (WHERE is_start_hour AND segment_class = 'mobile_brief') AS n_mobile_brief,
               count(*) FILTER (WHERE is_start_hour AND segment_class = 'mobile_long') AS n_mobile_long,
               count(*) FILTER (WHERE is_start_hour AND segment_class = 'unknown') AS n_unknown,
               sum(minutes_in_hour) AS outage_minutes
        FROM {pq(hourly)} WHERE NOT flag_hotspot GROUP BY 1)
      SELECT g.hour_start,
             coalesce(n_events, 0) AS n_events, coalesce(n_unlocated, 0) AS n_unlocated,
             coalesce(n_anomalous, 0) AS n_anomalous, coalesce(n_stationary, 0) AS n_stationary,
             coalesce(n_mobile_brief, 0) AS n_mobile_brief, coalesce(n_mobile_long, 0) AS n_mobile_long,
             coalesce(n_unknown, 0) AS n_unknown, coalesce(outage_minutes, 0) AS outage_minutes
      FROM grid g LEFT JOIN agg a ON a.hour_start = g.hour_start ORDER BY g.hour_start
    ) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


def build_cell_hour(con, events, calendar, out) -> None:
    """(r7 cell, hour, class) -> events that START in that hour and the sum of their durations; cls = segment_class
    index * 6 + duration_class index (6 = no duration), so the dashboard filters by class without the event table. hour_idx = whole hours since
    the first calendar day (int32), so a time window is a contiguous slice of the sorted table."""
    res = C.CELL_DAILY_RES
    seg = " ".join(f"WHEN '{c}' THEN {i}" for i, c in enumerate(C.SEGMENT_CLASSES))
    dur = " ".join(f"WHEN '{c}' THEN {i}" for i, c in enumerate(C.DURATION_CLASS_LABELS))
    nd = len(C.DURATION_CLASSES_ALL)
    con.execute(f"""
    COPY (
      SELECT h3_r{res} AS h3_int,
             CAST(date_diff('hour', (SELECT CAST(min(date) AS TIMESTAMP) FROM read_parquet('{Path(calendar).as_posix()}')),
                            date_trunc('hour', start_dt)) AS INTEGER) AS hour_idx,
             CAST((CASE segment_class {seg} END) * {nd} + coalesce(CASE duration_class {dur} END, {nd - 1}) AS UTINYINT) AS cls,
             CAST(count(*) AS INTEGER) AS n_events, CAST(sum(coalesce(duration_s, 0)) AS INTEGER) AS dur_s
      FROM {pq(events)}
      WHERE NOT flag_duplicate AND NOT flag_hotspot AND h3_r{res} IS NOT NULL AND start_dt IS NOT NULL
      GROUP BY 1, 2, 3 ORDER BY 2, 1, 3
    ) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


def build_anomalies(con, events, calendar, out) -> None:
    """Located events of segment_class 'anomalous' (the map layer): where the position is, and WHICH rule flagged them.
    `flag` = first rule in ANOMALY_POINT_FLAGS priority order that fired; `n_flags` = how many fired."""
    fl = C.ANOMALY_POINT_FLAGS
    case = " ".join(f"WHEN {f} THEN '{f[5:]}'" for f in fl)
    nf = " + ".join(f"CAST({f} AS INTEGER)" for f in fl)
    con.execute(f"""
    COPY (
      SELECT event_id, start_dt,
             CAST(date_diff('hour', (SELECT CAST(min(date) AS TIMESTAMP) FROM read_parquet('{Path(calendar).as_posix()}')),
                            date_trunc('hour', start_dt)) AS INTEGER) AS hour_idx,
             loc_lon AS lon, loc_lat AS lat, CASE {case} END AS flag, {nf} AS n_flags,
             duration_s, displacement_m, implied_speed_kmh
      FROM {pq(events)}
      WHERE segment_class = 'anomalous' AND NOT flag_duplicate AND NOT flag_hotspot AND loc_source <> 'none'
      ORDER BY event_id) TO '{Path(out).as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


# --------------------------------------------------------------------------- summary
def summarize(con, events, cells: dict, daily: pd.DataFrame) -> None:
    q = lambda s: con.execute(s).df()
    n_nd = q(f"SELECT count(*) n FROM {pq(events)} WHERE NOT flag_duplicate").n[0]
    n_an = q(f"SELECT count(*) n FROM {pq(events)} WHERE NOT flag_duplicate AND NOT flag_hotspot").n[0]
    n_loc = q(f"SELECT count(*) n FROM {pq(events)} WHERE NOT flag_duplicate AND NOT flag_hotspot AND loc_source<>'none'").n[0]
    df7 = cells[C.CELL_DAILY_RES]
    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    print(f"non-duplicate events: {n_nd:,} | analysis set (also minus hotspots): {n_an:,} | located: {n_loc:,}")
    for f in ["hourly", *[f"cells_r{r}" for r in C.CELL_RESOLUTIONS], "daily", "cell_daily_r7", "segments", "timeline_hourly", "cell_hour_r7", "anomalies"]:
        p = P / f"{f}.parquet"
        rows = q(f"SELECT count(*) n FROM {pq(p)}").n[0]
        print(f"  {f + '.parquet':24s} {rows:>12,} rows  {p.stat().st_size / 1e6:8.1f} MB")
    print("\nReconciliation checks:")
    h = q(f"SELECT count(*) rows, sum(is_start_hour::INT) start_rows, sum(minutes_in_hour) mins FROM {pq(P/'hourly.parquet')}").iloc[0]
    e = q(f"SELECT sum(duration_s)/60.0 mins FROM {pq(events)} WHERE NOT flag_duplicate").iloc[0]
    print(f"  hourly: {int(h.start_rows):,} start-hour rows vs {n_nd:,} events  ({'OK' if int(h.start_rows)==n_nd else 'MISMATCH'})")
    print(f"  hourly minutes {h.mins:,.1f} vs sum(duration)/60 {e.mins:,.1f}  (diff {h.mins - e.mins:+.3f})")
    print(f"  hourly rows / events = {h.rows / n_nd:.4f}; extra rows are events crossing an hour boundary")
    for r, df in cells.items():
        print(f"  cells_r{r}: sum(event_count) = {int(df.event_count.sum()):,} vs located analysis events {n_loc:,} "
              f"({'OK' if int(df.event_count.sum())==n_loc else 'MISMATCH'})")
    print(f"  daily: sum(n_events) = {int(daily.n_events.sum()):,} vs {n_an:,}; days with file {int(daily.has_file.sum())}, "
          f"days without file {int((~daily.has_file).sum())} -> n_events NaN: {int(daily.n_events[~daily.has_file].isna().sum())}")
    cd = q(f"SELECT sum(n_events) n, count(DISTINCT h3) cells FROM {pq(P/'cell_daily_r7.parquet')}").iloc[0]
    print(f"  cell_daily_r7: sum(n_events) = {int(cd.n):,} vs {n_loc:,} ({'OK' if int(cd.n)==n_loc else 'MISMATCH'}), {int(cd.cells):,} cells")
    th = q(f"SELECT sum(n_events) n, sum(n_unlocated) u, sum(n_anomalous) a, sum(outage_minutes) m, count(*) rows FROM {pq(P/'timeline_hourly.parquet')}").iloc[0]
    print(f"  timeline_hourly: sum(n_events) = {int(th.n):,} vs {n_an:,} ({'OK' if int(th.n)==n_an else 'MISMATCH'}); "
          f"unlocated {int(th.u):,} vs {n_an - n_loc:,} ({'OK' if int(th.u)==n_an - n_loc else 'MISMATCH'}); "
          f"rows {int(th.rows):,} = 24 x {int(daily.has_file.sum())} days ({'OK' if int(th.rows)==24*int(daily.has_file.sum()) else 'MISMATCH'}); "
          f"outage minutes vs daily: {th.m:,.1f} vs {daily.outage_minutes.sum():,.1f}")
    tc = q(f"SELECT sum(n_stationary + n_mobile_brief + n_mobile_long + n_unknown + n_anomalous) n FROM {pq(P/'timeline_hourly.parquet')}").iloc[0]
    print(f"  timeline_hourly: class counts sum to {int(tc.n):,} ({'OK' if int(tc.n)==n_an else 'MISMATCH'})")
    an = q(f"SELECT count(*) n, count(DISTINCT flag) f FROM {pq(P/'anomalies.parquet')}").iloc[0]
    print(f"  anomalies: {int(an.n):,} located anomalous events, {int(an.f)} distinct primary flags")
    ch = q(f"SELECT sum(n_events) n, sum(dur_s)/60.0 m, count(*) rows FROM {pq(P/'cell_hour_r7.parquet')}").iloc[0]
    print(f"  cell_hour_r7: sum(n_events) = {int(ch.n):,} vs located-by-r7 {int(df7.event_count.sum()):,} ({'OK' if int(ch.n)==int(df7.event_count.sum()) else 'MISMATCH'}); "
          f"duration {ch.m:,.1f} min vs cells_r7 {df7.outage_minutes.sum():,.1f}; {int(ch.rows):,} rows")
    print("\nCell confidence (share of cells | share of events):")
    for r, df in cells.items():
        g = df.groupby("confidence").agg(cells=("h3", "size"), events=("event_count", "sum"))
        g = g.reindex(["high", "medium", "sparse"]).fillna(0)
        print(f"  r{r}: " + " | ".join(f"{k}: {int(v.cells):,} cells ({v.cells/len(df):.1%}), {v.events/df.event_count.sum():.1%} events"
                                        for k, v in g.iterrows()))
    print("\nDistinct active days per cell (quantiles 25/50/75/90):")
    for r, df in cells.items():
        print(f"  r{r}: {df.distinct_active_days.quantile([.25,.5,.75,.9]).tolist()}   events: {df.event_count.quantile([.25,.5,.75,.9]).tolist()}")
    print("\nHotspot cells (cells that contain excluded hotspot events):",
          {r: int((df.n_hotspot_events > 0).sum()) for r, df in cells.items()})
    z = daily[daily.has_file]
    print(f"\ndaily: located share of events {z.n_events_located.sum()/z.n_events.sum():.4f}; "
          f"activity_index min {z.activity_index.min():.3f} median {z.activity_index.median():.3f}; "
          f"days with activity_index < 0.5: {int((z.activity_index < 0.5).sum())} (incl. Fri/Sat dips vs own weekday median)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ev, cal = P / "events.parquet", P / "coverage_calendar.parquet"
    con = connect()
    t = time.time()
    lap = lambda m: print(f"{m} ({time.time() - t:.0f}s)", flush=True)
    build_hourly(con, ev, P / "hourly.parquet"); lap("hourly.parquet")
    cells = {}
    src = derived_res_view(con, ev)
    for r in C.CELL_RESOLUTIONS:
        cells[r] = build_cells(con, ev, r, P / f"cells_r{r}.parquet", src if r not in C.H3_RESOLUTIONS else None)
        lap(f"cells_r{r}.parquet")
    daily = build_daily(con, ev, P / "hourly.parquet", cal, P / "daily.parquet"); lap("daily.parquet")
    build_cell_daily(con, ev, P / "hourly.parquet", cal, P / "cell_daily_r7.parquet"); lap("cell_daily_r7.parquet")
    build_segments(con, ev, P / "segments.parquet"); lap("segments.parquet")
    build_timeline_hourly(con, P / "hourly.parquet", cal, P / "timeline_hourly.parquet"); lap("timeline_hourly.parquet")
    build_cell_hour(con, ev, cal, P / "cell_hour_r7.parquet"); lap("cell_hour_r7.parquet")
    build_anomalies(con, ev, cal, P / "anomalies.parquet"); lap("anomalies.parquet")
    summarize(con, ev, cells, daily)
    import shutil; shutil.rmtree(P / "_duck_tmp", ignore_errors=True)


if __name__ == "__main__":
    main()
