"""Step 2 - clean + enrich raw_combined.parquet into events.parquet.   Run: python -m src.preprocess [--limit-days N]

Design: nothing is deleted. Every raw row stays and gets boolean `flag_*` columns; downstream code filters.
Pass 1 (pandas, one calendar day at a time): parse, location choice, displacement/speed, H3, per-row flags, duplicates.
Pass 2 (DuckDB over all days): repeated-coordinate hotspots, final events.parquet + hotspots.parquet.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time

import duckdb
import h3.api.basic_int as h3i
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config as C
from src import parsers as P
from src.geo import haversine_m

PARTS_DIR = C.PROCESSED_DIR / "_parts"
FLAGS = ["flag_missing_coords", "flag_no_location", "flag_zero_coords", "flag_outside_bbox", "flag_swapped_latlon",
         "flag_duration_mismatch", "flag_end_before_start", "flag_speed_gt_max", "flag_duplicate",
         "flag_value_ge_30", "flag_open_event"]          # + flag_hotspot added in pass 2


# --------------------------------------------------------------------------- pass 1
def process_day(g: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Enrich one day of raw rows (strings) -> one row per raw row. Pure function, unit-tested."""
    g = g.reset_index(drop=True)
    n = len(g)
    stats = {}
    start_dt = P.parse_datetime(g.EventStartDate, g.EventStartTime)
    end_dt = P.parse_datetime(g.EventEndDate, g.EventEndTime)
    dur = P.parse_duration(g.TotalDuration)
    stats["unparseable_start"] = int((start_dt.isna()).sum())
    stats["unparseable_end_nonnull"] = int((end_dt.isna() & g.EventEndDate.notna()).sum())
    stats["unparseable_duration_nonnull"] = int((dur.isna() & g.TotalDuration.notna()).sum())
    s_raw, e_raw = P.parse_lonlat(g.StartLongLat), P.parse_lonlat(g.EndLongLat)
    stats["unparseable_coord_nonnull"] = int((s_raw.a.isna() & g.StartLongLat.notna()).sum()
                                             + (e_raw.a.isna() & g.EndLongLat.notna()).sum())

    s_lon, s_lat, s_swap, s_in = P.normalize_lonlat(s_raw.a, s_raw.b)
    e_lon, e_lat, e_swap, e_in = P.normalize_lonlat(e_raw.a, e_raw.b)
    s_has, e_has = s_raw.a.notna().to_numpy(), e_raw.a.notna().to_numpy()

    # usable location: start if valid, else end, else none
    use_s, use_e = s_in, (~s_in) & e_in
    loc_lon = np.where(use_s, s_lon, np.where(use_e, e_lon, np.nan))
    loc_lat = np.where(use_s, s_lat, np.where(use_e, e_lat, np.nan))
    loc_source = np.where(use_s, "start", np.where(use_e, "end", "none"))
    has_loc = loc_source != "none"

    both_ok = s_in & e_in
    disp = np.where(both_ok, haversine_m(s_lon, s_lat, e_lon, e_lat), np.nan)
    dur_f = dur.astype("float64").to_numpy()
    speed = np.where(both_ok & ~np.isnan(dur_f),
                     disp / 1000.0 / (np.maximum(dur_f, C.MIN_DURATION_FOR_SPEED_S) / 3600.0), np.nan)
    check = ((end_dt - start_dt).dt.total_seconds()).round().astype("Int64")
    check_f = check.astype("float64").to_numpy()
    sd, ed = start_dt.dt.normalize(), end_dt.dt.normalize()
    n_days = ((ed - sd).dt.days + 1).astype("Int64")
    value = pd.to_numeric(g.EventValue, errors="coerce").astype("float32")

    # H3 (only where a usable location exists)
    cells = {r: np.full(n, -1, dtype="int64") for r in C.H3_RESOLUTIONS}
    idx = np.flatnonzero(has_loc)
    finest = max(C.H3_RESOLUTIONS)
    fine = [h3i.latlng_to_cell(la, lo, finest) for la, lo in zip(loc_lat[idx], loc_lon[idx])]
    for r in C.H3_RESOLUTIONS:
        cells[r][idx] = fine if r == finest else [h3i.cell_to_parent(c, r) for c in fine]

    out = pd.DataFrame({
        "event_id": (g.file_date.dt.strftime("%Y%m%d").astype("int64") * 1_000_000 + np.arange(1, n + 1)),
        "file_date": g.file_date,
        "start_dt": start_dt, "end_dt": end_dt,
        "duration_s": dur, "duration_check_s": check, "event_value": value,
        "start_lon": s_lon, "start_lat": s_lat, "end_lon": e_lon, "end_lat": e_lat,
        "loc_lon": loc_lon, "loc_lat": loc_lat, "loc_source": loc_source,
        "displacement_m": disp, "implied_speed_kmh": speed,
        "crosses_midnight": (ed > sd).fillna(False).to_numpy(), "n_days_spanned": n_days,
    })
    for r in C.H3_RESOLUTIONS:
        out[f"h3_r{r}"] = pd.Series(cells[r], dtype="Int64").where(has_loc, pd.NA)

    out["duration_class"] = np.select(
        [dur_f < e for e in C.DURATION_CLASS_EDGES_S] + [~np.isnan(dur_f)],
        list(C.DURATION_CLASS_LABELS), default=None)

    # ---- flags (never delete)
    zero = ((s_raw.a == 0) & (s_raw.b == 0)) | ((e_raw.a == 0) & (e_raw.b == 0))
    out["flag_missing_coords"] = ~(s_has & e_has)
    out["flag_no_location"] = ~has_loc
    out["flag_zero_coords"] = zero.to_numpy()
    out["flag_outside_bbox"] = (s_has & ~s_in) | (e_has & ~e_in)
    out["flag_swapped_latlon"] = s_swap | e_swap
    out["flag_duration_mismatch"] = np.abs(dur_f - check_f) > C.DURATION_MISMATCH_S      # NaN -> False
    out["flag_end_before_start"] = (end_dt < start_dt).to_numpy()
    out["flag_speed_gt_max"] = speed > C.MAX_SPEED_KMH
    key = ["start_dt", "end_dt", "start_lon", "start_lat", "end_lon", "end_lat", "duration_s", "event_value"]
    out["flag_duplicate"] = out.duplicated(subset=key, keep="first").to_numpy()          # 2nd+ copies only
    out["flag_value_ge_30"] = (value >= C.SIGNAL_ANOMALY_MIN).fillna(False).to_numpy()
    out["flag_open_event"] = (end_dt.isna() | dur.isna()).to_numpy()

    # ---- segment class: anomalous > unknown > stationary > mobile_brief/mobile_long
    anomalous = out[list(C.ANOMALOUS_FLAGS)].any(axis=1).to_numpy()
    no_disp = np.isnan(disp)
    out["segment_class"] = np.select(
        [anomalous, no_disp | np.isnan(dur_f), disp < C.STATIONARY_MAX_M, dur_f < C.MOBILE_BRIEF_MAX_S],
        ["anomalous", "unknown", "stationary", "mobile_brief"], default="mobile_long")
    return out, stats


def run_pass1(limit_days: int | None) -> dict:
    if PARTS_DIR.exists():
        shutil.rmtree(PARTS_DIR)
    PARTS_DIR.mkdir(parents=True)
    pf = pq.ParquetFile(C.PROCESSED_DIR / "raw_combined.parquet")
    totals, carry, last_date, done, rows, t0 = {}, None, None, 0, 0, time.time()

    def handle(g):
        nonlocal done, rows
        out, st = process_day(g)
        pq.write_table(pa.Table.from_pandas(out, preserve_index=False),
                       PARTS_DIR / f"{g.file_date.iloc[0].date()}.parquet", compression="zstd")
        for k, v in st.items():
            totals[k] = totals.get(k, 0) + v
        done += 1; rows += len(out)
        if done % 20 == 0:
            print(f"  {done} days, {rows:,} rows, {time.time() - t0:.0f}s", flush=True)

    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i).to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
        assert df.file_date.is_monotonic_increasing, "raw_combined.parquet must be sorted by file_date"
        last_date = df.file_date.iloc[-1]
        carry = df[df.file_date == last_date]
        for _, g in df[df.file_date != last_date].groupby("file_date", sort=True):
            handle(g)
            if limit_days and done >= limit_days:
                return totals
    if carry is not None and not (limit_days and done >= limit_days):
        handle(carry)
    return totals


# --------------------------------------------------------------------------- pass 2
def run_pass2() -> None:
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute(f"SET temp_directory='{(C.PROCESSED_DIR / '_duck_tmp').as_posix()}'")
    parts = f"read_parquet('{(PARTS_DIR / '*.parquet').as_posix()}')"
    k, D = C.COORD_KEY_DECIMALS, 10 ** C.COORD_KEY_DECIMALS
    con.execute(f"""
      CREATE TABLE hot AS
      WITH cand AS (
        SELECT cast(round(loc_lon*{D}) AS BIGINT) kx, cast(round(loc_lat*{D}) AS BIGINT) ky, count(*) n
        FROM {parts} WHERE loc_source <> 'none' GROUP BY 1,2 HAVING count(*) >= {C.HOTSPOT_MIN_EVENTS})
      SELECT c.kx, c.ky, c.n AS n_events, count(DISTINCT p.file_date) AS n_days,
             avg(CASE WHEN p.displacement_m IS NOT NULL THEN (p.displacement_m < {C.HOTSPOT_STUCK_M})::INT END) AS stuck_share,
             median(p.duration_s) AS median_duration_s
      FROM cand c JOIN {parts} p
        ON cast(round(p.loc_lon*{D}) AS BIGINT)=c.kx AND cast(round(p.loc_lat*{D}) AS BIGINT)=c.ky
      GROUP BY c.kx, c.ky, c.n""")
    print("\nHotspot candidates (>= %d events):" % C.HOTSPOT_MIN_EVENTS)
    print(con.execute(f"""SELECT kx/{D}.0 AS lon, ky/{D}.0 AS lat, n_events, n_days, round(stuck_share,3) stuck_share,
        median_duration_s, (n_days>={C.HOTSPOT_MIN_DAYS} AND stuck_share>={C.HOTSPOT_MIN_STUCK_SHARE}) AS is_hotspot
        FROM hot ORDER BY n_events DESC""").df().to_string(index=False))
    con.execute(f"""CREATE VIEW hot_ok AS SELECT * FROM hot
                    WHERE n_days >= {C.HOTSPOT_MIN_DAYS} AND stuck_share >= {C.HOTSPOT_MIN_STUCK_SHARE}""")
    con.execute(f"""COPY (SELECT kx/{D}.0 AS lon, ky/{D}.0 AS lat, n_events, n_days, stuck_share, median_duration_s
                     FROM hot_ok ORDER BY n_events DESC)
                    TO '{(C.PROCESSED_DIR / 'hotspots.parquet').as_posix()}' (FORMAT parquet)""")
    out = (C.PROCESSED_DIR / "events.parquet").as_posix()
    con.execute(f"""COPY (
        SELECT p.*, (h.kx IS NOT NULL) AS flag_hotspot
        FROM {parts} p LEFT JOIN hot_ok h
          ON cast(round(p.loc_lon*{D}) AS BIGINT)=h.kx AND cast(round(p.loc_lat*{D}) AS BIGINT)=h.ky
        ORDER BY p.event_id) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    shutil.rmtree(PARTS_DIR, ignore_errors=True)
    shutil.rmtree(C.PROCESSED_DIR / "_duck_tmp", ignore_errors=True)


# --------------------------------------------------------------------------- summary
def summarize(totals: dict) -> None:
    con = duckdb.connect()
    ev = f"read_parquet('{(C.PROCESSED_DIR / 'events.parquet').as_posix()}')"
    q = lambda s: con.execute(s).df()
    n = q(f"SELECT count(*) n FROM {ev}").n[0]
    print(f"\n{'=' * 78}\nSUMMARY  ({n:,} events -> data/processed/events.parquet)\n{'=' * 78}")
    print("parse failures on non-null raw values:", totals)
    allflags = FLAGS + ["flag_hotspot"]
    cnt = q("SELECT " + ",".join(f"sum({f}::INT) AS {f}" for f in allflags) + f" FROM {ev}").T
    cnt.columns = ["rows"]; cnt["pct"] = cnt.rows / n * 100
    print("\nRows flagged per rule:"); print(cnt.to_string(float_format=lambda v: f"{v:,.3f}" if v < 100 else f"{v:,.0f}"))
    anyf = " OR ".join(allflags)
    print("\nrows with >= 1 flag:", q(f"SELECT count(*) n FROM {ev} WHERE {anyf}").n[0],
          "| excluding missing_coords/no_location/open_event:",
          q("SELECT count(*) n FROM " + ev + " WHERE " + " OR ".join(f for f in allflags if f not in
            ("flag_missing_coords", "flag_no_location", "flag_open_event"))).n[0])
    for col in ("segment_class", "duration_class", "loc_source"):
        d = q(f"SELECT {col}, count(*) n, round(count(*)*100.0/{n},2) pct FROM {ev} GROUP BY 1 ORDER BY 2 DESC")
        print(f"\n{col}:"); print(d.to_string(index=False))
    print("\nsegment_class x duration_class (clean rows only: no flag except missing/no_location/open/hotspot):")
    clean = " AND ".join(f"NOT {f}" for f in allflags if f not in
                         ("flag_missing_coords", "flag_no_location", "flag_open_event", "flag_hotspot"))
    print(q(f"""SELECT segment_class, duration_class, count(*) n FROM {ev} WHERE {clean}
        GROUP BY ALL ORDER BY 1,2""").pivot(index="segment_class", columns="duration_class", values="n").fillna(0).astype(int).to_string())
    print("\ndisplacement_m / speed quantiles (events with both coordinates):")
    print(q(f"""SELECT quantile_cont(displacement_m,[0.1,0.25,0.5,0.75,0.9,0.99]) d,
        quantile_cont(implied_speed_kmh,[0.5,0.9,0.99,0.999]) s FROM {ev}""").iloc[0].to_dict())
    print("\ndistinct H3 cells:", q(f"SELECT count(DISTINCT h3_r5) r5, count(DISTINCT h3_r7) r7, count(DISTINCT h3_r9) r9 FROM {ev}").iloc[0].to_dict())
    print("crosses_midnight:", q(f"SELECT sum(crosses_midnight::INT) n FROM {ev}").n[0],
          "| n_days_spanned >= 3:", q(f"SELECT count(*) n FROM {ev} WHERE n_days_spanned >= 3").n[0])
    print("start date != file_date (cross-file duplicates would be missed if > 0):",
          q(f"SELECT count(*) n FROM {ev} WHERE date_trunc('day', start_dt) <> file_date").n[0])


def main() -> None:
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-days", type=int, default=None, help="debug: process only the first N days")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    print("Pass 1: per-day parsing, location, H3, flags ...", flush=True)
    totals = run_pass1(a.limit_days)
    print(f"Pass 1 done in {time.time() - t0:.0f}s. Pass 2: hotspots + final write ...", flush=True)
    run_pass2()
    summarize(totals)
    print(f"\nTotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
