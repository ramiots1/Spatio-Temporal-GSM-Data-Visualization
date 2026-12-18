"""Hexagon / hotspot inspector: DuckDB queries over events.parquet (about 0.3 s per scan) and the small figures they feed.

Everything here is pure (no Dash components): app.py renders the results. Queries are parametrised; only integers that
come from the app itself (H3 ids, hour ranges, class names from fixed lists) are ever formatted into SQL.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dashboard.query import DUR, SEG
from dashboard.viz import SEG_COLORS
from src import config as C

EVENTS = (C.PROCESSED_DIR / "events.parquet").as_posix()
SCORES = C.PROCESSED_DIR / "event_scores.parquet"            # model anomaly scores (src/ml_anomaly.py); optional
ALL_FLAGS = ["flag_missing_coords", "flag_no_location", "flag_zero_coords", "flag_outside_bbox", "flag_swapped_latlon",
             "flag_duration_mismatch", "flag_end_before_start", "flag_speed_gt_max", "flag_value_ge_30", "flag_open_event"]
FLAG_TEXT = {
    "flag_missing_coords": "start or end coordinate missing (the other one is used for the position when valid)",
    "flag_no_location": "no usable coordinate at all: the event is not on the map",
    "flag_zero_coords": "a coordinate is (0, 0)",
    "flag_outside_bbox": "a coordinate is outside the Algeria bounding box",
    "flag_swapped_latlon": "latitude/longitude look swapped (fixed for the position, kept as a flag)",
    "flag_duration_mismatch": f"TotalDuration differs from end - start by more than {C.DURATION_MISMATCH_S} s",
    "flag_end_before_start": "end time is before start time",
    "flag_speed_gt_max": f"implied start->end speed above {C.MAX_SPEED_KMH} km/h: a stale or wrong position",
    "flag_value_ge_30": "EventValue >= 30 although only < 30% events are logged",
    "flag_open_event": "event still open at the end of its file",
}
SEG_TEXT = {
    "stationary": f"start and end within {C.STATIONARY_MAX_M} m: a vehicle that stayed in place",
    "mobile_brief": f"moving, shorter than {C.MOBILE_BRIEF_MAX_S // 60} min: tunnel / shadow zone",
    "mobile_long": f"moving, at least {C.MOBILE_BRIEF_MAX_S // 60} min: a long stretch without signal",
    "anomalous": "a GPS / duration anomaly rule fired",
    "unknown": "only one coordinate: displacement cannot be computed",
}
COLS = ["event_id", "start_dt", "duration", "segment_class", "duration_class", "displacement_m", "speed_kmh", "loc_source", "flags",
        "anomaly_score", "reason"]


def connect():
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    return con


# ----------------------------------------------------------------------------- WHERE clause
STORED_RES = (5, 7, 9)                                      # events.parquet carries h3_r5 / r7 / r9; r6 and r8 are derived


def cell_condition(res: int, h3_int: int) -> str:
    """SQL condition selecting the events of one cell. r6 / r8 are not stored: src/aggregate.py assigns an event to
    the r6 / r8 PARENT of its r9 cell, so the same events are the ones whose r9 cell is a child of the cell
    (r6: 343 r9 children, r8: 7)."""
    if res in STORED_RES:
        return f"h3_r{res} = {int(h3_int)}"
    import h3.api.basic_int as h3i
    kids = h3i.cell_to_children(int(h3_int), 9)
    return f"h3_r9 IN ({','.join(str(int(k)) for k in kids)})"


def where(target: dict, cube, ranges, hw, segs, durs) -> tuple[str, list]:
    """SQL condition + parameters for one inspected thing under the current selection.
    target: {"kind": "cell", "res": r, "h3_int": id}  or  {"kind": "hot", "lon": x, "lat": y}
    ranges: list of (h0, h1) hour ranges (any of them); [None] = no time filter."""
    p: list = []
    if target["kind"] == "cell":
        w = [cell_condition(int(target["res"]), int(target["h3_int"])), "NOT flag_duplicate", "NOT flag_hotspot"]
    else:
        w = ["flag_hotspot", "NOT flag_duplicate", "abs(loc_lon - ?) < 0.000001", "abs(loc_lat - ?) < 0.000001"]
        p += [float(target["lon"]), float(target["lat"])]
    if ranges and ranges[0] is not None:
        parts = []
        for h0, h1 in ranges:
            parts.append("(start_dt >= CAST(? AS TIMESTAMP) AND start_dt < CAST(? AS TIMESTAMP))")
            p += [str(cube.ts(h0)), str(cube.ts(h1))]
        w.append("(" + " OR ".join(parts) + ")")
    if hw:
        ids = ",".join(str(int(a) * 24 + int(b)) for a, b in sorted(hw))
        w.append(f"((isodow(start_dt) - 1) * 24 + hour(start_dt)) IN ({ids})")
    if segs is not None and len(segs) < len(SEG):
        w.append("segment_class IN (" + ",".join(f"'{s}'" for s in segs if s in SEG) + ")" if segs else "FALSE")
    if durs is not None and len(durs) < len(DUR):
        names = [d for d in durs if d in DUR and d != "no duration"]
        cond = "duration_class IN (" + ",".join(f"'{d}'" for d in names) + ")" if names else "FALSE"
        w.append(f"({cond} OR duration_class IS NULL)" if "no duration" in durs and names else
                 "duration_class IS NULL" if "no duration" in durs else cond)
    return " AND ".join(w), p


# ----------------------------------------------------------------------------- summary (one scan into a temp table)
def summarize(w: str, p: list) -> dict:
    con = connect()
    flag_sql = ", ".join(f"sum(CAST({f} AS INTEGER)) AS {f}" for f in ALL_FLAGS)
    con.execute(f"CREATE TEMP TABLE t AS SELECT event_id, file_date, start_dt, duration_s, segment_class, loc_source, "
                f"{', '.join(ALL_FLAGS)} FROM read_parquet('{EVENTS}') WHERE {w}", p)
    head = con.execute(f"""SELECT count(*) AS n, coalesce(sum(duration_s), 0) / 60.0 AS outage_min, count(DISTINCT file_date) AS days,
                             median(duration_s) AS med, quantile_cont(duration_s, 0.9) AS p90, avg(duration_s) AS mean,
                             min(start_dt) AS first_seen, max(start_dt) AS last_seen,
                             count(*) FILTER (WHERE loc_source = 'end') AS n_end, {flag_sql} FROM t""").df().iloc[0].to_dict()
    seg = con.execute("SELECT segment_class, count(*) AS n FROM t GROUP BY 1").df().set_index("segment_class").n.to_dict()
    bins = C.HIST_BINS_PER_DECADE
    hist = con.execute(f"SELECT CAST(floor(log10(greatest(duration_s, 1)) * {bins}) AS INTEGER) AS b, count(*) AS n FROM t "
                       "WHERE duration_s IS NOT NULL GROUP BY 1 ORDER BY 1").df()
    ml = None
    if SCORES.exists() and int(head["n"]):
        lo, hi = con.execute("SELECT min(event_id), max(event_id) FROM t").fetchone()
        ml = con.execute(f"""SELECT avg(s.anomaly_score) AS mean, max(s.anomaly_score) AS max,
                               count(*) FILTER (WHERE s.anomaly_pct >= {1 - C.ANOMALY_TOP_FRAC}) AS n_top,
                               mode(s.reason) FILTER (WHERE s.anomaly_pct >= {1 - C.ANOMALY_TOP_FRAC}) AS top_reason
                             FROM t JOIN read_parquet('{SCORES.as_posix()}') s USING (event_id)
                             WHERE s.event_id BETWEEN {int(lo)} AND {int(hi)}""").df().iloc[0].to_dict()
    con.close()
    return {"head": head, "seg": seg, "hist": hist, "ml": ml}


def page(w: str, p: list, page_current: int, page_size: int) -> list[dict]:
    con = connect()
    fl = ", ".join(f"CASE WHEN {f} THEN '{f[5:]}' END" for f in ALL_FLAGS)
    df = con.execute(f"""SELECT event_id, strftime(start_dt, '%Y-%m-%d %H:%M:%S') AS start_dt, duration_s, segment_class,
                                coalesce(duration_class, 'n/a') AS duration_class, round(displacement_m, 0) AS displacement_m,
                                round(implied_speed_kmh, 1) AS speed_kmh, loc_source, concat_ws(', ', {fl}) AS flags
                         FROM read_parquet('{EVENTS}') WHERE {w} ORDER BY event_id LIMIT {int(page_size)} OFFSET {int(page_current) * int(page_size)}""", p).df()
    df["anomaly_score"], df["reason"] = None, None
    if SCORES.exists() and len(df):
        ids = ",".join(str(int(i)) for i in df.event_id)
        sc = con.execute(f"""SELECT event_id, printf('%.4f', anomaly_score) AS anomaly_score,
                                    CAST(reason AS VARCHAR) || CASE WHEN reason_z >= 0 THEN ' ↑ ' ELSE ' ↓ ' END
                                      || printf('(%+.1f)', reason_z) AS reason
                             FROM read_parquet('{SCORES.as_posix()}') WHERE event_id IN ({ids})""").df()
        df = df.drop(columns=["anomaly_score", "reason"]).merge(sc, on="event_id", how="left")
    con.close()
    from dashboard import viz
    df["duration"] = [viz.fmt_duration(x) if pd.notna(x) else "n/a" for x in df.pop("duration_s")]
    return df[COLS].astype(object).where(df[COLS].notna(), None).to_dict("records")


# ----------------------------------------------------------------------------- figures
INK, MUTED, GRID = "#e5e5e5", "#9a9a9a", "#2a2a2a"


def hist_figure(hist: pd.DataFrame, height: int = 215) -> dict:
    bins = C.HIST_BINS_PER_DECADE
    if hist.empty:
        return {"data": [], "layout": {"height": height, "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "annotations": [{"text": "no events", "showarrow": False}]}}
    lo = 10 ** (hist.b / bins)
    hi = 10 ** ((hist.b + 1) / bins)
    from dashboard import viz
    mid_log = (hist.b + 0.5) / bins                                             # bars live on a linear log10 axis
    classes = np.searchsorted(C.DURATION_CLASS_EDGES_S, 10 ** mid_log)
    bar_color = ["#d4d4d4" if i % 2 == 0 else "#8f8f8f" for i in classes]       # alternate shade per duration class (neutral: not the map scale)
    ticks = [1, 10, 60, 300, 1800, 7200, 86400]
    shapes = [{"type": "line", "xref": "x", "yref": "paper", "x0": np.log10(e), "x1": np.log10(e), "y0": 0, "y1": 1,
               "line": {"color": "#6b6b6b", "width": 1, "dash": "dot"}} for e in C.DURATION_CLASS_EDGES_S]
    return {"data": [{"type": "bar", "x": mid_log.tolist(), "y": hist.n.tolist(), "width": 0.92 / bins, "marker": {"color": bar_color},
                      "hovertext": [f"{viz.fmt_duration(a)} to {viz.fmt_duration(b)}<br><b>{int(n):,}</b> events" for a, b, n in zip(lo, hi, hist.n)],
                      "hoverinfo": "text"}],
            "layout": {"height": height, "margin": {"l": 44, "r": 8, "t": 6, "b": 36}, "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}}, "bargap": 0.05,
                       "xaxis": {"title": {"text": "duration (log scale; dotted = class edges)", "font": {"size": 11, "color": MUTED}},
                                 "tickvals": [float(np.log10(t)) for t in ticks], "ticktext": ["1 s", "10 s", "1 min", "5 min", "30 min", "2 h", "1 d"],
                                 "tickfont": {"size": 10, "color": MUTED}, "showgrid": False, "fixedrange": True,
                                 "range": [-0.05, float(max(mid_log.max() + 0.3, np.log10(3600)))]},
                       "yaxis": {"gridcolor": GRID, "tickfont": {"size": 10, "color": MUTED}, "fixedrange": True, "tickformat": ",.0f"},
                       "shapes": shapes, "font": {"color": INK}}}


def seg_figure(seg: dict, height: int = 215) -> dict:
    names = [s for s in SEG if seg.get(s, 0) > 0] or list(SEG)
    n = [int(seg.get(s, 0)) for s in names]
    tot = max(sum(n), 1)
    return {"data": [{"type": "bar", "orientation": "h", "y": names, "x": n, "marker": {"color": [SEG_COLORS[s] for s in names]},
                      "text": [f"{v:,} ({v / tot:.0%})" for v in n], "textposition": "outside", "cliponaxis": False,
                      "hovertext": [f"<b>{s}</b>: {v:,} events ({v / tot:.1%})<br>{SEG_TEXT[s]}" for s, v in zip(names, n)], "hoverinfo": "text"}],
            "layout": {"height": height, "margin": {"l": 92, "r": 78, "t": 4, "b": 24}, "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}},
                       "xaxis": {"gridcolor": GRID, "tickfont": {"size": 10, "color": MUTED}, "fixedrange": True, "tickformat": ",.0f"},
                       "yaxis": {"autorange": "reversed", "tickfont": {"size": 11}, "fixedrange": True}, "font": {"color": INK}}}


# ----------------------------------------------------------------------------- hotspot lookup
def hotspots_in_cell(hot: pd.DataFrame, res: int, h3_int: int) -> pd.DataFrame:
    import h3.api.basic_int as h3i
    cells = [h3i.latlng_to_cell(la, lo, res) for lo, la in zip(hot.lon, hot.lat)]
    return hot[np.array(cells) == int(h3_int)]
