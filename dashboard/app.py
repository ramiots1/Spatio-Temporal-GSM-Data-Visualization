"""GSM dead-zone dashboard (Plotly Dash).   Run from the repo root:  python -m dashboard.app

Reads ONLY precomputed files from data/processed/ (cells_r5/r7/r9, daily, timeline_hourly, cell_hour_r7, hotspots).
No raw data, no heavy computation at start-up: hexagon outlines are built lazily for the cells in view.

Linked views share one selection kept in a dcc.Store ("sel"): a time range (brushed on a timeline or picked on the
calendar) and a set of weekday x hour cells (picked on the heatmap). The map, KPIs and every chart read it.
"""
from __future__ import annotations

import threading
import time

_T0 = time.time()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update  # noqa: E402

from dashboard import charts, inspector, viz  # noqa: E402
from dashboard.query import DUR, SEG, WEEKDAYS, Cube, Layers, class_lookup, confidence  # noqa: E402
from src import config as C  # noqa: E402

P = C.PROCESSED_DIR
EDGE_KM = {5: "8.5 km", 6: "3.2 km", 7: "1.2 km", 8: "461 m", 9: "174 m"}
RES = C.CELL_RESOLUTIONS
FILTER_MAX_RES = 7                         # per-hour / per-class cell data exist at r7 (and its parents r6, r5)
CELL_COLS = ["h3", "h3_int", "lat", "lon", "event_count", "outage_minutes", "median_duration_s", "p90_duration_s",
             "distinct_active_days", "first_seen", "last_seen", "anomaly_share", "end_fallback_share",
             "confidence", "n_hotspot_events"]


# ----------------------------------------------------------------------------- data (precomputed only)
def load():
    daily = pd.read_parquet(P / "daily.parquet")
    hot = pd.read_parquet(P / "hotspots.parquet")
    data, breaks = {}, {}
    for r in RES:
        df = pd.read_parquet(P / f"cells_r{r}.parquet", columns=CELL_COLS)
        df = df[df.event_count > 0].copy()                       # hotspot-only cells are drawn as hotspot markers
        df["mean_s"] = df.outage_minutes * 60.0 / df.event_count
        df = df[df.mean_s > 0].reset_index(drop=True)            # log scale needs a positive mean duration
        bx, by = viz.tertile_breaks(df.event_count), viz.tertile_breaks(df.mean_s)
        df["xc"], df["yc"] = viz.classify(df.event_count, bx), viz.classify(df.mean_s, by)
        df["z"] = viz.bivariate_index(df.xc, df.yc) + 0.5
        df["grp"] = df.confidence
        data[r], breaks[r] = df, (bx, by)
    return daily, hot, data, breaks


DAILY, HOT, DATA, BREAKS = load()
CUBE = Cube()
CUBE.attach(DATA)
LAYERS = Layers(CUBE)
COORD_DECIMALS = {5: 3, 6: 3, 7: 3, 8: 4, 9: 4}   # outline precision (r9 edge ~174 m, 4 decimals ~ 11 m)


def _feature(h_str: str, h_int: int, res: int) -> dict:
    import h3.api.basic_int as h3i                      # lazy: not needed to serve the first page
    d = COORD_DECIMALS[res]
    r = [[round(lng, d), round(lat, d)] for lat, lng in h3i.cell_to_boundary(int(h_int))]
    r.append(r[0])
    return {"type": "Feature", "id": h_str, "geometry": {"type": "Polygon", "coordinates": [r]}}


def hover_data(d: pd.DataFrame) -> list[list]:
    """Compact per-cell numbers/strings for the hover template (much smaller than pre-built HTML)."""
    return [[h, int(n), round(m / 60, 1), viz.fmt_duration(mean), viz.fmt_duration(med), viz.fmt_duration(p90),
             int(days), conf, round(an, 4), round(ef, 4)]
            for h, n, m, mean, med, p90, days, conf, an, ef in zip(
                d.h3, d.event_count, d.outage_minutes * 60, d.mean_s, d.median_duration_s, d.p90_duration_s,
                d.distinct_active_days, d.confidence, d.anomaly_share, d.end_fallback_share)]


_PREP_LOCK = threading.Lock()
_READY: set[int] = set()


def prepare(res: int) -> None:
    """Build (once) the GeoJSON features and hover payload of every cell of a resolution."""
    if res in _READY:
        return
    with _PREP_LOCK:
        if res in _READY:
            return
        df = DATA[res]
        df["feat"] = [_feature(h, i, res) for h, i in zip(df.h3, df.h3_int)]
        df["hov"] = hover_data(df)
        _READY.add(res)


def _warm():
    CUBE._load_ch()                        # cell x hour x class table for the filtered map (~1.5 s)
    LAYERS.seg()
    LAYERS.ano()
    for r in RES:                          # in the background while the first page loads (r9 takes ~8 s)
        prepare(r)


_FIG5: list = []                           # cache of the (viewport-independent) r5 figure


# ----------------------------------------------------------------------------- map views: all / selection / comparison
def _plain(res: int) -> tuple[pd.DataFrame, tuple, dict]:
    prepare(res)
    return DATA[res], BREAKS[res], {}


def _cls(ck):
    return class_lookup(*ck) if ck else None


def _window_table(res: int, rng, hw, ck):
    """Cells re-aggregated inside the selection and class filters (r5 / r7 only). Class breaks are recomputed on it."""
    prepare(res)
    W = CUBE.window(rng, hw, res, _cls(ck))
    n, dur = W["n"], W["dur_s"]
    keep = np.where((n > 0) & (dur > 0))[0]
    t = DATA[res].iloc[keep][["h3", "h3_int", "lat", "lon", "feat"]].copy()
    t["event_count"], t["outage_minutes"] = n[keep], dur[keep] / 60.0
    t["mean_s"] = dur[keep] / n[keep]
    t["distinct_active_days"] = W["days"][keep]
    t["grp"] = confidence(t.event_count, t.distinct_active_days, W["data_days"])
    bx, by = viz.tertile_breaks(t.event_count), viz.tertile_breaks(t.mean_s)
    t["z"] = viz.bivariate_index(viz.classify(t.event_count, bx), viz.classify(t.mean_s, by)) + 0.5
    t["hov"] = [[h, int(c), round(m / 60, 1), viz.fmt_duration(ms), int(d), g]
                for h, c, m, ms, d, g in zip(t.h3, t.event_count, t.outage_minutes * 60, t.mean_s, t.distinct_active_days, t.grp)]
    return t, (bx, by), {"total": W["total"], "data_days": W["data_days"]}


def _compare_table(res: int, A, B, hw, ck):
    prepare(res)
    WA, WB = CUBE.window(A, hw, res, _cls(ck)), CUBE.window(B, hw, res, _cls(ck))
    nA, nB = WA["n"], WB["n"]
    enough = (nA + nB) >= C.CMP_MIN_EVENTS
    keep = np.where(enough)[0]
    t = DATA[res].iloc[keep][["h3", "h3_int", "lat", "lon", "feat"]].copy()
    l2 = viz.log2_share_ratio(nA[keep], nB[keep], WA["total"], WB["total"])
    t["z"] = viz.diverging_class(l2) + 0.5
    t["grp"] = "cmp"
    sA, sB = nA[keep] / max(WA["total"], 1), nB[keep] / max(WB["total"], 1)
    t["hov"] = [[h, int(a), int(b), round(x * 100, 3), round(y * 100, 3), viz.fmt_ratio(r), round((y - x) * 100, 3)]
                for h, a, b, x, y, r in zip(t.h3, nA[keep], nB[keep], sA, sB, l2)]
    return t, None, {"totA": WA["total"], "totB": WB["total"], "low": int(((nA + nB) > 0).sum() - enough.sum()), "drawn": len(keep)}


_VIEW_CACHE: dict = {}


def view_table(view: tuple, res: int):
    if view[0] == "all":
        return _plain(res)
    key = (view, res)
    if key not in _VIEW_CACHE:
        if len(_VIEW_CACHE) > 8:
            _VIEW_CACHE.pop(next(iter(_VIEW_CACHE)))
        _VIEW_CACHE[key] = _window_table(res, view[1], view[2], view[3]) if view[0] == "win" else _compare_table(res, view[1], view[2], view[3], view[4])
    return _VIEW_CACHE[key]


# ----------------------------------------------------------------------------- figure
def hover_template(res: int, kind: str) -> str:
    if kind == "all":
        return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]})<br>"
                "Events: <b>%{customdata[1]:,}</b> · outage %{customdata[2]:,.1f} h<br>"
                "Duration: mean %{customdata[3]} · median %{customdata[4]} · p90 %{customdata[5]}<br>"
                "Active days: <b>%{customdata[6]}</b><br>"
                "Confidence: <b>%{customdata[7]}</b><br>"
                "Anomalous %{customdata[8]:.1%} · positioned from end point %{customdata[9]:.1%}<extra></extra>")
    if kind == "win":
        return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]}) · selection only<br>"
                "Events: <b>%{customdata[1]:,}</b> · outage %{customdata[2]:,.1f} h<br>"
                "Mean duration: %{customdata[3]}<br>Active days in selection: <b>%{customdata[4]}</b><br>"
                "Confidence: <b>%{customdata[5]}</b><extra></extra>")
    return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]})<br>"
            "Share of period A's events: <b>%{customdata[3]:.3f}%</b> (%{customdata[1]:,} events)<br>"
            "Share of period B's events: <b>%{customdata[4]:.3f}%</b> (%{customdata[2]:,} events)<br>"
            "Share change: <b>%{customdata[5]}</b> (%{customdata[6]:+.3f} points)<br>"
            "<i>Shares, not raw counts: each period is normalised by its own total.</i><extra></extra>")


def make_figure(res: int, bounds, view: tuple, show_sparse: bool = True, hex_on: bool = True, extra_traces: list | None = None) \
        -> tuple[dict, int, int, str, tuple | None, dict]:
    """-> (figure, resolution drawn, n cells drawn, note, class breaks, extras). Only cells in view are sent for r7/r9;
    if the view holds more than DASH_MAX_CELLS hexagons a coarser resolution is drawn instead."""
    note = ""
    if view[0] != "all" and res > FILTER_MAX_RES:
        res, note = FILTER_MAX_RES, f" · filtered views go down to r{FILTER_MAX_RES} (per-hour cell data are precomputed at r7): showing r7"
    while True:
        tbl, breaks, extra = view_table(view, res)
        if bounds is not None and res != min(RES):
            x0, y0, x1, y1 = viz.pad_bounds(bounds)
            sub = tbl[(tbl.lon >= x0) & (tbl.lon <= x1) & (tbl.lat >= y0) & (tbl.lat <= y1)]
        else:
            sub = tbl
        if len(sub) <= C.DASH_MAX_CELLS or res == min(RES):
            break
        note = f" · r{res} would need {len(sub):,} hexagons here, showing a coarser resolution: zoom in for r{res}"
        res = max(r for r in RES if r < res)
    if view[0] == "all":
        sub = DATA[res].loc[sub.index]                              # same rows, now with feat / hov columns
    cmp_ = view[0] == "cmp"
    colorscale = viz.diverging_colorscale() if cmp_ else viz.discrete_colorscale()
    opac = {"cmp": 0.9} if cmp_ else C.DASH_OPACITY
    data = []                                                      # plain dicts: skips plotly's slow per-point validation
    for grp in ("cmp",) if cmp_ else ("sparse", "medium", "high"):  # faintest first so solid cells sit on top
        part = sub[sub.grp == grp]
        if part.empty or not hex_on or (grp == "sparse" and not show_sparse):
            continue
        data.append({
            "type": "choroplethmap", "name": grp, "showscale": False, "zmin": 0, "zmax": 7 if cmp_ else 9, "colorscale": colorscale,
            "geojson": {"type": "FeatureCollection", "features": part.feat.tolist()},
            "locations": part.h3.tolist(), "z": part.z.round(1).tolist(),
            "marker": {"opacity": opac[grp], "line": {"width": 0.6, "color": "#101010"}},
            "customdata": part.hov.tolist(), "hovertemplate": hover_template(res, view[0])})
    data += extra_traces or []
    if len(HOT):
        data.append({
            "type": "scattermap", "name": "hotspot", "mode": "markers", "lon": HOT.lon.tolist(), "lat": HOT.lat.tolist(),
            "customdata": [[lo, la, int(n), int(d), float(sh)] for lo, la, n, d, sh in zip(HOT.lon, HOT.lat, HOT.n_events, HOT.n_days, HOT.stuck_share)],
            "marker": {"size": 10, "color": "#ffffff"}, "hovertemplate": "%{text}<br><i>click to inspect</i><extra></extra>",
            "text": [f"<b>Repeated-coordinate hotspot</b> (depot / stuck GPS)<br>{n:,} events excluded from cell counts · "
                     f"seen on {d} days · {s:.0%} with start = end" for n, d, s in zip(HOT.n_events, HOT.n_days, HOT.stuck_share)]})
    lat, lon, zoom = C.DASH_INIT_VIEW
    fig = {"data": data, "layout": {
        "map": {"style": C.DASH_BASEMAP, "center": {"lat": lat, "lon": lon}, "zoom": zoom},
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False, "uirevision": "keep-view",
        "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}, "align": "left"}}}
    drawn = int((~((sub.grp == "sparse") & (not show_sparse))).sum()) if not cmp_ else len(sub)
    return fig, res, (drawn if hex_on else 0), note, breaks, extra


# ----------------------------------------------------------------------------- legend
def tip(text: str) -> html.Span:
    return html.Span("ⓘ", className="tip", **{"data-tip": text})


CMP_TIP = ("Each hexagon is coloured by its SHARE of the period's located events (cell events / all events of that period), "
           "not by raw counts. A fleet that is busier or has more days with data in one period would otherwise make every "
           "hexagon look 'worse'. Green = the hexagon holds a larger share of period B than of period A; purple = a smaller share. "
           f"Ratios use +{C.CMP_PSEUDO_EVENTS} pseudo-events per side, and hexagons with fewer than {C.CMP_MIN_EVENTS} events in A+B are not coloured.")


def layer_legend(info: dict) -> list:
    out = []
    if "seg" in info:
        i = info["seg"]
        if i.get("hidden"):
            out.append(html.Div("Lines hidden: the 'mobile_long' class is switched off.", className="unk"))
        else:
            out.append(html.H4("Mobile segments (start → end)", className="lh"))
            out.append(html.Div([html.Div([html.Span(className="ln", style={"background": c}), html.Span(l)], className="lnrow")
                                 for c, l in zip(viz.LINE_RAMP, viz.segment_bin_labels())], className="lnbox"))
            out.append(html.Div(f"{i['n']:,} in view" + (f", {i['shown']:,} drawn (fixed random sample)" if i["shown"] < i["n"] else ""), className="ybrk"))
    if "ano" in info:
        i = info["ano"]
        if i.get("hidden"):
            out.append(html.Div("Anomaly points hidden ('hide anomalous' is on).", className="unk"))
        else:
            out.append(html.H4("Anomaly points by rule", className="lh"))
            for f, c in viz.FLAG_COLORS.items():
                if not i["counts"].get(f):
                    continue
                out.append(html.Div([html.Span(className="d", style={"background": c, "border": "1px solid #555"}), html.Span(f"{f}: {i['counts'].get(f, 0):,}")], className="unk"))
            out.append(html.Div("rules with no located event in view are not listed", className="ybrk"))
            out.append(html.Div(f"{i['n']:,} located in view" + (f", {i['shown']:,} drawn" if i["shown"] < i["n"] else ""), className="ybrk"))
    return out


def legend(res: int, breaks, kind: str, extra: dict, info: dict | None = None, hex_on: bool = True) -> html.Div:
    lay = layer_legend(info or {})
    if not hex_on:
        return html.Div([html.H4("Layers"), *lay], className="legend") if lay else html.Div()
    if kind == "cmp":
        names = ["x1/4 or less", "", "", "≈ same", "", "", "x4 or more"]
        sw = [html.Div(className="sw", style={"background": c}) for c in viz.DIVERGING]
        scale = html.Div(sw, className="dv")
        lab = html.Div([html.Span("share fell in B"), html.Span("≈ same"), html.Span("share rose in B")], className="dvl")
        brk = html.Div(f"Classes of the share ratio B/A: ≤1/4 · 1/4–1/2 · 1/2–1/1.4 · ±1.4× · 1.4–2× · 2–4× · >4×", className="ybrk")
        unk = html.Div([html.Span(className="c"), html.Span(f"no colour = fewer than {C.CMP_MIN_EVENTS} events in A+B: unknown, not 'unchanged'")], className="unk")
        return html.Div([html.H4(["Change of share · B vs A · ", f"r{res} ", tip(CMP_TIP)]), scale, lab, brk, unk, *lay], className="legend")
    (bx0, bx1), (by0, by1) = breaks
    kids = [html.Div("mean duration  →", className="ylab")]
    names_y = ["short", "medium", "long"]
    for yi in (2, 1, 0):
        for xi in range(3):
            kids.append(html.Div(className="sw", style={"background": viz.PALETTE[yi][xi], "gridColumn": xi + 2, "gridRow": 3 - yi},
                                 title=f"{['few', 'some', 'many'][xi]} events · {names_y[yi]} mean duration"))
    for xi, t in enumerate(["few", "", "many"]):
        kids.append(html.Div(t, className="tick", style={"gridColumn": xi + 2, "gridRow": 4}))
    kids.append(html.Div("events per cell  →", className="xlab", style={"gridColumn": "2 / span 3", "gridRow": 5}))
    f = viz.fmt_count
    scope = "tertiles of the current selection" if kind == "win" else "tertiles, log scale"
    brk = html.Div([html.Div(f"Events ({scope}): ≤ {f(bx0)} · {f(bx0)}–{f(bx1)} · > {f(bx1)}"),
                    html.Div(f"Mean duration: ≤ {viz.fmt_duration(by0)} · {viz.fmt_duration(by0)}–{viz.fmt_duration(by1)} · > {viz.fmt_duration(by1)}")],
                   className="ybrk")
    hi, me = C.CONF_HIGH, C.CONF_MEDIUM
    conf = [html.Div([html.Span(className="c", style={"opacity": C.DASH_OPACITY["high"]}), html.Span(f"high (≥{hi[0]} ev., ≥{hi[1]} days)")], className="conf"),
            html.Div([html.Span(className="c", style={"opacity": C.DASH_OPACITY["medium"]}), html.Span(f"medium (≥{me[0]} ev., ≥{me[1]} days)")], className="conf"),
            html.Div([html.Span(className="c", style={"opacity": C.DASH_OPACITY["sparse"]}), html.Span("sparse: faded, read with care")], className="conf")]
    unk = html.Div([html.Span(className="c"), html.Span("no hexagon = UNKNOWN, not healthy")], className="unk")
    hot = html.Div([html.Span(className="d"), html.Span("depot / stuck-GPS point (excluded)")], className="unk")
    title = f"Events × mean duration · r{res}" + (" · selection" if kind == "win" else "")
    return html.Div([html.H4(title), html.Div(kids, className="bv"), brk, *conf, unk, hot, *lay], className="legend")


# ----------------------------------------------------------------------------- KPIs / notes
def _card(label, value, note, extra=None):
    return html.Div([html.Div(label, className="l"), html.Div(value, className="v"), html.Div(note, className="n"), *(extra or [])], className="kpi")


def kpis_explore(t: dict, scope: str) -> html.Div:
    n = max(t["events"], 1)
    return html.Div([
        _card("Events", f"{t['events']:,.0f}", f"unique events {scope}; depot/stuck-GPS points excluded"),
        _card("Outage hours", f"{t['outage_h']:,.0f} h", f"time below 30% signal {scope}"),
        _card("Unlocated events", f"{t['unlocated'] / n:.2%}", f"{t['unlocated']:,.0f} events not on the map"),
        _card("Flagged anomalous", f"{t['anomalous'] / n:.2%}", f"{t['anomalous']:,.0f} events with a GPS/duration anomaly"),
        _card("Days with data", f"{t['days_data']} / {t['days_total']}", f"{t['days_total'] - t['days_data']} days have no file (no data, not 0)"),
    ], className="kpis")


def _delta(a: float, b: float, pct_points=False) -> html.Span:
    if pct_points:
        d = (b - a) * 100
        return html.Span(f"{d:+.2f} pt", className="dl")
    if a <= 0:
        return html.Span("n/a", className="dl")
    return html.Span(f"{(b - a) / a:+.1%}", className="dl")


def kpis_compare(ta: dict, tb: dict) -> html.Div:
    def per_day(t, k):
        return t[k] / t["days_data"] if t["days_data"] else float("nan")
    rows = [
        ("Events per day with data", lambda t: per_day(t, "events"), lambda v: f"{v:,.0f}", False),
        ("Outage hours per day with data", lambda t: per_day(t, "outage_h"), lambda v: f"{v:,.0f} h", False),
        ("Mean outage per event", lambda t: t["outage_h"] * 60 / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.1f} min", False),
        ("Unlocated events", lambda t: t["unlocated"] / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.2%}", True),
        ("Flagged anomalous", lambda t: t["anomalous"] / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.2%}", True),
    ]
    cards = []
    for label, f, fmt, pp in rows:
        a, b = f(ta), f(tb)
        cards.append(_card(label, [html.Span("B ", className="ab b"), fmt(b)], [html.Span("A ", className="ab a"), fmt(a), " · change ", _delta(a, b, pp)]))
    return html.Div(cards, className="kpis")


def notes(t: dict, who: str = "") -> html.Div:
    """The 'no location' sentence for the current selection + the standing explanation of the colours."""
    n_ev, unloc = t["events"], t["unlocated"]
    if t.get("data_hours", 1) == 0:
        return html.Div(html.Div([html.B("No data in this selection."), " The days or hours you picked have no file (or none of the "
                                  "selected weekday-hours): this is unknown, not zero events."], className="warn"), className="notes")
    r5 = DATA[5]
    n_end = float((r5.event_count * r5.end_fallback_share).sum())
    N = DAILY.n_events.sum()
    return html.Div([
        html.Div([html.B(f"{unloc:,.0f} events ({unloc / max(n_ev, 1):.2%}) have no location and are not on the map{who}."),
                  f" Over the whole history a further {n_end:,.0f} events ({n_end / N:.1%}) have no start coordinate and are drawn at their end point."],
                 className="warn"),
        html.Div("Colour = event count (brightness: brighter = more events) × mean outage duration (blue short → grey → amber long), both on log "
                 "scales. Hexagons with few active days are faded; areas without a hexagon have no logged events: unknown, not healthy."),
    ], className="notes")


# ----------------------------------------------------------------------------- filters and map layers
SEG_LABELS = {"stationary": "stationary", "mobile_brief": "mobile brief", "mobile_long": "mobile long", "unknown": "unknown", "anomalous": "anomalous"}


def parse_filters(segs, durs, opts) -> dict:
    hide = "hide" in (opts or [])
    allowed = tuple(c for c in SEG if c in (segs or []) and not (hide and c == "anomalous"))
    return {"segs": allowed, "durs": tuple(d for d in DUR if d in (durs or [])), "sparse": "sparse" in (opts or []), "hide": hide}


def cls_key(fl: dict):
    """None when no class filter is active, else a hashable key understood by query.class_lookup."""
    return None if class_lookup(fl["segs"], fl["durs"]) is None else (fl["segs"], fl["durs"])


def _ranges(view: tuple):
    if view[0] == "cmp":
        return [view[1], view[2]], view[3]
    if view[0] == "win":
        return [view[1]], view[2]
    return [None], None


def layer_traces(bounds, view: tuple, fl: dict, layers) -> tuple[list, dict]:
    """Plain-dict traces for the segment lines and the anomaly points, plus the numbers the legend prints."""
    info, traces = {}, []
    if "seg" not in layers and "ano" not in layers:
        return traces, info
    ranges, hw = _ranges(view)
    hmask = CUBE.hour_mask(ranges, hw)
    pb = viz.pad_bounds(bounds) if bounds is not None else None
    if "seg" in layers:
        if "mobile_long" not in fl["segs"]:
            info["seg"] = {"hidden": True}
        else:
            dur_ok = np.array([d in fl["durs"] for d in DUR])
            idx, n = LAYERS.segments(hmask, dur_ok, pb, C.MAX_SEGMENT_LINES)
            S = LAYERS.seg()
            info["seg"] = {"n": n, "shown": len(idx)}
            for b, (color, label) in enumerate(zip(viz.LINE_RAMP, viz.segment_bin_labels())):
                k = idx[S["bin"][idx] == b]
                if not len(k):
                    continue
                lon = np.column_stack([S["lon0"][k], S["lon1"][k], np.full(len(k), np.nan)]).ravel()
                lat = np.column_stack([S["lat0"][k], S["lat1"][k], np.full(len(k), np.nan)]).ravel()
                traces.append({"type": "scattermap", "mode": "lines", "name": label, "lon": [None if x != x else round(float(x), 4) for x in lon],
                               "lat": [None if x != x else round(float(x), 4) for x in lat], "line": {"width": 1.6 if b >= 3 else 1.1, "color": color},
                               "hoverinfo": "skip", "showlegend": False})
    if "ano" in layers:
        if "anomalous" not in fl["segs"]:
            info["ano"] = {"hidden": True}
        else:
            df, n, counts = LAYERS.anomalies(hmask, pb, C.MAX_ANOMALY_POINTS)
            info["ano"] = {"n": n, "shown": len(df), "counts": counts}
            for flag, color in viz.FLAG_COLORS.items():
                part = df[df.flag == flag]
                if part.empty:
                    continue
                traces.append({"type": "scattermap", "mode": "markers", "name": flag, "lon": part.lon.round(5).tolist(), "lat": part.lat.round(5).tolist(),
                               "marker": {"size": 7 if flag == "speed_gt_max" else 11, "color": color}, "showlegend": False,
                               "text": [f"<b>{flag}</b><br>duration {viz.fmt_duration(d)}" + (f" · implied speed {v:,.0f} km/h" if v == v else "")
                                        for d, v in zip(part.duration_s, part.implied_speed_kmh)], "hovertemplate": "%{text}<extra></extra>"})
    return traces, info


# ----------------------------------------------------------------------------- selection helpers
def _ts(x) -> pd.Timestamp:
    return pd.Timestamp(x)


def parse_x_range(sd: dict):
    """(x0, x1) timestamps of a brush (box select) or of the points picked on a timeline; None when nothing selected."""
    if not sd:
        return None
    for k, v in (sd.get("range") or {}).items():
        if k.startswith("x") and v:
            a, b = sorted((_ts(v[0]), _ts(v[1])))
            return a, b
    xs = [_ts(p["x"]) for p in sd.get("points") or [] if "x" in p]
    return (min(xs), max(xs)) if xs else None


def snap(cube: Cube, x0, x1, hourly: bool) -> list[int]:
    """Outward snap of a brushed interval to whole hours (hourly detail) or whole days (everything else)."""
    u = pd.Timedelta(hours=1 if hourly else 24)
    a = int(np.floor((x0 - cube.origin) / u)) * (1 if hourly else 24)
    b = int(np.ceil((x1 - cube.origin) / u)) * (1 if hourly else 24)
    a = max(0, min(a, cube.n_hours - 1))
    b = min(cube.n_hours, max(b, a + (1 if hourly else 24)))
    return [a, b]


def hw_from_points(sd: dict):
    pts = (sd or {}).get("points") or []
    cells = {(WEEKDAYS.index(p["y"]), int(p["x"])) for p in pts if p.get("y") in WEEKDAYS and p.get("x") is not None}
    return [list(c) for c in sorted(cells)] if 0 < len(cells) < 168 else None


def period(start, end):
    """(h0, h1) hour range of an inclusive date pair, clipped to the history, or None."""
    if not start or not end:
        return None
    a, b = CUBE.hour_of(start), CUBE.hour_of(end) + 24
    a, b = max(0, a), min(CUBE.n_hours, b)
    return (a, b) if b > a else None


def describe_range(rng) -> str:
    if rng is None:
        return "full history"
    a, b = rng
    ta, tb = CUBE.ts(a), CUBE.ts(b - 1)
    if b - a <= C.TIMELINE_HOURLY_MAX_HOURS:
        return f"{ta:%a %d %b %Y %H:00} → {tb:%a %d %b %H:59}"
    return f"{ta:%d %b %Y} → {tb:%d %b %Y} ({(b - a) // 24} days)"


# ----------------------------------------------------------------------------- layout
app = Dash(__name__, title="GSM Dead-Zone Explorer · HAICK 2026")


def _graph(id_, h, **kw):
    return dcc.Graph(id=id_, style={"height": f"{h}px"}, config={"displaylogo": False, "displayModeBar": False, **kw}, figure={"data": [], "layout": {}})


def pills(id_, options, value, multi=False, **kw):
    """Checklist / RadioItems rendered as rounded toggle pills (see .pills in assets/style.css)."""
    comp = dcc.Checklist if multi else dcc.RadioItems
    return comp(id=id_, options=options, value=value, inline=True, className="pills", **kw)


def card(children, cls="", **kw):
    return html.Div(children, className=f"card {cls}".strip(), **kw)


def card_head(title, *right, sub=None):
    return html.Div([html.Div([html.H3(title), html.Div(sub, className="hint") if sub else None], className="ch-l"),
                     html.Div(list(right), className="ch-r")], className="card-head")


_have, _total = int(DAILY.has_file.sum()), len(DAILY)

app.layout = html.Div([
    html.Div([html.Span("●", className="dot"), html.B("Only <30% signal events are logged."),
              html.Span(" Empty map areas are "), html.B("UNKNOWN"), html.Span(" (good coverage or no traffic), never \"healthy\".")],
             className="topstripe"),
    html.Div([
        # ---- header
        html.Div([
            html.Div([
                html.Div(className="logo"),
                html.Div([html.H1("GSM Dead-Zone Explorer"),
                          html.Div("HAICK 2026 · spatio-temporal analysis of fleet GSM signal drops · Algeria, March 2023 – March 2024", className="sub")]),
            ], className="brand"),
            html.Div([html.Span(f"{_have} / {_total} days with data", className="pill-static"),
                      html.Span("Oct–Nov 2023 not recorded", className="pill-static warn")], className="hdr-r"),
        ], className="header"),
        html.Div(id="kpis"),
        # ---- selection bar
        card([
            html.Div([
                pills("vmode", [{"label": "Explore", "value": "explore"}, {"label": "Compare two periods", "value": "compare"}], "explore"),
                html.Div(id="chips", className="chips"),
                html.Button("Clear time range", id="clear-rng", n_clicks=0, className="btn"),
                html.Button("Clear hours", id="clear-hw", n_clicks=0, className="btn"),
            ], className="row"),
            html.Div([
                html.Span([html.Span("A", className="tag a"), "Period A", tip("Reference period. Both periods use the weekday-hour selection if one is set.")], className="lbl"),
                dcc.DatePickerRange(id="pa", start_date=C.CMP_DEFAULT_A[0], end_date=C.CMP_DEFAULT_A[1], min_date_allowed=CUBE.origin.date(),
                                    max_date_allowed=CUBE.dates[-1].date(), display_format="DD MMM YYYY", minimum_nights=0, className="dpr"),
                html.Button("← brushed range", id="set-a", n_clicks=0, className="btn a"),
                html.Span([html.Span("B", className="tag b"), "Period B", tip("Period compared with A.")], className="lbl"),
                dcc.DatePickerRange(id="pb", start_date=C.CMP_DEFAULT_B[0], end_date=C.CMP_DEFAULT_B[1], min_date_allowed=CUBE.origin.date(),
                                    max_date_allowed=CUBE.dates[-1].date(), display_format="DD MMM YYYY", minimum_nights=0, className="dpr"),
                html.Button("← brushed range", id="set-b", n_clicks=0, className="btn b"),
                html.Span(["Map = change of SHARE of each period's events", tip(CMP_TIP)], className="lbl muted"),
            ], id="cmpbox", className="row cmpbox", style={"display": "none"}),
        ], "selbar"),
        # ---- map
        card([
            html.Div([
                html.Div([html.Span("Layers", className="lbl"), pills("layers", [
                    {"label": "Hexagons", "value": "hex"}, {"label": "Long mobile segments", "value": "seg"},
                    {"label": "Anomaly points", "value": "ano"}], ["hex"], multi=True)], className="grp"),
                html.Div([html.Span("Resolution", className="lbl"), pills("res", [{"label": "Auto", "value": "auto"}] + [
                    {"label": f"r{r} · {EDGE_KM[r]}", "value": str(r)} for r in RES], "auto"),
                    tip(f"Auto keeps hexagons about {C.DASH_MIN_HEX_PX}-37 px wide on screen: zooming in switches to a finer H3 resolution "
                        "instead of blowing the same hexagons up.")], className="grp"),
            ], className="row"),
            html.Div([
                html.Div([html.Span("Segment class", className="lbl"), pills("f-seg", [{"label": SEG_LABELS[c], "value": c} for c in SEG], list(SEG), multi=True)], className="grp"),
                html.Div([html.Span("Duration", className="lbl"), pills("f-dur", [{"label": c, "value": c} for c in DUR], list(DUR), multi=True)], className="grp"),
                html.Div([pills("f-opt", [{"label": "Hide anomalous", "value": "hide"}, {"label": "Show sparse cells", "value": "sparse"}], ["sparse"], multi=True),
                          tip("Class filters apply to the hexagons, the lines, the inspector and the event table. KPIs, timelines and the calendar always "
                              "count every class; the stationary-vs-mobile chart shows all classes by definition.")], className="grp"),
            ], className="row"),
            html.Div([dcc.Graph(id="map", style={"height": "64vh"}, config={"scrollZoom": True, "displaylogo": False}),
                      html.Div(id="legend"), html.Div(id="status", className="status")], className="mapbox"),
            html.Div(id="notes"),
        ], "mapcard"),
        # ---- inspector
        card([
            card_head("Inspector", sub="Click a hexagon (or a depot dot) on the map. Follows the time range, hours and class filters."),
            dcc.Loading(html.Div(id="insp-body", children=html.Div("Nothing selected yet.", className="empty")), type="dot", color="#9aa4b2"),
            html.Div([
                html.Div(id="insp-table-title", className="cap"),
                dash_table.DataTable(
                    id="insp-table", page_action="custom", page_current=0, page_size=C.INSPECTOR_PAGE_SIZE, page_count=1, data=[],
                    columns=[{"name": n, "id": i} for i, n in zip(inspector.COLS, ["event", "start", "duration", "segment class", "duration class",
                                                                                 "start→end (m)", "speed km/h", "position from", "anomaly flags"])],
                    style_as_list_view=True, style_table={"overflowX": "auto", "borderRadius": "10px"},
                    style_cell={"fontSize": "12px", "padding": "7px 10px", "textAlign": "left", "whiteSpace": "nowrap", "maxWidth": "260px",
                                "overflow": "hidden", "textOverflow": "ellipsis", "backgroundColor": "#1b1b1b", "color": "#d4d4d4",
                                "border": "none", "borderBottom": "1px solid #2a2a2a", "fontFamily": "inherit"},
                    style_header={"fontWeight": "600", "backgroundColor": "#232323", "color": "#a3a3a3", "borderBottom": "1px solid #333",
                                  "textTransform": "uppercase", "fontSize": "11px", "letterSpacing": ".04em"},
                    style_data_conditional=[{"if": {"filter_query": '{segment_class} = "anomalous"'}, "color": "#ff8a70"},
                                            {"if": {"row_index": "odd"}, "backgroundColor": "#1e1e1e"}]),
            ], id="insp-table-box", style={"display": "none"}),
        ], "", id="inspector"),
        dcc.Store(id="insp"),
        # ---- timelines
        card([
            card_head("Timeline", html.Span(id="tl-hint", className="hint")),
            _graph("ov", 118),
            html.Div(id="dt-cap", className="cap"),
            _graph("dt", 300),
            html.Div([html.Span(className="key hatch"), "no data (no file: never zero)", html.Span(className="key wk"), "Fri/Sat (weekend: fewer vehicles)"],
                     className="keys"),
        ]),
        card([
            card_head("Stationary vs mobile events",
                      pills("cc-mode", [{"label": "Share", "value": "share"}, {"label": "Counts", "value": "count"}], "share"),
                      tip("Stationary = start and end within 250 m (a vehicle that stayed in place); mobile = it moved. The share view removes fleet volume: "
                          "a change here is a change in the kind of outage, not in how many vehicles were out. Follows the time range and hours selection.")),
            _graph("cc", 260, displayModeBar=False),
        ]),
        # ---- calendar + heatmap
        html.Div([
            card([
                card_head("Calendar", pills("cal-metric", [{"label": "Events", "value": "ev"}, {"label": "Outage min", "value": "out"},
                                                           {"label": "Min / event", "value": "mean"}, {"label": "vs typical day", "value": "typ"}], "ev")),
                _graph("cal", 218),
                html.Div([html.Span(className="key grey"), "no data (no file for that day)"], className="keys"),
            ]),
            card([
                card_head("Weekday × hour", pills("heat-mode", [{"label": "Events / hour", "value": "rate"}, {"label": "Share of weekday", "value": "share"}], "rate")),
                _graph("hm", 218),
                html.Div("Drag a box (or click) to select hours; hold shift to add.", className="keys"),
            ]),
        ], className="two"),
        html.Div("Analysis set: duplicates and repeated-coordinate hotspots excluded. Cell confidence uses distinct active days "
                 "because events of one day are mostly one vehicle. Method and numbers: REPORT.md.", className="foot"),
        dcc.Store(id="shown"),
        dcc.Store(id="sel", data={"rng": None, "hw": None, "n": 0}),
    ], className="wrap"),
])


# ----------------------------------------------------------------------------- callbacks
@app.callback(Output("sel", "data"), Input("ov", "selectedData"), Input("dt", "selectedData"), Input("cal", "selectedData"),
              Input("hm", "selectedData"), Input("clear-rng", "n_clicks"), Input("clear-hw", "n_clicks"), State("sel", "data"),
              prevent_initial_call=True)
def set_selection(ov, dt, cal, hm, _c1, _c2, sel):
    src, sel = ctx.triggered_id, dict(sel)
    if src == "clear-rng":
        sel["rng"] = None
    elif src == "clear-hw":
        sel["hw"] = None
    elif src == "ov":
        r = parse_x_range(ov)
        if r is None:
            return no_update
        sel["rng"] = snap(CUBE, *r, hourly=False)
    elif src == "dt":
        r = parse_x_range(dt)
        if r is None:
            return no_update
        h0, h1 = CUBE.clip(sel["rng"])
        sel["rng"] = snap(CUBE, *r, hourly=(h1 - h0) <= C.TIMELINE_HOURLY_MAX_HOURS)
    elif src == "cal":
        days = sorted(p["customdata"] for p in (cal or {}).get("points", []) if p.get("customdata"))
        if not days:
            return no_update
        sel["rng"] = [CUBE.hour_of(days[0]), CUBE.hour_of(days[-1]) + 24]
    elif src == "hm":
        hw = hw_from_points(hm)
        if hw is None and (hm or {}).get("points"):
            sel["hw"] = None                                        # everything selected = no filter
        elif hw is None:
            return no_update
        else:
            sel["hw"] = hw
    else:
        return no_update
    if sel["rng"] is not None and sel["rng"][1] - sel["rng"][0] >= CUBE.n_hours:
        sel["rng"] = None
    sel["n"] += src in ("clear-rng", "clear-hw")
    return sel


@app.callback(Output("pa", "start_date"), Output("pa", "end_date"), Output("pb", "start_date"), Output("pb", "end_date"),
              Input("set-a", "n_clicks"), Input("set-b", "n_clicks"), State("sel", "data"), State("pa", "start_date"), State("pa", "end_date"),
              State("pb", "start_date"), State("pb", "end_date"), prevent_initial_call=True)
def set_period(_a, _b, sel, a0, a1, b0, b1):
    if not sel.get("rng"):
        return no_update, no_update, no_update, no_update
    s, e = str(CUBE.ts(sel["rng"][0]).date()), str(CUBE.ts(sel["rng"][1] - 1).date())
    if ctx.triggered_id == "set-a":
        return s, e, no_update, no_update
    return no_update, no_update, s, e


def _cmp(vmode, a0, a1, b0, b1):
    if vmode != "compare":
        return None
    return {"A": period(a0, a1), "B": period(b0, b1)}


@app.callback(Output("kpis", "children"), Output("ov", "figure"), Output("dt", "figure"), Output("cal", "figure"), Output("hm", "figure"), Output("cc", "figure"),
              Output("chips", "children"), Output("cmpbox", "style"), Output("dt-cap", "children"), Output("notes", "children"), Output("tl-hint", "children"),
              Input("sel", "data"), Input("vmode", "value"), Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"),
              Input("pb", "end_date"), Input("cal-metric", "value"), Input("heat-mode", "value"), Input("cc-mode", "value"))
def views(sel, vmode, a0, a1, b0, b1, metric, hmode, ccmode):
    rng = tuple(sel["rng"]) if sel["rng"] else None
    hw = {tuple(x) for x in sel["hw"]} if sel["hw"] else None
    cmp_ = _cmp(vmode, a0, a1, b0, b1)
    if cmp_ and (cmp_["A"] is None or cmp_["B"] is None):
        cmp_ = None
    tok = f"{sel['n']}|{rng}|{sorted(hw) if hw else None}|{vmode}|{cmp_}"
    ov = charts.overview(CUBE, rng, hw, cmp_, "ov" + tok)
    dt, grain = charts.detail(CUBE, rng, hw, cmp_, "dt" + tok)
    cal = charts.calendar(CUBE, rng, hw, cmp_, metric, "cal" + tok + metric)
    hm = charts.heatmap(CUBE, rng, hw, cmp_, hmode, "hm" + tok + hmode)
    cc = charts.class_chart(CUBE, rng, hw, cmp_, ccmode, "cc" + tok + ccmode)
    chips = [html.Span([html.B("Time range: "), describe_range(rng)], className="chip"),
             html.Span([html.B("Hours: "), charts.hw_label(hw)], className="chip")]
    if cmp_:
        ta, tb = CUBE.totals(cmp_["A"], hw), CUBE.totals(cmp_["B"], hw)
        k = kpis_compare(ta, tb)
        who = f" (A: {ta['unlocated']:,.0f}, B: {tb['unlocated']:,.0f})"
        nt = notes({"events": ta["events"] + tb["events"], "unlocated": ta["unlocated"] + tb["unlocated"],
                    "data_hours": ta["data_hours"] + tb["data_hours"]}, " in periods A + B")
        chips = [html.Span([html.B("A: "), describe_range(cmp_["A"])], className="chip a"), html.Span([html.B("B: "), describe_range(cmp_["B"])], className="chip b"), chips[1]]
        hint = "Compare mode: brush a range, then press “A ← brushed range” or “B ← brushed range”."
    else:
        t = CUBE.totals(rng, hw)
        k = kpis_explore(t, "in the selection" if (rng or hw) else "over the whole history")
        nt = notes(t, " in the selection" if (rng or hw) else "")
        hint = "Drag on either chart to select a range · the lower chart zooms to it (hourly below ~3 days) · use the buttons to clear."
    cap = f"Detail: {describe_range(rng)} · {grain} bars" + (f" · hours restricted to {charts.hw_label(hw)}" if hw else "")
    return k, ov, dt, cal, hm, cc, chips, {"display": "flex" if cmp_ is not None or vmode == "compare" else "none"}, cap, nt, hint


def view_spec(vmode, sel, a0, a1, b0, b1, ck=None) -> tuple:
    rng = tuple(sel["rng"]) if sel["rng"] else None
    hw = frozenset(tuple(x) for x in sel["hw"]) if sel["hw"] else None
    if vmode == "compare":
        A, B = period(a0, a1), period(b0, b1)
        if A and B:
            return ("cmp", A, B, hw, ck)
    if rng or hw or ck:
        return ("win", rng, hw, ck)
    return ("all",)


@app.callback(Output("map", "figure"), Output("legend", "children"), Output("status", "children"), Output("shown", "data"),
              Input("res", "value"), Input("map", "relayoutData"), Input("sel", "data"), Input("vmode", "value"),
              Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"), Input("pb", "end_date"),
              Input("layers", "value"), Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"), State("shown", "data"))
def update(mode, relayout, sel, vmode, a0, a1, b0, b1, layers, f_seg, f_dur, f_opt, shown):
    zoom, bounds = viz.view_from_relayout(relayout)
    layers = layers or []
    fl = parse_filters(f_seg, f_dur, f_opt)
    view = view_spec(vmode, sel, a0, a1, b0, b1, cls_key(fl))
    lat = (bounds[1] + bounds[3]) / 2 if bounds is not None else C.DASH_INIT_VIEW[0]
    want = viz.auto_resolution(zoom, lat) if mode == "auto" else int(mode)
    if view[0] != "all":
        want = min(want, FILTER_MAX_RES)
    hex_on = "hex" in layers
    whole = want == min(RES)                            # r5: the whole country's hexagons are always drawn
    view_dep = "seg" in layers or "ano" in layers                    # the lines / points depend on the visible area
    key = f"{want}:{mode}:{view}:{layers}:{fl}" + ("" if whole and not view_dep else f":{[round(b, 2) for b in bounds]}")
    if key == shown:
        return no_update, no_update, no_update, no_update
    traces, info = layer_traces(bounds, view, fl, layers)
    plain = view[0] == "all" and whole and layers == ["hex"] and fl["sparse"]
    if plain and _FIG5:
        fig, res, n, note, breaks, extra = _FIG5[0]
    else:
        fig, res, n, note, breaks, extra = make_figure(want, None if whole else bounds, view, fl["sparse"], hex_on, traces)
        if plain:
            _FIG5.append((fig, res, n, note, breaks, extra))
    what = {"all": "", "win": " · selection", "cmp": " · B vs A"}[view[0]]
    if n == 0 and hex_on and view[0] != "all":
        what += " · nothing to draw: no events in this selection"
    status = f"Showing r{res} (~{EDGE_KM[res]}) · {n:,} hexagons{what}{' · auto' if mode == 'auto' else ''}{note}" if hex_on else "Hexagons hidden"
    if not fl["sparse"] and hex_on:
        status += " · sparse cells hidden"
    if view[0] == "cmp":
        status += (f" · A {extra['totA']:,.0f} events, B {extra['totB']:,.0f} events · {extra['low']:,} hexagons with < {C.CMP_MIN_EVENTS} events "
                   "in A+B left uncoloured")
    return fig, legend(res, breaks, view[0], extra, info, hex_on), status, key


# ----------------------------------------------------------------------------- inspector
def _scope_text(view: tuple, fl: dict) -> str:
    ranges, hw = _ranges(view)
    t = " + ".join(describe_range(r) for r in ranges) if view[0] == "cmp" else describe_range(ranges[0])
    cls = "all classes" if cls_key(fl) is None else f"{', '.join(fl['segs']) or 'no segment class'} · {', '.join(fl['durs']) or 'no duration class'}"
    return f"{t} · hours: {charts.hw_label(hw)} · {cls}"


def _stat(label, value, note=""):
    return html.Div([html.Div(label, className="l"), html.Div(value, className="v s"), html.Div(note, className="n")], className="kpi s")


def _hot_box(h: pd.Series) -> html.Div:
    return html.Div([
        html.B(f"Repeated depot / stuck-GPS coordinate ({h.lon:.5f}, {h.lat:.5f})"),
        html.Div(f"This exact coordinate was logged {int(h.n_events):,} times on {int(h.n_days)} different days, and in {h.stuck_share:.1%} of them the start and end "
                 f"position are identical (median outage {viz.fmt_duration(h.median_duration_s)}). A real dead zone does not give the same coordinate "
                 "to the metre, with the vehicle not moving, on that many different days: this is a depot or a GPS that keeps reporting its last fix. "
                 "These events are excluded from every count, colour and statistic of the hexagons and are shown as a white dot instead; do not read it as a dead zone.")],
        className="warn")


@app.callback(Output("insp-body", "children"), Output("insp", "data"), Output("insp-table-box", "style"), Output("insp-table", "page_current"),
              Output("insp-table-title", "children"),
              Input("map", "clickData"), Input("sel", "data"), Input("vmode", "value"), Input("pa", "start_date"), Input("pa", "end_date"),
              Input("pb", "start_date"), Input("pb", "end_date"), Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"),
              State("insp", "data"), prevent_initial_call=True)
def inspect(click, sel, vmode, a0, a1, b0, b1, f_seg, f_dur, f_opt, cur):
    if ctx.triggered_id == "map":
        pts = (click or {}).get("points") or []
        pt = pts[0] if pts else {}
        cd = pt.get("customdata")
        if pt.get("location"):
            import h3.api.basic_int as h3i
            hi = int(pt["location"], 16)
            target = {"kind": "cell", "res": h3i.get_resolution(hi), "h3_int": hi, "h3": pt["location"]}
        elif isinstance(cd, list) and len(cd) == 5 and not isinstance(cd[0], str):
            target = {"kind": "hot", "lon": cd[0], "lat": cd[1]}
        else:
            return no_update, no_update, no_update, no_update, no_update            # a line / point / empty map was clicked
    elif cur and cur.get("target"):
        target = cur["target"]
    else:
        return no_update, no_update, no_update, no_update, no_update
    fl = parse_filters(f_seg, f_dur, f_opt)
    view = view_spec(vmode, sel, a0, a1, b0, b1, cls_key(fl))
    ranges, hw = _ranges(view)
    w, p = inspector.where(target, CUBE, ranges, hw, fl["segs"], fl["durs"])
    S = inspector.summarize(w, p)
    h = S["head"]
    n = int(h["n"])
    if target["kind"] == "cell":
        res, hi = target["res"], target["h3_int"]
        import h3.api.basic_int as h3i
        lat, lon = h3i.cell_to_latlng(hi)
        title = f"Hexagon {target['h3']} · r{res} (~{EDGE_KM[res]}) · centre {lat:.4f}, {lon:.4f}"
        row = DATA[res][DATA[res].h3_int == hi]
        if view[0] == "all" and not row.empty:
            conf = f"{row.confidence.iloc[0]} (full history: {int(row.event_count.iloc[0]):,} events on {int(row.distinct_active_days.iloc[0])} days)"
        else:
            dd = sum(CUBE.totals(r, hw)["days_data"] for r in ranges)
            conf = f"{confidence([n], [int(h['days'])], max(dd, 1))[0]} (in this scope: {n:,} events on {int(h['days'])} days)"
        hot_rows = inspector.hotspots_in_cell(HOT, res, hi)
        hot_box = [html.Div([html.B("This hexagon contains a depot / stuck-GPS coordinate. "), "Its events are excluded from the numbers on this panel (and from the hexagon colour):"], className="warn")] + \
                  [_hot_box(r) for _, r in hot_rows.iterrows()] if len(hot_rows) else []
        n_hot = int(row.n_hotspot_events.iloc[0]) if not row.empty else 0
        if n_hot and not len(hot_rows):
            hot_box = [html.Div(f"{n_hot:,} repeated-coordinate events (depot / stuck GPS) fall in this hexagon and are excluded from the numbers below.", className="warn")]
    else:
        title = f"Repeated depot / stuck-GPS coordinate ({target['lon']:.5f}, {target['lat']:.5f})"
        hr = HOT[(abs(HOT.lon - target["lon"]) < 1e-6) & (abs(HOT.lat - target["lat"]) < 1e-6)]
        hot_box = [_hot_box(hr.iloc[0])] if len(hr) else []
        conf = "not applicable: this is an excluded point, not a coverage estimate"
    flags = [(f, int(h[f])) for f in inspector.ALL_FLAGS if h.get(f) and int(h[f]) > 0]
    flag_rows = [html.Div([html.Span(f"{c:,}", className="fc"), html.Span([html.B(f[5:]), " · ", inspector.FLAG_TEXT[f]])], className="flagrow") for f, c in flags] or \
                [html.Div("No anomaly flag fired on these events.", className="hint")]
    stats = html.Div([
        _stat("Events", f"{n:,}", "non-duplicate, hotspot events excluded" if target["kind"] == "cell" else "events at this coordinate"),
        _stat("Outage", f"{h['outage_min'] / 60:,.1f} h", "sum of durations"),
        _stat("Duration", viz.fmt_duration(h["mean"]) if n else "n/a", f"median {viz.fmt_duration(h['med'])} · p90 {viz.fmt_duration(h['p90'])}" if n else ""),
        _stat("Active days", f"{int(h['days'])}", f"first {h['first_seen']:%d %b %Y}, last {h['last_seen']:%d %b %Y}" if n else ""),
        _stat("Positioned from end point", f"{h['n_end'] / n:.1%}" if n else "n/a", "start coordinate missing" if n else ""),
    ], className="kpis five")
    body = html.Div([
        html.H4(title, className="ih"), html.Div(_scope_text(view, fl), className="hint"),
        *hot_box,
        html.Div([html.B("Confidence: "), conf], className="conf2") if target["kind"] == "cell" else html.Div(),
        stats,
        html.Div([
            html.Div([html.H4("Duration histogram"), dcc.Graph(figure=inspector.hist_figure(S["hist"]), config={"displayModeBar": False})], className="ic"),
            html.Div([html.H4("Segment-class breakdown"), dcc.Graph(figure=inspector.seg_figure(S["seg"]), config={"displayModeBar": False})], className="ic"),
            html.Div([html.H4("Anomaly flags (not exclusive)"), *flag_rows], className="ic flags"),
        ], className="three"),
    ]) if n else html.Div([html.H4(title, className="ih"), html.Div(_scope_text(view, fl), className="hint"), *hot_box,
                           html.Div("No events in this scope: nothing logged here for the current time range / hours / class filters (unknown, not healthy).", className="warn")])
    store = {"target": target, "where": w, "params": p, "n": n}
    return body, store, {"display": "block" if n else "none"}, 0, f"Events in this scope ({n:,}), ordered by event id"


@app.callback(Output("insp-table", "data"), Output("insp-table", "page_count"), Input("insp", "data"), Input("insp-table", "page_current"),
              prevent_initial_call=True)
def table_page(store, page_current):
    if not store or not store.get("n"):
        return [], 1
    rows = inspector.page(store["where"], store["params"], page_current or 0, C.INSPECTOR_PAGE_SIZE)
    return rows, max(1, -(-store["n"] // C.INSPECTOR_PAGE_SIZE))


def main():
    print(f"Dashboard ready in {time.time() - _T0:.1f}s -> http://127.0.0.1:{C.DASH_PORT}", flush=True)
    threading.Timer(1.0, _warm).start()          # after start-up: build r7/r9 outlines in the background
    app.run(debug=False, port=C.DASH_PORT)


if __name__ == "__main__":
    main()
