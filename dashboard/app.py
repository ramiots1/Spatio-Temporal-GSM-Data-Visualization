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
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update  # noqa: E402

from dashboard import charts, viz  # noqa: E402
from dashboard.query import WEEKDAYS, Cube, confidence  # noqa: E402
from src import config as C  # noqa: E402

P = C.PROCESSED_DIR
EDGE_KM = {5: "8.5 km", 7: "1.2 km", 9: "174 m"}
CELL_COLS = ["h3", "h3_int", "lat", "lon", "event_count", "outage_minutes", "median_duration_s", "p90_duration_s",
             "distinct_active_days", "first_seen", "last_seen", "anomaly_share", "end_fallback_share",
             "confidence", "n_hotspot_events"]


# ----------------------------------------------------------------------------- data (precomputed only)
def load():
    daily = pd.read_parquet(P / "daily.parquet")
    hot = pd.read_parquet(P / "hotspots.parquet")
    data, breaks = {}, {}
    for r in C.H3_RESOLUTIONS:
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
COORD_DECIMALS = {5: 3, 7: 3, 9: 4}        # outline precision (r9 edge ~174 m, 4 decimals ~ 11 m)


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
    CUBE._load_ch()                        # cell x hour table for the filtered map (~1 s)
    for r in (5, 7, 9):                    # in the background while the first page loads (r9 takes ~8 s)
        prepare(r)


_FIG5: list = []                           # cache of the (viewport-independent) r5 figure


# ----------------------------------------------------------------------------- map views: all / selection / comparison
def _plain(res: int) -> tuple[pd.DataFrame, tuple, dict]:
    prepare(res)
    return DATA[res], BREAKS[res], {}


def _window_table(res: int, rng, hw):
    """Cells re-aggregated inside the selection (r5 / r7 only). Class breaks are recomputed on the selection."""
    prepare(res)
    W = CUBE.window(rng, hw, res)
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


def _compare_table(res: int, A, B, hw):
    prepare(res)
    WA, WB = CUBE.window(A, hw, res), CUBE.window(B, hw, res)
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
        _VIEW_CACHE[key] = _window_table(res, view[1], view[2]) if view[0] == "win" else _compare_table(res, view[1], view[2], view[3])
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


def make_figure(res: int, bounds, view: tuple) -> tuple[dict, int, int, str, tuple | None, dict]:
    """-> (figure, resolution drawn, n cells drawn, note, class breaks, extras). Only cells in view are sent for r7/r9;
    if the view holds more than DASH_MAX_CELLS hexagons a coarser resolution is drawn instead."""
    note = ""
    if view[0] != "all" and res > 7:
        res, note = 7, " · r9 needs per-cell hourly data that is not precomputed: showing r7 for the selection"
    while True:
        tbl, breaks, extra = view_table(view, res)
        if bounds is not None and res != min(C.H3_RESOLUTIONS):
            x0, y0, x1, y1 = viz.pad_bounds(bounds)
            sub = tbl[(tbl.lon >= x0) & (tbl.lon <= x1) & (tbl.lat >= y0) & (tbl.lat <= y1)]
        else:
            sub = tbl
        if len(sub) <= C.DASH_MAX_CELLS or res == min(C.H3_RESOLUTIONS):
            break
        note = f" · r{res} would need {len(sub):,} hexagons here, showing a coarser resolution: zoom in for r{res}"
        res = {9: 7, 7: 5}[res]
    if view[0] == "all":
        sub = DATA[res].loc[sub.index]                              # same rows, now with feat / hov columns
    cmp_ = view[0] == "cmp"
    colorscale = viz.diverging_colorscale() if cmp_ else viz.discrete_colorscale()
    opac = {"cmp": 0.9} if cmp_ else C.DASH_OPACITY
    data = []                                                      # plain dicts: skips plotly's slow per-point validation
    for grp in ("cmp",) if cmp_ else ("sparse", "medium", "high"):  # faintest first so solid cells sit on top
        part = sub[sub.grp == grp]
        if part.empty:
            continue
        data.append({
            "type": "choroplethmap", "name": grp, "showscale": False, "zmin": 0, "zmax": 7 if cmp_ else 9, "colorscale": colorscale,
            "geojson": {"type": "FeatureCollection", "features": part.feat.tolist()},
            "locations": part.h3.tolist(), "z": part.z.round(1).tolist(),
            "marker": {"opacity": opac[grp], "line": {"width": 0.4, "color": "white"}},
            "customdata": part.hov.tolist(), "hovertemplate": hover_template(res, view[0])})
    if len(HOT):
        data.append({
            "type": "scattermap", "name": "hotspot", "mode": "markers", "lon": HOT.lon.tolist(), "lat": HOT.lat.tolist(),
            "marker": {"size": 9, "color": "#222"}, "hovertemplate": "%{text}<extra></extra>",
            "text": [f"<b>Repeated-coordinate hotspot</b> (depot / stuck GPS)<br>{n:,} events excluded from cell counts · "
                     f"seen on {d} days · {s:.0%} with start = end" for n, d, s in zip(HOT.n_events, HOT.n_days, HOT.stuck_share)]})
    lat, lon, zoom = C.DASH_INIT_VIEW
    fig = {"data": data, "layout": {
        "map": {"style": C.DASH_BASEMAP, "center": {"lat": lat, "lon": lon}, "zoom": zoom},
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False, "uirevision": "keep-view",
        "hoverlabel": {"bgcolor": "white", "font": {"size": 12}, "align": "left"}}}
    return fig, res, len(sub), note, breaks, extra


# ----------------------------------------------------------------------------- legend
def tip(text: str) -> html.Span:
    return html.Span("ⓘ", className="tip", **{"data-tip": text})


CMP_TIP = ("Each hexagon is coloured by its SHARE of the period's located events (cell events / all events of that period), "
           "not by raw counts. A fleet that is busier or has more days with data in one period would otherwise make every "
           "hexagon look 'worse'. Green = the hexagon holds a larger share of period B than of period A; purple = a smaller share. "
           f"Ratios use +{C.CMP_PSEUDO_EVENTS} pseudo-events per side, and hexagons with fewer than {C.CMP_MIN_EVENTS} events in A+B are not coloured.")


def legend(res: int, breaks, kind: str, extra: dict) -> html.Div:
    if kind == "cmp":
        names = ["x1/4 or less", "", "", "≈ same", "", "", "x4 or more"]
        sw = [html.Div(className="sw", style={"background": c}) for c in viz.DIVERGING]
        scale = html.Div(sw, className="dv")
        lab = html.Div([html.Span("share fell in B"), html.Span("≈ same"), html.Span("share rose in B")], className="dvl")
        brk = html.Div(f"Classes of the share ratio B/A: ≤1/4 · 1/4–1/2 · 1/2–1/1.4 · ±1.4× · 1.4–2× · 2–4× · >4×", className="ybrk")
        unk = html.Div([html.Span(className="c"), html.Span(f"no colour = fewer than {C.CMP_MIN_EVENTS} events in A+B: unknown, not 'unchanged'")], className="unk")
        return html.Div([html.H4(["Change of share · B vs A · ", f"r{res} ", tip(CMP_TIP)]), scale, lab, brk, unk], className="legend")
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
    return html.Div([html.H4(title), html.Div(kids, className="bv"), brk, *conf, unk, hot], className="legend")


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
        html.Div("Colour = event count (lightness) × mean outage duration (blue short → orange long), both on log scales. "
                 "Hexagons with few active days are faded; areas without a hexagon have no logged events: unknown, not healthy."),
    ], className="notes")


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
app = Dash(__name__, title="GSM dead zones · HAICK 2026")


def _graph(id_, h, **kw):
    return dcc.Graph(id=id_, style={"height": f"{h}px"}, config={"displaylogo": False, "displayModeBar": False, **kw}, figure={"data": [], "layout": {}})


app.layout = html.Div([
    html.Div([html.B("Only <30% signal events are logged. "),
              "Empty areas are ", html.B("UNKNOWN"), " (good coverage or no traffic), not healthy."], className="banner"),
    html.Div([
        html.H1("GSM dead-zone explorer"),
        html.Div("Event-triggered fleet telemetry, March 2023 – March 2024 (Oct–Nov 2023 not recorded)", className="sub"),
        html.Div(id="kpis"),
        # ---- filter bar
        html.Div([
            html.Div([html.B("View: "), dcc.RadioItems(id="vmode", value="explore", inline=True, options=[
                {"label": " Explore", "value": "explore"}, {"label": " Compare two periods", "value": "compare"}])], className="grp"),
            html.Div(id="chips", className="chips"),
            html.Button("Clear time range", id="clear-rng", n_clicks=0, className="btn"),
            html.Button("Clear hours", id="clear-hw", n_clicks=0, className="btn"),
        ], className="filterbar"),
        html.Div([
            html.Span([html.B("Period A "), tip("Reference period. Both periods use the weekday-hour selection below if one is set.")]),
            dcc.DatePickerRange(id="pa", start_date=C.CMP_DEFAULT_A[0], end_date=C.CMP_DEFAULT_A[1], min_date_allowed=CUBE.origin.date(),
                                max_date_allowed=CUBE.dates[-1].date(), display_format="DD MMM YYYY", minimum_nights=0, className="dpr"),
            html.Button("A ← brushed range", id="set-a", n_clicks=0, className="btn a"),
            html.Span([html.B("Period B "), tip("Period compared with A.")], style={"marginLeft": "18px"}),
            dcc.DatePickerRange(id="pb", start_date=C.CMP_DEFAULT_B[0], end_date=C.CMP_DEFAULT_B[1], min_date_allowed=CUBE.origin.date(),
                                max_date_allowed=CUBE.dates[-1].date(), display_format="DD MMM YYYY", minimum_nights=0, className="dpr"),
            html.Button("B ← brushed range", id="set-b", n_clicks=0, className="btn b"),
            html.Span([html.B("Map = change of SHARE of each period's events "), tip(CMP_TIP)], style={"marginLeft": "18px"}),
        ], id="cmpbox", className="cmpbox", style={"display": "none"}),
        html.Div([
            dcc.RadioItems(id="res", value="auto", inline=True, options=[
                {"label": " Auto (by zoom)", "value": "auto"},
                {"label": f" r5 · {EDGE_KM[5]}", "value": "5"},
                {"label": f" r7 · {EDGE_KM[7]}", "value": "7"},
                {"label": f" r9 · {EDGE_KM[9]}", "value": "9"}]),
            html.Span(id="status", className="status")], className="controls"),
        html.Div([dcc.Graph(id="map", style={"height": "58vh"}, config={"scrollZoom": True, "displaylogo": False}),
                  html.Div(id="legend")], className="mapbox"),
        html.Div(id="notes"),
        # ---- timelines
        html.Div([
            html.Div([html.H3("Timeline"), html.Span(id="tl-hint", className="hint")], className="hrow"),
            _graph("ov", 118),
            html.Div(id="dt-cap", className="cap"),
            _graph("dt", 300),
            html.Div([html.Span(className="key hatch"), "no data (no file: never zero)", html.Span(className="key wk"), "Fri/Sat (weekend: fewer vehicles)"],
                     className="keys"),
        ], className="panel"),
        # ---- calendar + heatmap
        html.Div([
            html.Div([
                html.Div([html.H3("Calendar"), dcc.Dropdown(id="cal-metric", value="ev", clearable=False, className="dd",
                                                            options=[{"label": v, "value": k} for k, v in charts.CAL_METRICS.items()])], className="hrow"),
                _graph("cal", 218),
                html.Div([html.Span(className="key grey"), "no data (no file for that day)"], className="keys"),
            ], className="panel wide"),
            html.Div([
                html.Div([html.H3("Weekday × hour"),
                          dcc.RadioItems(id="heat-mode", value="rate", inline=True, className="hm",
                                         options=[{"label": " events / hour", "value": "rate"}, {"label": " share of weekday", "value": "share"}])], className="hrow"),
                _graph("hm", 218),
                html.Div("Drag a box (or click) to select hours; hold shift to add.", className="keys"),
            ], className="panel"),
        ], className="two"),
        html.Div("Analysis set: duplicates and repeated-coordinate hotspots excluded. Cell confidence uses distinct active days "
                 "because events of one day are mostly one vehicle. See REPORT.md.", className="foot"),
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


@app.callback(Output("kpis", "children"), Output("ov", "figure"), Output("dt", "figure"), Output("cal", "figure"), Output("hm", "figure"),
              Output("chips", "children"), Output("cmpbox", "style"), Output("dt-cap", "children"), Output("notes", "children"), Output("tl-hint", "children"),
              Input("sel", "data"), Input("vmode", "value"), Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"),
              Input("pb", "end_date"), Input("cal-metric", "value"), Input("heat-mode", "value"))
def views(sel, vmode, a0, a1, b0, b1, metric, hmode):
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
    return k, ov, dt, cal, hm, chips, {"display": "flex" if cmp_ is not None or vmode == "compare" else "none"}, cap, nt, hint


def view_spec(vmode, sel, a0, a1, b0, b1) -> tuple:
    rng = tuple(sel["rng"]) if sel["rng"] else None
    hw = frozenset(tuple(x) for x in sel["hw"]) if sel["hw"] else None
    if vmode == "compare":
        A, B = period(a0, a1), period(b0, b1)
        if A and B:
            return ("cmp", A, B, hw)
    if rng or hw:
        return ("win", rng, hw)
    return ("all",)


@app.callback(Output("map", "figure"), Output("legend", "children"), Output("status", "children"), Output("shown", "data"),
              Input("res", "value"), Input("map", "relayoutData"), Input("sel", "data"), Input("vmode", "value"),
              Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"), Input("pb", "end_date"), State("shown", "data"))
def update(mode, relayout, sel, vmode, a0, a1, b0, b1, shown):
    zoom, bounds = viz.view_from_relayout(relayout)
    view = view_spec(vmode, sel, a0, a1, b0, b1)
    want = viz.auto_resolution(zoom) if mode == "auto" else int(mode)
    if view[0] != "all":
        want = min(want, 7)
    whole = want == min(C.H3_RESOLUTIONS)                            # r5: the whole country is always drawn
    key = f"{want}:{mode}:{view}" + ("" if whole else f":{[round(b, 2) for b in bounds]}")
    if key == shown:
        return no_update, no_update, no_update, no_update
    if view[0] == "all" and whole and _FIG5:
        fig, res, n, note, breaks, extra = _FIG5[0]
    else:
        fig, res, n, note, breaks, extra = make_figure(want, None if whole else bounds, view)
        if view[0] == "all" and whole:
            _FIG5.append((fig, res, n, note, breaks, extra))
    what = {"all": "", "win": " · selection", "cmp": " · B vs A"}[view[0]]
    if n == 0 and view[0] != "all":
        what += " · nothing to draw: no events in this selection"
    status = f"Showing r{res} (~{EDGE_KM[res]}) · {n:,} hexagons{what}{' · auto' if mode == 'auto' else ''}{note}"
    if view[0] == "cmp":
        status += (f" · A {extra['totA']:,.0f} events, B {extra['totB']:,.0f} events · {extra['low']:,} hexagons with < {C.CMP_MIN_EVENTS} events "
                   "in A+B left uncoloured")
    return fig, legend(res, breaks, view[0], extra), status, key


def main():
    print(f"Dashboard ready in {time.time() - _T0:.1f}s -> http://127.0.0.1:{C.DASH_PORT}", flush=True)
    threading.Timer(1.0, _warm).start()          # after start-up: build r7/r9 outlines in the background
    app.run(debug=False, port=C.DASH_PORT)


if __name__ == "__main__":
    main()
