"""GSM dead-zone dashboard (Plotly Dash).   Run from the repo root:  python -m dashboard.app

Reads ONLY precomputed files from data/processed/ (cells_r5/r7/r9, daily, hotspots). No raw data, no heavy
computation at start-up: hexagon outlines are built lazily for the cells in view.
"""
from __future__ import annotations

import threading
import time

_T0 = time.time()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dash import Dash, Input, Output, State, dcc, html, no_update  # noqa: E402

from dashboard import viz  # noqa: E402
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
        data[r], breaks[r] = df, (bx, by)
    return daily, hot, data, breaks


DAILY, HOT, DATA, BREAKS = load()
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
    for r in (5, 7, 9):                    # in the background while the first page loads (r9 takes ~8 s)
        prepare(r)


_FIG5: list = []                           # cache of the (viewport-independent) r5 figure


# ----------------------------------------------------------------------------- figure
def hover_template(res: int) -> str:
    return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]})<br>"
            "Events: <b>%{customdata[1]:,}</b> · outage %{customdata[2]:,.1f} h<br>"
            "Duration: mean %{customdata[3]} · median %{customdata[4]} · p90 %{customdata[5]}<br>"
            "Active days: <b>%{customdata[6]}</b><br>"
            "Confidence: <b>%{customdata[7]}</b><br>"
            "Anomalous %{customdata[8]:.1%} · positioned from end point %{customdata[9]:.1%}<extra></extra>")


def make_figure(res: int, bounds) -> tuple[dict, int, int, str]:
    """-> (figure, resolution actually drawn, n cells drawn, note). Only cells in view are sent for r7/r9; if the
    view holds more than DASH_MAX_CELLS hexagons a coarser resolution is drawn instead."""
    note = ""
    while True:
        df = DATA[res]
        if bounds is not None and res != min(C.H3_RESOLUTIONS):
            x0, y0, x1, y1 = viz.pad_bounds(bounds)
            sub = df[(df.lon >= x0) & (df.lon <= x1) & (df.lat >= y0) & (df.lat <= y1)]
        else:
            sub = df
        if len(sub) <= C.DASH_MAX_CELLS or res == min(C.H3_RESOLUTIONS):
            break
        note = f" · r{res} would need {len(sub):,} hexagons here, showing a coarser resolution: zoom in for r{res}"
        res = {9: 7, 7: 5}[res]
    prepare(res)
    sub = DATA[res].loc[sub.index]                                  # same rows, now with feat / hov columns
    colorscale = viz.discrete_colorscale()
    data = []                                                      # plain dicts: skips plotly's slow per-point validation
    for conf in ("sparse", "medium", "high"):                       # faintest first so solid cells sit on top
        part = sub[sub.confidence == conf]
        if part.empty:
            continue
        data.append({
            "type": "choroplethmap", "name": conf, "showscale": False, "zmin": 0, "zmax": 9, "colorscale": colorscale,
            "geojson": {"type": "FeatureCollection", "features": part.feat.tolist()},
            "locations": part.h3.tolist(), "z": part.z.round(1).tolist(),
            "marker": {"opacity": C.DASH_OPACITY[conf], "line": {"width": 0.4, "color": "white"}},
            "customdata": part.hov.tolist(), "hovertemplate": hover_template(res)})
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
    return fig, res, len(sub), note


# ----------------------------------------------------------------------------- legend
def legend(res: int) -> html.Div:
    (bx0, bx1), (by0, by1) = BREAKS[res]
    kids = []
    kids.append(html.Div("mean duration  →", className="ylab"))
    names_y = ["short", "medium", "long"]
    for yi in (2, 1, 0):
        for xi in range(3):
            kids.append(html.Div(className="sw", style={"background": viz.PALETTE[yi][xi], "gridColumn": xi + 2, "gridRow": 3 - yi},
                                 title=f"{['few', 'some', 'many'][xi]} events · {names_y[yi]} mean duration"))
    for xi, t in enumerate(["few", "", "many"]):
        kids.append(html.Div(t, className="tick", style={"gridColumn": xi + 2, "gridRow": 4}))
    kids.append(html.Div("events per cell  →", className="xlab", style={"gridColumn": "2 / span 3", "gridRow": 5}))
    f = viz.fmt_count
    brk = html.Div([html.Div(f"Events (tertiles, log scale): ≤ {f(bx0)} · {f(bx0)}–{f(bx1)} · > {f(bx1)}"),
                    html.Div(f"Mean duration: ≤ {viz.fmt_duration(by0)} · {viz.fmt_duration(by0)}–{viz.fmt_duration(by1)} · > {viz.fmt_duration(by1)}")],
                   className="ybrk")
    hi, me = C.CONF_HIGH, C.CONF_MEDIUM
    conf = html.Div([
        html.Span("Confidence:"),
        *[html.Span(className="c", style={"opacity": C.DASH_OPACITY[k]}) or html.Span() for k in ()],
        html.Span(className="c", style={"opacity": C.DASH_OPACITY["high"]}), html.Span(f"high (≥{hi[0]} ev., ≥{hi[1]} days)"),
    ], className="conf")
    conf2 = html.Div([html.Span(className="c", style={"opacity": C.DASH_OPACITY["medium"]}), html.Span(f"medium (≥{me[0]} ev., ≥{me[1]} days)")], className="conf")
    conf3 = html.Div([html.Span(className="c", style={"opacity": C.DASH_OPACITY["sparse"]}), html.Span("sparse: faded, read with care")], className="conf")
    unk = html.Div([html.Span(className="c"), html.Span("no hexagon = UNKNOWN, not healthy")], className="unk")
    hot = html.Div([html.Span(className="d"), html.Span("depot / stuck-GPS point (excluded)")], className="unk")
    return html.Div([html.H4(f"Events × mean duration · r{res}"), html.Div(kids, className="bv"), brk, conf, conf2, conf3, unk, hot],
                    className="legend")


# ----------------------------------------------------------------------------- KPIs / layout
def kpis() -> html.Div:
    d = DAILY
    n_ev = d.n_events.sum()
    hours = d.outage_minutes.sum() / 60
    unloc = d.n_events_unlocated.sum()
    anom = d.n_anomalous_events.sum()
    have, total = int(d.has_file.sum()), len(d)
    cards = [
        ("Events", f"{n_ev:,.0f}", "unique events, depot/stuck-GPS points excluded"),
        ("Outage hours", f"{hours:,.0f} h", "time below 30% signal, on days with data"),
        ("Unlocated events", f"{unloc / n_ev:.2%}", f"{unloc:,.0f} events not on the map"),
        ("Flagged anomalous", f"{anom / n_ev:.2%}", f"{anom:,.0f} events with a GPS/duration anomaly"),
        ("Days with data", f"{have} / {total}", f"{total - have} days have no file (shown as no data, not 0)"),
    ]
    return html.Div([html.Div([html.Div(l, className="l"), html.Div(v, className="v"), html.Div(n, className="n")], className="kpi")
                     for l, v, n in cards], className="kpis")


def notes() -> html.Div:
    d = DAILY
    n_ev = d.n_events.sum()
    unloc = d.n_events_unlocated.sum()
    r5 = DATA[5]
    # events placed by their END point (start coordinate missing): share per cell x events
    n_end = float((r5.event_count * r5.end_fallback_share).sum())
    return html.Div([
        html.Div([html.B(f"{unloc:,.0f} events ({unloc / n_ev:.2%}) have no location and are not on the map."),
                  f" A further {n_end:,.0f} events ({n_end / n_ev:.1%}) have no start coordinate and are drawn at their end point."],
                 className="warn"),
        html.Div("Colour = event count (lightness) × mean outage duration (blue short → orange long), both on log scales. "
                 "Hexagons with few active days are faded; areas without a hexagon have no logged events: unknown, not healthy."),
    ], className="notes")


app = Dash(__name__, title="GSM dead zones · HAICK 2026")
app.layout = html.Div([
    html.Div([html.B("Only <30% signal events are logged. "),
              "Empty areas are ", html.B("UNKNOWN"), " (good coverage or no traffic), not healthy."], className="banner"),
    html.Div([
        html.H1("GSM dead-zone explorer"),
        html.Div("Event-triggered fleet telemetry, March 2023 – March 2024 (Oct–Nov 2023 not recorded)", className="sub"),
        kpis(),
        html.Div([
            dcc.RadioItems(id="res", value="auto", inline=True, options=[
                {"label": " Auto (by zoom)", "value": "auto"},
                {"label": f" r5 · {EDGE_KM[5]}", "value": "5"},
                {"label": f" r7 · {EDGE_KM[7]}", "value": "7"},
                {"label": f" r9 · {EDGE_KM[9]}", "value": "9"}]),
            html.Span(id="status", className="status")], className="controls"),
        html.Div([dcc.Graph(id="map", style={"height": "68vh"}, config={"scrollZoom": True, "displaylogo": False}),
                  html.Div(id="legend")], className="mapbox"),
        notes(),
        html.Div("Analysis set: duplicates and repeated-coordinate hotspots excluded. Cell confidence uses distinct active days "
                 "because events of one day are mostly one vehicle. See REPORT.md.", className="foot"),
        dcc.Store(id="shown"),
    ], className="wrap"),
])


@app.callback(Output("map", "figure"), Output("legend", "children"), Output("status", "children"), Output("shown", "data"),
              Input("res", "value"), Input("map", "relayoutData"), State("shown", "data"))
def update(mode, relayout, shown):
    zoom, bounds = viz.view_from_relayout(relayout)
    want = viz.auto_resolution(zoom) if mode == "auto" else int(mode)
    whole = want == min(C.H3_RESOLUTIONS)                            # r5: the whole country is always drawn
    key = f"{want}:{mode}" if whole else f"{want}:{mode}:{[round(b, 2) for b in bounds]}"
    if key == shown:
        return no_update, no_update, no_update, no_update
    if whole and _FIG5:
        fig, res, n, note = _FIG5[0]
    else:
        fig, res, n, note = make_figure(want, None if whole else bounds)
        if whole:
            _FIG5.append((fig, res, n, note))
    status = f"Showing r{res} (~{EDGE_KM[res]}) · {n:,} hexagons{' · auto' if mode == 'auto' else ''}{note}"
    return fig, legend(res), status, key


def main():
    print(f"Dashboard ready in {time.time() - _T0:.1f}s -> http://127.0.0.1:{C.DASH_PORT}", flush=True)
    threading.Timer(1.0, _warm).start()          # after start-up: build r7/r9 outlines in the background
    app.run(debug=False, port=C.DASH_PORT)


if __name__ == "__main__":
    main()
