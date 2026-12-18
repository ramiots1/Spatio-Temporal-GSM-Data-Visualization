"""GSM dead-zone dashboard (Plotly Dash).   Run from the repo root:  python -m dashboard.app

Reads ONLY precomputed files from data/processed/ (cells_r5..r9, daily, timeline_hourly, cell_hour_r7, hotspots,
segments, anomalies, cell_daily_r7). No raw data, no heavy computation at start-up: hexagon outlines are built lazily.

Layout: a full-height map (the hero) between a collapsible filter sidebar and a "Top dead zones" panel; an inspector
drawer slides over the panel when a hexagon is clicked; the full-history timeline (range brush) is docked under the
map. Detail charts (hourly/daily detail, stationary vs mobile, calendar, weekday x hour) follow below the fold.

Linked views share one selection kept in a dcc.Store ("sel"): a time range (brushed on a timeline or picked on the
calendar) and a set of weekday x hour cells (picked on the heatmap). The map, KPIs, dead-zone list and every chart read it.
"""
from __future__ import annotations

import threading
import time

_T0 = time.time()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update  # noqa: E402

from dashboard import charts, geo, inspector, viz  # noqa: E402
from dashboard.query import DUR, SEG, WEEKDAYS, Cube, Layers, class_lookup, confidence  # noqa: E402
from src import config as C  # noqa: E402

P = C.PROCESSED_DIR
EDGE_KM = {5: "8.5 km", 6: "3.2 km", 7: "1.2 km", 8: "461 m", 9: "174 m"}
RES = C.CELL_RESOLUTIONS
FILTER_MAX_RES = 7                         # per-hour / per-class cell data exist at r7 (and its parents r6, r5)
CELL_COLS = ["h3", "h3_int", "lat", "lon", "event_count", "outage_minutes", "median_duration_s", "p90_duration_s",
             "distinct_active_days", "first_seen", "last_seen", "anomaly_share", "end_fallback_share",
             "confidence", "n_hotspot_events"]
TRANSPARENT = [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]]
HOVERLABEL = {"bgcolor": "#202020", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}, "align": "left"}


# ----------------------------------------------------------------------------- data (precomputed only)
def load():
    daily = pd.read_parquet(P / "daily.parquet")
    hot = pd.read_parquet(P / "hotspots.parquet")
    data = {}
    for r in RES:
        df = pd.read_parquet(P / f"cells_r{r}.parquet", columns=CELL_COLS)
        df = df[df.event_count > 0].copy()                       # hotspot-only cells are drawn as hotspot markers
        df["mean_s"] = df.outage_minutes * 60.0 / df.event_count
        df = df[df.mean_s > 0].reset_index(drop=True)            # log scale needs a positive value
        df["grp"] = df.confidence
        data[r] = df
    return daily, hot, data


DAILY, HOT, DATA = load()
CUBE = Cube()
CUBE.attach(DATA)
LAYERS = Layers(CUBE)
COORD_DECIMALS = {5: 3, 6: 3, 7: 3, 8: 4, 9: 4}   # outline precision (r9 edge ~174 m, 4 decimals ~ 11 m)
TOTAL = CUBE.totals(None)                          # whole-history totals: the "of total" denominators
# ML outputs (written offline by src/ml_*.py); the dashboard works without them
SURGES = pd.read_parquet(P / "surges.parquet") if (P / "surges.parquet").exists() else None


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


_FIG_CACHE: dict = {}                      # (res, metric) -> r5 figure (viewport-independent)


# ----------------------------------------------------------------------------- map views: all / selection / comparison
def _cls(ck):
    return class_lookup(*ck) if ck else None


def _window_table(res: int, rng, hw, ck):
    """Cells re-aggregated inside the selection and class filters (r5-r7)."""
    prepare(res)
    W = CUBE.window(rng, hw, res, _cls(ck))
    n, dur = W["n"], W["dur_s"]
    keep = np.where((n > 0) & (dur > 0))[0]
    t = DATA[res].iloc[keep][["h3", "h3_int", "lat", "lon", "feat"]].copy()
    t["event_count"], t["outage_minutes"] = n[keep], dur[keep] / 60.0
    t["mean_s"] = dur[keep] / n[keep]
    t["distinct_active_days"] = W["days"][keep]
    t["grp"] = confidence(t.event_count, t.distinct_active_days, W["data_days"])
    t["hov"] = [[h, int(c), round(m / 60, 1), viz.fmt_duration(ms), int(d), g]
                for h, c, m, ms, d, g in zip(t.h3, t.event_count, t.outage_minutes * 60, t.mean_s, t.distinct_active_days, t.grp)]
    return t, {"total": W["total"], "data_days": W["data_days"]}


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
    return t, {"totA": WA["total"], "totB": WB["total"], "low": int(((nA + nB) > 0).sum() - enough.sum()), "drawn": len(keep)}


_VIEW_CACHE: dict = {}


def view_table(view: tuple, res: int):
    if view[0] == "all":
        prepare(res)
        return DATA[res], {}
    key = (view, res)
    if key not in _VIEW_CACHE:
        if len(_VIEW_CACHE) > 8:
            _VIEW_CACHE.pop(next(iter(_VIEW_CACHE)))
        _VIEW_CACHE[key] = _window_table(res, view[1], view[2], view[3]) if view[0] == "win" else _compare_table(res, view[1], view[2], view[3], view[4])
    return _VIEW_CACHE[key]


_BREAKS: dict = {}


def scale_for(tbl: pd.DataFrame, view: tuple, res: int, metric: str) -> dict:
    """Class edges of the drawn scale. Computed on the cells that get a fill (high + medium confidence) of the whole
    table of this resolution - not only those in view - so colours do not change while panning."""
    key = (view, res, metric)
    if key in _BREAKS:
        return _BREAKS[key]
    filled = tbl[tbl.grp != "sparse"]
    base = filled if len(filled) else tbl
    if metric == "biv":
        sc = {"kind": "biv", "bx": viz.tertile_breaks(base.event_count), "by": viz.tertile_breaks(base.mean_s)}
    else:
        vals = viz.metric_values(metric, base.event_count, base.outage_minutes, base.distinct_active_days)
        lo, hi, edges = viz.log_breaks(vals, C.DASH_N_CLASSES, C.DASH_CLIP_QUANTILE)
        sc = {"kind": "seq", "metric": metric, "lo": lo, "hi": hi, "edges": edges.tolist()}
    if len(_BREAKS) > 64:
        _BREAKS.pop(next(iter(_BREAKS)))
    _BREAKS[key] = sc
    return sc


def z_values(part: pd.DataFrame, sc: dict) -> np.ndarray:
    if sc["kind"] == "biv":
        return viz.bivariate_index(viz.classify(part.event_count, sc["bx"]), viz.classify(part.mean_s, sc["by"])) + 0.5
    vals = viz.metric_values(sc["metric"], part.event_count, part.outage_minutes, part.distinct_active_days)
    return viz.seq_class(vals, sc["edges"]) + 0.5


# ----------------------------------------------------------------------------- figure
def hover_template(res: int, kind: str) -> str:
    if kind == "all":
        return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]})<br>"
                "Outage: <b>%{customdata[2]:,.1f} h</b> · events <b>%{customdata[1]:,}</b><br>"
                "Duration: mean %{customdata[3]} · median %{customdata[4]} · p90 %{customdata[5]}<br>"
                "Active days: %{customdata[6]} · confidence: <b>%{customdata[7]}</b><br>"
                "Anomalous %{customdata[8]:.1%} · positioned from end point %{customdata[9]:.1%}<br>"
                "<i>click to inspect</i><extra></extra>")
    if kind == "win":
        return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]}) · selection only<br>"
                "Outage: <b>%{customdata[2]:,.1f} h</b> · events <b>%{customdata[1]:,}</b><br>"
                "Mean duration: %{customdata[3]} · active days: %{customdata[4]}<br>"
                "Confidence: <b>%{customdata[5]}</b><br><i>click to inspect</i><extra></extra>")
    return (f"<b>Cell %{{customdata[0]}}</b> (r{res}, ~{EDGE_KM[res]})<br>"
            "Share of period A's events: <b>%{customdata[3]:.3f}%</b> (%{customdata[1]:,} events)<br>"
            "Share of period B's events: <b>%{customdata[4]:.3f}%</b> (%{customdata[2]:,} events)<br>"
            "Share change: <b>%{customdata[5]}</b> (%{customdata[6]:+.3f} points)<br>"
            "<i>Shares, not raw counts: each period is normalised by its own total.</i><extra></extra>")


def _city_trace() -> dict:
    cities = geo.major_cities()
    return {"type": "scattermap", "name": "cities", "mode": "markers+text", "lon": [c[2] for c in cities], "lat": [c[1] for c in cities],
            "text": [c[0] for c in cities], "textposition": "top right", "textfont": {"size": 11, "color": "#bdbdbd"},
            "marker": {"size": 4, "color": "#bdbdbd"}, "hoverinfo": "skip", "showlegend": False}


def _hot_traces() -> list[dict]:
    if not len(HOT):
        return []
    return [{"type": "scattermap", "name": "hotspot", "mode": "markers", "lon": HOT.lon.tolist(), "lat": HOT.lat.tolist(),
             "customdata": [[lo, la, int(n), int(d), float(sh)] for lo, la, n, d, sh in zip(HOT.lon, HOT.lat, HOT.n_events, HOT.n_days, HOT.stuck_share)],
             "marker": {"size": 9, "color": "#ffffff"}, "hovertemplate": "%{text}<br><i>click to inspect</i><extra></extra>",
             "text": [f"<b>Depot / stuck-GPS point</b> (excluded from the hexagons)<br>{n:,} events · seen on {d} days · {s:.0%} with start = end"
                      for n, d, s in zip(HOT.n_events, HOT.n_days, HOT.stuck_share)]}]


def _focus_trace(focus: dict | None) -> list[dict]:
    """White outline around the hexagon open in the inspector."""
    if not focus or focus.get("kind") != "cell":
        return []
    f = _feature(focus["h3"], int(focus["h3"], 16), focus["res"])      # the int64 id does not survive JSON in the browser
    return [{"type": "choroplethmap", "name": "focus", "showscale": False, "geojson": {"type": "FeatureCollection", "features": [f]},
             "locations": [focus["h3"]], "z": [0], "zmin": 0, "zmax": 1, "colorscale": TRANSPARENT,
             "marker": {"line": {"width": 3, "color": "#ffffff"}}, "hoverinfo": "skip"}]


def make_figure(res: int, bounds, view: tuple, show_sparse: bool = True, hex_on: bool = True, extra_traces: list | None = None,
                metric: str = C.DASH_DEFAULT_METRIC, focus: dict | None = None, cam: dict | None = None, view_zoom: float | None = None) \
        -> tuple[dict, int, int, str, dict | None, dict]:
    """-> (figure, resolution drawn, n cells drawn, note, scale, extras). Only cells in view are sent for r6-r9;
    if the view holds more than DASH_MAX_CELLS hexagons a coarser resolution is drawn instead."""
    note = ""
    if view[0] != "all" and res > FILTER_MAX_RES:
        res, note = FILTER_MAX_RES, f" · filtered views go down to r{FILTER_MAX_RES}"
    while True:
        tbl, extra = view_table(view, res)
        if bounds is not None and res != min(RES):
            x0, y0, x1, y1 = viz.pad_bounds(bounds)
            sub = tbl[(tbl.lon >= x0) & (tbl.lon <= x1) & (tbl.lat >= y0) & (tbl.lat <= y1)]
        else:
            sub = tbl
        if len(sub) <= C.DASH_MAX_CELLS or res == min(RES):
            break
        note = f" · too many r{res} hexagons here ({len(sub):,}): zoom in"
        res = max(r for r in RES if r < res)
    cmp_ = view[0] == "cmp"
    sc = None if cmp_ else scale_for(tbl, view, res, metric)
    data = []                                                      # plain dicts: skips plotly's slow per-point validation
    drawn = 0
    if hex_on:
        groups = ("cmp",) if cmp_ else (("sparse",) if show_sparse else ()) + ("medium", "high")
        for grp in groups:                                         # sparse outlines first, solid cells on top
            part = sub[sub.grp == grp]
            if part.empty:
                continue
            drawn += len(part)
            tr = {"type": "choroplethmap", "name": grp, "showscale": False,
                  "geojson": {"type": "FeatureCollection", "features": part.feat.tolist()}, "locations": part.h3.tolist(),
                  "customdata": part.hov.tolist(), "hovertemplate": hover_template(res, view[0])}
            if grp == "sparse":                                    # uncertain, not "low": outline only, no fill
                col, w = C.DASH_SPARSE_OUTLINE
                tr.update({"z": [0] * len(part), "zmin": 0, "zmax": 1, "colorscale": TRANSPARENT, "marker": {"line": {"width": w, "color": col}}})
            elif cmp_:
                tr.update({"z": part.z.round(1).tolist(), "zmin": 0, "zmax": len(viz.DIVERGING), "colorscale": viz.diverging_colorscale(),
                           "marker": {"opacity": 0.92, "line": {"width": 0.5, "color": "#101010"}}})
            else:
                biv = sc["kind"] == "biv"
                tr.update({"z": np.round(z_values(part, sc), 1).tolist(), "zmin": 0, "zmax": 9 if biv else viz.N_SEQ,
                           "colorscale": viz.discrete_colorscale() if biv else viz.seq_colorscale(),
                           "marker": {"opacity": C.DASH_OPACITY[grp], "line": {"width": 0.5, "color": "#101010"}}})
            data.append(tr)
    data += extra_traces or []
    data += _focus_trace(focus) + _hot_traces()
    lat, lon, zoom = C.DASH_INIT_VIEW
    if cam:
        lat, lon, zoom = cam["lat"], cam["lon"], cam["zoom"]
    if (view_zoom if view_zoom is not None else zoom) < C.DASH_CITY_LABEL_MAX_ZOOM:
        data.append(_city_trace())
    fig = {"data": data, "layout": {
        "map": {"style": C.DASH_BASEMAP, "center": {"lat": lat, "lon": lon}, "zoom": zoom},
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False, "uirevision": f"cam{(cam or {}).get('n', 0)}",
        "hoverlabel": HOVERLABEL}}
    return fig, res, drawn, note, sc, extra


# ----------------------------------------------------------------------------- legend (one line + "?" popover)
def tip(text: str) -> html.Span:
    return html.Span("i", className="tip", tabIndex=0, role="note", **{"data-tip": text, "aria-label": text})


CMP_TIP = ("Each hexagon is coloured by its SHARE of the period's located events (cell events / all events of that period), "
           "not by raw counts: a busier fleet or more days with data in one period would otherwise make every hexagon look "
           "'worse'. Red-orange = the hexagon holds a larger share of period B than of A (worse); teal = a smaller share (improved). "
           f"Ratios use +{C.CMP_PSEUDO_EVENTS} pseudo-events per side; hexagons with fewer than {C.CMP_MIN_EVENTS} events in A+B are not drawn.")


def popover(label, children, cls="", title=None) -> html.Details:
    """Keyboard-accessible popover (native <details>: Enter / Space toggles it)."""
    return html.Details([html.Summary(label, title=title, className="pop-btn"), html.Div(children, className="pop-body")],
                        className=f"pop {cls}".strip())


def surge_key() -> list:
    """Timeline legend entry for the surge markers (model estimate) + its explanation."""
    if SURGES is None:
        return []
    n = int(SURGES.is_surge.sum())
    return [html.Span([html.I(className="k-surge"), f"outage surge ({n} days) · model estimate"], className="hint key"),
            popover("?", [
                html.P([html.B("Outage surge"), " = a day whose total outage time is far above what is normal for that weekday."]),
                html.P(f"Expected = median of the same weekday over the previous {C.SURGE_LOOKBACK_WEEKS} weeks (days without a file "
                       f"ignored, at least {C.SURGE_MIN_HISTORY} needed). Surge when (actual - expected) / (1.4826 x MAD) > {C.SURGE_Z:g}. "
                       "Weekday-aware because Fridays and Saturdays have far fewer vehicles."),
                html.P("Holidays and the near-empty files of 9-16 Dec 2023 are never used as reference days. The 'driver' says whether "
                       "the extra time came from more events or longer events. Click a marker to show that day on the map."),
                html.P("Fleet-wide signal: a surge can simply mean more vehicles were driving, not worse coverage.", className="muted"),
            ], cls="pop-up", title="How surges are detected")]


SURGE_KEY = surge_key()


def _layer_keys(info: dict) -> tuple[list, list]:
    """(inline keys, popover paragraphs) for the line and anomaly layers."""
    keys, more = [], []
    if "seg" in info:
        i = info["seg"]
        if i.get("hidden"):
            more.append(html.P("Long-segment lines are hidden: the 'mobile long' class is switched off."))
        else:
            keys.append(html.Span([html.I(className="k-line"), "long segment"], className="key"))
            more.append(html.Div([html.H5("Long mobile segments (start → end)"),
                                  html.Div([html.Span([html.I(className="k-line", style={"background": c}), l], className="key")
                                            for c, l in zip(viz.LINE_RAMP, viz.segment_bin_labels())], className="keyrow"),
                                  html.P(f"{i['n']:,} in view" + (f", {i['shown']:,} drawn (fixed random sample): line density is not event density."
                                                                   if i["shown"] < i["n"] else "."))]))
    if "ano" in info:
        i = info["ano"]
        if i.get("hidden"):
            more.append(html.P("Anomaly points are hidden ('Hide anomalous' is on)."))
        else:
            keys.append(html.Span([html.I(className="k-ring"), "anomaly"], className="key"))
            rules = ", ".join(f"{f} {c:,}" for f, c in sorted(i["counts"].items(), key=lambda x: -x[1]))
            more.append(html.Div([html.H5("Anomaly points (white rings)"),
                                  html.P(f"{i['n']:,} located in view" + (f", {i['shown']:,} drawn" if i["shown"] < i["n"] else "") +
                                         f". First rule that fired: {rules or 'none'}. A ring marks where the GPS CLAIMED to be, not a dead zone.")]))
    return keys, more


def legend(res: int, sc: dict | None, kind: str, extra: dict, info: dict | None = None, hex_on: bool = True) -> html.Div:
    keys, more = _layer_keys(info or {})
    hi, me = C.CONF_HIGH, C.CONF_MEDIUM
    common = [html.Span([html.I(className="k-sparse"), "outline = sparse"], className="key"),
              html.Span([html.I(className="k-none"), "no hexagon = unknown"], className="key"),
              html.Span([html.I(className="k-dot"), "depot"], className="key")]
    conf_p = html.P(f"Confidence: filled = at least {me[0]} events on {me[1]} distinct days (solid at {hi[0]} events on {hi[1]} days). "
                    "Cells below that are drawn as an OUTLINE without fill: the value is uncertain, not low. "
                    "No hexagon = no logged event: good coverage or no vehicle passed - unknown, never healthy.")
    depot_p = html.P("White dots = repeated-coordinate points (depots / GPS stuck on its last fix). Their events are excluded from every hexagon.")
    if not hex_on:
        if not keys:
            return html.Div()
        return html.Div([html.Div(keys, className="keys"), popover("?", more, "right", "How to read the map")], className="legend")
    if kind == "cmp":
        ramp = html.Div([html.Span("share fell · better", className="end"), html.Div([html.I(style={"background": c}) for c in viz.DIVERGING], className="ramp"),
                         html.Span("rose · worse", className="end")], className="scale")
        body = [html.H5(f"Change of share, B vs A · r{res}"), html.P(CMP_TIP),
                html.P("Classes of the share ratio B/A: ≤1/4 · 1/4–1/2 · 1/2–1/1.4 · within ×1.4 (dark grey) · 1.4–2× · 2–4× · >4×."), depot_p, *more]
        return html.Div([ramp, html.Div([html.Span([html.I(className="k-none"), f"no hexagon = < {C.CMP_MIN_EVENTS} events or none"], className="key"),
                                         common[2], *keys], className="keys"),
                         popover("?", body, "right", "How to read the map")], className="legend")
    if sc["kind"] == "biv":
        (bx0, bx1), (by0, by1) = sc["bx"], sc["by"]
        grid = html.Div([html.I(style={"background": viz.PALETTE[2 - yi][xi]}) for yi in range(3) for xi in range(3)], className="biv")
        scale = html.Div([grid, html.Span(["events →", html.Br(), "duration ↑"], className="end")], className="scale")
        body = [html.H5(f"Advanced: events × mean duration · r{res}"),
                html.P("Columns: number of events (purple grows to the right). Rows: mean outage duration (orange grows upwards). "
                       "Lightness rises with both, so the brightest hexagons have many AND long outages."),
                html.P(f"Events (tertiles): ≤ {viz.fmt_count(bx0)} · {viz.fmt_count(bx0)}–{viz.fmt_count(bx1)} · > {viz.fmt_count(bx1)}. "
                       f"Mean duration: ≤ {viz.fmt_duration(by0)} · {viz.fmt_duration(by0)}–{viz.fmt_duration(by1)} · > {viz.fmt_duration(by1)}."),
                conf_p, depot_p, *more]
        return html.Div([scale, html.Div(common + keys, className="keys"), popover("?", body, "right", "How to read the map")], className="legend")
    m = sc["metric"]
    label, _ = viz.METRICS[m]
    f = lambda v: viz.fmt_metric(m, v)  # noqa: E731
    ramp = html.Div([html.Span(f(sc["lo"]), className="end"), html.Div([html.I(style={"background": c}) for c in viz.SEQ7], className="ramp"),
                     html.Span(f"≥ {f(sc['hi'])}", className="end")], className="scale", title=label)
    edges = [sc["lo"]] + sc["edges"] + [sc["hi"]]
    cls_txt = " · ".join(f"{f(a)}–{f(b)}" for a, b in zip(edges[:-1], edges[1:]))
    defs = {"outage": "sum of the outage durations of the cell's events (= events × mean duration)",
            "events": "number of logged signal drops in the cell", "mean": "mean outage duration of the cell's events",
            "rate": "events divided by the number of distinct days with at least one event in the cell"}
    body = [html.H5(f"{label} · r{res} (~{EDGE_KM[res]})" + (" · selection" if kind == "win" else "")),
            html.P(f"{label}: {defs[m]}. Colour = 7 classes of equal width on a log scale from the minimum to the 99th percentile "
                   "of the filled cells; the top class also holds everything above it. Brighter = more."),
            html.P(f"Classes: {cls_txt} (top class: ≥ {f(sc['hi'])})."), conf_p, depot_p, *more]
    return html.Div([html.Span(label, className="mname"), ramp, html.Div(common + keys, className="keys"),
                     popover("?", body, "right", "How to read the map")], className="legend")


# ----------------------------------------------------------------------------- KPIs / notes
def _card(label, value, note, extra=None):
    return html.Div([html.Div(label, className="l"), html.Div([html.Span(value, className="v"), html.Span(note, className="n")], className="vl"),
                     *(extra or [])], className="kpi")


def _pct(x, tot):
    if not tot:
        return ""
    return "whole history" if abs(x - tot) < 0.5e-3 * tot else f"{x / tot:.1%} of total"


def kpis_explore(t: dict, filt: dict | None = None, scoped: bool = False) -> html.Div:
    """t: totals of the time/hour selection. filt: class-filtered totals (located events only) or None."""
    ev, out_h = (filt["total"], filt["dur_total"] / 3600) if filt else (t["events"], t["outage_h"])
    anom = filt["anomalous"] if filt else t["anomalous"]
    mean_min = out_h * 60 / ev if ev else float("nan")
    return html.Div([
        _card("Events", f"{ev:,.0f}", _pct(ev, TOTAL["events"]),
              [html.Div("located events matching the class filters" if filt else ("unique events in the selection" if scoped else "unique events, depots excluded"),
                        className="s")]),
        _card("Outage time", f"{out_h:,.0f} h", _pct(out_h, TOTAL["outage_h"]), [html.Div("time below 30% signal", className="s")]),
        _card("Mean outage", f"{mean_min:.1f} min" if ev else "n/a", "per event", [html.Div(f"whole history: {TOTAL['outage_h'] * 60 / TOTAL['events']:.1f} min", className="s")]),
        _card("Flagged anomalous", f"{anom / ev:.2%}" if ev else "n/a", f"{anom:,.0f} events", [html.Div("GPS / duration rule fired", className="s")]),
        _card("Days with data", f"{t['days_data']} / {t['days_total']}", "in range",
              [html.Div(f"{t['days_total'] - t['days_data']} without a file: no data, not 0", className="s")]),
    ], className="kpis")


def _delta(a: float, b: float, pct_points=False) -> html.Span:
    if pct_points:
        return html.Span(f"{(b - a) * 100:+.2f} pt", className="dl")
    if not a or a <= 0:
        return html.Span("n/a", className="dl")
    return html.Span(f"{(b - a) / a:+.1%}", className="dl")


def kpis_compare(ta: dict, tb: dict) -> html.Div:
    def per_day(t, k):
        return t[k] / t["days_data"] if t["days_data"] else float("nan")
    rows = [
        ("Events / day with data", lambda t: per_day(t, "events"), lambda v: f"{v:,.0f}", False),
        ("Outage h / day with data", lambda t: per_day(t, "outage_h"), lambda v: f"{v:,.0f} h", False),
        ("Mean outage", lambda t: t["outage_h"] * 60 / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.1f} min", False),
        ("Unlocated events", lambda t: t["unlocated"] / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.2%}", True),
        ("Flagged anomalous", lambda t: t["anomalous"] / t["events"] if t["events"] else float("nan"), lambda v: f"{v:.2%}", True),
    ]
    cards = []
    for label, f, fmt, pp in rows:
        a, b = f(ta), f(tb)
        cards.append(_card(label, [html.Span("B", className="ab b"), fmt(b)], ["change ", _delta(a, b, pp)],
                           [html.Div([html.Span("A", className="ab a"), fmt(a)], className="s")]))
    return html.Div(cards, className="kpis")


def notes(t: dict, who: str = "") -> html.Div:
    """The 'no location' facts for the current selection (shown in the 'Why are some areas empty?' popover)."""
    n_ev, unloc = t["events"], t["unlocated"]
    if t.get("data_hours", 1) == 0:
        return html.P([html.B("No data in this selection: "), "the days or hours you picked have no file. Unknown, not zero events."])
    r5 = DATA[5]
    n_end = float((r5.event_count * r5.end_fallback_share).sum())
    N = DAILY.n_events.sum()
    return html.Div([
        html.P([html.B(f"{unloc:,.0f} events ({unloc / max(n_ev, 1):.2%}){who} have no location"), " and cannot be on the map."]),
        html.P(f"Over the whole history a further {n_end:,.0f} events ({n_end / N:.1%}) have no start coordinate and are drawn at their end point."),
    ])


WHY_EMPTY = [
    html.H5("Why are some areas empty?"),
    html.P([html.B("Only drops below 30% signal are logged."), " A hexagon means at least one vehicle logged a drop there."]),
    html.P([html.B("No hexagon = unknown, never healthy:"), " either the coverage was fine, or no vehicle of the fleet passed. "
            "The data cannot tell these apart, so no colour on the map means 'good'."]),
    html.P([html.B("Outlined hexagons"), f" have too few events or days (below {C.CONF_MEDIUM[0]} events on {C.CONF_MEDIUM[1]} days) "
            "to trust their value: uncertain, not low."]),
    html.P([html.B("Missing days:"), " October–November 2023 (and 15 Dec 2023) have no file. The timeline shows them hatched as "
            "'no data', never as zero."]),
    html.P([html.B("White dots"), " are depots or GPS units stuck on their last fix: excluded from every hexagon."]),
]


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
            if len(df):
                lon, lat = df.lon.round(5).tolist(), df.lat.round(5).tolist()
                text = [f"<b>Anomaly: {f}</b><br>duration {viz.fmt_duration(d)}" + (f" · implied speed {v:,.0f} km/h" if v == v else "")
                        for f, d, v in zip(df.flag, df.duration_s, df.implied_speed_kmh)]
                # one marker style for every rule: a white ring (white disc + dark core), never a colour of the fill scale
                traces.append({"type": "scattermap", "mode": "markers", "name": "anomaly", "lon": lon, "lat": lat, "showlegend": False,
                               "marker": {"size": 8, "color": viz.ANOMALY_RING}, "text": text, "hovertemplate": "%{text}<extra></extra>"})
                traces.append({"type": "scattermap", "mode": "markers", "name": "anomaly-core", "lon": lon, "lat": lat, "showlegend": False,
                               "marker": {"size": 4.5, "color": "#141414"}, "hoverinfo": "skip"})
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


# ----------------------------------------------------------------------------- top dead zones
_SPARK: dict = {}


def sparklines(cells: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Weekly outage hours of r7 cells over the full history (DuckDB on cell_daily_r7) and a per-week 'has data' flag."""
    need = [c for c in cells if c not in _SPARK]
    n_weeks = -(-CUBE.n_days // 7)
    if need:
        con = inspector.connect()
        ids = ",".join(str(int(c)) for c in need)
        df = con.execute(f"SELECT h3_int, date, outage_minutes FROM '{(P / 'cell_daily_r7.parquet').as_posix()}' WHERE h3_int IN ({ids})").df()
        day = ((pd.to_datetime(df.date) - CUBE.origin) / pd.Timedelta(days=1)).astype(int).to_numpy()
        for c in need:
            k = df.h3_int.to_numpy() == c
            _SPARK[c] = np.bincount(day[k] // 7, df.outage_minutes.to_numpy()[k] / 60.0, n_weeks)
    week_has = np.add.reduceat(CUBE.day_has.astype(int), np.arange(0, CUBE.n_days, 7)) > 0
    return {c: (_SPARK[c], week_has) for c in cells}


def top_dead_zones(view: tuple) -> tuple[pd.DataFrame, str]:
    """The TOP_DZ_N r7 cells with the most outage time among high-confidence cells, in the current time / hour / class
    selection. Compare mode ranks period B."""
    if view[0] == "cmp":
        view, scope = ("win", view[2], view[3], view[4]), "period B"
    else:
        scope = "full history" if view[0] == "all" else "selection"
    tbl, _ = view_table(view, C.TOP_DZ_RES)
    t = tbl[tbl.grp.isin(C.TOP_DZ_CONFIDENCE)].nlargest(C.TOP_DZ_N, "outage_minutes")
    return t, scope


def dz_row(rank: int, r: pd.Series, spark: tuple[np.ndarray, np.ndarray]) -> html.Button:
    w, has = spark
    top = max(float(w.max()), 1e-9)
    bars = [html.I(className="nd" if not h else None, style={"height": f"{max(4, 100 * v / top):.0f}%"} if h else None) for v, h in zip(w, has)]
    return html.Button([
        html.Span(f"{rank}", className="rk"),
        html.Span([html.Span(geo.place_name(r.lat, r.lon), className="nm"),
                   html.Span(f"{r.event_count:,.0f} ev · {int(r.distinct_active_days)} d · mean {viz.fmt_duration(r.mean_s)}", className="sb",
                             title=f"{r.event_count:,.0f} events on {int(r.distinct_active_days)} days, mean outage {viz.fmt_duration(r.mean_s)}")], className="tx"),
        html.Span([html.Span(f"{r.outage_minutes / 60:,.0f} h", className="val"), html.Span(bars, className="spark", title="weekly outage hours, full history (hatched = no data)")],
                  className="rt"),
    ], id={"type": "dz", "h3": r.h3}, className="dz", n_clicks=0, title=f"Fly to {r.h3} and inspect it")


# ----------------------------------------------------------------------------- layout
app = Dash(__name__, title="GSM Dead-Zone Explorer · HAICK 2026")


def _graph(id_, h, **kw):
    return dcc.Graph(id=id_, style={"height": f"{h}px"}, config={"displaylogo": False, "displayModeBar": False, **kw}, figure={"data": [], "layout": {}})


def pills(id_, options, value, multi=False, cls="pills", **kw):
    """Checklist / RadioItems rendered as toggle pills (see .pills in assets/style.css); native inputs, so keyboard-usable."""
    comp = dcc.Checklist if multi else dcc.RadioItems
    return comp(id=id_, options=options, value=value, inline=True, className=cls, **kw)


def card(children, cls="", **kw):
    return html.Div(children, className=f"card {cls}".strip(), **kw)


def card_head(title, *right, sub=None):
    return html.Div([html.Div([html.H3(title), html.Div(sub, className="hint") if sub else None], className="ch-l"),
                     html.Div(list(right), className="ch-r")], className="card-head")


def section(title, children, open_=True, id_=None, **kw):
    return html.Details([html.Summary(title), html.Div(children, className="sec-body")], open=open_, className="sec",
                        **({"id": id_} if id_ else {}), **kw)


def date_range(id_, a, b):
    return dcc.DatePickerRange(id=id_, start_date=a, end_date=b, min_date_allowed=CUBE.origin.date(), max_date_allowed=CUBE.dates[-1].date(),
                               display_format="DD MMM YY", minimum_nights=0, className="dpr")


SIDEBAR = html.Aside([
    section("Compare periods", [
        html.Div([html.Span("A", className="ab a"), date_range("pa", *C.CMP_DEFAULT_A)], className="prow"),
        html.Button("A ← brushed range", id="set-a", n_clicks=0, className="btn sm"),
        html.Div([html.Span("B", className="ab b"), date_range("pb", *C.CMP_DEFAULT_B)], className="prow"),
        html.Button("B ← brushed range", id="set-b", n_clicks=0, className="btn sm"),
        html.P(["Map = change of each cell's SHARE of its period's events ", tip(CMP_TIP)], className="hint"),
    ], id_="cmpbox", style={"display": "none"}),
    section("Layers", pills("layers", [{"label": "Hexagons", "value": "hex"}, {"label": "Long segments", "value": "seg"},
                                       {"label": "Anomaly points", "value": "ano"}], ["hex"], multi=True, cls="pills col")),
    section("Metric", [pills("metric", [{"label": viz.METRICS[k][0], "value": k} for k in viz.METRICS], C.DASH_DEFAULT_METRIC, cls="pills col"),
                       html.Div(id="metric-note", className="hint")]),
    section("Segment class", pills("f-seg", [{"label": SEG_LABELS[c], "value": c} for c in SEG], list(SEG), multi=True)),
    section("Duration", pills("f-dur", [{"label": c, "value": c} for c in DUR], list(DUR), multi=True)),
    section("Data quality", [pills("f-opt", [{"label": "Hide anomalous", "value": "hide"}, {"label": "Show sparse cells", "value": "sparse"}],
                                   ["sparse"], multi=True, cls="pills col"),
                             html.P("Class filters apply to the map, KPIs, dead zones and inspector; the timelines count every class.", className="hint")]),
    section("Advanced", [
        html.Div("Resolution", className="lbl"),
        pills("res", [{"label": "Auto", "value": "auto"}] + [{"label": f"r{r} · {EDGE_KM[r]}", "value": str(r)} for r in RES], "auto"),
        html.P(f"Auto keeps hexagons about {C.DASH_MIN_HEX_PX}-37 px wide: zooming in switches to a finer H3 level instead of enlarging the same hexagons.",
               className="hint"),
        html.Div("Colour", className="lbl"),
        pills("biv", [{"label": "Bivariate: events × mean duration", "value": "biv"}], [], multi=True, cls="pills col"),
    ], open_=False),
], id="sidebar", className="sidebar", **{"aria-label": "Filters"})

RIGHT = html.Aside([
    html.Div([
        html.Div([html.H3("Top dead zones"), tip("The 10 r7 cells (~1.2 km) with the most outage time among HIGH-confidence cells "
                                                  f"(≥ {C.CONF_HIGH[0]} events on ≥ {C.CONF_HIGH[1]} days) in the current selection and filters, named by the "
                                                  "nearest town (offline list). Total outage follows traffic, so busy city cells rank high: "
                                                  "use 'Events per active day' or the inspector to separate busy from bad.")], className="ph"),
        html.Div(id="dz-scope", className="hint"),
        dcc.Loading(html.Div(id="dz-list", className="dz-list"), type="dot", color="#9a9a9a", delay_show=300),
    ], className="panel"),
    html.Div([
        html.Div([html.H3("Inspector"), html.Button("×", id="drawer-close", n_clicks=0, className="x", title="Close inspector", **{"aria-label": "Close inspector"})],
                 className="ph"),
        dcc.Loading(html.Div(id="insp-body", children=html.Div("Click a hexagon or a dead zone.", className="empty")), type="dot", color="#9a9a9a", delay_show=300),
        html.Div([
            html.Div(id="insp-table-title", className="cap"),
            dash_table.DataTable(
                id="insp-table", page_action="custom", page_current=0, page_size=C.INSPECTOR_PAGE_SIZE, page_count=1, data=[],
                columns=[{"name": n, "id": i} for i, n in zip(inspector.COLS, ["event", "start", "duration", "segment class", "duration class",
                                                                             "start→end (m)", "speed km/h", "position from", "anomaly flags"])],
                style_as_list_view=True, style_table={"overflowX": "auto", "borderRadius": "8px"},
                style_cell={"fontSize": "12px", "padding": "6px 8px", "textAlign": "left", "whiteSpace": "nowrap", "maxWidth": "200px",
                            "overflow": "hidden", "textOverflow": "ellipsis", "backgroundColor": "#1b1b1b", "color": "#d4d4d4",
                            "border": "none", "borderBottom": "1px solid #2a2a2a", "fontFamily": "inherit", "fontVariantNumeric": "tabular-nums"},
                style_header={"fontWeight": "600", "backgroundColor": "#232323", "color": "#a3a3a3", "borderBottom": "1px solid #333", "fontSize": "11px"},
                style_data_conditional=[{"if": {"filter_query": '{segment_class} = "anomalous"'}, "color": "#ff9a80"},
                                        {"if": {"row_index": "odd"}, "backgroundColor": "#1e1e1e"}]),
        ], id="insp-table-box", style={"display": "none"}),
    ], id="drawer", className="drawer", **{"aria-label": "Inspector"}),
], className="rightcol")

app.layout = html.Div([
    html.Div([
        html.Header([
            html.Button("☰", id="sb-toggle", n_clicks=0, className="icon-btn", title="Show / hide filters", **{"aria-label": "Show or hide filters"}),
            html.Div(className="logo"),
            html.Div([html.H1("GSM Dead-Zone Explorer"), html.Div("Fleet GSM signal drops · Algeria, Mar 2023 – Mar 2024 · HAICK 2026", className="sub")],
                     className="brand"),
            popover([html.Span("i", className="ic"), "Why are some areas empty?"], [*WHY_EMPTY, html.Div(id="notes")], "why", "Why are some areas empty?"),
            pills("vmode", [{"label": "Explore", "value": "explore"}, {"label": "Compare periods", "value": "compare"}], "explore", cls="pills seg"),
        ], className="top"),
        html.Div(id="kpis"),
        html.Div([
            SIDEBAR,
            html.Div([
                dcc.Graph(id="map", style={"height": "100%", "width": "100%"}, responsive=True,
                          config={"scrollZoom": True, "displaylogo": False, "displayModeBar": False}),
                html.Div(className="loadbar"),
                html.Div(id="status", className="status"),
                html.Div(id="legend"),
            ], className="mapwrap"),
            RIGHT,
        ], className="main"),
        html.Div([
            html.Div([
                html.H3("Timeline"),
                html.Span("drag to select a range · daily events, hatched = no file", className="hint"),
                *SURGE_KEY,
                html.Span(id="tl-range", className="chip"),
                html.Button("Clear range", id="clear-rng", n_clicks=0, className="btn sm"),
                html.Span(id="tl-hours", className="chip"),
                html.Button("Clear hours", id="clear-hw", n_clicks=0, className="btn sm", style={"display": "none"}),
            ], className="dock-head"),
            _graph("ov", 92),
        ], className="dock"),
    ], className="hero"),
    html.Div([
        card([card_head("Detail", html.Span(id="dt-cap", className="hint")), _graph("dt", 280),
              html.Div([html.Span(className="key-sw hatch"), "no data (no file: never zero)", html.Span(className="key-sw wk"), "Fri/Sat (weekend: fewer vehicles)"],
                       className="keys")]),
        card([
            card_head("Stationary vs mobile events",
                      pills("cc-mode", [{"label": "Share", "value": "share"}, {"label": "Counts", "value": "count"}], "share"),
                      tip("Stationary = start and end within 250 m (a vehicle that stayed in place); mobile = it moved. The share view removes fleet volume: "
                          "a change here is a change in the kind of outage, not in how many vehicles were out. Follows the time range and hours selection.")),
            _graph("cc", 240),
        ]),
        html.Div([
            card([
                card_head("Calendar", pills("cal-metric", [{"label": "Events", "value": "ev"}, {"label": "Outage min", "value": "out"},
                                                           {"label": "Min / event", "value": "mean"}, {"label": "vs typical day", "value": "typ"}], "ev")),
                _graph("cal", 218),
                html.Div([html.Span(className="key-sw grey"), "no data (no file for that day) · click a day to select it"], className="keys"),
            ]),
            card([
                card_head("Weekday × hour", pills("heat-mode", [{"label": "Events / hour", "value": "rate"}, {"label": "Share of weekday", "value": "share"}], "rate")),
                _graph("hm", 218),
                html.Div("Drag a box (or click) to select hours; shift adds.", className="keys"),
            ]),
        ], className="two"),
        html.Div("Analysis set: duplicates and repeated-coordinate hotspots excluded. Cell confidence uses distinct active days "
                 "because events of one day are mostly one vehicle. Method and numbers: REPORT.md.", className="foot"),
    ], className="below"),
    dcc.Store(id="shown"),
    dcc.Store(id="cam"),
    dcc.Store(id="insp"),
    dcc.Store(id="sel", data={"rng": None, "hw": None, "n": 0}),
], id="app", className="app")


# ----------------------------------------------------------------------------- callbacks
@app.callback(Output("app", "className"), Input("sb-toggle", "n_clicks"), prevent_initial_call=True)
def toggle_sidebar(n):
    return "app nosb" if (n or 0) % 2 else "app"


# the map must redraw at its new width once the sidebar transition (0.25 s) has finished
app.clientside_callback(
    "function(n){ setTimeout(function(){ window.dispatchEvent(new Event('resize')); }, 320); return window.dash_clientside.no_update; }",
    Output("sb-toggle", "title"), Input("sb-toggle", "n_clicks"), prevent_initial_call=True)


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
              Input("set-a", "n_clicks"), Input("set-b", "n_clicks"), State("sel", "data"), prevent_initial_call=True)
def set_period(_a, _b, sel):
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


def filtered_totals(rng, hw, ck) -> dict | None:
    """Located-event totals of the time / hour selection restricted to the class filters (None = no class filter)."""
    if ck is None:
        return None
    W = CUBE.window(rng, hw, None, _cls(ck))
    return {"total": W["total"], "dur_total": W["dur_total"], "anomalous": float(W["by_seg"][SEG.index("anomalous")])}


@app.callback(Output("kpis", "children"), Output("ov", "figure"), Output("dt", "figure"), Output("cal", "figure"), Output("hm", "figure"),
              Output("cc", "figure"), Output("cmpbox", "style"), Output("dt-cap", "children"), Output("notes", "children"),
              Output("tl-range", "children"), Output("tl-hours", "children"), Output("tl-hours", "style"), Output("clear-hw", "style"),
              Output("clear-rng", "disabled"),
              Input("sel", "data"), Input("vmode", "value"), Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"),
              Input("pb", "end_date"), Input("cal-metric", "value"), Input("heat-mode", "value"), Input("cc-mode", "value"),
              Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"))
def views(sel, vmode, a0, a1, b0, b1, metric, hmode, ccmode, f_seg, f_dur, f_opt):
    rng = tuple(sel["rng"]) if sel["rng"] else None
    hw = {tuple(x) for x in sel["hw"]} if sel["hw"] else None
    cmp_ = _cmp(vmode, a0, a1, b0, b1)
    if cmp_ and (cmp_["A"] is None or cmp_["B"] is None):
        cmp_ = None
    tok = f"{sel['n']}|{rng}|{sorted(hw) if hw else None}|{vmode}|{cmp_}"
    ov = charts.overview(CUBE, rng, hw, cmp_, "ov" + tok, height=92, surges=SURGES)
    dt, grain = charts.detail(CUBE, rng, hw, cmp_, "dt" + tok)
    cal = charts.calendar(CUBE, rng, hw, cmp_, metric, "cal" + tok + metric)
    hm = charts.heatmap(CUBE, rng, hw, cmp_, hmode, "hm" + tok + hmode)
    cc = charts.class_chart(CUBE, rng, hw, cmp_, ccmode, "cc" + tok + ccmode)
    if cmp_:
        ta, tb = CUBE.totals(cmp_["A"], hw), CUBE.totals(cmp_["B"], hw)
        k = kpis_compare(ta, tb)
        nt = notes({"events": ta["events"] + tb["events"], "unlocated": ta["unlocated"] + tb["unlocated"],
                    "data_hours": ta["data_hours"] + tb["data_hours"]}, " in periods A + B")
        rtxt = [html.Span("A", className="ab a"), describe_range(cmp_["A"]), html.Span("B", className="ab b"), describe_range(cmp_["B"])]
    else:
        t = CUBE.totals(rng, hw)
        k = kpis_explore(t, filtered_totals(rng, hw, cls_key(parse_filters(f_seg, f_dur, f_opt))), bool(rng or hw))
        nt = notes(t, " in the selection" if (rng or hw) else "")
        rtxt = describe_range(rng)
    cap = f"{describe_range(rng)} · {grain} bars" + (f" · hours {charts.hw_label(hw)}" if hw else "")
    show = {"display": "inline-flex"} if hw else {"display": "none"}
    return (k, ov, dt, cal, hm, cc, {"display": "block" if vmode == "compare" else "none"}, cap, nt, rtxt,
            ["Hours: ", charts.hw_label(hw)] if hw else "", show, show, rng is None)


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


def _metric(metric, biv) -> str:
    return "biv" if biv else (metric or C.DASH_DEFAULT_METRIC)


@app.callback(Output("map", "figure"), Output("legend", "children"), Output("status", "children"), Output("shown", "data"),
              Output("metric-note", "children"),
              Input("res", "value"), Input("map", "relayoutData"), Input("sel", "data"), Input("vmode", "value"),
              Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"), Input("pb", "end_date"),
              Input("layers", "value"), Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"),
              Input("metric", "value"), Input("biv", "value"), Input("insp", "data"), State("shown", "data"), State("cam", "data"))
def update(mode, relayout, sel, vmode, a0, a1, b0, b1, layers, f_seg, f_dur, f_opt, metric, biv, insp, shown, cam):
    zoom, bounds = viz.view_from_relayout(relayout)
    layers = layers or []
    fl = parse_filters(f_seg, f_dur, f_opt)
    m = _metric(metric, biv)
    view = view_spec(vmode, sel, a0, a1, b0, b1, cls_key(fl))
    lat = (bounds[1] + bounds[3]) / 2 if bounds is not None else C.DASH_INIT_VIEW[0]
    want = viz.auto_resolution(zoom, lat) if mode == "auto" else int(mode)
    if view[0] != "all":
        want = min(want, FILTER_MAX_RES)
    hex_on = "hex" in layers
    whole = want == min(RES)                            # r5: the whole country's hexagons are always drawn
    view_dep = "seg" in layers or "ano" in layers                    # the lines / points depend on the visible area
    focus = (insp or {}).get("target")
    camn = (cam or {}).get("n", 0)
    key = f"{want}:{mode}:{view}:{layers}:{fl}:{m}:{focus and focus.get('h3', focus.get('lon'))}:{camn}:{zoom < C.DASH_CITY_LABEL_MAX_ZOOM}" + \
          ("" if whole and not view_dep else f":{[round(b, 2) for b in bounds]}")
    mnote = "Bivariate colour is on (Advanced): the metric choice is not used." if m == "biv" else ""
    if key == shown:
        return no_update, no_update, no_update, no_update, mnote
    traces, info = layer_traces(bounds, view, fl, layers)
    plain = view[0] == "all" and whole and layers == ["hex"] and fl["sparse"] and not focus and not camn
    ck_ = (m,)
    if plain and ck_ in _FIG_CACHE:
        fig, res, n, note, sc, extra = _FIG_CACHE[ck_]
    else:
        fig, res, n, note, sc, extra = make_figure(want, None if whole else bounds, view, fl["sparse"], hex_on, traces, m, focus, cam, zoom)
        if plain:
            _FIG_CACHE[ck_] = (fig, res, n, note, sc, extra)
    what = {"all": "", "win": " · selection", "cmp": " · B vs A"}[view[0]]
    if n == 0 and hex_on and view[0] != "all":
        what += " · no events in this selection"
    status = f"r{res} · {EDGE_KM[res]} · {n:,} hexagons{what}{' · auto' if mode == 'auto' else ''}{note}" if hex_on else "Hexagons hidden"
    if view[0] == "cmp":
        status += f" · {extra['low']:,} with < {C.CMP_MIN_EVENTS} events not drawn"
    return fig, legend(res, sc, view[0], extra, info, hex_on), status, key, mnote


@app.callback(Output("dz-list", "children"), Output("dz-scope", "children"),
              Input("sel", "data"), Input("vmode", "value"), Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"),
              Input("pb", "end_date"), Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"))
def dead_zones(sel, vmode, a0, a1, b0, b1, f_seg, f_dur, f_opt):
    fl = parse_filters(f_seg, f_dur, f_opt)
    view = view_spec(vmode, sel, a0, a1, b0, b1, cls_key(fl))
    t, scope = top_dead_zones(view)
    if t.empty:
        return html.Div("No high-confidence cell in this selection.", className="empty"), f"Ranked by total outage · {scope}"
    sp = sparklines([int(x) for x in t.h3_int])
    rows = [dz_row(i + 1, r, sp[int(r.h3_int)]) for i, (_, r) in enumerate(t.iterrows())]
    return rows, f"Ranked by total outage time · r{C.TOP_DZ_RES} cells · {scope}" + (" · class filters on" if cls_key(fl) else "")


@app.callback(Output("cam", "data"), Output("map", "relayoutData"), Input({"type": "dz", "h3": ALL}, "n_clicks"), State("cam", "data"),
              prevent_initial_call=True)
def fly(_clicks, cam):
    t = ctx.triggered_id
    if not isinstance(t, dict) or not (ctx.triggered and ctx.triggered[0].get("value")):
        return no_update, no_update
    import h3.api.basic_int as h3i
    lat, lon = h3i.cell_to_latlng(int(t["h3"], 16))
    z = C.TOP_DZ_FLY_ZOOM
    cam = {"n": (cam or {}).get("n", 0) + 1, "lat": lat, "lon": lon, "zoom": z}
    return cam, {"map.center": {"lat": lat, "lon": lon}, "map.zoom": z}


# ----------------------------------------------------------------------------- inspector
def _scope_text(view: tuple, fl: dict) -> str:
    ranges, hw = _ranges(view)
    t = " + ".join(describe_range(r) for r in ranges) if view[0] == "cmp" else describe_range(ranges[0])
    cls = "all classes" if cls_key(fl) is None else f"{', '.join(fl['segs']) or 'no segment class'} · {', '.join(fl['durs']) or 'no duration class'}"
    return f"{t} · hours: {charts.hw_label(hw)} · {cls}"


def _stat(label, value, note=""):
    return html.Div([html.Div(label, className="l"), html.Div(value, className="v"), html.Div(note, className="s")], className="stat")


def _hot_box(h: pd.Series) -> html.Div:
    return html.Div([
        html.B(f"Depot / stuck-GPS coordinate ({h.lon:.5f}, {h.lat:.5f})"),
        html.P(f"This exact coordinate was logged {int(h.n_events):,} times on {int(h.n_days)} different days, and in {h.stuck_share:.1%} of them the start and end "
               f"position are identical (median outage {viz.fmt_duration(h.median_duration_s)}). A real dead zone does not give the same coordinate "
               "to the metre, with the vehicle not moving, on that many different days: this is a depot or a GPS that keeps reporting its last fix. "
               "These events are excluded from every count, colour and statistic of the hexagons and are shown as a white dot instead; do not read it as a dead zone.")],
        className="warn")


@app.callback(Output("insp-body", "children"), Output("insp", "data"), Output("insp-table-box", "style"), Output("insp-table", "page_current"),
              Output("insp-table-title", "children"), Output("drawer", "className"),
              Input("map", "clickData"), Input({"type": "dz", "h3": ALL}, "n_clicks"), Input("sel", "data"), Input("vmode", "value"),
              Input("pa", "start_date"), Input("pa", "end_date"), Input("pb", "start_date"), Input("pb", "end_date"),
              Input("f-seg", "value"), Input("f-dur", "value"), Input("f-opt", "value"), Input("drawer-close", "n_clicks"),
              State("insp", "data"), prevent_initial_call=True)
def inspect(click, _dz, sel, vmode, a0, a1, b0, b1, f_seg, f_dur, f_opt, _close, cur):
    trig = ctx.triggered_id
    skip = (no_update,) * 6
    if trig == "drawer-close":
        return no_update, None, no_update, no_update, no_update, "drawer"
    if trig == "map":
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
            return skip                                                         # a line / point / empty map was clicked
    elif isinstance(trig, dict) and trig.get("type") == "dz":
        if not (ctx.triggered and ctx.triggered[0].get("value")):
            return skip                                                         # the list was just re-rendered
        target = {"kind": "cell", "res": C.TOP_DZ_RES, "h3_int": int(trig["h3"], 16), "h3": trig["h3"]}
    elif cur and cur.get("target"):
        target = dict(cur["target"])
        if target["kind"] == "cell":                                            # int64 ids lose precision as JSON numbers
            target["h3_int"] = int(target["h3"], 16)
    else:
        return skip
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
        title = geo.place_name(lat, lon)
        sub = f"Hexagon r{res} (~{EDGE_KM[res]}) · {target['h3']} · {lat:.4f}, {lon:.4f}"
        row = DATA[res][DATA[res].h3_int == hi]
        if view[0] == "all" and not row.empty:
            conf = f"{row.confidence.iloc[0]} (full history: {int(row.event_count.iloc[0]):,} events on {int(row.distinct_active_days.iloc[0])} days)"
        else:
            dd = sum(CUBE.totals(r, hw)["days_data"] for r in ranges)
            conf = f"{confidence([n], [int(h['days'])], max(dd, 1))[0]} (in this scope: {n:,} events on {int(h['days'])} days)"
        hot_rows = inspector.hotspots_in_cell(HOT, res, hi)
        hot_box = [html.Div([html.B("This hexagon contains a depot / stuck-GPS coordinate. "), "Its events are excluded from the numbers below (and from the colour)."],
                            className="warn")] + [_hot_box(r) for _, r in hot_rows.iterrows()] if len(hot_rows) else []
        n_hot = int(row.n_hotspot_events.iloc[0]) if not row.empty else 0
        if n_hot and not len(hot_rows):
            hot_box = [html.Div(f"{n_hot:,} repeated-coordinate events (depot / stuck GPS) fall in this hexagon and are excluded from the numbers below.", className="warn")]
    else:
        title = f"Depot / stuck GPS near {geo.place_name(target['lat'], target['lon'])}"
        sub = f"Repeated coordinate {target['lon']:.5f}, {target['lat']:.5f}"
        hr = HOT[(abs(HOT.lon - target["lon"]) < 1e-6) & (abs(HOT.lat - target["lat"]) < 1e-6)]
        hot_box = [_hot_box(hr.iloc[0])] if len(hr) else []
        conf = None
    flags = [(f, int(h[f])) for f in inspector.ALL_FLAGS if h.get(f) and int(h[f]) > 0]
    flag_rows = [html.Div([html.Span(f"{c:,}", className="fc"), html.Span([html.B(f[5:]), " · ", inspector.FLAG_TEXT[f]])], className="flagrow") for f, c in flags] or \
                [html.Div("No anomaly flag fired on these events.", className="hint")]
    head = [html.H4(title, className="ih"), html.Div(sub, className="hint"), html.Div(_scope_text(view, fl), className="hint")]
    if not n:
        body = html.Div([*head, *hot_box, html.Div("No events in this scope: nothing logged here for the current time range / hours / class filters "
                                                   "(unknown, not healthy).", className="warn")])
    else:
        stats = html.Div([
            _stat("Outage", f"{h['outage_min'] / 60:,.1f} h", "sum of durations"),
            _stat("Events", f"{n:,}", "hotspot events excluded" if target["kind"] == "cell" else "at this coordinate"),
            _stat("Mean duration", viz.fmt_duration(h["mean"]), f"median {viz.fmt_duration(h['med'])} · p90 {viz.fmt_duration(h['p90'])}"),
            _stat("Active days", f"{int(h['days'])}", f"{h['first_seen']:%d %b %Y} → {h['last_seen']:%d %b %Y}"),
        ], className="stats")
        body = html.Div([
            *head, *hot_box,
            html.Div([html.B("Confidence: "), conf], className="conf2") if conf else None,
            html.Div(f"{h['n_end'] / n:.1%} positioned from their end point (start coordinate missing).", className="hint"),
            stats,
            html.H5("Duration histogram"), dcc.Graph(figure=inspector.hist_figure(S["hist"], height=170), config={"displayModeBar": False}),
            html.H5("Segment class"), dcc.Graph(figure=inspector.seg_figure(S["seg"], height=150), config={"displayModeBar": False}),
            html.H5("Anomaly flags (not exclusive)"), html.Div(flag_rows, className="flags"),
        ])
    store = {"target": target, "where": w, "params": p, "n": n}
    return body, store, {"display": "block" if n else "none"}, 0, f"Events in this scope ({n:,}), by event id", "drawer open"


@app.callback(Output("insp-table", "data"), Output("insp-table", "page_count"), Input("insp", "data"), Input("insp-table", "page_current"),
              prevent_initial_call=True)
def table_page(store, page_current):
    if not store or not store.get("n"):
        return [], 1
    rows = inspector.page(store["where"], store["params"], page_current or 0, C.INSPECTOR_PAGE_SIZE)
    return rows, max(1, -(-store["n"] // C.INSPECTOR_PAGE_SIZE))


def main():
    print(f"Dashboard ready in {time.time() - _T0:.1f}s -> http://127.0.0.1:{C.DASH_PORT}", flush=True)
    threading.Timer(1.0, _warm).start()          # after start-up: build r6-r9 outlines in the background
    app.run(debug=False, port=C.DASH_PORT)


if __name__ == "__main__":
    main()
