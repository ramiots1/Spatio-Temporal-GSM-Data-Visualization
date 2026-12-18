"""Plotly figures (plain dicts, no plotly validation) for the linked views: timelines, calendar heatmap, weekday x hour.

Every builder receives the shared selection (`rng`, `hw`) and returns a figure that SHOWS it: the brushed range is
shaded, the selected weekday-hour cells are outlined. Missing days are drawn as hatched / grey "no data", never as 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dashboard import viz
from dashboard.query import WEEKDAYS, Cube
from src import config as C

INK, MUTED, GRID = "#e5e5e5", "#9a9a9a", "#2a2a2a"
BG = "rgba(0,0,0,0)"                               # figures sit on the card background
EV_COLOR, EV_LIGHT = "#6ea8fe", "#34507c"          # events: bright = Sun-Thu, dim = Fri/Sat (fewer vehicles)
OUT_COLOR, OUT_LIGHT = "#f0a35e", "#7a5232"        # outage minutes
SEL_FILL, SEL_LINE = "rgba(245,184,61,0.14)", "#f5b83d"
CMP_COLORS = {"A": "#cbd5e1", "B": "#c4b5fd"}          # B lavender: not the teal / red-orange of the change scale
SURGE_COLOR = "#f472b6"                            # surge markers: pink, not the blue bars nor the amber selection
HATCH = {"shape": "/", "fgcolor": "#5e5e5e", "bgcolor": "#1c1c1c", "size": 6, "solidity": 0.4}
WEEKEND = (4, 5)                                   # Friday, Saturday (Algeria)
SUN_FIRST = [6, 0, 1, 2, 3, 4, 5]                  # heatmap / calendar row order


def _fmt(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def _runs(missing: np.ndarray, min_len: int):
    """[(start, end_inclusive)] of runs of True in `missing` that are at least min_len long."""
    out, i, n = [], 0, len(missing)
    while i < n:
        if missing[i]:
            j = i
            while j + 1 < n and missing[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def hw_label(hw) -> str:
    """'Sun-Thu 06-09 h' style description of a weekday x hour selection."""
    if not hw:
        return "all hours"
    days = sorted({w for w, _ in hw})
    hrs = sorted({h for _, h in hw})
    full = {w: sorted(h for ww, h in hw if ww == w) for w in days}
    same = all(v == hrs for v in full.values())
    def rng(vals, names=None):
        out, i = [], 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
                j += 1
            a, b = vals[i], vals[j]
            out.append(f"{a:02d}" if a == b else f"{a:02d}-{b:02d}") if names is None else out.append(names[a] if a == b else f"{names[a]}-{names[b]}")
            i = j + 1
        return ", ".join(out)
    order = [w for w in SUN_FIRST if w in days]
    d_txt = ", ".join(WEEKDAYS[w] for w in order) if len(order) <= 3 else f"{len(order)} weekdays ({', '.join(WEEKDAYS[w] for w in order)})"
    if same:
        return f"{d_txt} · {rng(hrs)} h"
    return f"{len(hw)} weekday-hour cells"


# ----------------------------------------------------------------------------- shared pieces
def _bands(cube: Cube, rng, cmp, h0=None, h1=None) -> list[dict]:
    """Shaded x-ranges on a timeline: the brushed range (explore) or periods A and B (compare)."""
    shapes, notes = [], []
    if cmp:
        for k, (a, b) in cmp.items():
            if a is None:
                continue
            shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": _fmt(cube.ts(a)), "x1": _fmt(cube.ts(b)), "y0": 0, "y1": 1,
                           "fillcolor": CMP_COLORS[k], "opacity": 0.14, "line": {"color": CMP_COLORS[k], "width": 1.5}, "layer": "below"})
            notes.append({"xref": "x", "yref": "paper", "x": _fmt(cube.ts((a + b) // 2)), "y": 0.98, "yanchor": "top",
                          "text": f"<b>{k}</b>", "showarrow": False, "font": {"color": CMP_COLORS[k], "size": 13}})
    elif rng is not None:
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": _fmt(cube.ts(rng[0])), "x1": _fmt(cube.ts(rng[1])), "y0": 0,
                       "y1": 1, "fillcolor": SEL_FILL, "line": {"color": SEL_LINE, "width": 1.2}, "layer": "below"})
    return shapes, notes


def _gap_notes(xs_mid: list[str], has: np.ndarray, min_len: int, yref: str) -> list[dict]:
    notes = []
    for a, b in _runs(~has, min_len):
        notes.append({"xref": "x", "yref": yref, "x": xs_mid[(a + b) // 2], "y": 0.5, "text": "<b>no data</b>", "showarrow": False,
                      "font": {"color": "#d4d4d4", "size": 12}, "bgcolor": "rgba(23,23,23,0.85)", "borderpad": 3})
    return notes


def _bar_panel(x, y, has, weekend, dark, light, name, unit, labels, width_ms, xa="x", ya="y"):
    """Bars for the data + hatched bars for no-data slots (a different trace, so they are never read as zero)."""
    y = np.where(has, y, np.nan)
    top = float(np.nanmax(y)) if np.isfinite(y).any() else 1.0
    colors = [light if w else dark for w in weekend]
    data = {"type": "bar", "x": x, "y": [None if not np.isfinite(v) else float(v) for v in y], "name": name, "xaxis": xa, "yaxis": ya,
            "marker": {"color": colors}, "width": width_ms * 0.88,
            "hovertext": [f"<b>{l}</b><br>{v:,.0f} {unit}" if np.isfinite(v) else "" for l, v in zip(labels, y)], "hoverinfo": "text",
            "selected": {"marker": {"opacity": 1}}, "unselected": {"marker": {"opacity": 1}}, "showlegend": False}
    miss = ~has
    gap = {"type": "bar", "x": [x[i] for i in np.where(miss)[0]], "y": [top] * int(miss.sum()), "name": "no data", "xaxis": xa, "yaxis": ya,
           "width": width_ms, "marker": {"pattern": HATCH, "line": {"width": 0}}, "hovertext": [f"<b>{labels[i]}</b><br>no data (no file)"
           for i in np.where(miss)[0]], "hoverinfo": "text", "showlegend": False}
    return [data, gap]


def _day_geometry(cube: Cube, d0: int, d1: int):
    dates = cube.dates[d0:d1]
    x = [_fmt(d + pd.Timedelta(hours=12)) for d in dates]
    labels = [d.strftime("%a %d %b %Y") for d in dates]
    weekend = [d.weekday() in WEEKEND for d in dates]
    return x, labels, weekend


def _axes_common():
    return {"showgrid": False, "zeroline": False, "fixedrange": True, "linecolor": GRID, "tickfont": {"color": MUTED, "size": 11}}


def _base_layout(height, uirev):
    return {"height": height, "margin": {"l": 56, "r": 14, "t": 10, "b": 28}, "paper_bgcolor": BG, "plot_bgcolor": BG,
            "dragmode": "select", "selectdirection": "h", "clickmode": "event+select", "showlegend": False, "bargap": 0, "barmode": "overlay",
            "uirevision": uirev, "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}}, "font": {"color": INK}}


# ----------------------------------------------------------------------------- timelines
def surge_trace(surges: pd.DataFrame, y: float) -> dict:
    """Model-estimate markers at height y (above the tallest bar) over surge days (src/ml_surges.py).
    A marker sits at noon of its day, so clicking it selects exactly that day (same path as clicking a bar)."""
    s = surges[surges.is_surge]
    # 3 lines at most: the strip is 92 px tall and Plotly drops a hover label taller than the figure
    hov = [f"<b>Surge {d:%a %d %b %Y}</b> · model estimate · click to map it<br>"
           f"outage <b>{a / 60:,.0f} h</b> vs expected {e / 60:,.0f} h (<b>{p:+.0f}%</b>) · z {z:.1f}<br>"
           f"driver: <b>{t}</b> ({ae:,.0f} vs {ee:,.0f} events · {m:.1f} vs {me:.1f} min/event)"
           for d, a, e, p, z, t, ae, ee, m, me in zip(s.date, s.actual_minutes, s.expected_minutes, s.pct_above, s.z, s.surge_type,
                                                      s.actual_events, s.expected_events, s.minutes_per_event, s.expected_minutes_per_event)]
    return {"type": "scatter", "mode": "markers", "x": [_fmt(d + pd.Timedelta(hours=12)) for d in s.date], "y": [y] * len(s),
            "xaxis": "x", "yaxis": "y", "name": "surge", "cliponaxis": False,
            "marker": {"symbol": "triangle-down", "size": 11, "color": SURGE_COLOR, "line": {"color": "#141414", "width": 1.5}},
            "selected": {"marker": {"opacity": 1}}, "unselected": {"marker": {"opacity": 1}},
            "hovertext": hov, "hoverinfo": "text", "showlegend": False}


def overview(cube: Cube, rng, hw, cmp, uirev, height: int = 118, surges: pd.DataFrame | None = None) -> dict:
    """Full-history strip of daily events: the place to brush a range. Surge days get a marker above their bar."""
    s = cube.daily_series(hw)
    x, labels, weekend = _day_geometry(cube, 0, cube.n_days)
    traces = _bar_panel(x, s["ev"], s["has"], weekend, EV_COLOR, EV_LIGHT, "events", "events", labels, 86_400_000)
    shapes, notes = _bands(cube, rng, cmp)
    lay = _base_layout(height, uirev)
    lay.update({"xaxis": {**_axes_common(), "type": "date", "range": [_fmt(cube.origin), _fmt(cube.origin + pd.Timedelta(days=cube.n_days))],
                          "tickformat": "%b %Y", "dtick": "M1", "ticklabelmode": "period"},
                "yaxis": {**_axes_common(), "showgrid": True, "gridcolor": GRID, "tickformat": ".2s", "nticks": 3, "rangemode": "tozero"},
                "shapes": shapes, "annotations": notes + _gap_notes(x, s["has"], C.GAP_LABEL_MIN_DAYS, "paper")})
    lay["margin"]["b"] = 22
    if surges is not None and surges.is_surge.any():
        top = float(np.nanmax(np.where(s["has"], s["ev"], np.nan)))
        traces.append(surge_trace(surges, top * 1.13))
        lay["yaxis"]["range"] = [0, top * 1.22]            # room for the markers above the tallest bar
    return {"data": traces, "layout": lay}


def detail(cube: Cube, rng, hw, cmp, uirev) -> tuple[dict, str]:
    """Events and outage minutes (two stacked panels, one shared time axis) over the selected range; daily bars, or
    hourly bars when the range is at most TIMELINE_HOURLY_MAX_HOURS."""
    h0, h1 = cube.clip(rng)
    hourly = (h1 - h0) <= C.TIMELINE_HOURLY_MAX_HOURS
    if hourly:
        s = cube.hourly_series(h0, h1, hw)
        ts = [cube.ts(h) for h in range(h0, h1)]
        x = [_fmt(t + pd.Timedelta(minutes=30)) for t in ts]
        labels = [t.strftime("%a %d %b %Y, %H:00-%H:59") for t in ts]
        weekend = [t.weekday() in WEEKEND for t in ts]
        ev, out, has, width = s["ev"], s["out"], s["has"], 3_600_000
        xr = [_fmt(cube.ts(h0)), _fmt(cube.ts(h1))]
        unit_e, unit_o, grain = "events starting this hour", "outage min in this hour", "hourly"
        gap_min = 6
    else:
        d0, d1 = h0 // 24, (h1 - 1) // 24 + 1
        s = cube.daily_series(hw)
        x, labels, weekend = _day_geometry(cube, d0, d1)
        ev, out, has, width = s["ev"][d0:d1], s["out"][d0:d1], s["has"][d0:d1], 86_400_000
        xr = [_fmt(cube.ts(d0 * 24)), _fmt(cube.ts(d1 * 24))]
        unit_e, unit_o, grain = "events", "outage min", "daily"
        gap_min = C.GAP_LABEL_MIN_DAYS
    traces = _bar_panel(x, ev, has, weekend, EV_COLOR, EV_LIGHT, "events", unit_e, labels, width, "x", "y")
    traces += _bar_panel(x, out, has, weekend, OUT_COLOR, OUT_LIGHT, "outage", unit_o, labels, width, "x2", "y2")
    shapes, notes = _bands(cube, None, cmp)           # the detail axis IS the selection: no shading needed
    lay = _base_layout(300, uirev)
    ax = {**_axes_common(), "type": "date", "range": xr}
    if hourly:
        ax.update({"tickformat": "%a %d %b\n%H:00", "nticks": 12})
    lay.update({"xaxis": {**ax, "anchor": "y", "matches": "x2", "showticklabels": False}, "xaxis2": {**ax, "anchor": "y2"},
                "yaxis": {**_axes_common(), "domain": [0.56, 1], "showgrid": True, "gridcolor": GRID, "tickformat": ",.0f", "rangemode": "tozero"},
                "yaxis2": {**_axes_common(), "domain": [0, 0.44], "showgrid": True, "gridcolor": GRID, "tickformat": ",.0f", "rangemode": "tozero"},
                "shapes": shapes,
                "annotations": notes + _gap_notes(x, has, gap_min, "y domain") + [
                    {"xref": "paper", "yref": "paper", "x": 0, "y": 1.0, "yanchor": "bottom", "xanchor": "left", "showarrow": False,
                     "text": f"<b>Events</b> per {'hour' if hourly else 'day'}", "font": {"size": 12, "color": INK}},
                    {"xref": "paper", "yref": "paper", "x": 0, "y": 0.44, "yanchor": "bottom", "xanchor": "left", "showarrow": False,
                     "text": f"<b>Outage minutes</b> per {'hour' if hourly else 'day'}", "font": {"size": 12, "color": INK}}]})
    lay["margin"].update({"t": 22, "b": 36})
    return {"data": traces, "layout": lay}, grain


# ----------------------------------------------------------------------------- calendar heatmap
CAL_METRICS = {"ev": "Events", "out": "Outage minutes", "mean": "Mean outage per event (min)", "typ": "Events vs a typical day (same weekday = 1)"}


def _cal_values(cube: Cube, hw, metric: str) -> np.ndarray:
    s = cube.daily_series(hw)
    ev, out, has = s["ev"], s["out"], s["has"]
    if metric == "ev":
        z = ev
    elif metric == "out":
        z = out
    elif metric == "mean":
        z = np.divide(out, ev, out=np.full_like(out, np.nan), where=ev > 0)
    else:
        wd = (cube.origin.weekday() + np.arange(cube.n_days)) % 7
        z = np.full(cube.n_days, np.nan)
        for w in range(7):
            m = (wd == w) & has
            if m.any():
                med = np.median(ev[m])
                z[m] = ev[m] / med if med > 0 else np.nan
    return np.where(has, z, np.nan)


def calendar(cube: Cube, rng, hw, cmp, metric: str, uirev) -> dict:
    """Days x weeks grid. Missing days are grey with a "no data" label; a brushed range is outlined and the rest dimmed."""
    z = _cal_values(cube, hw, metric)
    s = cube.daily_series(hw)
    has = s["has"]
    row_of = (cube.dates.weekday + 1) % 7                                   # Sunday = 0
    wk0 = cube.dates[0] - pd.Timedelta(days=int(row_of[0]))
    week = ((cube.dates - wk0).days // 7).to_numpy()
    nw = int(week.max()) + 1
    grid = np.full((7, nw), np.nan)
    miss = np.full((7, nw), np.nan)
    text = [[None] * nw for _ in range(7)]
    for i, d in enumerate(cube.dates):
        r, w = int(row_of[i]), int(week[i])
        if has[i]:
            grid[r, w] = z[i] if np.isfinite(z[i]) else 0.0
            ev, out = s["ev"][i], s["out"][i]
            extra = f"<br>{out / ev:.1f} min outage per event" if ev > 0 else ""
            text[r][w] = f"<b>{d:%a %d %b %Y}</b><br>{ev:,.0f} events · {out:,.0f} outage min{extra}<br>{CAL_METRICS[metric]}: <b>{z[i]:,.2f}</b>" if np.isfinite(z[i]) else f"<b>{d:%a %d %b %Y}</b><br>no events in the selected hours"
        else:
            miss[r, w] = 1
            text[r][w] = f"<b>{d:%a %d %b %Y}</b><br>no data: no file for this day (not zero events)"
    dim = np.full((7, nw), np.nan)
    shapes, notes = [], []
    if cmp:
        for k, (a, b) in cmp.items():
            if a is None:
                continue
            _outline(cube, shapes, week, row_of, a // 24, (b - 1) // 24 + 1, CMP_COLORS[k])
    elif rng is not None:
        a, b = rng[0] // 24, (rng[1] - 1) // 24 + 1
        for i in range(cube.n_days):
            if not (a <= i < b):
                dim[row_of[i], week[i]] = 1
        _outline(cube, shapes, week, row_of, a, b, SEL_LINE)
    zz = np.where(np.isfinite(grid), grid, np.nan)
    traces = [
        {"type": "heatmap", "z": zz.tolist(), "hovertext": text, "hoverinfo": "text", "xgap": 2, "ygap": 2, "colorscale": viz.SEQUENTIAL,
         "colorbar": {"thickness": 8, "len": 0.9, "tickfont": {"size": 10, "color": MUTED}, "outlinewidth": 0},
         "zmin": float(np.nanpercentile(z[has], 2)) if has.any() and np.isfinite(z[has]).any() else 0,
         "zmax": float(np.nanpercentile(z[has], 98)) if has.any() and np.isfinite(z[has]).any() else 1},
        {"type": "heatmap", "z": miss.tolist(), "hovertext": text, "hoverinfo": "text", "xgap": 2, "ygap": 2, "showscale": False,
         "colorscale": [[0, "#3a3a3a"], [1, "#3a3a3a"]], "zmin": 0, "zmax": 1},
        {"type": "heatmap", "z": dim.tolist(), "hoverinfo": "skip", "xgap": 2, "ygap": 2, "showscale": False,
         "colorscale": [[0, "rgba(27,27,27,0.7)"], [1, "rgba(27,27,27,0.7)"]], "zmin": 0, "zmax": 1},
    ]
    sel_idx = [] if rng is None else [i for i in range(cube.n_days) if rng[0] // 24 <= i < (rng[1] - 1) // 24 + 1]
    traces.append({"type": "scatter", "mode": "markers", "x": week.tolist(), "y": row_of.tolist(), "customdata": [d.strftime("%Y-%m-%d") for d in cube.dates],
                   "marker": {"size": 18, "opacity": 0}, "selected": {"marker": {"opacity": 0}}, "unselected": {"marker": {"opacity": 0}},
                   "hoverinfo": "skip", "showlegend": False, "selectedpoints": sel_idx or None})
    for a, b in _runs(~has, 7):                                             # "no data" labels on long gaps
        w_mid = float(np.mean(week[a:b + 1]))
        notes.append({"x": w_mid, "y": 3, "xref": "x", "yref": "y", "text": "<b>no data</b>", "showarrow": False, "font": {"size": 12, "color": "#d4d4d4"}})
    ticks, names = [], []
    for i, d in enumerate(cube.dates):
        if d.day == 1 or i == 0:
            ticks.append(int(week[i]))
            names.append(d.strftime("%b %Y") if (d.month in (1, 3) or i == 0) else d.strftime("%b"))
    lay = {"height": 218, "margin": {"l": 36, "r": 10, "t": 30, "b": 4}, "paper_bgcolor": BG, "plot_bgcolor": BG, "showlegend": False,
           "dragmode": "select", "clickmode": "event+select", "uirevision": uirev, "shapes": shapes, "annotations": notes,
           "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}}, "font": {"color": INK},
           "xaxis": {"side": "top", "tickvals": ticks, "ticktext": names, "showgrid": False, "zeroline": False, "fixedrange": True,
                     "tickfont": {"size": 11, "color": MUTED}, "range": [-0.5, nw - 0.5]},
           "yaxis": {"tickvals": list(range(7)), "ticktext": ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], "autorange": "reversed", "showgrid": False,
                     "zeroline": False, "fixedrange": True, "tickfont": {"size": 11, "color": MUTED}, "range": [6.5, -0.5]}}
    return {"data": traces, "layout": lay}


def _outline(cube: Cube, shapes: list, week, row_of, a: int, b: int, color: str) -> None:
    """One rectangle per calendar column covered by days [a, b)."""
    a, b = max(0, a), min(cube.n_days, b)
    for w in sorted(set(week[a:b].tolist())):
        idx = [i for i in range(a, b) if week[i] == w]
        r0, r1 = min(row_of[i] for i in idx), max(row_of[i] for i in idx)
        shapes.append({"type": "rect", "xref": "x", "yref": "y", "x0": w - 0.5, "x1": w + 0.5, "y0": r0 - 0.5, "y1": r1 + 0.5,
                       "line": {"color": color, "width": 2}, "fillcolor": "rgba(0,0,0,0)", "layer": "above"})


# ----------------------------------------------------------------------------- weekday x hour heatmap
HEAT_MODES = {"rate": "Events per hour", "share": "Share of the weekday's events"}


def heatmap(cube: Cube, rng, hw, cmp, mode: str, uirev) -> dict:
    """Mean events per observed hour (or the share of that weekday's events) for each weekday x hour cell, over the
    selected time range. In compare mode: the change in share of the period's events, B - A (diverging)."""
    def grid(r):
        h = cube.heat(r)
        n = h["n"]
        rate = np.divide(h["ev"], n, out=np.full((7, 24), np.nan), where=n > 0)
        outr = np.divide(h["out"], n, out=np.full((7, 24), np.nan), where=n > 0)
        tot = np.nansum(h["ev"])
        sh_day = np.divide(rate, np.nansum(rate, axis=1, keepdims=True), out=np.full((7, 24), np.nan), where=np.nansum(rate, axis=1, keepdims=True) > 0)
        sh_all = np.divide(h["ev"], tot, out=np.full((7, 24), np.nan), where=tot > 0)
        return rate, outr, n, sh_day, sh_all
    order = SUN_FIRST
    if cmp and cmp.get("A") and cmp["A"][0] is not None and cmp.get("B") and cmp["B"][0] is not None:
        ra, _, na, _, sa = grid(cmp["A"])
        rb, _, nb, _, sb = grid(cmp["B"])
        z = (sb - sa) * 100.0
        ok = (na > 0) & (nb > 0)
        z = np.where(ok, z, np.nan)
        lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
        lim = max(lim, 1e-6)
        text = [[(f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>share of period A's events: {sa[w, h]:.2%}<br>share of period B's events: {sb[w, h]:.2%}<br>"
                  f"change: <b>{(sb[w, h] - sa[w, h]) * 100:+.2f} points</b>") if ok[w, h] else f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>no data in A or B"
                 for h in range(24)] for w in order]
        zz = z[order]
        hm = {"type": "heatmap", "z": zz.tolist(), "x": list(range(24)), "y": [WEEKDAYS[w] for w in order], "hovertext": text, "hoverinfo": "text",
              "xgap": 2, "ygap": 2, "colorscale": [[0, viz.DIVERGING[0]], [0.25, viz.DIVERGING[1]], [0.5, viz.DIVERGING[3]], [0.75, viz.DIVERGING[5]], [1, viz.DIVERGING[6]]],
              "zmin": -lim, "zmax": lim, "colorbar": {"thickness": 8, "len": 0.9, "ticksuffix": " pt", "tickfont": {"size": 10, "color": MUTED}, "outlinewidth": 0}}
        title = "Share of period's events: B − A"
    else:
        rate, outr, n, sh_day, _ = grid(rng)
        z = sh_day if mode == "share" else rate
        text = [[(f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>{rate[w, h]:,.0f} events / hour · {outr[w, h]:,.1f} outage min / hour<br>"
                  f"{sh_day[w, h]:.1%} of a typical {WEEKDAYS[w]}'s events<br>average over {int(n[w, h])} days with data") if n[w, h] > 0
                 else f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>no data" for h in range(24)] for w in order]
        hm = {"type": "heatmap", "z": z[order].tolist(), "x": list(range(24)), "y": [WEEKDAYS[w] for w in order], "hovertext": text, "hoverinfo": "text",
              "xgap": 2, "ygap": 2, "colorscale": viz.SEQUENTIAL, "colorbar": {"thickness": 8, "len": 0.9, "tickfont": {"size": 10, "color": MUTED},
              "outlinewidth": 0, "tickformat": ".0%" if mode == "share" else ",.0f"}}
        title = HEAT_MODES[mode]
    ys = [WEEKDAYS[w] for w in order]
    pts = [(h, WEEKDAYS[w]) for w in order for h in range(24)]
    sel = set(hw or [])
    sel_idx = [i for i, (w, h) in enumerate((w, h) for w in order for h in range(24)) if (w, h) in sel]
    outline = [(h, WEEKDAYS[w]) for w, h in ((w, h) for w in order for h in range(24)) if (w, h) in sel]
    traces = [hm,
              {"type": "scatter", "mode": "markers", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "marker": {"size": 20, "opacity": 0},
               "selected": {"marker": {"opacity": 0}}, "unselected": {"marker": {"opacity": 0}}, "hoverinfo": "skip", "showlegend": False,
               "selectedpoints": sel_idx or None},
              {"type": "scatter", "mode": "markers", "x": [p[0] for p in outline], "y": [p[1] for p in outline], "hoverinfo": "skip", "showlegend": False,
               "marker": {"symbol": "square-open", "size": 17, "color": "#f5f5f5", "line": {"width": 2.2, "color": "#f5f5f5"}}}]
    lay = {"height": 218, "margin": {"l": 36, "r": 10, "t": 26, "b": 44}, "paper_bgcolor": BG, "plot_bgcolor": BG, "showlegend": False,
           "dragmode": "select", "clickmode": "event+select", "uirevision": uirev, "font": {"color": INK},
           "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}},
           "xaxis": {"tickvals": list(range(0, 24, 3)), "ticktext": [f"{h:02d}" for h in range(0, 24, 3)], "showgrid": False, "zeroline": False,
                     "fixedrange": True, "tickfont": {"size": 11, "color": MUTED}, "range": [-0.5, 23.5], "title": {"text": "hour of day", "font": {"size": 11, "color": MUTED}, "standoff": 4}},
           "yaxis": {"autorange": "reversed", "showgrid": False, "zeroline": False, "fixedrange": True, "tickfont": {"size": 11, "color": MUTED},
                     "categoryorder": "array", "categoryarray": ys},
           "annotations": [{"xref": "paper", "yref": "paper", "x": 0, "y": 1.02, "yanchor": "bottom", "xanchor": "left", "showarrow": False,
                            "text": f"<b>{title}</b>", "font": {"size": 12}}]}
    return {"data": traces, "layout": lay}


# ----------------------------------------------------------------------------- stationary vs mobile over time
CLASS_LABELS = {"stationary": "stationary (< 250 m)", "mobile_brief": "mobile, < 5 min", "mobile_long": "mobile, >= 5 min",
                "unknown": "unknown (one coordinate)", "anomalous": "anomalous"}
CC_MODES = {"count": "events", "share": "share of events (100%)"}


def class_chart(cube: Cube, rng, hw, cmp, mode: str, uirev) -> dict:
    """Events by segment class over the selected range (daily, or hourly for <= 72 h). Stacked counts, or 100%-stacked
    shares: the share view removes fleet volume, so a rise in 'stationary' is a change in what the events are, not in how
    many vehicles were out. No-data days are hatched."""
    from dashboard.query import CLASS_SERIES
    h0, h1 = cube.clip(rng)
    hourly = (h1 - h0) <= C.TIMELINE_HOURLY_MAX_HOURS
    if hourly:
        ser = cube.class_hourly(h0, h1, hw)
        has = cube.has[h0:h1]
        ts = [cube.ts(h) for h in range(h0, h1)]
        x = [_fmt(t + pd.Timedelta(minutes=30)) for t in ts]
        labels = [t.strftime("%a %d %b, %H:00") for t in ts]
        width, xr, gap_min = 3_600_000, [_fmt(cube.ts(h0)), _fmt(cube.ts(h1))], 6
    else:
        d0, d1 = h0 // 24, (h1 - 1) // 24 + 1
        ser = {k: v[d0:d1] for k, v in cube.class_daily(hw).items()}
        has = cube.day_has[d0:d1]
        x, labels, _ = _day_geometry(cube, d0, d1)
        width, xr, gap_min = 86_400_000, [_fmt(cube.ts(d0 * 24)), _fmt(cube.ts(d1 * 24))], C.GAP_LABEL_MIN_DAYS
    tot = sum(ser.values())
    traces = []
    for k in CLASS_SERIES:
        v = np.where(has, ser[k], np.nan)
        share = np.divide(v, tot, out=np.full_like(v, np.nan), where=tot > 0)
        traces.append({"type": "bar", "x": x, "y": [None if not np.isfinite(a) else float(a) for a in v], "name": CLASS_LABELS[k], "width": width * 0.88,
                       "marker": {"color": viz.SEG_COLORS[k]},
                       "hovertext": [f"<b>{l}</b><br>{CLASS_LABELS[k]}: {a:,.0f} events ({b:.1%})" if np.isfinite(a) and np.isfinite(b) else ""
                                     for l, a, b in zip(labels, v, share)], "hoverinfo": "text"})
    miss = np.where(~has)[0]
    top = float(np.nanmax(tot[has])) if has.any() and np.isfinite(tot[has]).any() else 1.0
    traces.append({"type": "bar", "x": [x[i] for i in miss], "y": [top] * len(miss), "name": "no data", "width": width, "showlegend": True,
                   "marker": {"pattern": HATCH, "line": {"width": 0}}, "hovertext": [f"<b>{labels[i]}</b><br>no data (no file)" for i in miss], "hoverinfo": "text"})
    lay = {"height": 260, "margin": {"l": 56, "r": 14, "t": 8, "b": 34}, "paper_bgcolor": BG, "plot_bgcolor": BG, "barmode": "stack", "bargap": 0,
           "uirevision": uirev, "dragmode": False, "font": {"color": INK}, "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}},
           "legend": {"orientation": "h", "y": -0.18, "x": 0, "font": {"size": 11}},
           "xaxis": {**_axes_common(), "type": "date", "range": xr, **({"tickformat": "%a %d %b\n%H:00", "nticks": 12} if hourly else {})},
           "yaxis": {**_axes_common(), "showgrid": True, "gridcolor": GRID, "rangemode": "tozero",
                     **({"tickformat": ".0%"} if mode == "share" else {"tickformat": ",.0f"})},
           "annotations": _gap_notes(x, has, gap_min, "paper")}
    if mode == "share":
        lay["barnorm"] = "fraction"
    return {"data": traces, "layout": lay}
