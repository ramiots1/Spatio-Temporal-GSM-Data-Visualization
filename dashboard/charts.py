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


PARTIAL_HATCH = {"shape": "/", "fgcolor": "#a3a3a3", "bgcolor": "rgba(0,0,0,0)", "size": 9, "solidity": 0.15}   # lighter than "no data"


def partial_text(cube: Cube, i: int) -> str:
    d = cube.dates[i]
    return (f"<b>partial day</b>: {cube.raw_rows[i]:,.0f} raw rows, {cube.row_ratio[i]:.0%} of a typical {d:%A} "
            f"({cube.typical_rows[i]:,.0f})<br>holiday or incomplete file · left out of baselines and comparisons")


def _bar_panel(x, y, has, weekend, dark, light, name, unit, labels, width_ms, xa="x", ya="y", partial=None, partial_tips=None):
    """Bars for the data + hatched bars for no-data slots (a different trace, so they are never read as zero) + a
    lighter hatch over partial days (a file exists but holds < PARTIAL_DAY_FRAC of a typical day)."""
    y = np.where(has, y, np.nan)
    top = float(np.nanmax(y)) if np.isfinite(y).any() else 1.0
    colors = [light if w else dark for w in weekend]
    part = np.zeros(len(x), bool) if partial is None else np.asarray(partial, bool) & np.asarray(has, bool)
    tips = partial_tips or [""] * len(x)
    data = {"type": "bar", "x": x, "y": [None if not np.isfinite(v) else float(v) for v in y], "name": name, "xaxis": xa, "yaxis": ya,
            "marker": {"color": colors}, "width": width_ms * 0.88,
            "hovertext": [(f"<b>{l}</b><br>{v:,.0f} {unit}" + (f"<br>{t}" if p else "")) if np.isfinite(v) else ""
                          for l, v, p, t in zip(labels, y, part, tips)], "hoverinfo": "text",
            "selected": {"marker": {"opacity": 1}}, "unselected": {"marker": {"opacity": 1}}, "showlegend": False}
    miss = ~np.asarray(has, bool)
    gap = {"type": "bar", "x": [x[i] for i in np.where(miss)[0]], "y": [top] * int(miss.sum()), "name": "no data", "xaxis": xa, "yaxis": ya,
           "width": width_ms, "marker": {"pattern": HATCH, "line": {"width": 0}}, "hovertext": [f"<b>{labels[i]}</b><br>no data (no file)"
           for i in np.where(miss)[0]], "hoverinfo": "text", "showlegend": False}
    out = [data, gap]
    if part.any():
        k = np.where(part)[0]
        out.append({"type": "bar", "x": [x[i] for i in k], "y": [top] * len(k), "name": "partial day", "xaxis": xa, "yaxis": ya,
                    "width": width_ms, "marker": {"color": "rgba(0,0,0,0)", "pattern": PARTIAL_HATCH, "line": {"width": 0}},
                    "hovertext": [f"<b>{labels[i]}</b><br>{tips[i]}" for i in k], "hoverinfo": "text", "showlegend": False})
    return out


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


def _partial_tips(cube: Cube, d0: int, d1: int) -> list[str]:
    return [partial_text(cube, i) if cube.partial_day[i] else "" for i in range(d0, d1)]


def overview(cube: Cube, rng, hw, cmp, uirev, height: int = 118, surges: pd.DataFrame | None = None) -> dict:
    """Full-history strip of daily events: the place to brush a range. Surge days get a marker above their bar."""
    s = cube.daily_series(hw)
    x, labels, weekend = _day_geometry(cube, 0, cube.n_days)
    traces = _bar_panel(x, s["ev"], s["has"], weekend, EV_COLOR, EV_LIGHT, "events", "events", labels, 86_400_000,
                        partial=s["partial"], partial_tips=_partial_tips(cube, 0, cube.n_days))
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


ROLL_COLOR = "#f5f5f5"                                  # 7-day mean line: near-white over the blue bars
DUR_COLOR, DUR_BAND = "#f0a35e", "rgba(240,163,94,0.22)"


def _title(text, y):
    return {"xref": "paper", "yref": "paper", "x": 0, "y": y, "yanchor": "bottom", "xanchor": "left", "showarrow": False,
            "text": text, "font": {"size": 12, "color": INK}}


def _nums(a):
    return [None if v is None or not np.isfinite(v) else float(v) for v in a]


def _line(x, y, name, color, xa, ya, width=2, hover=None, mode="lines"):
    t = {"type": "scatter", "mode": mode, "x": x, "y": _nums(y), "name": name, "xaxis": xa, "yaxis": ya,
         "line": {"color": color, "width": width}, "connectgaps": False, "showlegend": False}
    if hover is not None:
        t.update({"hovertext": hover, "hoverinfo": "text"})
    else:
        t["hoverinfo"] = "skip"
    return t


def _band(x, lo, hi, xa, ya, color=DUR_BAND):
    """p25-p75 band: one closed polygon per run of slots that have both values (fill 'toself', runs separated by None),
    so the band never bridges a gap of missing or partial days."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    bx, by = [], []
    for a, b in _runs(ok, 1):
        idx = list(range(a, b + 1))
        bx += [x[i] for i in idx] + [x[i] for i in reversed(idx)] + [None]
        by += [float(hi[i]) for i in idx] + [float(lo[i]) for i in reversed(idx)] + [None]
    return [{"type": "scatter", "mode": "lines", "x": bx, "y": by, "xaxis": xa, "yaxis": ya, "line": {"width": 0}, "fill": "toself",
             "fillcolor": color, "hoverinfo": "skip", "showlegend": False, "name": "p25-p75"}]


def detail(cube: Cube, rng, hw, cmp, uirev) -> tuple[dict, str]:
    """Two stacked panels on one time axis over the selected range (no dual axis):
    (1) events per day (bars) + a 7-day rolling mean that skips missing and partial days;
    (2) mean minutes per event (line) with the p25-p75 band of the event durations.
    Minutes per DAY are not shown: they are events/day x minutes/event, so they mostly repeat panel 1.
    Hourly bars when the range is at most TIMELINE_HOURLY_MAX_HOURS (no rolling mean then). In compare mode the two
    periods are overlaid, aligned by weekday (detail_compare)."""
    if cmp and cmp.get("A") and cmp.get("B"):
        return detail_compare(cube, cmp["A"], cmp["B"], hw, uirev), "A vs B, aligned by weekday"
    h0, h1 = cube.clip(rng)
    hourly = (h1 - h0) <= C.TIMELINE_HOURLY_MAX_HOURS
    if hourly:
        s = cube.hourly_series(h0, h1, hw)
        ts = [cube.ts(h) for h in range(h0, h1)]
        x = [_fmt(t + pd.Timedelta(minutes=30)) for t in ts]
        labels = [t.strftime("%a %d %b %Y, %H:00-%H:59") for t in ts]
        weekend = [t.weekday() in WEEKEND for t in ts]
        ev, has, width, part = s["ev"], s["has"], 3_600_000, s["partial"]
        dn, dsum = s["dur_n"], s["dur_sum"]
        tips = [partial_text(cube, h // 24) if p else "" for h, p in zip(range(h0, h1), part)]
        q, roll = s["dur_q"], None
        xr = [_fmt(cube.ts(h0)), _fmt(cube.ts(h1))]
        unit_e, grain, gap_min = "events starting this hour", "hourly", 6
    else:
        d0, d1 = h0 // 24, (h1 - 1) // 24 + 1
        s = cube.daily_series(hw)
        x, labels, weekend = _day_geometry(cube, d0, d1)
        ev, has, width, part = s["ev"][d0:d1], s["has"][d0:d1], 86_400_000, s["partial"][d0:d1]
        dn, dsum = s["dur_n"][d0:d1], s["dur_sum"][d0:d1]
        tips = _partial_tips(cube, d0, d1)
        q = cube.ddur_q[:, d0:d1] if not hw else np.full((3, d1 - d0), np.nan)   # quantiles exist for whole days only
        roll = cube.rolling_mean(s["ev"], hw=hw)[d0:d1]
        xr = [_fmt(cube.ts(d0 * 24)), _fmt(cube.ts(d1 * 24))]
        unit_e, grain, gap_min = "events", "daily", C.GAP_LABEL_MIN_DAYS
    traces = _bar_panel(x, ev, has, weekend, EV_COLOR, EV_LIGHT, "events", unit_e, labels, width, "x", "y", partial=part, partial_tips=tips)
    if roll is not None:
        traces.append(_line(x, roll, "7-day mean", ROLL_COLOR, "x", "y", 2,
                            [f"<b>{l}</b><br>{C.ROLLING_DAYS}-day mean: {v:,.0f} events/day (usable days only)" if np.isfinite(v) else ""
                             for l, v in zip(labels, roll)]))
    usable = np.asarray(has, bool) & ~np.asarray(part, bool)
    mean_min = np.where(usable & (dn > 0), dsum / np.maximum(dn, 1) / 60.0, np.nan)
    lo, mid, hi = (np.where(usable, q[i] / 60.0, np.nan) for i in range(3))
    traces += _band(x, lo, hi, "x2", "y2")
    hov = [(f"<b>{l}</b><br>mean <b>{m:.1f} min</b> per event" + (f"<br>p25-p75 {a:.1f}-{b:.1f} min · median {c:.1f} min" if np.isfinite(a) else "")
            + f"<br>{n:,.0f} events with a duration") if np.isfinite(m) else ""
           for l, m, a, b, c, n in zip(labels, mean_min, lo, hi, mid, dn)]
    line = _line(x, mean_min, "mean min / event", DUR_COLOR, "x2", "y2", 2, hov, mode="lines+markers" if hourly or len(x) <= 45 else "lines")
    line["marker"] = {"size": 4, "color": DUR_COLOR}
    traces.append(line)
    shapes, notes = _bands(cube, None, cmp)           # the detail axis IS the selection: no shading needed
    lay = _base_layout(300, uirev)
    ax = {**_axes_common(), "type": "date", "range": xr}
    if hourly:
        ax.update({"tickformat": "%a %d %b\n%H:00", "nticks": 12})
    top2 = float(np.nanmax(hi)) if np.isfinite(hi).any() else (float(np.nanmax(mean_min)) if np.isfinite(mean_min).any() else 1.0)
    t1 = f"<b>Events</b> per {'hour' if hourly else 'day'}"
    if roll is not None:
        t1 += (f"   <span style='color:{ROLL_COLOR}'>━</span> {C.ROLLING_DAYS}-day mean (missing and partial days skipped"
               + (", selected weekdays only)" if hw else ")"))
    t2 = f"<b>Mean minutes per event</b>   <span style='color:{DUR_COLOR}'>━</span> mean"
    t2 += ("   <span style='color:#b07a4a'>█</span> p25-p75 of durations" if not hw or hourly else " (p25-p75 band: whole days only)")
    lay.update({"xaxis": {**ax, "anchor": "y", "matches": "x2", "showticklabels": False}, "xaxis2": {**ax, "anchor": "y2"},
                "yaxis": {**_axes_common(), "domain": [0.56, 1], "showgrid": True, "gridcolor": GRID, "tickformat": ",.0f", "rangemode": "tozero"},
                "yaxis2": {**_axes_common(), "domain": [0, 0.42], "showgrid": True, "gridcolor": GRID, "tickformat": ",.1f",
                           "range": [0, top2 * 1.08], "ticksuffix": " min"},
                "shapes": shapes,
                "annotations": notes + _gap_notes(x, has, gap_min, "y domain") + [_title(t1, 1.0), _title(t2, 0.42)]})
    lay["margin"].update({"t": 22, "b": 36})
    return {"data": traces, "layout": lay}, grain


def _period_days(P) -> np.ndarray:
    return np.arange(P[0] // 24, (P[1] - 1) // 24 + 1)


def detail_compare(cube: Cube, A, B, hw, uirev) -> dict:
    """Compare mode: A and B (B already aligned to A by weekday) overlaid on 'day of period'. Day k of A and day k of B
    are the same weekday, so the weekend dips line up and a difference is not a weekday-mix artefact. Missing and
    partial days are gaps (left out of comparisons)."""
    s = cube.daily_series(hw)
    da, db = _period_days(A), _period_days(B)
    n = max(len(da), len(db))
    xs = list(range(n))
    traces, top = [], 0.0
    for key, days in (("A", da), ("B", db)):
        ok = cube.day_ok[days]
        ev = np.where(ok, s["ev"][days], np.nan)
        mpe = np.where(ok & (s["dur_n"][days] > 0), s["dur_sum"][days] / np.maximum(s["dur_n"][days], 1) / 60.0, np.nan)
        lab = [f"{cube.dates[d]:%a %d %b %Y}" + ("" if cube.day_has[d] else " · no data") + (" · partial day (left out)" if cube.partial_day[d] else "")
               for d in days]
        col = CMP_COLORS[key]
        for y, xa, ya, fmt in ((ev, "x", "y", "{:,.0f} events"), (mpe, "x2", "y2", "{:.2f} min per event")):
            t = _line(xs[:len(days)], y, key, col, xa, ya, 2,
                      [f"<b>{key}</b> {l}<br>" + fmt.format(v) if np.isfinite(v) else f"<b>{key}</b> {l}" for l, v in zip(lab, y)], mode="lines+markers")
            t["marker"] = {"size": 5, "color": col}
            traces.append(t)
        top = max(top, float(np.nanmax(mpe)) if np.isfinite(mpe).any() else 0.0)
    wd = [cube.dates[d].strftime("%a") for d in da]
    step = 1 if n <= 21 else 7
    tv = [i for i in xs[::step] if i < len(wd)]
    tick = {"tickvals": tv, "ticktext": [f"{wd[i]}<br>day {i + 1}" if step == 1 else f"day {i + 1} · {wd[i]}" for i in tv]}
    lay = _base_layout(300, uirev)
    ax = {**_axes_common(), "range": [-0.5, n - 0.5], **tick}
    lay.update({"dragmode": False, "hovermode": "x unified",
                "xaxis": {**ax, "anchor": "y", "matches": "x2", "showticklabels": False}, "xaxis2": {**ax, "anchor": "y2"},
                "yaxis": {**_axes_common(), "domain": [0.56, 1], "showgrid": True, "gridcolor": GRID, "tickformat": ",.0f", "rangemode": "tozero"},
                "yaxis2": {**_axes_common(), "domain": [0, 0.42], "showgrid": True, "gridcolor": GRID, "tickformat": ",.1f",
                           "range": [0, max(top, 1.0) * 1.15], "ticksuffix": " min"},
                "annotations": [
                    _title(f"<b>Events per day</b>   <span style='color:{CMP_COLORS['A']}'>━</span> A   <span style='color:{CMP_COLORS['B']}'>━</span> B"
                           "   · day k of A and day k of B are the same weekday", 1.0),
                    _title("<b>Mean minutes per event</b> (does not depend on how many vehicles drove)", 0.42)]})
    lay["margin"].update({"t": 22, "b": 40})
    return {"data": traces, "layout": lay}


# ----------------------------------------------------------------------------- calendar heatmap
CAL_METRICS = {"typ": "Events vs a typical day (same weekday, previous 6 weeks)", "ev": "Events", "out": "Outage minutes",
               "mean": "Mean outage per event (min)"}
NO_DATA_FILL = "#202020"


def _cal_values(cube: Cube, hw, metric: str):
    """(values, expected); expected is only set for 'typ' (the same-weekday median of the previous weeks)."""
    s = cube.daily_series(hw)
    ev, out, has = s["ev"], s["out"], s["has"]
    exp = None
    if metric == "ev":
        z = ev
    elif metric == "out":
        z = out
    elif metric == "mean":
        z = np.divide(out, ev, out=np.full_like(out, np.nan), where=ev > 0)
    else:
        z, exp = cube.typical_ratio(ev)
    return np.where(has, z, np.nan), exp


def _cell_hatch(shapes, w, r, color, width=1.4, dash=None):
    shapes.append({"type": "line", "xref": "x", "yref": "y", "x0": w - 0.42, "y0": r + 0.42, "x1": w + 0.42, "y1": r - 0.42,
                   "line": {"color": color, "width": width, **({"dash": dash} if dash else {})}, "layer": "above"})


def calendar(cube: Cube, rng, hw, cmp, metric: str, uirev) -> dict:
    """Days x weeks grid. Default 'vs typical day': each day's events / the median of the same weekday over the previous
    CAL_TYPICAL_WEEKS weeks (usable days only), on a diverging scale centred at x1 (teal = fewer than typical, neutral
    grey = typical, red-orange = more). Missing days: dark cell with a grey diagonal ('no data'); partial days: a light
    dotted diagonal; days without a baseline: dotted outline. A brushed range is outlined and the rest dimmed."""
    z, exp = _cal_values(cube, hw, metric)
    s = cube.daily_series(hw)
    has, part = s["has"], cube.partial_day
    typ = metric == "typ"
    row_of = (cube.dates.weekday + 1) % 7                                   # Sunday = 0
    wk0 = cube.dates[0] - pd.Timedelta(days=int(row_of[0]))
    week = ((cube.dates - wk0).days // 7).to_numpy()
    nw = int(week.max()) + 1
    grid = np.full((7, nw), np.nan)
    miss = np.full((7, nw), np.nan)
    text = [[None] * nw for _ in range(7)]
    shapes, notes = [], []
    lim = C.CAL_RATIO_CLIP_LOG2
    for i, d in enumerate(cube.dates):
        r, w = int(row_of[i]), int(week[i])
        if not has[i]:
            miss[r, w] = 1
            text[r][w] = f"<b>{d:%a %d %b %Y}</b><br>no data: no file for this day (not zero events)"
            _cell_hatch(shapes, w, r, "#6a6a6a")
            continue
        ev, out = s["ev"][i], s["out"][i]
        extra = f"<br>{out / ev:.1f} min outage per event" if ev > 0 else ""
        head = f"<b>{d:%a %d %b %Y}</b><br>{ev:,.0f} events · {out:,.0f} outage min{extra}"
        if part[i]:
            _cell_hatch(shapes, w, r, "#bdbdbd", 1.2, "dot")
            text[r][w] = f"{head}<br>{partial_text(cube, i)}"
            if not typ and np.isfinite(z[i]):
                grid[r, w] = z[i]
            continue
        if typ:
            if np.isfinite(z[i]) and z[i] > 0:
                grid[r, w] = float(np.clip(np.log2(z[i]), -lim, lim))
                text[r][w] = (f"{head}<br>typical {d:%A} (median of the previous {C.CAL_TYPICAL_WEEKS} weeks): {exp[i]:,.0f} events<br>"
                              f"vs typical: <b>x{z[i]:.2f}</b> ({z[i] - 1:+.0%})")
            elif np.isfinite(z[i]):
                grid[r, w] = -lim
                text[r][w] = f"{head}<br>no event in the selected hours (typical {exp[i]:,.0f})"
            else:
                shapes.append({"type": "rect", "xref": "x", "yref": "y", "x0": w - 0.42, "x1": w + 0.42, "y0": r - 0.42, "y1": r + 0.42,
                               "line": {"color": "#7a7a7a", "width": 1, "dash": "dot"}, "fillcolor": "rgba(0,0,0,0)", "layer": "above"})
                text[r][w] = (f"{head}<br>no baseline: fewer than {C.CAL_TYPICAL_MIN} usable same-weekday days in the previous "
                              f"{C.CAL_TYPICAL_WEEKS} weeks")
        else:
            grid[r, w] = z[i] if np.isfinite(z[i]) else 0.0
            text[r][w] = f"{head}<br>{CAL_METRICS[metric]}: <b>{z[i]:,.2f}</b>" if np.isfinite(z[i]) else f"<b>{d:%a %d %b %Y}</b><br>no events in the selected hours"
    dim = np.full((7, nw), np.nan)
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
    ok = has & ~part
    if typ:
        n = len(viz.DIVERGING)
        tv = [-1, -0.5, 0, 0.5, 1]
        heat = {"colorscale": [[k / (n - 1), c] for k, c in enumerate(viz.DIVERGING)], "zmin": -lim, "zmax": lim,
                "colorbar": {"thickness": 8, "len": 0.9, "tickfont": {"size": 10, "color": MUTED}, "outlinewidth": 0,
                             "tickvals": [t * lim for t in tv], "ticktext": [f"x{2 ** (t * lim):.2g}" if t else "x1" for t in tv]}}
    else:
        vals = z[ok & np.isfinite(z)]
        heat = {"colorscale": viz.SEQUENTIAL, "colorbar": {"thickness": 8, "len": 0.9, "tickfont": {"size": 10, "color": MUTED}, "outlinewidth": 0},
                "zmin": float(np.percentile(vals, 2)) if len(vals) else 0, "zmax": float(np.percentile(vals, 98)) if len(vals) else 1}
    traces = [
        {"type": "heatmap", "z": grid.tolist(), "hovertext": text, "hoverinfo": "text", "xgap": 2, "ygap": 2, **heat},
        {"type": "heatmap", "z": miss.tolist(), "hovertext": text, "hoverinfo": "text", "xgap": 2, "ygap": 2, "showscale": False,
         "colorscale": [[0, NO_DATA_FILL], [1, NO_DATA_FILL]], "zmin": 0, "zmax": 1},
        {"type": "heatmap", "z": dim.tolist(), "hoverinfo": "skip", "xgap": 2, "ygap": 2, "showscale": False,
         "colorscale": [[0, "rgba(27,27,27,0.7)"], [1, "rgba(27,27,27,0.7)"]], "zmin": 0, "zmax": 1},
    ]
    sel_idx = [] if rng is None else [i for i in range(cube.n_days) if rng[0] // 24 <= i < (rng[1] - 1) // 24 + 1]
    traces.append({"type": "scatter", "mode": "markers", "x": week.tolist(), "y": row_of.tolist(), "customdata": [d.strftime("%Y-%m-%d") for d in cube.dates],
                   "marker": {"size": 18, "opacity": 0}, "selected": {"marker": {"opacity": 0}}, "unselected": {"marker": {"opacity": 0}},
                   "hoverinfo": "skip", "showlegend": False, "selectedpoints": sel_idx or None})
    for a, b in _runs(~has, 7):                                             # "no data" labels on long gaps
        w_mid = float(np.mean(week[a:b + 1]))
        notes.append({"x": w_mid, "y": 3, "xref": "x", "yref": "y", "text": "<b>no data</b>", "showarrow": False,
                      "font": {"size": 12, "color": "#d4d4d4"}, "bgcolor": "rgba(23,23,23,0.85)"})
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
HEAT_MODES = {"share": "Share of the weekday's events, by hour", "dur": "Mean minutes per event"}


def heatmap(cube: Cube, rng, hw, cmp, mode: str, uirev) -> dict:
    """Weekday x hour over the selected time range (usable days only), all 24 hours.
    'share' (default): mean events in that hour / mean events of that weekday, so each row sums to 100% and the far
    smaller Friday/Saturday fleet does not hide the shape of their day. 'dur': mean minutes per event starting in that
    hour. In compare mode: the change in share of the period's events, B - A (diverging)."""
    def grid(r):
        h = cube.heat(r)
        n = h["n"]
        rate = np.divide(h["ev"], n, out=np.full((7, 24), np.nan), where=n > 0)
        dur = np.divide(h["dur_sum"], h["dur_n"] * 60.0, out=np.full((7, 24), np.nan), where=h["dur_n"] > 0)
        tot = np.nansum(h["ev"])
        rs = np.nansum(rate, axis=1, keepdims=True)
        sh_day = np.divide(rate, rs, out=np.full((7, 24), np.nan), where=rs > 0)
        sh_all = np.divide(h["ev"], tot, out=np.full((7, 24), np.nan), where=tot > 0)
        return rate, n, sh_day, sh_all, dur, h["dur_n"]
    order = SUN_FIRST
    if cmp and cmp.get("A") and cmp["A"][0] is not None and cmp.get("B") and cmp["B"][0] is not None:
        _, na, _, sa, _, _ = grid(cmp["A"])
        _, nb, _, sb, _, _ = grid(cmp["B"])
        z = (sb - sa) * 100.0
        ok = (na > 0) & (nb > 0)
        z = np.where(ok, z, np.nan)
        lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
        lim = max(lim, 1e-6)
        text = [[(f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>share of period A's events: {sa[w, h]:.2%}<br>share of period B's events: {sb[w, h]:.2%}<br>"
                  f"change: <b>{(sb[w, h] - sa[w, h]) * 100:+.2f} points</b>") if ok[w, h] else f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>no data in A or B"
                 for h in range(24)] for w in order]
        hm = {"type": "heatmap", "z": z[order].tolist(), "x": list(range(24)), "y": [WEEKDAYS[w] for w in order], "hovertext": text, "hoverinfo": "text",
              "xgap": 2, "ygap": 2, "colorscale": [[0, viz.DIVERGING[0]], [0.25, viz.DIVERGING[1]], [0.5, viz.DIVERGING[3]], [0.75, viz.DIVERGING[5]], [1, viz.DIVERGING[6]]],
              "zmin": -lim, "zmax": lim, "colorbar": {"thickness": 8, "len": 0.9, "ticksuffix": " pt", "tickfont": {"size": 10, "color": MUTED}, "outlinewidth": 0}}
        title = "Share of period's events: B − A"
    else:
        rate, n, sh_day, _, dur, dn = grid(rng)
        z = dur if mode == "dur" else sh_day
        text = [[(f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>{sh_day[w, h]:.1%} of a typical {WEEKDAYS[w]}'s events ({rate[w, h]:,.0f} events / hour)<br>"
                  f"mean {dur[w, h]:.1f} min per event ({dn[w, h]:,.0f} events)<br>average over {int(n[w, h])} days with data") if n[w, h] > 0
                 else f"<b>{WEEKDAYS[w]} {h:02d}:00</b><br>no data" for h in range(24)] for w in order]
        hm = {"type": "heatmap", "z": z[order].tolist(), "x": list(range(24)), "y": [WEEKDAYS[w] for w in order], "hovertext": text, "hoverinfo": "text",
              "xgap": 2, "ygap": 2, "colorscale": viz.SEQUENTIAL, "colorbar": {"thickness": 8, "len": 0.9, "tickfont": {"size": 10, "color": MUTED},
              "outlinewidth": 0, **({"tickformat": ".1f", "ticksuffix": " min"} if mode == "dur" else {"tickformat": ".0%"})}}
        if mode == "dur" and np.isfinite(dur).any():                       # night hours with a few long events would flatten the rest
            hm.update({"zmin": float(np.nanpercentile(dur, 2)), "zmax": float(np.nanpercentile(dur, 98))})
        title = HEAT_MODES.get(mode, HEAT_MODES["share"])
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
           "xaxis": {"tickvals": list(range(24)), "ticktext": [f"{h:02d}" for h in range(24)], "showgrid": False, "zeroline": False,
                     "fixedrange": True, "tickfont": {"size": 9, "color": MUTED}, "range": [-0.5, 23.5], "tickangle": 0,
                     "title": {"text": "hour of day (event start)", "font": {"size": 11, "color": MUTED}, "standoff": 4}},
           "yaxis": {"autorange": "reversed", "showgrid": False, "zeroline": False, "fixedrange": True, "tickfont": {"size": 11, "color": MUTED},
                     "categoryorder": "array", "categoryarray": ys},
           "annotations": [{"xref": "paper", "yref": "paper", "x": 0, "y": 1.02, "yanchor": "bottom", "xanchor": "left", "showarrow": False,
                            "text": f"<b>{title}</b>", "font": {"size": 12}}]}
    return {"data": traces, "layout": lay}


# ----------------------------------------------------------------------------- stationary vs mobile
CLASS_LABELS = {"stationary": "stationary (< 250 m)", "mobile_brief": "mobile, < 5 min", "mobile_long": "mobile, ≥ 5 min",
                "unknown": "unknown (one coordinate)", "anomalous": "anomalous"}
CC_MODES = {"week": "weekly share", "hour": "by hour of day"}
_DARK_TEXT = ("mobile_brief", "mobile_long")            # light fills: dark label text


def class_chart(cube: Cube, rng, hw, cmp, mode: str, uirev) -> dict:
    """(a) one horizontal 100% bar: the class mix of the whole selection; (b) the weekly share of each class (lines), or
    (c) its share by hour of day. Shares remove fleet volume: a change is a change in the KIND of event, not in how many
    vehicles drove. Weeks need >= CLASS_WEEK_MIN_DAYS usable days (missing and partial days skipped), else a gap.
    In compare mode the chart describes period B."""
    from dashboard.query import CLASS_SERIES
    if cmp and cmp.get("B"):
        rng = cmp["B"]
    tot = cube.class_period(rng, hw)
    T = sum(tot.values())
    traces, notes = [], []
    acc = 0.0
    for k in CLASS_SERIES:                                                     # (a) the period bar
        v = tot[k] / T if T else 0.0
        traces.append({"type": "bar", "orientation": "h", "x": [v], "y": [0], "base": [acc], "xaxis": "x", "yaxis": "y", "width": 0.8,
                       "marker": {"color": viz.SEG_COLORS[k], "line": {"color": "#1b1b1b", "width": 1}}, "name": CLASS_LABELS[k], "showlegend": False,
                       "hovertext": [f"<b>{CLASS_LABELS[k]}</b><br>{tot[k]:,.0f} events · {v:.1%} of the selection"], "hoverinfo": "text"})
        if v >= 0.06:
            notes.append({"xref": "x", "yref": "y", "x": acc + v / 2, "y": 0, "text": f"{v:.0%}", "showarrow": False,
                          "font": {"size": 11, "color": "#111111" if k in _DARK_TEXT else "#f5f5f5"}})
        acc += v
    weekly = mode != "hour"
    if weekly:
        W = cube.class_weekly(rng, hw)
        weekly = int(W["good"].sum()) >= 2                                     # a short range: switch to the hour-of-day view
    if weekly:
        tw = sum(W[k] for k in CLASS_SERIES)
        x = [_fmt(t + pd.Timedelta(days=3.5)) for t in W["start"]]
        for k in CLASS_SERIES:
            sh = np.divide(W[k], tw, out=np.full(len(tw), np.nan), where=np.isfinite(tw) & (tw > 0))
            hov = [f"<b>week of {t:%d %b %Y}</b> ({int(d)} usable days)<br>{CLASS_LABELS[k]}: {v:.1%}" if np.isfinite(v)
                   else f"<b>week of {t:%d %b %Y}</b><br>fewer than {C.CLASS_WEEK_MIN_DAYS} usable days: not shown"
                   for t, d, v in zip(W["start"], W["days"], sh)]
            t = _line(x, sh, CLASS_LABELS[k], viz.SEG_COLORS[k], "x2", "y2", 2, hov, mode="lines+markers")
            t.update({"marker": {"size": 4, "color": viz.SEG_COLORS[k]}, "showlegend": True})
            traces.append(t)
        xa2 = {**_axes_common(), "type": "date", "tickformat": "%b %Y" if len(x) > 10 else "%d %b"}
        for a, b in _runs(~W["good"], 2):
            notes.append({"xref": "x2", "yref": "y2 domain", "x": x[(a + b) // 2], "y": 0.5, "text": "<b>no data</b>", "showarrow": False,
                          "font": {"size": 11, "color": "#d4d4d4"}, "bgcolor": "rgba(23,23,23,0.85)"})
        sub = f"<b>Weekly share</b> of each class (weeks with ≥ {C.CLASS_WEEK_MIN_DAYS} usable days; missing and partial days skipped)"
    else:
        H = cube.class_by_hour(rng, hw)
        th = sum(H[k] for k in CLASS_SERIES)
        xs = list(range(24))
        for k in CLASS_SERIES:
            sh = np.divide(H[k], th, out=np.full(24, np.nan), where=th > 0)
            hov = [f"<b>{h:02d}:00-{h:02d}:59</b><br>{CLASS_LABELS[k]}: {v:.1%} ({c:,.0f} events)" if np.isfinite(v) else f"<b>{h:02d}:00</b><br>no data"
                   for h, v, c in zip(xs, sh, H[k])]
            t = _line(xs, sh, CLASS_LABELS[k], viz.SEG_COLORS[k], "x2", "y2", 2, hov, mode="lines+markers")
            t.update({"marker": {"size": 4, "color": viz.SEG_COLORS[k]}, "showlegend": True})
            traces.append(t)
        xa2 = {**_axes_common(), "range": [-0.5, 23.5], "tickvals": xs, "ticktext": [f"{h:02d}" for h in xs], "tickfont": {"size": 9, "color": MUTED}}
        sub = "<b>Share of each class by hour of day</b> (event start)" + ("" if mode == "hour" else " · range too short for weekly lines")
    lay = {"height": 300, "margin": {"l": 56, "r": 14, "t": 8, "b": 30}, "paper_bgcolor": BG, "plot_bgcolor": BG, "barmode": "overlay",
           "uirevision": uirev, "dragmode": False, "font": {"color": INK}, "hovermode": "closest",
           "hoverlabel": {"bgcolor": "#262626", "bordercolor": "#3a3a3a", "font": {"size": 12, "color": "#f0f0f0"}},
           "legend": {"orientation": "h", "y": -0.14, "x": 0, "font": {"size": 11}},
           "xaxis": {**_axes_common(), "domain": [0, 1], "anchor": "y", "range": [0, 1], "showticklabels": False},
           "yaxis": {**_axes_common(), "domain": [0.82, 0.96], "range": [-0.5, 0.5], "showticklabels": False},
           "xaxis2": {**xa2, "domain": [0, 1], "anchor": "y2"},
           "yaxis2": {**_axes_common(), "domain": [0, 0.66], "showgrid": True, "gridcolor": GRID, "tickformat": ".0%", "rangemode": "tozero"},
           "annotations": notes + [_title("<b>Selected period</b>: class mix (100%)", 0.965), _title(sub, 0.68)]}
    return {"data": traces, "layout": lay}


# ----------------------------------------------------------------------------- top dead zones over time (horizon chart)
HZ_POS = (viz.DIVERGING[4], viz.DIVERGING[6])          # more events than the cell's median: x1-x2, x2-x4 (brighter = more)
HZ_NEG = (viz.DIVERGING[2], viz.DIVERGING[0])          # fewer: x1/2-x1, x1/4-x1/2


def horizon_values(counts: np.ndarray, day_ok: np.ndarray, bands: int = C.HORIZON_BANDS) -> tuple[np.ndarray, float]:
    """(log2(events / median), median): median of the cell's daily events over the usable days of the full history
    (zero-event days count as 0); unusable days are NaN; values clipped to +/- bands."""
    c = np.asarray(counts, float)
    med = float(np.median(c[day_ok])) if day_ok.any() else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(day_ok & (med > 0), np.log2(np.maximum(c, 1e-9) / med), np.nan)
    return np.clip(v, -bands, bands), med


def horizon(cube: Cube, rows: list[dict], rng, uirev) -> dict:
    """Horizon chart, one row per cell (rows: [{h3, label, counts[n_days]}]): log2(daily events / the cell's own median),
    folded into HORIZON_BANDS bands of one log2 unit per side, all drawn upward from the row's baseline: red-orange =
    more events than usual for that cell, teal = fewer, brighter = further from usual (x2, x4). Missing days are hatched,
    partial days lightly hatched (both left out of the median). Click a row to show the cell on the map."""
    h0, h1 = cube.clip(rng)
    d0, d1 = h0 // 24, (h1 - 1) // 24 + 1
    x, labels, _ = _day_geometry(cube, d0, d1)
    nb, R, nd = C.HORIZON_BANDS, len(rows), d1 - d0
    has, part = cube.day_has[d0:d1], cube.partial_day[d0:d1]
    ys = {(s, b): [] for s in "pn" for b in range(nb)}
    base, hov, cd, gx, gb, px, pb = [], [], [], [], [], [], []
    for i, r in enumerate(rows):
        y0 = R - 1 - i                                                    # rank 1 at the top
        v, med = horizon_values(r["counts"], cube.day_ok)
        v, c = v[d0:d1], np.asarray(r["counts"], float)[d0:d1]
        for b in range(nb):
            ys[("p", b)].append(np.clip(v - b, 0, 1) * 0.9)
            ys[("n", b)].append(np.clip(-v - b, 0, 1) * 0.9)
        base += [y0] * nd
        cd += [r["h3"]] * nd
        for j in range(nd):
            if not has[j]:
                hov.append(f"<b>{r['label']}</b><br>{labels[j]}: no data (no file)")
                gx.append(x[j]), gb.append(y0)
            elif part[j]:
                hov.append(f"<b>{r['label']}</b><br>{labels[j]}: {c[j]:,.0f} events · partial day, left out")
                px.append(x[j]), pb.append(y0)
            else:
                hov.append(f"<b>{r['label']}</b><br>{labels[j]}: <b>{c[j]:,.0f}</b> events · usual (median) {med:,.0f}/day · "
                           f"<b>x{c[j] / med:.2f}</b><br>click to show this cell on the map" if med > 0 else f"<b>{r['label']}</b><br>{labels[j]}")
    traces = []
    for sign, cols in (("n", HZ_NEG), ("p", HZ_POS)):
        for b in range(nb):
            y = np.concatenate(ys[(sign, b)]) if R else np.array([])
            traces.append({"type": "bar", "x": x * R, "y": [float(t) if np.isfinite(t) and t > 0 else None for t in y], "base": base,
                           "marker": {"color": cols[b], "line": {"width": 0}}, "width": 86_400_000, "hoverinfo": "skip", "showlegend": False,
                           "name": f"{'more' if sign == 'p' else 'fewer'} than usual, band {b + 1}"})
    if gx:
        traces.append({"type": "bar", "x": gx, "y": [0.9] * len(gx), "base": gb, "width": 86_400_000, "hoverinfo": "skip", "showlegend": False,
                       "name": "no data", "marker": {"pattern": HATCH, "line": {"width": 0}}})
    if px:
        traces.append({"type": "bar", "x": px, "y": [0.9] * len(px), "base": pb, "width": 86_400_000, "hoverinfo": "skip", "showlegend": False,
                       "name": "partial day", "marker": {"color": "rgba(0,0,0,0)", "pattern": PARTIAL_HATCH, "line": {"width": 0}}})
    # one invisible full-height bar per (row, day): the hover text and the click target ("show this cell")
    traces.append({"type": "bar", "x": x * R, "y": [0.9] * (R * nd), "base": base, "width": 86_400_000, "customdata": cd,
                   "marker": {"color": "rgba(0,0,0,0)"}, "hovertext": hov, "hoverinfo": "text", "showlegend": False, "name": "row"})
    lay = _base_layout(max(120, 30 * R + 40), uirev)
    lay.update({"barmode": "overlay", "dragmode": False, "clickmode": "event", "hovermode": "closest",
                "margin": {"l": 200, "r": 14, "t": 6, "b": 26},
                "xaxis": {**_axes_common(), "type": "date", "range": [_fmt(cube.ts(d0 * 24)), _fmt(cube.ts(d1 * 24))]},
                "yaxis": {**_axes_common(), "range": [-0.06, max(R, 1)], "tickvals": [R - 1 - i + 0.45 for i in range(R)],
                          "ticktext": [r["label"] for r in rows], "tickfont": {"size": 11, "color": INK}},
                "shapes": [{"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": k, "y1": k, "line": {"color": GRID, "width": 1}}
                           for k in range(1, R)]})
    return {"data": traces, "layout": lay}
