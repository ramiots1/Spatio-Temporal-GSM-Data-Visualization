"""Pure helpers for the dashboard (no Dash import): bivariate classes, formatting, viewport maths, CVD check."""
from __future__ import annotations

import itertools
import math

import numpy as np

from src import config as C

# ---- default map colour: ONE metric, sequential, perceptually uniform (matplotlib "inferno" sampled from t = 0.32 to
# 0.98: the near-black start of inferno is cut so the lowest class is still 0.20 OKLab L brighter than the dark basemap).
# 7 classes on a log scale, top class = at or above the 99th percentile. No blue (reads as "healthy") and no grey (reads
# as "no data") in the hexagon fill. Neighbouring classes are >= 8.69 DeltaE x100 apart under normal / protan / deutan /
# tritan vision (tests/test_redesign.py).
SEQ7 = ["#721a6e", "#a02a63", "#ca404a", "#ea632a", "#fa9207", "#f9c72f", "#f5f992"]
N_SEQ = len(SEQ7)

# ---- "Advanced" bivariate view, PALETTE[y][x]: x = events (dim -> purple), y = mean duration (dim -> orange). Lightness
# rises with BOTH axes (low-low = dim mauve, high-high = bright pink), so it still reads as "more = brighter".
# Searched in OKLCH: min DeltaE x100 between grid neighbours 9.5, and 9.5 between the mirror classes (purple-only vs
# orange-only), over normal / protan / deutan / tritan.
PALETTE = [
    ["#4c3549", "#5c528a", "#7c6ac3"],   # short mean duration: few -> many events
    ["#824c26", "#a2647f", "#bc82c8"],   # medium
    ["#b6611b", "#db7c76", "#fd99c5"],   # long
]
MAP_BG = "#161616"                       # approximate land colour of carto-darkmatter, for contrast checks


def tertile_breaks(values) -> tuple[float, float]:
    """Tertile cut points of log10(values) (finite, > 0 only). Returned back on the raw scale."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return 1.0, 1.0
    lo, hi = np.quantile(np.log10(v), [1 / 3, 2 / 3])
    return 10 ** lo, 10 ** hi


def classify(values, breaks) -> np.ndarray:
    """0 / 1 / 2 with '<= b0', '(b0, b1]', '> b1' semantics (matches the legend labels)."""
    return np.digitize(np.asarray(values, dtype="float64"), breaks, right=True)


def bivariate_index(xc, yc) -> np.ndarray:
    return np.asarray(yc) * 3 + np.asarray(xc)


def _steps(colors: list) -> list:
    n, scale = len(colors), []
    for k, c in enumerate(colors):
        scale += [[k / n, c], [(k + 1) / n, c]]
    return scale


def discrete_colorscale() -> list:
    """Plotly colorscale giving bivariate class k (z in [k, k+1)) its colour, for z in [0, 9]."""
    return _steps([c for row in PALETTE for c in row])


def seq_colorscale() -> list:
    """Plotly colorscale giving sequential class k (z in [k, k+1)) its colour, for z in [0, N_SEQ]."""
    return _steps(SEQ7)


# ------------------------------------------------------------------ single-metric classes (default map)
METRICS = {   # key -> (label, unit used in the legend)
    "outage": ("Total outage time", "h"),
    "events": ("Events", "events"),
    "mean": ("Mean outage duration", "s"),
    "rate": ("Events per active day", "/day"),
}


def metric_values(metric: str, event_count, outage_minutes, active_days) -> np.ndarray:
    n = np.asarray(event_count, dtype="float64")
    m = np.asarray(outage_minutes, dtype="float64")
    if metric == "outage":
        return m / 60.0                                        # hours
    if metric == "events":
        return n
    if metric == "mean":
        return np.divide(m * 60.0, n, out=np.zeros_like(n), where=n > 0)
    d = np.asarray(active_days, dtype="float64")
    return np.divide(n, d, out=np.zeros_like(n), where=d > 0)


def log_breaks(values, k: int = N_SEQ, clip_q: float = 0.99) -> tuple[float, float, np.ndarray]:
    """(lo, hi, inner edges): k classes of equal width in log10 between the minimum and the clip_q quantile of the
    positive values. Everything at or above the quantile falls in the top class, so a handful of extreme cells
    cannot compress the rest of the scale."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return 1.0, 1.0, np.ones(k - 1)
    lo, hi = float(v.min()), float(np.quantile(v, clip_q))
    if hi <= lo:
        hi = lo * 1.0001
    return lo, hi, 10 ** np.linspace(np.log10(lo), np.log10(hi), k + 1)[1:-1]


def seq_class(values, edges) -> np.ndarray:
    """0 .. len(edges) with '<= edge' semantics (top class = above the last edge)."""
    return np.digitize(np.asarray(values, dtype="float64"), edges, right=True)


def fmt_metric(metric: str, v: float) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    if metric == "mean":
        return fmt_duration(v)
    if metric == "outage":
        return f"{v:,.0f} h" if v >= 10 else f"{v:,.1f} h"
    if metric == "rate":
        return f"{v:,.1f}/day" if v < 100 else f"{v:,.0f}/day"
    return f"{v:,.0f}"


def fmt_duration(sec) -> str:
    if sec is None or not np.isfinite(sec):
        return "n/a"
    sec = float(sec)
    if sec < 60:
        return f"{sec:.0f} s"
    if sec < 3600:
        m, s = divmod(round(sec), 60)
        return f"{m} min {s:02d} s"
    if sec < 86400:
        h, m = divmod(round(sec / 60), 60)
        return f"{h} h {m:02d} min"
    return f"{sec / 86400:.1f} days"


def fmt_count(n) -> str:
    n = float(n)
    if n >= 10_000:
        return f"{n:,.0f}"
    return f"{n:,.0f}"


# ------------------------------------------------------------------ viewport
def view_from_relayout(relayout, default=C.DASH_INIT_VIEW, aspect=1.8):
    """-> (zoom, (lon_min, lat_min, lon_max, lat_max)) from a Plotly relayoutData dict (map.* keys).
    Uses the exact derived bounds when present, otherwise approximates from centre + zoom."""
    lat, lon, zoom = default
    if relayout:
        zoom = relayout.get("map.zoom", zoom)
        c = relayout.get("map.center")
        if isinstance(c, dict):
            lon, lat = c.get("lon", lon), c.get("lat", lat)
        d = relayout.get("map._derived")
        if isinstance(d, dict) and d.get("coordinates"):
            xs = [p[0] for p in d["coordinates"]]
            ys = [p[1] for p in d["coordinates"]]
            return zoom, (min(xs), min(ys), max(xs), max(ys))
    span_lon = 360.0 / 2 ** zoom * (1000 / 512)          # assumes a ~1000 px wide map
    span_lat = span_lon / aspect
    return zoom, (lon - span_lon / 2, lat - span_lat / 2, lon + span_lon / 2, lat + span_lat / 2)


def pad_bounds(b, frac=C.DASH_VIEW_PADDING):
    x0, y0, x1, y1 = b
    dx, dy = (x1 - x0) * frac, (y1 - y0) * frac
    return x0 - dx, y0 - dy, x1 + dx, y1 + dy


def hex_px(res: int, zoom: float, lat: float = 30.0) -> float:
    """On-screen width (px) of an H3 hexagon of resolution `res` at map zoom `zoom` (512 px tiles, MapLibre)."""
    m_per_px = 78271.517 * math.cos(math.radians(lat)) / 2 ** zoom
    return 2 * C.H3_EDGE_M[res] / m_per_px


def auto_resolution(zoom: float, lat: float = 30.0) -> int:
    """Finest resolution whose hexagons are still >= DASH_MIN_HEX_PX wide: hexagons keep a near-constant screen size
    (one resolution step is ~2.6x in size) instead of growing with every zoom level."""
    best = min(C.CELL_RESOLUTIONS)
    for r in sorted(C.CELL_RESOLUTIONS):
        if hex_px(r, zoom, lat) >= C.DASH_MIN_HEX_PX:
            best = r
    return best


# ------------------------------------------------------------------ colour-vision check
_M = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _lab(hex_color: str, mode: str) -> np.ndarray:
    c = np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    if mode != "normal":
        lin = np.clip(_M[mode] @ lin, 0, 1)
    return _M2 @ np.cbrt(_M1 @ lin)


def delta_e(h1: str, h2: str, mode: str = "normal") -> float:
    """OKLab distance x 100 between two colours as seen with `mode` in {normal, protan, deutan, tritan}."""
    return 100 * float(np.linalg.norm(_lab(h1, mode) - _lab(h2, mode)))


def neighbour_pairs():
    """Grid neighbours (differ by one class on one axis) and the two ends of the duration axis per column."""
    nb, ends = [], []
    for y, x in itertools.product(range(3), range(3)):
        if x < 2:
            nb.append(((y, x), (y, x + 1)))
        if y < 2:
            nb.append(((y, x), (y + 1, x)))
    for x in range(3):
        ends.append(((0, x), (2, x)))
    return nb, ends


# ------------------------------------------------------------------ diverging scale (period comparison)
# Teal (the cell's share of events FELL in B: improved) <-> red-orange (share ROSE: worse), 7 classes, neutral dark
# grey midpoint ("about the same") close to the basemap; the colour gets BRIGHTER the bigger the change. Teal vs
# red-orange separates on the blue-yellow axis, which red-green colour blindness keeps. Searched in OKLCH: min DeltaE
# x100 between neighbouring classes 8.3 and 9.2 between mirror classes, over normal / protan / deutan / tritan.
# class 0 = share fell most in B.
DIVERGING = ["#4ecfd4", "#2bb0b5", "#1e8589", "#363636", "#a3634f", "#d5836a", "#f7a085"]
SEQUENTIAL = [[k / (N_SEQ - 1), c] for k, c in enumerate(SEQ7)]   # continuous version for the calendar / heatmap

def log2_share_ratio(n_a, n_b, tot_a, tot_b, pseudo: float = C.CMP_PSEUDO_EVENTS) -> np.ndarray:
    """log2 of (share of period B's events) / (share of period A's events) per cell, pseudo-counted."""
    a = (np.asarray(n_a, dtype="float64") + pseudo) / max(float(tot_a), 1.0)
    b = (np.asarray(n_b, dtype="float64") + pseudo) / max(float(tot_b), 1.0)
    return np.log2(b / a)


def diverging_class(log2r, breaks=C.CMP_LOG2_BREAKS) -> np.ndarray:
    return np.digitize(np.asarray(log2r, dtype="float64"), breaks, right=True)


def diverging_colorscale() -> list:
    return _steps(DIVERGING)


def fmt_ratio(log2r: float) -> str:
    r = 2 ** log2r
    return f"x{r:.2f}" if r >= 1 else f"x1/{1 / r:.2f}"


# ------------------------------------------------------------------ categorical colours (checked in tests with delta_e)
# SEG_COLORS: three shades of ONE hue (OKLCH h=265, L 0.48 / 0.66 / 0.85) for the ordered movement classes
# stationary -> mobile < 5 min -> mobile >= 5 min (more movement = brighter), grey = unknown, red = anomalous. Searched
# over hue / lightness / chroma: minimum pairwise DeltaE x100 over normal/protan/deutan/tritan is 9.9.
# FLAG_COLORS: searched with speed = coral fixed: minimum 9.7. All >= 25 from the card background.
SEG_COLORS = {"stationary": "#445c90", "mobile_brief": "#7791ca", "mobile_long": "#b7cefe", "unknown": "#707070", "anomalous": "#ff6b4a"}
FLAG_COLORS = {"speed_gt_max": "#ff6b4a", "outside_bbox": "#3bb39c", "duration_mismatch": "#fb89e9", "zero_coords": "#f5f5f5",
               "end_before_start": "#877cf8", "swapped_latlon": "#69f6a9"}
LINE_RAMP = ["#5a5a5a", "#7d7d7d", "#a3a3a3", "#cfcfcf", "#ffffff"]   # mobile_long lines by duration bin: dim grey -> white
# (neutral on purpose: lines are not hexagons, and the inferno fill already uses every warm hue)
ANOMALY_RING = "#ffffff"   # anomaly points: one marker style (white ring), never a colour of the fill scale


def segment_bin_labels() -> list[str]:
    e = C.SEGMENT_BIN_EDGES_S
    return [f"5-{e[0] // 60} min"] + [f"{e[i] // 60}-{e[i + 1] // 60} min" for i in range(len(e) - 1)] + [f"> {e[-1] // 60} min"]
