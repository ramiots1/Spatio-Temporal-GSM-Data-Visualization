"""Pure helpers for the dashboard (no Dash import): bivariate classes, formatting, viewport maths, CVD check."""
from __future__ import annotations

import itertools
import math

import numpy as np

from src import config as C

# 3x3 bivariate palette, PALETTE[y][x]:  x = events (light -> dark), y = mean duration (blue -> neutral -> orange).
# Lightness carries the count axis and a blue<->orange hue axis (the pair that survives red-green colour
# blindness) carries duration. Built by search (see tests/test_dashboard_viz.py::test_palette_is_cvd_separable).
PALETTE = [
    ["#cbe1ff", "#7ca2f6", "#254bb2"],   # short mean duration
    ["#e5e0dc", "#aca39b", "#5f5349"],   # medium
    ["#ffd3b2", "#e9884d", "#962d00"],   # long
]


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


def discrete_colorscale() -> list:
    """Plotly colorscale giving class k (z in [k, k+1)) its colour, for z in [0, 9]."""
    flat = [c for row in PALETTE for c in row]
    scale = []
    for k, c in enumerate(flat):
        scale += [[k / 9, c], [(k + 1) / 9, c]]
    return scale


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


def auto_resolution(zoom: float) -> int:
    z5, z7 = C.DASH_AUTO_ZOOM
    return 5 if zoom < z5 else 7 if zoom < z7 else 9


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
# Purple <-> green (survives red-green colour blindness), 7 classes, lightness strictly rising to a light-grey middle.
# Found by search (min neighbour DeltaE x100 = 12.2 over normal/protan/deutan/tritan; the ColorBrewer PRGn steps
# had 2.3 between the pale classes) and kept >= 6 away from the light basemap. class 0 = share fell most in B.
DIVERGING = ["#762a83", "#a36eb0", "#c09acd", "#dbdbdb", "#8cc292", "#549d65", "#1b7837"]
SEQUENTIAL = [[0, "#eef3fc"], [0.5, "#7ca2f6"], [1, "#1b3a8f"]]        # one hue, light -> dark (counts, durations)


def log2_share_ratio(n_a, n_b, tot_a, tot_b, pseudo: float = C.CMP_PSEUDO_EVENTS) -> np.ndarray:
    """log2 of (share of period B's events) / (share of period A's events) per cell, pseudo-counted."""
    a = (np.asarray(n_a, dtype="float64") + pseudo) / max(float(tot_a), 1.0)
    b = (np.asarray(n_b, dtype="float64") + pseudo) / max(float(tot_b), 1.0)
    return np.log2(b / a)


def diverging_class(log2r, breaks=C.CMP_LOG2_BREAKS) -> np.ndarray:
    return np.digitize(np.asarray(log2r, dtype="float64"), breaks, right=True)


def diverging_colorscale() -> list:
    n = len(DIVERGING)
    scale = []
    for k, c in enumerate(DIVERGING):
        scale += [[k / n, c], [(k + 1) / n, c]]
    return scale


def fmt_ratio(log2r: float) -> str:
    r = 2 ** log2r
    return f"x{r:.2f}" if r >= 1 else f"x1/{1 / r:.2f}"


# ------------------------------------------------------------------ categorical colours (checked in tests with delta_e)
# Okabe-Ito based; minimum pairwise DeltaE x100 over normal/protan/deutan/tritan is 8.6 for SEG_COLORS, 9.6 for FLAG_COLORS.
SEG_COLORS = {"stationary": "#009e73", "mobile_brief": "#e69f00", "mobile_long": "#0072b2", "unknown": "#a3acb9", "anomalous": "#d55e00"}
FLAG_COLORS = {"speed_gt_max": "#d55e00", "outside_bbox": "#0072b2", "duration_mismatch": "#cc79a7", "zero_coords": "#000000",
               "end_before_start": "#56b4e9", "swapped_latlon": "#f0e442"}
LINE_RAMP = ["#9ca3af", "#6b7280", "#4b5563", "#1f2937", "#000000"]      # mobile_long lines by duration bin: neutral grey -> black
# (a neutral ramp on purpose: blue/orange already mean short/long duration on the hexagons, orange is the anomaly colour)


def segment_bin_labels() -> list[str]:
    e = C.SEGMENT_BIN_EDGES_S
    return [f"5-{e[0] // 60} min"] + [f"{e[i] // 60}-{e[i + 1] // 60} min" for i in range(len(e) - 1)] + [f"> {e[-1] // 60} min"]
