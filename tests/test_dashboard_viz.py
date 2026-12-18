import numpy as np
import pytest

from dashboard import viz
from src import config as C

MODES = ("normal", "protan", "deutan", "tritan")


def test_tertile_breaks_and_classes_use_log_scale():
    v = np.array([1, 10, 100, 1000, 10000, 100000, 1e6, 1e7, 1e8])
    b0, b1 = viz.tertile_breaks(v)
    assert 100 < b0 < 10_000 and 10_000 < b1 < 1e7
    c = viz.classify(v, (b0, b1))
    assert c.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_classify_boundaries_are_inclusive_on_the_upper_side():
    assert viz.classify([5, 5.0001, 10, 10.1], (5, 10)).tolist() == [0, 1, 1, 2]    # '<= b0', '(b0, b1]', '> b1'


def test_tertile_ignores_nan_zero_and_negative():
    b = viz.tertile_breaks([np.nan, 0, -3, 1, 10, 100])
    assert all(np.isfinite(b))


def test_colorscale_gives_each_class_its_colour():
    flat = [c for row in viz.PALETTE for c in row]
    scale = viz.discrete_colorscale()
    assert len(scale) == 18
    for k, colour in enumerate(flat):                     # z = k + 0.5 on a 0..9 axis lands inside class k
        pos = (k + 0.5) / 9
        got = [c for (a, c), (b, _) in zip(scale[::2], scale[1::2]) if a <= pos <= b][0]
        assert got == colour
    assert viz.bivariate_index(np.array([2]), np.array([1]))[0] == 5     # y*3 + x


def test_fmt_duration():
    assert viz.fmt_duration(47) == "47 s"
    assert viz.fmt_duration(192) == "3 min 12 s"
    assert viz.fmt_duration(3900) == "1 h 05 min"
    assert viz.fmt_duration(3 * 86400) == "3.0 days"
    assert viz.fmt_duration(float("nan")) == "n/a" and viz.fmt_duration(None) == "n/a"


def test_viewport_uses_derived_bounds_when_present():
    rl = {"map.zoom": 7.0, "map.center": {"lon": 3, "lat": 33},
          "map._derived": {"coordinates": [[-1, 35], [8, 35], [8, 31], [-1, 31]]}}
    zoom, b = viz.view_from_relayout(rl)
    assert zoom == 7.0 and b == (-1, 31, 8, 35)


def test_viewport_falls_back_to_centre_and_zoom_and_to_defaults():
    zoom, (x0, y0, x1, y1) = viz.view_from_relayout({"map.zoom": 10, "map.center": {"lon": 3.05, "lat": 36.75}})
    assert zoom == 10 and x0 < 3.05 < x1 and y0 < 36.75 < y1 and (x1 - x0) < 2
    zoom, b = viz.view_from_relayout(None)                  # nothing yet -> initial view
    assert zoom == C.DASH_INIT_VIEW[2]
    assert viz.view_from_relayout({"autosize": True})[0] == C.DASH_INIT_VIEW[2]


def test_auto_resolution_thresholds():
    # the chosen resolution is the finest whose hexagons are still >= DASH_MIN_HEX_PX wide on screen,
    # so hexagons keep a roughly constant on-screen size instead of growing as the user zooms in
    for lat in (20.0, 33.0, 36.5):
        prev = 0
        for z in [x / 4 for x in range(16, 61)]:
            r = viz.auto_resolution(z, lat)
            assert r in C.CELL_RESOLUTIONS and r >= prev
            prev = r
            if r != min(C.CELL_RESOLUTIONS):
                assert viz.hex_px(r, z, lat) >= C.DASH_MIN_HEX_PX
            finer = [q for q in C.CELL_RESOLUTIONS if q > r]
            if finer:
                assert viz.hex_px(min(finer), z, lat) < C.DASH_MIN_HEX_PX
    assert viz.auto_resolution(5, 33) == 5 and viz.auto_resolution(13, 33) == 9


def test_pad_bounds():
    x0, y0, x1, y1 = viz.pad_bounds((0, 0, 10, 10), 0.1)
    assert (x0, y0, x1, y1) == (-1, -1, 11, 11)


# ---------------------------------------------------------------- colour-vision safety of the palette
def _L(hex_color):
    return viz._lab(hex_color, "normal")[0]


def test_palette_lightness_encodes_event_count():
    for row in viz.PALETTE:                                  # dark basemap: brighter as the count class grows
        assert _L(row[1]) - _L(row[0]) > 0.08 and _L(row[2]) - _L(row[1]) > 0.08
        assert _L(row[0]) > _L(viz.MAP_BG) + 0.15             # even the lowest class stands out from the basemap


@pytest.mark.parametrize("mode", MODES)
def test_palette_neighbouring_classes_are_distinguishable_under_cvd(mode):
    nb, ends = viz.neighbour_pairs()
    for (a, b) in nb:
        assert viz.delta_e(viz.PALETTE[a[0]][a[1]], viz.PALETTE[b[0]][b[1]], mode) >= 4.5, (a, b, mode)
    for (a, b) in ends:                                      # short vs long duration, same count class
        assert viz.delta_e(viz.PALETTE[a[0]][a[1]], viz.PALETTE[b[0]][b[1]], mode) >= 9, (a, b, mode)


# ---------------------------------------------------------------- the app itself (needs processed data)
needs_data = pytest.mark.skipif(not (C.PROCESSED_DIR / "cells_r5.parquet").exists(), reason="run src.aggregate first")


@needs_data
def test_callback_returns_figure_legend_and_caps_cells():
    from dashboard import app as A
    sel = {"rng": None, "hw": None, "n": 0}
    args = ("explore", None, None, None, None, ["hex"], list(C.SEGMENT_CLASSES), list(C.DURATION_CLASSES_ALL), ["sparse"])
    tail = (C.DASH_DEFAULT_METRIC, [], None) + ((0,) if A.ANOM else ()) + ((str(A.FC_DAYS[0])[:10],) if A.FC is not None else ())
    # metric, bivariate toggle, inspector store, ML slider, forecast day
    fig, legend, status, key, _ = A.update("auto", None, sel, *args, *tail, None, None)
    assert "r5" in status and fig["data"] and key.startswith("5:")
    assert A.update("auto", None, sel, *args, *tail, key, None)[0] is A.no_update   # same view -> nothing re-sent
    ALL = ("all",)
    fig, res, n, note, *_ = A.make_figure(9, (-9, 18, 12, 38), ALL)    # whole country at r9 -> must fall back
    assert res < 9 and n <= C.DASH_MAX_CELLS and "zoom in" in note
    fig, res, n, note, *_ = A.make_figure(9, (2.9, 36.6, 3.3, 36.9), ALL)   # Algiers -> r9 is drawn
    assert res == 9 and 0 < n <= C.DASH_MAX_CELLS
    confs = [t["name"] for t in fig["data"] if t["type"] == "choroplethmap"]
    assert confs == [c for c in ("sparse", "medium", "high") if c in confs]   # sparse outlines first, solid cells on top
    assert all(t["marker"]["opacity"] == C.DASH_OPACITY[t["name"]] for t in fig["data"] if t["type"] == "choroplethmap" and t["name"] != "sparse")
