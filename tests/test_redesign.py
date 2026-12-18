"""Map colouring, dead-zone panel, geocoding and KPI filters of the redesigned dashboard."""
import json
import math

import numpy as np
import pytest

from dashboard import geo, viz
from src import config as C

MODES = ("normal", "protan", "deutan", "tritan")
needs_data = pytest.mark.skipif(not (C.PROCESSED_DIR / "cells_r7.parquet").exists(), reason="run src.aggregate first")


def _lch(hex_color):
    L, a, b = viz._lab(hex_color, "normal")
    return L, math.hypot(a, b), (math.degrees(math.atan2(b, a)) + 360) % 360


# ---------------------------------------------------------------- palettes (colour-vision simulation, OKLab x 100)
def test_sequential_is_ordered_separable_and_visible_on_the_dark_map():
    L = [_lch(c)[0] for c in viz.SEQ7]
    assert all(b > a for a, b in zip(L, L[1:]))                                   # brighter = more
    assert L[0] > _lch(viz.MAP_BG)[0] + 0.15                                       # lowest class still stands out
    for m in MODES:
        assert min(viz.delta_e(a, b, m) for a, b in zip(viz.SEQ7, viz.SEQ7[1:])) >= 8, m


def test_hexagon_fill_has_no_blue_and_no_grey():
    for c in viz.SEQ7 + [x for row in viz.PALETTE for x in row]:
        _, chroma, hue = _lch(c)
        assert chroma >= 0.04, c                                                   # not grey ("no data")
        assert not (200 <= hue <= 265), c                                          # not blue ("healthy")


def test_bivariate_is_lightness_ordered_and_separable():
    P = viz.PALETTE
    for y in range(3):
        for x in range(2):
            assert _lch(P[y][x + 1])[0] > _lch(P[y][x])[0] and _lch(P[x + 1][y])[0] > _lch(P[x][y])[0]
    nb, _ = viz.neighbour_pairs()
    for m in MODES:
        assert min(viz.delta_e(P[a[0]][a[1]], P[b[0]][b[1]], m) for a, b in nb) >= 9, m
        assert min(viz.delta_e(P[y][x], P[x][y], m) for x, y in [(1, 0), (2, 0), (2, 1)]) >= 9, m   # purple-only vs orange-only


def test_diverging_is_teal_to_red_orange_with_a_neutral_middle():
    d = viz.DIVERGING
    assert _lch(d[3])[1] < 0.01                                                    # neutral midpoint
    assert all(170 <= _lch(c)[2] <= 215 for c in d[:3])                            # teal = share fell (better)
    assert all(20 <= _lch(c)[2] <= 50 for c in d[4:])                              # red-orange = share rose (worse)
    for m in MODES:
        assert min(viz.delta_e(a, b, m) for a, b in zip(d, d[1:])) >= 8, m


# ---------------------------------------------------------------- classing
def test_log_breaks_clip_at_the_quantile():
    v = np.concatenate([np.logspace(0, 3, 995), np.full(5, 1e9)])                # 0.5% extreme outliers
    lo, hi, edges = viz.log_breaks(v, 7, 0.99)
    assert lo == 1 and hi < 1e6 and len(edges) == 6
    k = viz.seq_class(v, edges)
    assert k.min() == 0 and k.max() == 6 and (k[-5:] == 6).all()                  # outliers land in the top class
    w = np.diff(np.log10(np.r_[lo, edges, hi]))
    assert np.allclose(w, w[0])                                                    # equal width on the log scale


def test_metric_values():
    n, m, d = np.array([10, 4]), np.array([30.0, 2.0]), np.array([5, 0])
    assert viz.metric_values("outage", n, m, d).tolist() == [0.5, 2 / 60]
    assert viz.metric_values("events", n, m, d).tolist() == [10, 4]
    assert viz.metric_values("mean", n, m, d).tolist() == [180.0, 30.0]
    assert viz.metric_values("rate", n, m, d).tolist() == [2.0, 0.0]


# ---------------------------------------------------------------- offline geocoding
def test_place_names():
    assert geo.place_name(36.470, 2.828) == "Blida"
    town, km, dr = geo.nearest(36.47, 2.95)                                        # ~11 km east of Blida
    assert town == "Blida" and 9 < km < 13 and dr == "E"
    assert geo.place_name(36.47, 2.95) == "11 km E of Blida"
    assert len(geo.major_cities()) >= 20


# ---------------------------------------------------------------- the app (needs processed data)
@pytest.fixture(scope="module")
def app():
    if not (C.PROCESSED_DIR / "cells_r7.parquet").exists():
        pytest.skip("run src.aggregate first")
    import dashboard.app as A
    return A


def test_top_dead_zones_are_confident_and_ranked(app):
    t, scope = app.top_dead_zones(("all",))
    assert scope == "full history" and len(t) == C.TOP_DZ_N
    assert set(t.grp) <= set(C.TOP_DZ_CONFIDENCE)
    assert t.outage_minutes.is_monotonic_decreasing
    r7 = app.DATA[7]
    best = r7[r7.confidence.isin(C.TOP_DZ_CONFIDENCE)].outage_minutes.max()
    assert t.outage_minutes.iloc[0] == best
    sp = app.sparklines([int(t.h3_int.iloc[0])])[int(t.h3_int.iloc[0])]
    assert np.isclose(sp[0].sum(), t.outage_minutes.iloc[0] / 60, rtol=1e-6)        # weekly sparkline sums to the cell total
    assert not sp[1].all()                                                          # Oct-Nov weeks flagged as no data
    tb, scope = app.top_dead_zones(("cmp", (0, 24 * 30), (24 * 365, 24 * 395), None, None))
    assert scope == "period B" and len(tb) and (tb.outage_minutes <= t.outage_minutes.iloc[0]).all()


def test_sparse_cells_are_outlines_and_anomalies_one_marker(app):
    fig, res, n, note, sc, extra = app.make_figure(7, (2.9, 36.6, 3.3, 36.9), ("all",))
    sp = [t for t in fig["data"] if t.get("name") == "sparse"]
    assert sp and all(c[1] == "rgba(0,0,0,0)" for c in sp[0]["colorscale"]) and "line" in sp[0]["marker"]
    assert sc["kind"] == "seq" and len(sc["edges"]) == C.DASH_N_CLASSES - 1
    fl = app.parse_filters(list(app.SEG), list(app.DUR), ["sparse"])
    tr, info = app.layer_traces((2.9, 36.6, 3.3, 36.9), ("all",), fl, ["ano"])
    colours = {t["marker"]["color"] for t in tr}
    assert colours == {viz.ANOMALY_RING, "#141414"} and not colours & set(viz.SEQ7)


def test_kpis_follow_class_filters(app):
    full = app.CUBE.window(None, None, None, None)
    parts = [app.filtered_totals(None, None, ((s,), tuple(app.DUR)))["total"] for s in app.SEG]
    assert np.isclose(sum(parts), full["total"]) and full["total"] <= app.TOTAL["events"]
    assert app.filtered_totals(None, None, None) is None


def test_int64_cell_id_survives_the_browser(app):
    t, _ = app.top_dead_zones(("all",))
    h = t.h3.iloc[0]
    lossy = json.loads(json.dumps(float(int(h, 16))))                               # what a JS number keeps
    assert int(lossy) != int(h, 16)                                                 # the bug this guards against
    tr = app._focus_trace({"kind": "cell", "res": 7, "h3": h, "h3_int": lossy})
    assert tr and tr[0]["locations"] == [h]
