"""Layers, class filters, inspector queries, class chart (need data/processed; skipped otherwise)."""
import itertools

import numpy as np
import pytest

from dashboard import viz
from src import config as C

pytestmark = pytest.mark.skipif(not (C.PROCESSED_DIR / "anomalies.parquet").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def app():
    import dashboard.app as a
    return a


def test_class_lookup():
    from dashboard.query import DUR, SEG, class_lookup
    assert class_lookup(SEG, DUR) is None                              # nothing filtered
    t = class_lookup(("stationary",), DUR)
    assert t.sum() == len(DUR) and t[:len(DUR)].all()
    t = class_lookup(SEG, ("<1min",))
    assert t.sum() == len(SEG) and t[0] and not t[1]
    assert not class_lookup((), DUR).any()


def test_window_class_filter_partitions_events(app):
    from dashboard.query import SEG, class_lookup, DUR
    cube = app.CUBE
    full = cube.window(None, None, 7)["total"]
    parts = [cube.window(None, None, 7, class_lookup((s,), DUR))["total"] for s in SEG]
    assert sum(parts) == full
    assert parts[SEG.index("stationary")] == cube.cls["stationary"].sum()
    assert parts[SEG.index("mobile_long")] == cube.cls["mobile_long"].sum()
    dparts = [cube.window(None, None, 7, class_lookup(SEG, (d,)))["total"] for d in DUR]
    assert sum(dparts) == full


def test_layers_counts(app):
    hm = app.CUBE.hour_mask([None])
    idx, n_seg = app.LAYERS.segments(hm, np.ones(6, bool), None, 10)
    assert n_seg == 2_057_786 and len(idx) == 10
    df, n, counts = app.LAYERS.anomalies(hm, None, 50)
    assert n == sum(counts.values()) and counts["speed_gt_max"] > 38_000 and len(df) == 50
    # a time window thins the lines out; a duration filter removes them
    assert app.LAYERS.segments(app.CUBE.hour_mask([(0, 24 * 7)]), np.ones(6, bool), None, 10)[1] < n_seg
    assert app.LAYERS.segments(hm, np.zeros(6, bool), None, 10)[1] == 0


def test_layer_traces_respect_filters(app):
    fl = app.parse_filters(list(app.SEG), list(app.DUR), ["sparse"])
    tr, info = app.layer_traces((2.9, 36.6, 3.3, 36.9), ("all",), fl, ["seg", "ano"])
    assert info["seg"]["shown"] <= C.MAX_SEGMENT_LINES and info["ano"]["n"] > 0 and tr
    fl2 = app.parse_filters(list(app.SEG), list(app.DUR), ["sparse", "hide"])             # hide anomalous
    assert "anomalous" not in fl2["segs"]
    tr, info = app.layer_traces(None, ("all",), fl2, ["seg", "ano"])
    assert info["ano"] == {"hidden": True}


def test_hide_anomalous_and_sparse_in_map(app):
    fl = app.parse_filters(list(app.SEG), list(app.DUR), ["hide", "sparse"])
    ck = app.cls_key(fl)
    assert ck is not None and "anomalous" not in ck[0]
    fig, res, n, *_ = app.make_figure(5, None, app.view_spec("explore", {"rng": None, "hw": None}, None, None, None, None, ck))
    assert n > 0
    fig, res, n_nosparse, *_ = app.make_figure(5, None, ("all",), show_sparse=False)
    _, _, n_all, *_ = app.make_figure(5, None, ("all",))
    assert all(t["name"] != "sparse" for t in fig["data"] if t["type"] == "choroplethmap") and n_nosparse < n_all


def test_inspector_reconciles_with_cell_table(app):
    from dashboard import inspector as I
    row = app.DATA[7].sort_values("event_count").iloc[len(app.DATA[7]) // 2]
    tg = {"kind": "cell", "res": 7, "h3_int": int(row.h3_int)}
    w, p = I.where(tg, app.CUBE, [None], None, app.SEG, app.DUR)
    S = I.summarize(w, p)
    assert int(S["head"]["n"]) == int(row.event_count)
    assert sum(S["seg"].values()) == int(row.event_count)
    assert int(S["head"]["days"]) == int(row.distinct_active_days)
    rows = I.page(w, p, 0, 5)
    assert len(rows) == min(5, int(row.event_count)) and set(rows[0]) == set(I.COLS)
    assert rows[0]["event_id"] < I.page(w, p, 1, 5)[0]["event_id"] if row.event_count > 5 else True
    # a class filter narrows the same cell
    w2, p2 = I.where(tg, app.CUBE, [None], None, ("stationary",), app.DUR)
    assert int(I.summarize(w2, p2)["head"]["n"]) == S["seg"].get("stationary", 0)


def test_inspector_hotspot_explanation_data(app):
    from dashboard import inspector as I
    h = app.HOT.iloc[0]
    w, p = I.where({"kind": "hot", "lon": h.lon, "lat": h.lat}, app.CUBE, [None], None, app.SEG, app.DUR)
    assert int(I.summarize(w, p)["head"]["n"]) == int(h.n_events)
    import h3.api.basic_int as h3i
    assert len(I.hotspots_in_cell(app.HOT, 7, h3i.latlng_to_cell(h.lat, h.lon, 7))) >= 1
    box = app._hot_box(h)
    assert "depot" in str(box.children[1].children) or "depot" in str(box.children)


def test_class_chart(app):
    from dashboard import charts
    f = charts.class_chart(app.CUBE, None, None, None, "week", "u")
    bars = [t for t in f["data"] if t["type"] == "bar"]
    assert len(bars) == 5 and abs(sum(b["x"][0] for b in bars) - 1) < 1e-9          # (a) one 100% bar for the period
    lines = [t for t in f["data"] if t["type"] == "scatter"]
    assert len(lines) == 5 and all(t["showlegend"] for t in lines)                  # (b) weekly share per class
    assert any(v is None for v in lines[0]["y"])                                    # Oct-Nov weeks: a gap, never 0
    f = charts.class_chart(app.CUBE, None, None, None, "hour", "u")
    assert all(len(t["x"]) == 24 for t in f["data"] if t["type"] == "scatter")      # (c) by hour of day
    f = charts.class_chart(app.CUBE, (24 * 60, 24 * 61), None, None, "week", "u")  # 1 day: weekly lines impossible
    assert all(len(t["x"]) == 24 for t in f["data"] if t["type"] == "scatter")


def test_class_palette_is_one_hue_ordered():
    lab = {k: viz._lab(c, "normal") for k, c in viz.SEG_COLORS.items()}
    hue = lambda v: np.degrees(np.arctan2(v[2], v[1]))
    blues = [lab[k] for k in ("stationary", "mobile_brief", "mobile_long")]
    assert max(hue(v) for v in blues) - min(hue(v) for v in blues) < 8                  # one hue ...
    assert blues[0][0] < blues[1][0] < blues[2][0]                                       # ... ordered by lightness
    assert np.hypot(*lab["unknown"][1:]) < 0.01                                          # unknown = grey


@pytest.mark.parametrize("colors,floor", [(viz.SEG_COLORS, 8), (viz.FLAG_COLORS, 8)])
def test_categorical_colours_cvd_safe(colors, floor):
    cols = list(colors.values())
    for mode in ("normal", "protan", "deutan", "tritan"):
        assert min(viz.delta_e(a, b, mode) for a, b in itertools.combinations(cols, 2)) >= floor
