"""Filter engine behind the linked views (no Dash, no Plotly): everything is numpy over precomputed tables.

Time is an integer hour index h = whole hours since the first calendar day. A *selection* is
    rng = (h0, h1)   half-open hour range, or None for the whole history
    hw  = {(weekday, hour), ...} set of weekday x hour-of-day cells (Monday = 0), or None for all hours
Hours of days WITHOUT a file are "no data": they carry has=False and are excluded from every denominator.
"""
from __future__ import annotations

import math
import threading

import numpy as np
import pandas as pd

from src import config as C

P = C.PROCESSED_DIR
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEG = C.SEGMENT_CLASSES
DUR = C.DURATION_CLASSES_ALL
CLASS_SERIES = ("stationary", "mobile_brief", "mobile_long", "unknown", "anomalous")


def class_lookup(segs, durs):
    """bool[30] over cls = segment index * 6 + duration index: True where both classes are allowed. None = no filter."""
    segs, durs = set(segs if segs is not None else SEG), set(durs if durs is not None else DUR)
    if len(segs) == len(SEG) and len(durs) == len(DUR):
        return None
    t = np.zeros(C.N_CLASS_CODES, bool)
    for i, sname in enumerate(SEG):
        for j, dname in enumerate(DUR):
            t[i * len(DUR) + j] = sname in segs and dname in durs
    return t


class Cube:
    def __init__(self):
        daily = pd.read_parquet(P / "daily.parquet", columns=["date", "has_file"])
        self.origin = pd.Timestamp(daily.date.min())
        self.n_days = len(daily)
        self.n_hours = self.n_days * 24
        self.day_has = daily.has_file.to_numpy(bool)
        th = pd.read_parquet(P / "timeline_hourly.parquet")
        idx = ((th.hour_start - self.origin) / pd.Timedelta(hours=1)).round().astype(int).to_numpy()
        n = self.n_hours
        self.has = np.zeros(n, bool)
        self.has[idx] = True
        self.ev, self.unl, self.anom, self.out = (np.zeros(n) for _ in range(4))
        self.ev[idx], self.unl[idx] = th.n_events.to_numpy(), th.n_unlocated.to_numpy()
        self.anom[idx], self.out[idx] = th.n_anomalous.to_numpy(), th.outage_minutes.to_numpy()
        self.cls = {k: np.zeros(n) for k in CLASS_SERIES}
        for k in CLASS_SERIES:
            self.cls[k][idx] = th["n_anomalous" if k == "anomalous" else f"n_{k}"].to_numpy()
        h = np.arange(n)
        self.day = h // 24
        self.hod = h % 24
        self.wd = (self.origin.weekday() + self.day) % 7
        self.hw_id = self.wd * 24 + self.hod
        self.dates = pd.date_range(self.origin, periods=self.n_days)
        self._lock = threading.Lock()
        self._ch = None

    # ------------------------------------------------------------------ helpers
    def ts(self, h: int) -> pd.Timestamp:
        return self.origin + pd.Timedelta(hours=int(h))

    def hour_of(self, ts) -> int:
        return int(math.floor((pd.Timestamp(ts) - self.origin) / pd.Timedelta(hours=1)))

    def clip(self, rng):
        if rng is None:
            return 0, self.n_hours
        a, b = max(0, int(rng[0])), min(self.n_hours, int(rng[1]))
        return (a, b) if b > a else (a, min(a + 1, self.n_hours))

    def hw_ok(self, hw) -> np.ndarray:
        if not hw:
            return np.ones(self.n_hours, bool)
        t = np.zeros(7 * 24, bool)
        for wd, hr in hw:
            t[int(wd) * 24 + int(hr)] = True
        return t[self.hw_id]

    # ------------------------------------------------------------------ series for the timelines / calendar
    def daily_series(self, hw=None) -> dict:
        ok = self.hw_ok(hw) & self.has
        f = lambda a: np.where(ok, a, 0.0).reshape(-1, 24).sum(1)
        return {"ev": f(self.ev), "out": f(self.out), "has": self.day_has}

    def hourly_series(self, h0: int, h1: int, hw=None) -> dict:
        s = slice(h0, h1)
        ok = (self.hw_ok(hw) & self.has)[s]
        return {"ev": np.where(ok, self.ev[s], 0.0), "out": np.where(ok, self.out[s], 0.0), "has": self.has[s],
                "sel": self.hw_ok(hw)[s]}

    def class_daily(self, hw=None) -> dict:
        ok = self.hw_ok(hw) & self.has
        return {k: np.where(ok, v, 0.0).reshape(-1, 24).sum(1) for k, v in self.cls.items()}

    def class_hourly(self, h0: int, h1: int, hw=None) -> dict:
        ok = (self.hw_ok(hw) & self.has)[h0:h1]
        return {k: np.where(ok, v[h0:h1], 0.0) for k, v in self.cls.items()}

    def hour_mask(self, ranges, hw=None) -> np.ndarray:
        """bool[n_hours]: hours inside ANY of the ranges (None = whole history) and inside the weekday-hour selection."""
        m = np.zeros(self.n_hours, bool)
        for r in ranges:
            a, b = self.clip(r)
            m[a:b] = True
        return m & self.hw_ok(hw) & self.has

    # ------------------------------------------------------------------ KPIs
    def totals(self, rng, hw=None) -> dict:
        h0, h1 = self.clip(rng)
        s = slice(h0, h1)
        ok = (self.hw_ok(hw) & self.has)[s]
        ev = float(self.ev[s][ok].sum())
        days_total = (h1 - 1) // 24 - h0 // 24 + 1
        days_data = int(self.day_has[h0 // 24:(h1 - 1) // 24 + 1].sum())
        return {"events": ev, "outage_h": float(self.out[s][ok].sum()) / 60.0, "unlocated": float(self.unl[s][ok].sum()),
                "anomalous": float(self.anom[s][ok].sum()), "days_data": days_data, "days_total": days_total,
                "data_hours": int(ok.sum())}

    # ------------------------------------------------------------------ weekday x hour grid (time range only)
    def heat(self, rng) -> dict:
        h0, h1 = self.clip(rng)
        s = slice(h0, h1)
        has = self.has[s]
        i = self.hw_id[s][has]
        mk = lambda a: np.bincount(i, a[s][has], 168).reshape(7, 24) if has.any() else np.zeros((7, 24))
        return {"ev": mk(self.ev), "out": mk(self.out), "n": np.bincount(i, minlength=168).reshape(7, 24).astype(float)}

    # ------------------------------------------------------------------ map: per-cell aggregates inside a selection
    def attach(self, cells: dict[int, pd.DataFrame]) -> None:
        self._cells = cells

    def _load_ch(self):
        with self._lock:
            if self._ch is None:
                import h3.api.basic_int as h3i
                t = pd.read_parquet(P / "cell_hour_r7.parquet")
                r7 = self._cells[7]
                row7 = pd.Index(r7.h3_int).get_indexer(t.h3_int.to_numpy())
                parent = {}
                for pr in (5, 6):                                  # coarser resolutions = parents of the r7 cells
                    par = np.array([h3i.cell_to_parent(int(c), pr) for c in r7.h3_int], dtype=np.int64)
                    parent[pr] = pd.Index(self._cells[pr].h3_int).get_indexer(par)
                self._ch = (t.hour_idx.to_numpy(), row7.astype(np.int32), t.n_events.to_numpy(), t.dur_s.to_numpy(), parent,
                            t.cls.to_numpy())
        return self._ch

    def window(self, rng, hw, res: int, cls_ok=None) -> dict:
        """Per-cell event count, summed duration and distinct active days inside the selection, aligned with the rows of
        cells[res] (res 5, 6 or 7), plus the selection's total located events (cells not drawn included)."""
        hour, row7, n, dur, parent, cls = self._load_ch()
        h0, h1 = self.clip(rng)
        a, b = np.searchsorted(hour, [h0, h1])
        hr, cell, n, dur = hour[a:b], row7[a:b], n[a:b], dur[a:b]
        k = None
        if hw:
            k = self.hw_ok(hw)[hr]
        if cls_ok is not None:
            kc = cls_ok[cls[a:b]]
            k = kc if k is None else k & kc
        cl = cls[a:b]
        if k is not None:
            hr, cell, n, dur, cl = hr[k], cell[k], n[k], dur[k], cl[k]
        total = float(n.sum())
        dur_total = float(dur.sum())
        by_seg = np.bincount(cl // len(DUR), n, len(SEG))              # located events per segment class
        if res is None:                                                 # totals only (KPIs)
            return {"total": total, "dur_total": dur_total, "by_seg": by_seg}
        if res != 7:
            cell = np.where(cell >= 0, parent[res][np.maximum(cell, 0)], -1)
        k = cell >= 0
        hr, cell, n, dur = hr[k], cell[k], n[k], dur[k]
        nc = len(self._cells[res])
        d0 = h0 // 24
        nd = (h1 - 1) // 24 - d0 + 1
        seen = np.zeros((nc, nd), bool)
        seen[cell, self.day[hr] - d0] = True
        ok = self.hw_ok(hw)[h0:h1] & self.has[h0:h1]
        data_days = len(np.unique(self.day[h0:h1][ok])) if ok.any() else 0
        return {"n": np.bincount(cell, n, nc), "dur_s": np.bincount(cell, dur, nc), "days": seen.sum(1),
                "total": total, "dur_total": dur_total, "by_seg": by_seg, "data_days": data_days}


def confidence(n, days, data_days: int) -> np.ndarray:
    """high / medium / sparse inside a selection: config thresholds, with the day threshold capped by what the
    selection can offer (a 3-day window can never show 10 distinct days)."""
    (hn, hd), (mn, md) = C.CONF_HIGH, C.CONF_MEDIUM
    fh, fm = C.WINDOW_CONF_DAYS_FRAC
    hd = min(hd, max(1, math.ceil(fh * data_days)))
    md = min(md, max(1, math.ceil(fm * data_days)))
    n, days = np.asarray(n), np.asarray(days)
    return np.where((n >= hn) & (days >= hd), "high", np.where((n >= mn) & (days >= md), "medium", "sparse"))


# ----------------------------------------------------------------------------- map layers: mobile_long lines, anomaly points
class Layers:
    """Segment lines and anomaly points for the map. Both tables are loaded once (lazily), shuffled with a fixed seed so
    that "the first N inside the view" is a fixed random sample (stable while panning), and filtered with numpy."""

    def __init__(self, cube: Cube):
        self.cube = cube
        self._lock = threading.Lock()
        self._seg = self._ano = self._ml = None

    def _hour_idx(self, ts: pd.Series) -> np.ndarray:
        return ((ts - self.cube.origin) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64) if len(ts) else np.zeros(0, np.int64)

    def seg(self):
        with self._lock:
            if self._seg is None:
                d = pd.read_parquet(P / "segments.parquet", columns=["start_dt", "duration_s", "start_lon", "start_lat", "end_lon", "end_lat"])
                d = d.sample(frac=1.0, random_state=7).reset_index(drop=True)
                self._seg = {"h": np.floor(self._hour_idx(d.start_dt)).astype(np.int32), "dur": d.duration_s.to_numpy(np.int64),
                             "lon0": d.start_lon.to_numpy(np.float32), "lat0": d.start_lat.to_numpy(np.float32),
                             "lon1": d.end_lon.to_numpy(np.float32), "lat1": d.end_lat.to_numpy(np.float32)}
                self._seg["dclass"] = np.searchsorted(C.DURATION_CLASS_EDGES_S, self._seg["dur"], side="right").astype(np.int8)
                self._seg["bin"] = np.searchsorted(C.SEGMENT_BIN_EDGES_S, self._seg["dur"], side="right").astype(np.int8)
            return self._seg

    def ano(self):
        with self._lock:
            if self._ano is None:
                d = pd.read_parquet(P / "anomalies.parquet", columns=["hour_idx", "lon", "lat", "flag", "duration_s", "implied_speed_kmh"])
                d = d.sample(frac=1.0, random_state=7).reset_index(drop=True)
                self._ano = d
            return self._ano

    def ml(self):
        """Top-scored located events (src/ml_anomaly.py, model estimate); empty table if the file does not exist."""
        with self._lock:
            if self._ml is None:
                f = P / "anomaly_points.parquet"
                cols = ["hour_idx", "lon", "lat", "anomaly_score", "anomaly_pct", "reason", "reason_z", "rule_flag", "duration_s",
                        "displacement_m", "implied_speed_kmh", "start_dt"]
                d = pd.read_parquet(f, columns=cols) if f.exists() else pd.DataFrame(columns=cols)
                self._ml = d.sample(frac=1.0, random_state=7).reset_index(drop=True)
            return self._ml

    def ml_points(self, hmask, bounds, min_score: float, cap: int):
        """-> (rows to draw, number matching in view) of scored events with anomaly_score >= min_score."""
        M = self.ml()
        if not len(M):
            return M, 0
        m = hmask[M.hour_idx.to_numpy()] & self._in_view(M.lon.to_numpy(), M.lat.to_numpy(), bounds) & (M.anomaly_score.to_numpy() >= min_score)
        idx = np.flatnonzero(m)
        return M.iloc[idx[:cap]], len(idx)

    @staticmethod
    def _in_view(lon, lat, bounds):
        if bounds is None:
            return np.ones(len(lon), bool)
        x0, y0, x1, y1 = bounds
        return (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)

    def segments(self, hmask, dur_ok, bounds, cap: int):
        """-> (indices of the lines to draw, number of lines matching in view). dur_ok: bool[6] over duration classes."""
        S = self.seg()
        m = hmask[S["h"]] & dur_ok[S["dclass"]]
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            m &= ((S["lon0"] >= x0) & (S["lon0"] <= x1) & (S["lat0"] >= y0) & (S["lat0"] <= y1)) | \
                 ((S["lon1"] >= x0) & (S["lon1"] <= x1) & (S["lat1"] >= y0) & (S["lat1"] <= y1))
        idx = np.flatnonzero(m)
        return idx[:cap], len(idx)

    def anomalies(self, hmask, bounds, cap: int):
        A = self.ano()
        m = hmask[A.hour_idx.to_numpy()] & self._in_view(A.lon.to_numpy(), A.lat.to_numpy(), bounds)
        idx = np.flatnonzero(m)
        counts = A.flag.iloc[idx].value_counts().to_dict()
        return A.iloc[idx[:cap]], len(idx), counts
