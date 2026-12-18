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
                parent = {5: np.full(len(r7), -1, np.int64)}
                par = np.array([h3i.cell_to_parent(int(c), 5) for c in r7.h3_int], dtype=np.int64)
                parent[5] = pd.Index(self._cells[5].h3_int).get_indexer(par)
                self._ch = (t.hour_idx.to_numpy(), row7.astype(np.int32), t.n_events.to_numpy(), t.dur_s.to_numpy(), parent)
        return self._ch

    def window(self, rng, hw, res: int) -> dict:
        """Per-cell event count, summed duration and distinct active days inside the selection, aligned with the rows of
        cells[res] (res 5 or 7), plus the selection's total located events (cells not drawn included)."""
        hour, row7, n, dur, parent = self._load_ch()
        h0, h1 = self.clip(rng)
        a, b = np.searchsorted(hour, [h0, h1])
        hr, cell, n, dur = hour[a:b], row7[a:b], n[a:b], dur[a:b]
        if hw:
            k = self.hw_ok(hw)[hr]
            hr, cell, n, dur = hr[k], cell[k], n[k], dur[k]
        total = float(n.sum())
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
                "total": total, "data_days": data_days}


def confidence(n, days, data_days: int) -> np.ndarray:
    """high / medium / sparse inside a selection: config thresholds, with the day threshold capped by what the
    selection can offer (a 3-day window can never show 10 distinct days)."""
    (hn, hd), (mn, md) = C.CONF_HIGH, C.CONF_MEDIUM
    fh, fm = C.WINDOW_CONF_DAYS_FRAC
    hd = min(hd, max(1, math.ceil(fh * data_days)))
    md = min(md, max(1, math.ceil(fm * data_days)))
    n, days = np.asarray(n), np.asarray(days)
    return np.where((n >= hn) & (days >= hd), "high", np.where((n >= mn) & (days >= md), "medium", "sparse"))
