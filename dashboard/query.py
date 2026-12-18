"""Filter engine behind the linked views (no Dash, no Plotly): everything is numpy over precomputed tables.

Time is an integer hour index h = whole hours since the first calendar day. A *selection* is
    rng = (h0, h1)   half-open hour range, or None for the whole history
    hw  = {(weekday, hour), ...} set of weekday x hour-of-day cells (Monday = 0), or None for all hours
Hours of days WITHOUT a file are "no data": they carry has=False and are excluded from every denominator.
Partial days (a file with < PARTIAL_DAY_FRAC of the typical rows, src/time_stats.py) are shown, but `ok` (usable hours)
leaves them out of every baseline and of period comparisons.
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
        # partial days and duration statistics (src/time_stats.py)
        q = pd.read_parquet(P / "day_quality.parquet")
        qi = ((pd.to_datetime(q.date) - self.origin) / pd.Timedelta(days=1)).round().astype(int).to_numpy()
        self.partial_day = np.zeros(self.n_days, bool)
        self.row_ratio = np.full(self.n_days, np.nan)
        self.typical_rows = np.full(self.n_days, np.nan)
        self.raw_rows = np.full(self.n_days, np.nan)
        self.partial_day[qi] = q.is_partial.to_numpy(bool)
        self.row_ratio[qi], self.typical_rows[qi] = q.row_ratio.to_numpy(float), q.typical_rows.to_numpy(float)
        self.raw_rows[qi] = q.n_raw_rows.to_numpy(float)
        self.day_ok = self.day_has & ~self.partial_day                  # usable for baselines / comparisons
        self.ok = self.has & self.day_ok[self.day]
        dh = pd.read_parquet(P / "duration_hourly.parquet")
        hi = ((dh.hour_start - self.origin) / pd.Timedelta(hours=1)).round().astype(int).to_numpy()
        self.dur_n, self.dur_sum = np.zeros(n), np.zeros(n)
        self.dur_q = np.full((3, n), np.nan)                           # p25, p50, p75 of the events starting in the hour
        self.dur_n[hi], self.dur_sum[hi] = dh.n.to_numpy(float), dh.sum_s.to_numpy(float)
        self.dur_q[:, hi] = dh[["p25_s", "p50_s", "p75_s"]].to_numpy(float).T
        dd = pd.read_parquet(P / "duration_daily.parquet")
        di = ((pd.to_datetime(dd.date) - self.origin) / pd.Timedelta(days=1)).round().astype(int).to_numpy()
        self.ddur_q = np.full((3, self.n_days), np.nan)
        self.ddur_q[:, di] = dd[["p25_s", "p50_s", "p75_s"]].to_numpy(float).T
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
        return {"ev": f(self.ev), "out": f(self.out), "has": self.day_has, "partial": self.partial_day,
                "dur_n": f(self.dur_n), "dur_sum": f(self.dur_sum)}

    def hourly_series(self, h0: int, h1: int, hw=None) -> dict:
        s = slice(h0, h1)
        ok = (self.hw_ok(hw) & self.has)[s]
        return {"ev": np.where(ok, self.ev[s], 0.0), "out": np.where(ok, self.out[s], 0.0), "has": self.has[s],
                "sel": self.hw_ok(hw)[s], "partial": self.partial_day[self.day[s]],
                "dur_n": np.where(ok, self.dur_n[s], 0.0), "dur_sum": np.where(ok, self.dur_sum[s], 0.0),
                "dur_q": np.where(ok, self.dur_q[:, s], np.nan)}

    def day_in_hw(self, hw) -> np.ndarray:
        """bool[n_days]: days whose weekday has at least one selected hour (all days when no hours are selected)."""
        if not hw:
            return np.ones(self.n_days, bool)
        wds = {int(w) for w, _ in hw}
        return np.isin((self.origin.weekday() + np.arange(self.n_days)) % 7, list(wds))

    def rolling_mean(self, values: np.ndarray, days: int = C.ROLLING_DAYS, min_days: int = C.ROLLING_MIN_DAYS, hw=None) -> np.ndarray:
        """Trailing mean over the last `days` calendar days, using only usable days (file, not partial) and, with an
        hours selection, only the weekdays that have selected hours; a window with fewer than `min_days` such days gives
        NaN (a gap in the line), so missing days are skipped, never read as 0."""
        use = self.day_ok & self.day_in_hw(hw)
        if hw:                                                         # fewer weekdays per window: scale the minimum
            min_days = max(1, int(np.ceil(min_days * len({int(w) for w, _ in hw}) / 7)))
        v = np.where(use, values, 0.0)
        c = np.r_[0.0, np.cumsum(v)]
        k = np.r_[0, np.cumsum(use.astype(int))]
        i = np.arange(self.n_days)
        lo = np.maximum(0, i - days + 1)
        n = k[i + 1] - k[lo]
        return np.where(n >= min_days, (c[i + 1] - c[lo]) / np.maximum(n, 1), np.nan)

    def typical_ratio(self, values: np.ndarray, weeks: int = C.CAL_TYPICAL_WEEKS, min_days: int = C.CAL_TYPICAL_MIN):
        """(ratio, expected): each day vs the median of the same weekday over the previous `weeks` weeks (usable days
        only, >= min_days of them, else NaN). Partial and missing days get NaN."""
        from src.ml_surges import weekday_baseline
        b = weekday_baseline(pd.Series(np.where(self.day_has, values, np.nan)), weeks=weeks, min_history=min_days,
                             reference=pd.Series(self.day_ok))
        exp = b.expected.to_numpy()
        ratio = np.divide(values, exp, out=np.full(self.n_days, np.nan), where=np.isfinite(exp) & (exp > 0))
        return np.where(self.day_ok, ratio, np.nan), exp

    def class_daily(self, hw=None) -> dict:
        ok = self.hw_ok(hw) & self.has
        return {k: np.where(ok, v, 0.0).reshape(-1, 24).sum(1) for k, v in self.cls.items()}

    def class_hourly(self, h0: int, h1: int, hw=None) -> dict:
        ok = (self.hw_ok(hw) & self.has)[h0:h1]
        return {k: np.where(ok, v[h0:h1], 0.0) for k, v in self.cls.items()}

    def class_period(self, rng, hw=None) -> dict:
        """Events per segment class over the whole selection (every hour with data)."""
        h0, h1 = self.clip(rng)
        ok = (self.hw_ok(hw) & self.has)[h0:h1]
        return {k: float(v[h0:h1][ok].sum()) for k, v in self.cls.items()}

    def class_weekly(self, rng, hw=None, min_days: int = C.CLASS_WEEK_MIN_DAYS) -> dict:
        """Class counts per calendar week (Sunday-first, like the calendar) inside the selection, usable days only.
        Weeks with fewer than min_days usable days are NaN (a gap). Returns week starts, counts and day counts."""
        h0, h1 = self.clip(rng)
        ok = np.zeros(self.n_hours, bool)
        ok[h0:h1] = True
        ok &= self.hw_ok(hw) & self.ok
        sun0 = (self.origin.weekday() + 1) % 7                         # days since the previous Sunday
        week = (self.day + sun0) // 7
        nw = int(week[-1]) + 1
        days = np.zeros(nw)
        dmask = np.zeros(self.n_days, bool)
        dmask[np.unique(self.day[ok])] = True
        np.add.at(days, (np.arange(self.n_days) + sun0) // 7, dmask.astype(float))
        out = {k: np.bincount(week[ok], v[ok], nw) for k, v in self.cls.items()}
        good = days >= min_days
        w_lo, w_hi = (h0 // 24 + sun0) // 7, ((h1 - 1) // 24 + sun0) // 7 + 1
        starts = self.origin - pd.Timedelta(days=sun0) + pd.to_timedelta(np.arange(nw) * 7, unit="D")
        sl = slice(w_lo, w_hi)
        return {"start": starts[sl], "days": days[sl], "good": good[sl], **{k: np.where(good, v, np.nan)[sl] for k, v in out.items()}}

    def class_by_hour(self, rng, hw=None) -> dict:
        """Class counts by hour of day over the selection (usable days only)."""
        h0, h1 = self.clip(rng)
        s = slice(h0, h1)
        ok = (self.hw_ok(hw) & self.ok)[s]
        hod = self.hod[s][ok]
        return {k: np.bincount(hod, v[s][ok], 24) for k, v in self.cls.items()}

    def hour_mask(self, ranges, hw=None) -> np.ndarray:
        """bool[n_hours]: hours inside ANY of the ranges (None = whole history) and inside the weekday-hour selection."""
        m = np.zeros(self.n_hours, bool)
        for r in ranges:
            a, b = self.clip(r)
            m[a:b] = True
        return m & self.hw_ok(hw) & self.has

    # ------------------------------------------------------------------ KPIs
    def totals(self, rng, hw=None, skip_partial: bool = False) -> dict:
        """Event / outage totals of a selection. skip_partial (period comparisons): partial days left out, and
        days_data counts only the usable days, so per-day values compare like with like."""
        h0, h1 = self.clip(rng)
        s = slice(h0, h1)
        ok = (self.hw_ok(hw) & (self.ok if skip_partial else self.has))[s]
        ev = float(self.ev[s][ok].sum())
        days_total = (h1 - 1) // 24 - h0 // 24 + 1
        ds = slice(h0 // 24, (h1 - 1) // 24 + 1)
        days_data = int((self.day_ok if skip_partial else self.day_has)[ds].sum())
        return {"events": ev, "outage_h": float(self.out[s][ok].sum()) / 60.0, "unlocated": float(self.unl[s][ok].sum()),
                "anomalous": float(self.anom[s][ok].sum()), "days_data": days_data, "days_total": days_total,
                "days_partial": int(self.partial_day[ds].sum()), "data_hours": int(ok.sum())}

    # ------------------------------------------------------------------ weekday x hour grid (time range only)
    def heat(self, rng) -> dict:
        """Weekday x hour sums over the selection's USABLE hours (partial days are left out: they would pull the
        averages of their weekday down). n = number of usable hours per cell, the denominator of every mean."""
        h0, h1 = self.clip(rng)
        s = slice(h0, h1)
        has = self.ok[s]
        i = self.hw_id[s][has]
        mk = lambda a: np.bincount(i, a[s][has], 168).reshape(7, 24) if has.any() else np.zeros((7, 24))
        return {"ev": mk(self.ev), "out": mk(self.out), "dur_n": mk(self.dur_n), "dur_sum": mk(self.dur_sum),
                "n": np.bincount(i, minlength=168).reshape(7, 24).astype(float)}

    def align_weekday(self, A, B):
        """Period B aligned to A by weekday: B's start moves to the nearest day with A's start weekday (at most 3 days
        away; ties go earlier) and B takes A's length, so both periods hold the same weekdays. Shifted by whole weeks
        if it would leave the history. Returns (h0, h1) or None."""
        if A is None or B is None:
            return B
        la = (A[1] - A[0] + 23) // 24
        da, db = A[0] // 24, B[0] // 24
        off = (self.wd[da * 24] - self.wd[db * 24]) % 7                # days forward to A's weekday
        start = db + off if off <= 3 else db + off - 7
        while start + la > self.n_days and start - 7 >= 0:
            start -= 7
        while start < 0:
            start += 7
        end = min(self.n_days, start + la)
        return (start * 24, end * 24) if end > start else None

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

    def window(self, rng, hw, res: int, cls_ok=None, skip_partial: bool = False) -> dict:
        """Per-cell event count, summed duration and distinct active days inside the selection, aligned with the rows of
        cells[res] (res 5, 6 or 7), plus the selection's total located events (cells not drawn included).
        skip_partial (period comparisons): hours of partial days are left out."""
        hour, row7, n, dur, parent, cls = self._load_ch()
        h0, h1 = self.clip(rng)
        a, b = np.searchsorted(hour, [h0, h1])
        hr, cell, n, dur = hour[a:b], row7[a:b], n[a:b], dur[a:b]
        k = None
        if hw or skip_partial:
            k = (self.hw_ok(hw) & (self.ok if skip_partial else True))[hr]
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
        ok = self.hw_ok(hw)[h0:h1] & (self.ok if skip_partial else self.has)[h0:h1]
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
