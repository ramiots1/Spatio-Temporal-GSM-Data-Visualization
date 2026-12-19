"""ML step B - next-day hotspot forecasting per H3 r6 cell.   Run: python -m src.ml_forecast

Target: a cell's SHARE of the day's located events (share in % of the day's total). The share removes fleet
activity: a Friday with 8,000 events and a Sunday with 68,000 are on the same scale. Raw events and outage minutes
are kept for display.

Panel: r6 cells (parents of the r7 cells of cell_daily_r7) with >= FC_MIN_ACTIVE_DAYS active days in the TRAINING
period. One row per (cell, target day t) for every day t with a file; features use days < t only. Days without a file
are NaN in every feature (never 0) and never a target.

Features: share lags 1, 2, 7; rolling mean 7 and 28 and rolling std 7 (NaN-aware, minimum number of days with a file);
days since the cell's last event; weekday, weekend (Fri/Sat), Ramadan, public holiday (known in advance for t);
mean over the 6 neighbours (h3 grid_disk k=1) of lag 1 and rolling mean 7; cell profile from the TRAINING period only
(stationary share, mean duration, active days, log events).

Model: LightGBM regressor; time split train (<= FC_TRAIN_END, the last 4 weeks of it used for early stopping, then
refit on the whole training period with the best number of trees), test FC_TEST_START -> last date. Quantile models
(alpha 0.1 / 0.9) give a p10-p90 band. Baselines: same weekday last week (lag 7) and the 7-day rolling mean.

Future: FC_HORIZON days after the last date, RECURSIVE: day t+1 is predicted, its predicted share is written into the
history as if observed, then t+2 is predicted from it, and so on. One model serves every horizon; errors compound with
the horizon (a direct approach would need 7 models and 7 shifted feature sets).

Explanations (model explanation of the model estimate, not causes): LightGBM's built-in TreeSHAP contributions
(predict(..., pred_contrib=True)) of the mean model for every test and forecast row -> forecast_contrib.parquet; their
mean |contribution| per feature on the test period -> docs/figures/forecast_contrib_global.png.

Writes forecast.parquet, forecast_metrics.json, forecast_contrib.parquet, docs/figures/forecast_feature_importance.png
"""
from __future__ import annotations

import json
import sys
import time

import h3.api.basic_int as h3i
import numpy as np
import pandas as pd

from src import config as C
from src.explain import FC_LABELS, contributions

P = C.PROCESSED_DIR
FEATURES = ["lag1", "lag2", "lag7", "roll7", "roll28", "std7", "days_since", "weekday", "weekend", "ramadan", "holiday",
            "nb_lag1", "nb_roll7", "prof_stationary", "prof_mean_dur_min", "prof_active_days", "prof_log_events"]


# ----------------------------------------------------------------------------- matrices (cells x calendar days)
def load_grid():
    """-> dict with dates, has (bool[day]), cells (r6 ids, ALL cells seen), E / O / ST (events, outage min, stationary;
    cells x days; 0 where the day has a file and the cell no event, NaN where the day has no file), total (located
    events per day, NaN without file)."""
    cd = pd.read_parquet(P / "cell_daily_r7.parquet", columns=["h3_int", "date", "n_events", "outage_minutes", "n_stationary"])
    u = cd.h3_int.unique()
    parent = pd.Series([h3i.cell_to_parent(int(c), C.FC_RES) for c in u], index=u)
    cd["r6"] = cd.h3_int.map(parent).to_numpy()
    g = cd.groupby(["r6", "date"], as_index=False)[["n_events", "outage_minutes", "n_stationary"]].sum()
    daily = pd.read_parquet(P / "daily.parquet", columns=["date", "has_file"])
    dates = pd.DatetimeIndex(pd.date_range(daily.date.min(), daily.date.max(), freq="D"))
    has = daily.set_index("date").has_file.reindex(dates).fillna(False).to_numpy(bool)
    cells = np.sort(g.r6.unique())
    ci = pd.Series(np.arange(len(cells)), index=cells)
    di = pd.Series(np.arange(len(dates)), index=dates)
    mats = {}
    for col, key in (("n_events", "E"), ("outage_minutes", "O"), ("n_stationary", "ST")):
        M = np.zeros((len(cells), len(dates)))
        M[ci[g.r6].to_numpy(), di[g.date].to_numpy()] = g[col].to_numpy()
        M[:, ~has] = np.nan
        mats[key] = M
    total = np.nansum(mats["E"], axis=0)
    total = np.where(has, total, np.nan)
    return {"dates": dates, "has": has, "cells": cells, "total": total, **mats}


def share_matrix(E: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Share of the day's located events, in %. NaN on days without a file (or without any event)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, 100 * E / total, np.nan)


def neighbors(cells: np.ndarray) -> list[np.ndarray]:
    """Row indices of the k=1 neighbours of each cell, among `cells` (a neighbour never seen has share 0 on file days:
    it is represented by index len(cells), a virtual all-zero row)."""
    ci = {c: i for i, c in enumerate(cells)}
    zero = len(cells)
    return [np.array([ci.get(n, zero) for n in h3i.grid_disk(int(c), 1) if n != c]) for c in cells]


def _shift(S: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(S, np.nan)
    out[:, k:] = S[:, :-k]
    return out


def _roll(S: np.ndarray, w: int, min_n: int, fn: str) -> np.ndarray:
    """Rolling statistic over days t-w .. t-1 (the target day itself excluded), NaN-aware."""
    X = np.full_like(S, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for t in range(1, S.shape[1]):
                win = S[:, max(0, t - w):t]
                n = np.sum(~np.isnan(win), axis=1)
                v = np.nanmean(win, axis=1) if fn == "mean" else np.nanstd(win, axis=1, ddof=1)
                X[:, t] = np.where(n >= min_n, v, np.nan)
    return X


def days_since(E: np.ndarray) -> np.ndarray:
    """Days between t and the cell's last day with an event before t (NaN if none yet)."""
    n_c, n_d = E.shape
    out = np.full((n_c, n_d), np.nan)
    last = np.full(n_c, np.nan)
    for t in range(n_d):
        out[:, t] = t - last
        hit = np.nan_to_num(E[:, t], nan=0) > 0
        last = np.where(hit, t, last)
    return out


def calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    ram = np.zeros(len(dates), bool)
    for a, b in C.RAMADAN:
        ram |= (dates >= a) & (dates <= b)
    return pd.DataFrame({"weekday": dates.weekday, "weekend": dates.weekday.isin(C.WEEKEND_DAYS).astype(int),
                         "ramadan": ram.astype(int), "holiday": dates.isin(pd.to_datetime(C.HOLIDAYS)).astype(int)}, index=dates)


def feature_cube(S: np.ndarray, E: np.ndarray, nb: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Every time-varying feature as a cells x days matrix; column t only uses columns < t of S and E."""
    lag1 = _shift(S, 1)
    roll7 = _roll(S, 7, C.FC_ROLL_MIN[7], "mean")
    Z = np.vstack([np.nan_to_num(S, nan=0.0), np.zeros((1, S.shape[1]))])          # for neighbour sums
    Zr = np.vstack([np.nan_to_num(roll7, nan=0.0), np.zeros((1, S.shape[1]))])
    nb_lag1 = np.array([Z[i].mean(axis=0) for i in nb])
    nb_roll7 = np.array([Zr[i].mean(axis=0) for i in nb])
    nb_lag1 = _shift(np.where(np.isnan(S), np.nan, nb_lag1), 1)                       # same day-has-file mask as S
    nb_roll7 = np.where(np.isnan(roll7), np.nan, nb_roll7)
    return {"lag1": lag1, "lag2": _shift(S, 2), "lag7": _shift(S, 7), "roll7": roll7,
            "roll28": _roll(S, 28, C.FC_ROLL_MIN[28], "mean"), "std7": _roll(S, 7, C.FC_ROLL_MIN[7], "std"),
            "days_since": days_since(E), "nb_lag1": nb_lag1, "nb_roll7": nb_roll7}


def profile(G: dict, rows: np.ndarray, train_mask: np.ndarray) -> pd.DataFrame:
    """Static cell profile computed on training-period days only."""
    E, O, ST = (G[k][rows][:, train_mask] for k in ("E", "O", "ST"))
    ev = np.nansum(E, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"prof_stationary": np.nansum(ST, axis=1) / ev, "prof_mean_dur_min": np.nansum(O, axis=1) / ev,
                             "prof_active_days": np.nansum(E > 0, axis=1), "prof_log_events": np.log1p(ev)})


def panel(G: dict, feats: dict, rows: np.ndarray, prof: pd.DataFrame, S: np.ndarray, days: np.ndarray) -> pd.DataFrame:
    """Long table (cell, day) for the panel cells and the given day indices."""
    cal = calendar(G["dates"])
    nc, nd = len(rows), len(days)
    df = pd.DataFrame({"cell_i": np.repeat(np.arange(nc), nd), "day_i": np.tile(days, nc)})
    for k, M in feats.items():
        df[k] = M[rows][:, days].ravel()
    for k in ("weekday", "weekend", "ramadan", "holiday"):
        df[k] = np.tile(cal[k].to_numpy()[days], nc)
    for k in prof:
        df[k] = np.repeat(prof[k].to_numpy(), nd)
    df["target"] = S[rows][:, days].ravel()
    df["date"] = G["dates"][df.day_i.to_numpy()]
    return df


# ----------------------------------------------------------------------------- models and metrics
def fit_models(tr: pd.DataFrame, va: pd.DataFrame):
    import lightgbm as lgb
    X, y = tr[FEATURES], tr.target
    base = dict(C.FC_LGB, random_state=C.SEED, verbose=-1, n_jobs=-1)
    m = lgb.LGBMRegressor(objective="regression", **base)
    m.fit(X, y, eval_X=(va[FEATURES],), eval_y=(va.target,), callbacks=[lgb.early_stopping(C.FC_EARLY_STOP, verbose=False)])
    best = {"mean": int(m.best_iteration_ or C.FC_LGB["n_estimators"])}
    for q in C.FC_QUANTILES:
        mq = lgb.LGBMRegressor(objective="quantile", alpha=q, **base)
        mq.fit(X, y, eval_X=(va[FEATURES],), eval_y=(va.target,), eval_metric="quantile",
               callbacks=[lgb.early_stopping(C.FC_EARLY_STOP, verbose=False)])
        best[q] = int(mq.best_iteration_ or C.FC_LGB["n_estimators"])
    full = pd.concat([tr, va])
    out = {}
    for key, obj in (("mean", {"objective": "regression"}), *((q, {"objective": "quantile", "alpha": q}) for q in C.FC_QUANTILES)):
        out[key] = lgb.LGBMRegressor(**obj, **dict(base, n_estimators=best[key])).fit(full[FEATURES], full.target)
    return out, best


def precision_at_k(df: pd.DataFrame, col: str, k: int) -> float:
    """Mean over days of |top-k predicted cells ∩ top-k actual cells| / k."""
    vals = []
    for _, d in df.groupby("date"):
        if len(d) < k:
            continue
        a = set(d.nlargest(k, "target").cell_i)
        p = set(d.nlargest(k, col).cell_i)
        vals.append(len(a & p) / k)
    return float(np.mean(vals)) if vals else float("nan")


def metrics(df: pd.DataFrame, cols: dict) -> dict:
    out = {}
    for name, col in cols.items():
        e = df[col] - df.target
        out[name] = {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                     **{f"p@{k}": precision_at_k(df, col, k) for k in C.FC_PREC_K}}
    return out


# ----------------------------------------------------------------------------- future (recursive)
def forecast_future(G, models, rows, prof, nb, S, E):
    """FC_HORIZON days after the last date, one day at a time; each prediction is fed back as an observed share."""
    n_d = len(G["dates"])
    extra = pd.date_range(G["dates"][-1] + pd.Timedelta(days=1), periods=C.FC_HORIZON, freq="D")
    dates = G["dates"].append(extra)
    S2 = np.hstack([S, np.full((S.shape[0], C.FC_HORIZON), np.nan)])
    E2 = np.hstack([E, np.full((E.shape[0], C.FC_HORIZON), np.nan)])
    # cells outside the panel keep their last-28-day mean share (they only matter as neighbours)
    tail = np.nanmean(S[:, -28:], axis=1)
    # expected day total for the "had an event" test of days_since: median of the same weekday over the last 6 weeks
    tot = pd.Series(G["total"], index=G["dates"])
    G2 = dict(G, dates=dates)
    out = []
    for h, day in enumerate(extra):
        t = n_d + h
        feats = feature_cube(S2[:, :t + 1], E2[:, :t + 1], nb)
        df = panel(G2, {k: v for k, v in feats.items()}, rows, prof, S2[:, :t + 1], np.array([t]))
        pr = {k: m.predict(df[FEATURES]) for k, m in models.items()}
        p = np.maximum(pr["mean"], 0)
        contrib, bias = contributions(models["mean"], df[FEATURES])
        S2[:, t] = tail
        S2[rows, t] = p
        same = tot[(tot.index.weekday == day.weekday())].dropna().tail(6)
        exp_total = float(same.median())
        E2[:, t] = S2[:, t] / 100 * exp_total
        out.append(pd.DataFrame({"cell_i": np.arange(len(rows)), "date": day, "predicted": p,
                                 "p10": np.maximum(pr[C.FC_QUANTILES[0]], 0), "p90": np.maximum(pr[C.FC_QUANTILES[1]], 0),
                                 "expected_day_events": exp_total, "horizon": h + 1, "raw": pr["mean"], "bias": bias,
                                 **{f"c_{f}": contrib[:, j] for j, f in enumerate(FEATURES)},
                                 **{f"v_{f}": df[f].to_numpy() for f in FEATURES}}))
    return pd.concat(out, ignore_index=True)


def importance_plot(model, path) -> pd.Series:
    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
    ax.barh(imp.index, imp.values, color="#3b8fe8")
    for i, v in enumerate(imp.values):
        ax.text(v, i, f" {v:.1%}", va="center", fontsize=8)
    ax.set_xlabel("share of total gain (LightGBM, mean model)")
    ax.set_title("Hotspot forecast: feature importance", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def contrib_plot(imp_gain: pd.Series, mean_abs: pd.Series, path) -> None:
    """Global explanation: mean |contribution| (pp of share) next to the gain importance, same feature order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = mean_abs.sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=130, sharey=True)
    for ax, ser, lab, fmt in ((axes[0], mean_abs[order], "mean |contribution| (pp of share), test period", "{:.4f}"),
                              (axes[1], imp_gain.reindex(order), "share of total gain", "{:.1%}")):
        ax.barh([FC_LABELS[f] for f in order], ser.values, color="#555555")
        for i, v in enumerate(ser.values):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=7.5)
        ax.set_xlabel(lab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_title("Contributions (TreeSHAP)", fontsize=10)
    axes[1].set_title("Gain importance", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    lap = lambda m: print(f"{m} ({time.time() - t0:.0f}s)", flush=True)
    G = load_grid()
    dates, has = G["dates"], G["has"]
    S = share_matrix(G["E"], G["total"])
    train_days = has & (dates <= C.FC_TRAIN_END)
    active_tr = np.nansum(G["E"][:, train_days] > 0, axis=1)
    rows = np.flatnonzero(active_tr >= C.FC_MIN_ACTIVE_DAYS)
    nb = neighbors(G["cells"])
    lap(f"grid: {len(G['cells']):,} r6 cells x {len(dates)} days; panel {len(rows):,} cells "
        f"({np.nansum(G['E'][rows]) / np.nansum(G['E']):.1%} of located events)")
    feats = feature_cube(S, G["E"], nb)
    prof = profile(G, rows, train_days)
    days = np.flatnonzero(has)
    df = panel(G, feats, rows, prof, S, days)
    df = df[df.target.notna() & (df.day_i >= 7)].reset_index(drop=True)          # first week: no lag 7 at all
    tr = df[df.date < C.FC_VALID_START]
    va = df[(df.date >= C.FC_VALID_START) & (df.date <= C.FC_TRAIN_END)]
    te = df[df.date >= C.FC_TEST_START].copy()
    lap(f"rows: train {len(tr):,} ({tr.date.nunique()} days) | valid {len(va):,} ({va.date.nunique()} days) | "
        f"test {len(te):,} ({te.date.nunique()} days)")
    models, best = fit_models(tr, va)
    lap(f"models fitted, best iterations {best}")
    te["raw"] = models["mean"].predict(te[FEATURES])
    te["predicted"] = np.maximum(te.raw, 0)
    contrib, bias = contributions(models["mean"], te[FEATURES])
    gap = float(np.abs(contrib.sum(axis=1) + bias - te.raw).max())
    assert gap < 1e-6, f"contributions do not sum to the prediction (max gap {gap})"
    mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES)
    te["p10"] = np.maximum(models[C.FC_QUANTILES[0]].predict(te[FEATURES]), 0)
    te["p90"] = np.maximum(models[C.FC_QUANTILES[1]].predict(te[FEATURES]), 0)
    te["base_lag7"], te["base_roll7"] = te.lag7, te.roll7
    common = te.dropna(subset=["base_lag7", "base_roll7"])
    m = metrics(common, {"model": "predicted", "same weekday last week": "base_lag7", "7-day mean": "base_roll7"})
    m_all = metrics(te.assign(base_lag7=te.base_lag7.fillna(0), base_roll7=te.base_roll7.fillna(0)),
                    {"model": "predicted", "same weekday last week": "base_lag7", "7-day mean": "base_roll7"})
    best_base = min(("same weekday last week", "7-day mean"), key=lambda k: m[k]["mae"])
    cover = float(((te.target >= te.p10) & (te.target <= te.p90)).mean())
    imp = importance_plot(models["mean"], C.FIG_DIR / "forecast_feature_importance.png")
    res = {"panel_cells": int(len(rows)), "grid_cells": int(len(G["cells"])),
           "panel_event_share": float(np.nansum(G["E"][rows]) / np.nansum(G["E"])),
           "train": [str(tr.date.min().date()), str(tr.date.max().date())], "valid": [C.FC_VALID_START, C.FC_TRAIN_END],
           "test": [str(te.date.min().date()), str(te.date.max().date())], "test_days": int(te.date.nunique()),
           "rows": {"train": len(tr), "valid": len(va), "test": len(te), "test_common": len(common)},
           "best_iterations": {str(k): v for k, v in best.items()}, "target": "share of the day's located events, in %",
           "metrics_common": m, "metrics_all_rows_baseline_nan_as_0": m_all, "best_baseline": best_base,
           "mae_improvement_vs_best_baseline_pct": 100 * (1 - m["model"]["mae"] / m[best_base]["mae"]),
           "p10_p90_coverage": cover, "importance_gain": imp.round(4).to_dict(),
           "contrib_mean_abs_pp": mean_abs.sort_values(ascending=False).round(6).to_dict(),
           "contrib_bias_pp": float(bias[0]), "contrib_max_sum_gap": gap}
    contrib_plot(imp, mean_abs, C.FIG_DIR / "forecast_contrib_global.png")
    lap("test metrics computed")
    fut = forecast_future(G, models, rows, prof, nb, S, G["E"])
    lap(f"future: {fut.date.min().date()} -> {fut.date.max().date()} (recursive)")
    res["future"] = [str(fut.date.min().date()), str(fut.date.max().date())]
    (P / "forecast_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    cells = G["cells"][rows]
    te_out = pd.DataFrame({"h3_int": cells[te.cell_i.to_numpy()], "date": te.date, "predicted": te.predicted, "p10": te.p10,
                           "p90": te.p90, "actual": te.target, "is_future": False, "horizon": 1,
                           "actual_events": G["E"][rows][te.cell_i.to_numpy(), te.day_i.to_numpy()],
                           "actual_outage_minutes": G["O"][rows][te.cell_i.to_numpy(), te.day_i.to_numpy()],
                           "day_events": G["total"][te.day_i.to_numpy()], "base_lag7": te.base_lag7, "base_roll7": te.base_roll7})
    fu_out = pd.DataFrame({"h3_int": cells[fut.cell_i.to_numpy()], "date": fut.date, "predicted": fut.predicted, "p10": fut.p10,
                           "p90": fut.p90, "actual": np.nan, "is_future": True, "horizon": fut.horizon, "actual_events": np.nan,
                           "actual_outage_minutes": np.nan, "day_events": fut.expected_day_events, "base_lag7": np.nan,
                           "base_roll7": np.nan})
    out = pd.concat([te_out, fu_out], ignore_index=True)
    out["predicted_events"] = out.predicted / 100 * out.day_events            # an estimate: share x (expected) day total
    out["h3"] = [h3i.int_to_str(int(c)) for c in out.h3_int]
    lat_lon = {c: h3i.cell_to_latlng(int(c)) for c in cells}
    out["lat"] = out.h3_int.map(lambda c: lat_lon[c][0])
    out["lon"] = out.h3_int.map(lambda c: lat_lon[c][1])
    out.to_parquet(P / "forecast.parquet", index=False)
    lap(f"forecast.parquet: {len(out):,} rows")
    ct = pd.DataFrame({"h3_int": cells[te.cell_i.to_numpy()], "date": te.date.to_numpy(), "is_future": False,
                       "raw": te.raw.to_numpy(), "bias": bias,
                       **{f"c_{f}": contrib[:, j] for j, f in enumerate(FEATURES)},
                       **{f"v_{f}": te[f].to_numpy() for f in FEATURES}})
    cf = fut.assign(h3_int=cells[fut.cell_i.to_numpy()], is_future=True)[ct.columns]
    ct = pd.concat([ct, cf], ignore_index=True)
    ct[[c for c in ct if c.startswith(("c_", "v_")) or c in ("raw", "bias")]] = \
        ct[[c for c in ct if c.startswith(("c_", "v_")) or c in ("raw", "bias")]].astype(np.float32)
    ct.to_parquet(P / "forecast_contrib.parquet", index=False)
    lap(f"forecast_contrib.parquet: {len(ct):,} rows (contributions + bias = raw prediction, max gap {gap:.1e})")
    print(json.dumps({k: v for k, v in res.items() if k not in ("importance_gain",)}, indent=2))
    print("importance:", imp.round(3).to_dict())


if __name__ == "__main__":
    main()
