"""ML step A - unsupervised anomaly scoring of every event.   Run: python -m src.ml_anomaly

Two IsolationForests (no labels exist):
  spatial      events with a start->end displacement (both coordinates known): duration, displacement, implied speed,
               duration mismatch, hour (sin/cos), weekday, movement class (one-hot), log density of the event's r7 cell
  non-spatial  events with one or no coordinate (no displacement, so no speed or movement class): duration, duration
               mismatch, hour (sin/cos), weekday
A single model with imputed spatial features would make "no coordinate" itself the anomaly; two models compare each
event with events that carry the same information.

if_score = the IsolationForest score of Liu et al. (2008), s = 2^(-E[h(x)] / c(n)) in (0, 1), higher = more unusual
(sklearn returns -s from score_samples). Raw scores of two forests built on different feature spaces are NOT comparable:
in a first run the 5-feature model, with 21% of the events, took 44% of the overall top 1% (2-6 s events around
midnight). So anomaly_score = the percentile rank of if_score WITHIN the event's model, in [0, 1]: 0.99 = more unusual
than 99% of the events that carry the same information. "Top 1%" is then 1% of each model.
reason = the continuous feature farthest from the training median, in robust z units (|x - median| / (1.4826 MAD)).

The movement class is recomputed from displacement and duration (stationary / brief / long) instead of reading
segment_class: segment_class = "anomalous" IS the rule-based flag, and feeding it to the model would make the
comparison with the rules circular.

Trained on the analysis set (no duplicates, no depot hotspots); every non-duplicate event is scored. 107 events
without a TotalDuration get no score (NaN).

Writes: event_scores.parquet, anomaly_points.parquet (top-scored located events for the map layer), adds
anomaly_score_mean / anomaly_score_max to cells_r5..r9.parquet, docs/anomaly_top20.md, docs/figures/anomaly_score_dist.png
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest

from src import config as C

P = C.PROCESSED_DIR
EVENTS = P / "events.parquet"
READ_COLS = ["event_id", "start_dt", "duration_s", "duration_check_s", "displacement_m", "implied_speed_kmh", "h3_r7",
             "flag_duplicate", "flag_hotspot"]
CLASSES = ("stationary", "mobile_brief", "mobile_long")
SPATIAL = ["log_duration", "log_displacement", "speed", "duration_gap", "hour_sin", "hour_cos", "weekday",
           *[f"cls_{c}" for c in CLASSES], "log_cell_density"]
NONSPATIAL = ["log_duration", "duration_gap", "hour_sin", "hour_cos", "weekday"]
REASON_FEATURES = {"log_duration": "duration", "log_displacement": "displacement", "speed": "implied speed",
                   "duration_gap": "duration mismatch", "log_cell_density": "cell density"}
MODELS = {"spatial": SPATIAL, "non-spatial": NONSPATIAL}
SCALE_FLOOR = 1e-3            # robust scale floor (duration_gap has MAD 0: only 3 events differ at all)
Z_CAP = 999.0


# ----------------------------------------------------------------------------- features (pure, tested)
def split_mask(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(spatial, non-spatial) row masks. Events without a duration are in neither (not scored)."""
    has_dur = df["duration_s"].notna().to_numpy()
    has_disp = df["displacement_m"].notna().to_numpy()
    return has_dur & has_disp, has_dur & ~has_disp


def build_features(df: pd.DataFrame, density: pd.Series, speed_clip: float) -> pd.DataFrame:
    """Feature table for ALL rows of df (NaN where a feature does not exist for the row: no displacement -> no speed,
    class or density). Uses only the event itself and the static cell density: no other event's time order."""
    dur = df["duration_s"].astype(float)
    disp = df["displacement_m"].astype(float)
    ts = pd.to_datetime(df["start_dt"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    has_disp = disp.notna()
    stationary = disp < C.STATIONARY_MAX_M
    brief = ~stationary & (dur < C.MOBILE_BRIEF_MAX_S)
    cls = {"stationary": stationary, "mobile_brief": brief, "mobile_long": ~stationary & ~brief}
    dens = df["h3_r7"].map(density) if len(density) else pd.Series(np.nan, index=df.index)
    X = pd.DataFrame({
        "log_duration": np.log1p(dur.clip(lower=0)),
        "log_displacement": np.log1p(disp),
        "speed": df["implied_speed_kmh"].astype(float).clip(upper=speed_clip).where(has_disp),
        "duration_gap": (dur - df["duration_check_s"].astype(float)).abs(),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekday": ts.dt.weekday.astype(float),
        **{f"cls_{c}": m.astype(float).where(has_disp) for c, m in cls.items()},
        # a located event whose r7 cell is unknown (e.g. (0, 0) coordinates) gets density 0: "nobody else was there"
        "log_cell_density": np.log1p(dens.fillna(0).astype(float)).where(has_disp),
    }, index=df.index)
    return X


def robust_stats(X: pd.DataFrame, cols) -> tuple[np.ndarray, np.ndarray]:
    med = X[cols].median().to_numpy()
    mad = (X[cols] - med).abs().median().to_numpy()
    return med, np.maximum(1.4826 * mad, SCALE_FLOOR)


def main_reason(X: pd.DataFrame, cols, med, scale) -> tuple[np.ndarray, np.ndarray]:
    """(feature name, signed robust z) of the feature farthest from the median, per row."""
    z = (X[cols].to_numpy(float) - med) / scale
    a = np.nan_to_num(np.abs(z), nan=-1.0)
    i = a.argmax(axis=1)
    zz = z[np.arange(len(z)), i]
    return np.asarray(cols)[i], np.clip(zz, -Z_CAP, Z_CAP)


# ----------------------------------------------------------------------------- pipeline
def density_table() -> pd.Series:
    c = pd.read_parquet(P / "cells_r7.parquet", columns=["h3_int", "event_count", "n_hotspot_events"])
    return pd.Series((c.event_count + c.n_hotspot_events).to_numpy(float), index=c.h3_int.to_numpy())


def training_sample(rng: np.random.Generator) -> pd.DataFrame:
    """ANOMALY_TRAIN_N random analysis-set events per model (fixed seed)."""
    t = pq.read_table(EVENTS, columns=["event_id", "duration_s", "displacement_m", "flag_duplicate", "flag_hotspot"]).to_pandas()
    t = t[~t.flag_duplicate & ~t.flag_hotspot]
    sp, ns = split_mask(t)
    ids = []
    for m in (sp, ns):
        pool = t.event_id.to_numpy()[m]
        ids.append(rng.choice(pool, size=min(C.ANOMALY_TRAIN_N, len(pool)), replace=False))
    keep = np.sort(np.concatenate(ids))
    tbl = pq.read_table(EVENTS, columns=READ_COLS, filters=[("event_id", "in", pa.array(keep))])
    return tbl.to_pandas()


def training_features(sample: pd.DataFrame, density: pd.Series):
    """-> (speed_clip, {model: training feature table}, {model: (reason cols, median, robust scale)})."""
    sp, ns = split_mask(sample)
    speed_clip = float(sample.loc[sp, "implied_speed_kmh"].quantile(C.ANOMALY_SPEED_CLIP_Q))
    X = build_features(sample, density, speed_clip)
    Xs, stats = {}, {}
    for name, m in (("spatial", sp), ("non-spatial", ns)):
        Xm = X.loc[m, MODELS[name]]
        assert not Xm.isna().any().any(), f"NaN in {name} training features"
        rc = [c for c in MODELS[name] if c in REASON_FEATURES]
        Xs[name], stats[name] = Xm, (rc, *robust_stats(Xm, rc))
    return speed_clip, Xs, stats


def fit(sample: pd.DataFrame, density: pd.Series):
    sp, ns = split_mask(sample)
    speed_clip, Xs, stats = training_features(sample, density)
    models, typical = {}, {}
    for name, m in (("spatial", sp), ("non-spatial", ns)):
        cols = MODELS[name]
        Xm = Xs[name]
        models[name] = IsolationForest(n_estimators=C.ANOMALY_TREES, contamination="auto", random_state=C.SEED,
                                       n_jobs=-1).fit(Xm.to_numpy(np.float32))
        typical[name] = {"duration_s": float(sample.loc[m, "duration_s"].median())}
        print(f"  {name}: trained on {len(Xm):,} events, {len(cols)} features", flush=True)
    return models, stats, speed_clip, typical


def score_all(models, stats, speed_clip, density) -> pd.DataFrame:
    pf = pq.ParquetFile(EVENTS)
    parts, t0, done = [], time.time(), 0
    for b in pf.iter_batches(batch_size=1_000_000, columns=READ_COLS):
        df = b.to_pandas()
        df = df[~df.flag_duplicate].reset_index(drop=True)
        X = build_features(df, density, speed_clip)
        sp, ns = split_mask(df)
        score = np.full(len(df), np.nan, np.float32)
        model = np.full(len(df), "", object)
        reason = np.full(len(df), None, object)
        rz = np.full(len(df), np.nan, np.float32)
        for name, m in (("spatial", sp), ("non-spatial", ns)):
            if not m.any():
                continue
            cols = MODELS[name]
            Xm = X.loc[m, cols]
            score[m] = -models[name].score_samples(Xm.to_numpy(np.float32))
            model[m] = name
            rc, med, sc = stats[name]
            r, z = main_reason(Xm, rc, med, sc)
            reason[m], rz[m] = r, z
        parts.append(pd.DataFrame({"event_id": df.event_id.to_numpy(), "anomaly_score": score, "model": model,
                                   "reason": reason, "reason_z": rz, "flag_hotspot": df.flag_hotspot.to_numpy()}))
        done += len(df)
        print(f"  scored {done:,} events ({time.time() - t0:.0f}s)", flush=True)
    out = pd.concat(parts, ignore_index=True).rename(columns={"anomaly_score": "if_score"})
    out["anomaly_score"] = out.groupby("model").if_score.rank(pct=True, method="average").astype(np.float32)
    out["anomaly_pct"] = out["anomaly_score"]                 # kept as a separate name for the SQL / layer code
    out["model"] = out.model.replace("", None).astype("category")
    out["reason"] = out.reason.map(REASON_FEATURES).astype("category")
    return out


def per_cell(con) -> None:
    """anomaly_score_mean / _max per cell (analysis set), added to cells_r5..r9 in place (idempotent)."""
    from src.aggregate import derived_res_view
    src = derived_res_view(con, EVENTS)
    con.execute(f"CREATE OR REPLACE TEMP VIEW sc AS SELECT * FROM read_parquet('{(P / 'event_scores.parquet').as_posix()}')")
    for r in C.CELL_RESOLUTIONS:
        g = con.execute(f"""SELECT e.h3_r{r} AS h3_int, avg(s.anomaly_score) AS anomaly_score_mean, max(s.anomaly_score) AS anomaly_score_max
                            FROM {src} e JOIN sc s USING (event_id)
                            WHERE NOT e.flag_duplicate AND NOT e.flag_hotspot AND e.h3_r{r} IS NOT NULL GROUP BY 1""").df()
        path = P / f"cells_r{r}.parquet"
        cells = pd.read_parquet(path)
        cells = cells.drop(columns=[c for c in ("anomaly_score_mean", "anomaly_score_max") if c in cells])
        cells = cells.merge(g, on="h3_int", how="left")
        cells.to_parquet(path, index=False)
        print(f"  cells_r{r}: {cells.anomaly_score_mean.notna().sum():,} cells with a mean score", flush=True)


def anomaly_points(con, thr: float) -> pd.DataFrame:
    """Located analysis-set events with anomaly_pct >= thr (the pool of the map layer), with rule-flag info."""
    fl = C.ANOMALY_POINT_FLAGS
    case = " ".join(f"WHEN {f} THEN '{f[5:]}'" for f in fl)
    cal = (P / "coverage_calendar.parquet").as_posix()
    d = con.execute(f"""
      SELECT e.event_id, CAST(date_diff('hour', (SELECT CAST(min(date) AS TIMESTAMP) FROM read_parquet('{cal}')),
                                        date_trunc('hour', e.start_dt)) AS INTEGER) AS hour_idx,
             e.loc_lon AS lon, e.loc_lat AS lat, s.anomaly_score, s.anomaly_pct, s.reason, s.reason_z, s.model,
             CASE {case} END AS rule_flag, e.duration_s, e.displacement_m, e.implied_speed_kmh, e.start_dt
      FROM read_parquet('{EVENTS.as_posix()}') e JOIN sc s USING (event_id)
      WHERE s.anomaly_pct >= {thr} AND NOT e.flag_duplicate AND NOT e.flag_hotspot AND e.loc_source <> 'none'
      ORDER BY e.event_id""").df()
    d.to_parquet(P / "anomaly_points.parquet", index=False)
    return d


# ----------------------------------------------------------------------------- validation
def explain(r, typical: dict) -> str:
    """One-line, rule-free description of why an event stands out: its extreme values against the typical (median)
    event of the same model."""
    bits = []
    if pd.notna(r.implied_speed_kmh) and r.implied_speed_kmh > C.MAX_SPEED_KMH:
        bits.append(f"{r.displacement_m / 1000:,.0f} km between start and end in {_dur(r.duration_s)} "
                    f"({r.implied_speed_kmh:,.0f} km/h): the position jumped")
    elif pd.notna(r.displacement_m) and r.displacement_m > 100_000:
        bits.append(f"start and end {r.displacement_m / 1000:,.0f} km apart")
    if r.duration_s >= 86_400 or r.duration_s >= 20 * typical["duration_s"]:
        bits.append(f"lasted {_dur(r.duration_s)} (typical {_dur(typical['duration_s'])})")
    elif r.duration_s <= typical["duration_s"] / 10:
        bits.append(f"only {_dur(r.duration_s)} long (typical {_dur(typical['duration_s'])})")
    if r.duration_gap > 0:
        bits.append(f"TotalDuration differs from end - start by {r.duration_gap:,.0f} s")
    if pd.notna(r.log_cell_density) and pd.notna(r.cell_events) and r.cell_events <= 5:
        bits.append(f"in a cell with only {r.cell_events:,.0f} event(s) in the whole history")
    elif pd.notna(r.log_cell_density) and pd.isna(r.cell_events):
        bits.append("its cell has no other event")
    h = pd.Timestamp(r.start_dt)
    if h.hour < 5 or h.hour >= 22:
        bits.append(f"at night ({h:%a %H:%M})")
    if r.model == "non-spatial":
        bits.append("no start->end position to compare")
    return "; ".join(bits) if bits else f"unusual combination; farthest feature: {r.reason} (z = {r.reason_z:+.1f})"


def _dur(s) -> str:
    s = float(s)
    if s >= 86_400:
        return f"{s / 86_400:.1f} days"
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.0f} min"
    return f"{s:.0f} s"


def validate(con, scores: pd.DataFrame, speed_clip: float, density: pd.Series, typical: dict) -> dict:
    rules = con.execute(f"""SELECT event_id, ({' OR '.join(C.ANOMALOUS_FLAGS)}) AS rule_flag
                            FROM read_parquet('{EVENTS.as_posix()}') WHERE NOT flag_duplicate""").df()
    s = scores.merge(rules, on="event_id", how="left")
    s = s[s.anomaly_score.notna()]
    top = s.anomaly_pct >= 1 - C.ANOMALY_TOP_FRAC
    n_top, n_rule = int(top.sum()), int(s.rule_flag.sum())
    both = int((top & s.rule_flag).sum())
    by_model = {m: {"events": int((s.model == m).sum()), "top": int((top & (s.model == m)).sum())} for m in MODELS}
    res = {"scored": int(len(s)), "not_scored": int(scores.anomaly_score.isna().sum()), "top_frac": C.ANOMALY_TOP_FRAC,
           "top_events": n_top, "rule_flagged": n_rule, "top_and_rule": both,
           "rule_flagged_by_model": {m: int((s.rule_flag & (s.model == m)).sum()) for m in MODELS},
           "top_overlap_pct": 100 * both / n_top, "rule_recall_pct": 100 * both / max(n_rule, 1),
           "rule_share_all_pct": 100 * n_rule / len(s),
           "speed_clip_kmh": speed_clip, "by_model": by_model,
           "top_reasons": s[top].reason.value_counts().astype(int).to_dict(),
           "if_score_at_top": {m: float(s.if_score[(s.model == m) & top].min()) for m in MODELS},
           "typical": typical,
           "slider": {str(q): float(q) for q in C.ANOMALY_SLIDER_STEPS}}
    (P / "anomaly_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # top 20 with their features
    t20 = s.sort_values(["anomaly_score", "if_score"], ascending=False).head(20)
    ev = pq.read_table(EVENTS, columns=READ_COLS + ["start_lon", "start_lat", "end_lon", "end_lat", "segment_class"],
                       filters=[("event_id", "in", pa.array(t20.event_id.to_numpy()))]).to_pandas()
    X = build_features(ev, density, speed_clip)
    ev = pd.concat([ev, X.drop(columns=[c for c in X if c in ev])], axis=1)
    ev["cell_events"] = ev.h3_r7.map(density)
    t = t20.merge(ev, on="event_id", how="left").sort_values(["anomaly_score", "if_score"], ascending=False)
    lines = ["# Top 20 events by anomaly score (model estimate)", "",
             "Generated by `python -m src.ml_anomaly`. `score` = percentile of the IsolationForest score within the event's model "
             "(1.000000 = the most unusual), `IF` = raw IsolationForest score; `reason` = feature farthest from the median (robust z). "
             "`rule` = a rule-based anomaly flag fired. Explanations are generated from the feature values (typical = median of "
             "the training sample of the same model), not by the rules.", "",
             "| # | event_id | score | IF | model | start | duration | displacement | speed km/h | start -> end (lon, lat) | cell events (r7) | rule | reason (z) | explanation |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(t.itertuples(), 1):
        disp = f"{r.displacement_m / 1000:,.1f} km" if pd.notna(r.displacement_m) else "n/a"
        spd = f"{r.implied_speed_kmh:,.0f}" if pd.notna(r.implied_speed_kmh) else "n/a"
        se = (f"({r.start_lon:.3f}, {r.start_lat:.3f}) -> ({r.end_lon:.3f}, {r.end_lat:.3f})"
              if pd.notna(r.start_lon) and pd.notna(r.end_lon) else "one or no coordinate")
        ce = f"{r.cell_events:,.0f}" if pd.notna(r.cell_events) else "n/a"
        lines.append(f"| {i} | {r.event_id} | {r.anomaly_score:.6f} | {r.if_score:.3f} | {r.model} | {pd.Timestamp(r.start_dt):%Y-%m-%d %H:%M} | "
                     f"{_dur(r.duration_s)} | {disp} | {spd} | {se} | {ce} | {'yes' if r.rule_flag else 'no'} | "
                     f"{r.reason} ({r.reason_z:+.1f}) | {explain(r, typical[r.model])} |")
    lines += ["", f"Top {C.ANOMALY_TOP_FRAC:.0%} of scores: {n_top:,} events; {both:,} of them carry a rule-based flag "
              f"(**{res['top_overlap_pct']:.1f}%**). Rule-flagged events: {n_rule:,} ({res['rule_share_all_pct']:.2f}% of scored "
              f"events); {res['rule_recall_pct']:.1f}% of them are in the top {C.ANOMALY_TOP_FRAC:.0%}."]
    (C.ROOT / "docs" / "anomaly_top20.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # score distribution
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=130, sharey=True)
    for ax, (name, col) in zip(axes, (("spatial", "#3b8fe8"), ("non-spatial", "#8a8a8a"))):
        m = s.model == name
        bins = np.linspace(s.if_score[m].min(), s.if_score[m].max(), 100)
        ax.hist(s.if_score[m], bins=bins, histtype="step", lw=1.6, color=col, label=f"all events ({int(m.sum()):,})")
        ax.hist(s.if_score[m & s.rule_flag], bins=bins, histtype="stepfilled", alpha=0.65, color="#d94f2b",
                label=f"rule-flagged ({int((m & s.rule_flag).sum()):,})")
        thr = res["if_score_at_top"][name]
        ax.axvline(thr, color="#222", ls="--", lw=1)
        ax.text(thr, 0.97, f" top {C.ANOMALY_TOP_FRAC:.0%}", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
        ax.set_title(f"{name} model", fontsize=10)
        ax.set_xlabel("IsolationForest score (higher = more unusual)")
        ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[0]
    ax.set_ylabel("events (log scale)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "anomaly_score_dist.png")
    plt.close(fig)
    return res


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import duckdb
    t0 = time.time()
    rng = np.random.default_rng(C.SEED)
    density = density_table()
    sample = training_sample(rng)
    print(f"training sample: {len(sample):,} events ({time.time() - t0:.0f}s)", flush=True)
    models, stats, speed_clip, typical = fit(sample, density)
    print(f"speed clip (p{C.ANOMALY_SPEED_CLIP_Q * 100:g} of the sample): {speed_clip:,.0f} km/h ({time.time() - t0:.0f}s)", flush=True)
    scores = score_all(models, stats, speed_clip, density)
    scores.drop(columns="flag_hotspot").to_parquet(P / "event_scores.parquet", index=False)
    print(f"event_scores.parquet: {len(scores):,} rows ({time.time() - t0:.0f}s)", flush=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute(f"SET temp_directory='{(P / '_duck_tmp').as_posix()}'")
    per_cell(con)
    pts = anomaly_points(con, 1 - C.ANOMALY_TOP_FRAC)
    print(f"anomaly_points.parquet: {len(pts):,} located analysis-set events in the top {C.ANOMALY_TOP_FRAC:.0%} "
          f"({pts.rule_flag.notna().sum():,} also rule-flagged)", flush=True)
    res = validate(con, scores, speed_clip, density, typical)
    print(json.dumps(res, indent=2))
    import shutil
    shutil.rmtree(P / "_duck_tmp", ignore_errors=True)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
