"""Explanations of the anomaly scores (model explanation of the model estimate).   Run: python -m src.ml_explain

For every event in the top ANOMALY_TOP_FRAC of its model, the 3 features farthest from the training median in robust
z units (|x - median| / (1.4826 MAD)): "why is this event unusual". The first one is the stored `reason` of
event_scores.parquet (checked). The medians and scales come from the same seeded training sample as src.ml_anomaly,
rebuilt here (no rescoring, about 1 minute). The non-spatial model has only 2 explainable features (duration and the
duration mismatch), so its events get 2 reasons.

The forecast's explanations (LightGBM contributions) are written by src.ml_forecast.

Writes anomaly_explain.parquet, anomaly_explain.json, docs/figures/anomaly_reasons_top1.png
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config as C
from src import ml_anomaly as A
from src.explain import top_k_reasons

P = C.PROCESSED_DIR
K = 3


def reasons_plot(counts: pd.Series, total: int, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    c = counts.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=130)
    ax.barh(c.index, c.values, color="#555555")
    for i, v in enumerate(c.values):
        ax.text(v, i, f" {v:,} ({v / total:.1%})", va="center", fontsize=8)
    ax.set_xlabel(f"events in the top {C.ANOMALY_TOP_FRAC:.0%} of anomaly scores (n = {total:,})", fontsize=9)
    ax.set_title("Main reason: feature farthest from the typical event (robust z)", fontsize=10)
    ax.set_xlim(0, c.max() * 1.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    density = A.density_table()
    sample = A.training_sample(np.random.default_rng(C.SEED))         # same seed, same draw as src.ml_anomaly
    speed_clip, _, stats = A.training_features(sample, density)
    sc = pd.read_parquet(P / "event_scores.parquet", columns=["event_id", "anomaly_pct", "model", "reason", "reason_z"])
    top = sc[sc.anomaly_pct >= 1 - C.ANOMALY_TOP_FRAC].reset_index(drop=True)
    ev = pq.read_table(A.EVENTS, columns=A.READ_COLS, filters=[("event_id", "in", pa.array(top.event_id.to_numpy()))]).to_pandas()
    ev = top[["event_id", "model"]].merge(ev, on="event_id", how="left")
    X = A.build_features(ev, density, speed_clip)
    out = pd.DataFrame({"event_id": ev.event_id, "model": ev.model.astype(str)})
    for j in range(K):
        out[f"reason{j + 1}"], out[f"z{j + 1}"] = None, np.nan
    for name in A.MODELS:
        m = (out.model == name).to_numpy()
        rc, med, scale = stats[name]
        r, z = top_k_reasons(X.loc[m], rc, med, scale, k=min(K, len(rc)), cap=A.Z_CAP)
        for j in range(r.shape[1]):
            out.loc[m, f"reason{j + 1}"] = [A.REASON_FEATURES[x] for x in r[:, j]]
            out.loc[m, f"z{j + 1}"] = z[:, j]
    out = out.merge(top[["event_id", "anomaly_pct", "reason", "reason_z"]], on="event_id")
    same = float((out.reason1 == out.reason.astype(str)).mean())
    assert same > 0.999, f"top-1 reason differs from the stored main reason on {1 - same:.2%} of events"
    counts = out.reason1.value_counts()
    pairs = (out.reason1 + " + " + out.reason2.fillna("-")).value_counts()
    res = {"top_events": int(len(out)), "top1_matches_stored_reason": same,
           "main_reason_counts": counts.astype(int).to_dict(),
           "reason_pairs_top10": pairs.head(10).astype(int).to_dict(),
           "second_reason_beyond_z3_pct": float((out.z2.abs() > 3).mean() * 100),
           "by_model": out.model.value_counts().astype(int).to_dict()}
    out.drop(columns=["reason", "reason_z"]).to_parquet(P / "anomaly_explain.parquet", index=False)
    (P / "anomaly_explain.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    reasons_plot(counts, len(out), C.FIG_DIR / "anomaly_reasons_top1.png")
    print(json.dumps(res, indent=2))
    print(f"anomaly_explain.parquet: {len(out):,} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
