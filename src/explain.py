"""Model explanations (pure helpers, tested). They explain the MODEL ESTIMATE, never the causes of network failure.

- Forecast: LightGBM's built-in TreeSHAP (predict(..., pred_contrib=True)): one additive contribution per feature plus
  a bias (the model's average output), summing exactly to the raw prediction.
- Anomaly: the k features farthest from the training median in robust z units (|x - median| / (1.4826 MAD)),
  the same measure as `ml_anomaly.main_reason`, extended from 1 to k features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- forecast (LightGBM contributions)
FC_LABELS = {
    "lag1": "share yesterday", "lag2": "share 2 days before", "lag7": "share same weekday last week",
    "roll7": "7-day mean share", "roll28": "28-day mean share", "std7": "7-day variability",
    "days_since": "days since last event", "weekday": "weekday", "weekend": "weekend day", "ramadan": "Ramadan",
    "holiday": "public holiday", "nb_lag1": "neighbours' share yesterday", "nb_roll7": "neighbours' 7-day mean share",
    "prof_stationary": "stationary share (training)", "prof_mean_dur_min": "mean outage per event (training)",
    "prof_active_days": "active days (training)", "prof_log_events": "cell size in training",
}
_SHARE = {"lag1", "lag2", "lag7", "roll7", "roll28", "std7", "nb_lag1", "nb_roll7"}
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def contributions(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(contributions [n, n_features], bias [n]) of a fitted LGBMRegressor; contributions.sum(1) + bias == raw prediction."""
    c = np.asarray(model.predict(X, pred_contrib=True))
    return c[:, :-1], c[:, -1]


def fmt_value(feature: str, v) -> str:
    """Feature value in plain words ('' when there is no single meaningful value, e.g. a weekday averaged over a week)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if feature in _SHARE:
        return f"{v:.2f}%"
    if feature == "weekday":
        return _DAYS[int(round(v))] if float(v).is_integer() else ""
    if feature in ("weekend", "ramadan", "holiday"):
        return ("yes" if v >= 0.5 else "no") if v in (0, 1) else ""
    if feature == "days_since":
        return f"{v:.0f} d"
    if feature == "prof_stationary":
        return f"{100 * v:.0f}%"
    if feature == "prof_mean_dur_min":
        return f"{v:.1f} min"
    if feature == "prof_active_days":
        return f"{v:.0f} days"
    if feature == "prof_log_events":
        return f"{np.expm1(v):,.0f} events"
    return f"{v:.3g}"


def pp(x: float) -> str:
    """A contribution in percentage points, signed (2 decimals, 3 below 0.005)."""
    return f"{x:+.3f} pp" if abs(x) < 0.005 else f"{x:+.2f} pp"


def top_contributions(contrib: pd.Series, values: pd.Series | None = None, k: int = 3) -> list[tuple[str, float, str]]:
    """The k largest |contributions| as (feature, contribution, phrase), phrase e.g. '7-day mean share 3.10% (+0.84 pp)'."""
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:k]
    out = []
    for f, c in top.items():
        v = fmt_value(f, None if values is None else values.get(f))
        out.append((f, float(c), f"{FC_LABELS.get(f, f)}{' ' + v if v else ''} ({pp(c)})"))
    return out


# ----------------------------------------------------------------------------- anomaly (robust z, top k)
def top_k_reasons(X: pd.DataFrame, cols, med, scale, k: int = 3, cap: float = 999.0) -> tuple[np.ndarray, np.ndarray]:
    """(feature names [n, k], signed robust z [n, k]) of the k features farthest from the median, per row, in order.
    Column 0 equals `ml_anomaly.main_reason`. NaN features rank last."""
    z = (X[list(cols)].to_numpy(float) - med) / scale
    a = np.nan_to_num(np.abs(z), nan=-1.0)
    order = np.argsort(-a, axis=1, kind="stable")[:, :k]
    zz = np.take_along_axis(z, order, axis=1)
    return np.asarray(cols)[order], np.clip(zz, -cap, cap)


_CALENDAR = ("weekday", "weekend", "ramadan", "holiday")


def mean_explanation(rows: pd.DataFrame, features) -> tuple[float, float, pd.Series, pd.Series]:
    """Average explanation over several forecast rows of one cell (e.g. the 7 forecast days). Contributions are additive,
    so their mean + the bias = the mean raw prediction. -> (bias, mean raw prediction, mean contributions, mean values);
    calendar values are blanked (a mean weekday is not a day)."""
    c = rows[[f"c_{f}" for f in features]].mean()
    c.index = list(features)
    v = rows[[f"v_{f}" for f in features]].mean()
    v.index = list(features)
    v[[f for f in _CALENDAR if f in v.index]] = np.nan
    return float(rows.bias.iloc[0]), float(rows.raw.mean()), c, v
