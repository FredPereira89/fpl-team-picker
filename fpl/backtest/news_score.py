"""Scoring the team-news sweep against what happened.

The sweep is a challenger and is judged forward only. Primary metric: Brier
score of P(start) -- minutes >= 60 -- with the sweep minus without it, paired
per player, bootstrapped. Guard: the picked XI plus captain must not score
fewer points with the sweep than without it. Only gameweeks with a log row
for the selected forecast version count.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.news_log import read_counterfactual, read_log

MIN_GWS = 8
START_MINUTES = 60
FORMATIONS = [(d, m, f) for d in (3, 4, 5) for m in (2, 3, 4, 5) for f in (1, 2, 3)
              if d + m + f == 10]


def _boot(values: np.ndarray, n_boot: int, seed: int) -> dict:
    n = len(values)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n": n}


def brier_improvement(p_with, p_without, y, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (p_without - y)^2 - (p_with - y)^2: positive means the sweep helped."""
    pw, po, y = (np.asarray(a, dtype=float) for a in (p_with, p_without, y))
    return _boot((po - y) ** 2 - (pw - y) ** 2, n_boot, seed)


def pick_xi(frame: pd.DataFrame, col: str) -> tuple[list[int], int]:
    """Best legal XI by `col` (1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD) and its captain."""
    f = frame.assign(_s=frame[col].astype(float).fillna(0.0))
    by_pos = {p: f[f["position"] == p].sort_values("_s", ascending=False)
              for p in ("GKP", "DEF", "MID", "FWD")}
    best, best_total = None, -np.inf
    for d, m, fw in FORMATIONS:
        picks = {"GKP": 1, "DEF": d, "MID": m, "FWD": fw}
        if any(len(by_pos[p]) < k for p, k in picks.items()):
            continue
        chosen = pd.concat([by_pos[p].head(k) for p, k in picks.items()])
        if chosen["_s"].sum() > best_total:
            best, best_total = chosen, chosen["_s"].sum()
    if best is None:
        return [], -1
    return ([int(i) for i in best["player_id"]],
            int(best.loc[best["_s"].idxmax(), "player_id"]))


def xi_points(frame: pd.DataFrame, col: str, actual: dict) -> float:
    """Points the XI picked by `col` scored, with the captain counted twice."""
    xi, cap = pick_xi(frame, col)
    if not xi:
        return 0.0
    return float(sum(actual.get(i, 0.0) for i in xi) + actual.get(cap, 0.0))


def _scored_rows(root: Path, gw: int, version: str, actuals: pd.DataFrame) -> pd.DataFrame:
    rows = [r for r in read_log(root, gw) if r.get("forecast_version") == version]
    if not rows or actuals is None or actuals.empty:
        return pd.DataFrame()
    acts = actuals[actuals["fixture_count"] == 1][["player_id", "minutes"]]
    df = pd.DataFrame(rows).merge(acts, on="player_id", how="inner")
    df = df.dropna(subset=["p_start_final", "p_start_model", "minutes"])
    df["y"] = (df["minutes"] >= START_MINUTES).astype(float)
    return df


def _guard_diff(root: Path, gw: int, version: str, actuals: pd.DataFrame) -> float:
    cf = read_counterfactual(root, gw, version)
    if cf is None:
        return 0.0          # nothing changed, so the XI is the same
    actual = dict(zip(actuals["player_id"].astype(int), actuals["actual"].astype(float)))
    return (xi_points(cf, "xp_next1_with", actual)
            - xi_points(cf, "xp_next1_without", actual))


def score_news(root: Path, gws: list[int], actuals_by_gw: dict[int, pd.DataFrame],
               versions: dict[int, str], n_boot: int = 2000, seed: int = 0) -> dict:
    frames, diffs = [], []
    for gw in gws:
        df = _scored_rows(root, gw, versions[gw], actuals_by_gw[gw])
        if df.empty:
            continue
        frames.append(df)
        diffs.append(_guard_diff(root, gw, versions[gw], actuals_by_gw[gw]))
    n_gw = len(frames)
    all_rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["p_start_final", "p_start_model", "y", "tier"])

    def improvement(df):
        return brier_improvement(df["p_start_final"], df["p_start_model"], df["y"],
                                 n_boot, seed)

    primary = improvement(all_rows)
    tiered = all_rows[all_rows["tier"].notna()]
    per_tier = {t: improvement(g) for t, g in tiered.groupby("tier")}
    guard = _boot(np.asarray(diffs, dtype=float), n_boot, seed)
    guard = {"mean_diff": guard["mean"] if n_gw else 0.0,
             "lo": guard["lo"] if n_gw else 0.0, "hi": guard["hi"] if n_gw else 0.0,
             "n_gw": n_gw}
    if n_gw < MIN_GWS:
        verdict = "INSUFFICIENT"
    else:
        verdict = "KEEP" if primary["lo"] > 0 and guard["hi"] >= 0 else "DROP"
    return {"n_gw": n_gw, "primary": primary, "per_tier": per_tier, "guard": guard,
            "verdict": verdict}
