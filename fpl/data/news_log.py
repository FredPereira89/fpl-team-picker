"""Audit trail for the team-news sweep.

Past news was never archived, so the sweep cannot be backtested -- only
forward-tested. That makes this log half the deliverable: every candidate the
sweep considered (including those it left alone), what the model said without
the sweep, what it said with it, and the evidence behind any change.

Layout under `<root>/news_log/`:
    gw{N}.jsonl                          append-only, one row per player
    counterfactual/gw{N}_{version}.parquet   both arms, keyed to the forecast
                                             version in the ledger manifest
"""
import json
from pathlib import Path

import pandas as pd

LOG_DIR = "news_log"
CF_DIR = "counterfactual"


def counterfactual_frame(minutes_with: pd.DataFrame, minutes_without: pd.DataFrame,
                         xp_with: pd.DataFrame, xp_without: pd.DataFrame) -> pd.DataFrame:
    """Both arms side by side, one row per player in `xp_with`."""
    out = xp_with[["player_id", "position"]].copy()
    out["player_id"] = out["player_id"].astype(int)

    def col(frame: pd.DataFrame, name: str, new: str) -> pd.Series:
        s = frame.set_index(frame["player_id"].astype(int))[name]
        return out["player_id"].map(s).rename(new)

    out["p_start_with"] = col(minutes_with, "p_start", "p_start_with")
    out["p_start_without"] = col(minutes_without, "p_start", "p_start_without")
    out["xp_next1_with"] = col(xp_with, "xp_next1", "xp_next1_with")
    out["xp_next1_without"] = col(xp_without, "xp_next1", "xp_next1_without")
    return out.reset_index(drop=True)


def log_rows(*, gw: int, forecast_version: str, sweep_id: str, considered: list[int],
             news: dict[int, dict], superseded: list[int], minutes_with: pd.DataFrame,
             minutes_without: pd.DataFrame) -> list[dict]:
    """One row per candidate, whether or not the sweep gave it an override."""
    with_ = dict(zip(minutes_with["player_id"].astype(int), minutes_with["p_start"]))
    without = dict(zip(minutes_without["player_id"].astype(int), minutes_without["p_start"]))
    applied = {int(pid): e for pid, e in news.items() if e.get("origin") == "sweep"}
    ids = sorted({int(i) for i in considered} | set(applied) | {int(i) for i in superseded})
    out = []
    for pid in ids:
        e = applied.get(pid)
        beaten = pid in {int(i) for i in superseded}
        out.append({
            "gw": int(gw), "forecast_version": str(forecast_version),
            "sweep_id": None if sweep_id is None else str(sweep_id), "player_id": pid,
            "tier": None if e is None else e.get("tier"),
            "p_start_model": _num(without.get(pid)),
            "p_start_final": _num(with_.get(pid)),
            "p_start_override": None if e is None else float(e["p_start_override"]),
            "weight": None if e is None else float(e["weight"]),
            "url": None if e is None else e.get("url"),
            "retrieved_at": None if e is None else e.get("checked_at"),
            "superseded": beaten,
        })
    return out


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def write_log(root: Path, gw: int, rows: list[dict]) -> Path:
    path = Path(root) / LOG_DIR / f"gw{int(gw)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return path


def read_log(root: Path, gw: int) -> list[dict]:
    path = Path(root) / LOG_DIR / f"gw{int(gw)}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _cf_path(root: Path, gw: int, forecast_version: str) -> Path:
    return Path(root) / LOG_DIR / CF_DIR / f"gw{int(gw)}_{forecast_version}.parquet"


def write_counterfactual(root: Path, gw: int, forecast_version: str,
                         frame: pd.DataFrame) -> Path:
    path = _cf_path(root, gw, forecast_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def read_counterfactual(root: Path, gw: int, forecast_version: str) -> pd.DataFrame | None:
    path = _cf_path(root, gw, forecast_version)
    return pd.read_parquet(path) if path.exists() else None
