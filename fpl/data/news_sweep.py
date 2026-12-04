"""The automated team-news sweep file, validated without ever raising.

`data/news_sweep.yaml` is written each week by the team-news-sweep skill from
web search, so it is untrusted input. A bad entry is rejected and reported; a
bad file is ignored whole. Neither may stop a live run before the deadline --
unlike the hand-written `overrides.yaml`, whose loader rightly raises.

Valid entries come out in the shape `minutes_model` already blends, plus a
per-entry `weight` taken from config by tier (the file cannot choose its own)
and `origin: "sweep"`, the marker the counterfactual run uses to take them out.
"""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .overrides import override_age_hours

MAX_QUOTE = 200
# A "he is out" call on a player FPL still shows as healthy is the costliest
# mistake a misread can make: it benches an owned starter. It needs a second
# independent mention, or the club itself as the source.
OUT_THRESHOLD = 0.05


@dataclass
class SweepCheck:
    sweep_id: str | None = None
    gw: int | None = None
    considered: list[int] = field(default_factory=list)
    entries: dict[int, dict] = field(default_factory=dict)
    rejected: list[tuple[object, str]] = field(default_factory=list)
    error: str | None = None


def _ints(values) -> list[int]:
    out = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def check_sweep(path: Path, gw: int, players: pd.DataFrame, weights: dict[str, float],
                max_age_hours: float | None = None,
                now: datetime | None = None) -> SweepCheck:
    """Validate `path` for gameweek `gw`. Never raises."""
    p = Path(path)
    if not p.exists():
        return SweepCheck()
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as exc:  # unreadable bytes or invalid YAML
        return SweepCheck(error=f"{p.name} could not be read: {str(exc)[:120]}")
    if raw is None:
        return SweepCheck()
    if not isinstance(raw, dict):
        return SweepCheck(error=f"{p.name} is not a mapping; ignored")

    try:
        file_gw = None if raw.get("gw") is None else int(raw["gw"])
    except (TypeError, ValueError):
        file_gw = None
    if file_gw != int(gw):
        return SweepCheck(
            error=f"{p.name} is for GW {raw.get('gw')}, this run is GW {int(gw)}; "
                  f"ignored")

    result = SweepCheck(sweep_id=None if raw.get("sweep_id") is None else str(raw["sweep_id"]),
                        gw=int(gw), considered=_ints(raw.get("considered")))
    status = {int(r.player_id): str(r.status) for r in players.itertuples()}
    items = raw.get("overrides")
    for item in items if isinstance(items, list) else []:
        reason = _reject_reason(item, int(gw), status, weights)
        if reason:
            result.rejected.append((item, reason))
            continue
        pid = int(item["player_id"])
        url = str(item["url"]).strip()
        quote = str(item.get("quote") or "")
        retrieved = item.get("retrieved_at")
        age = override_age_hours(retrieved, now)
        result.entries[pid] = {
            "p_start_override": float(item["p_start_override"]),
            "note": quote,
            "source": url,
            "until_gw": int(gw),
            "checked_at": None if retrieved is None else str(retrieved),
            "age_hours": age,
            "stale": max_age_hours is not None and (age is None or age > float(max_age_hours)),
            "weight": float(weights[str(item["tier"])]),
            "tier": str(item["tier"]),
            "url": url,
            "quote": quote,
            "origin": "sweep",
        }
    return result


def _reject_reason(item, gw: int, status: dict[int, str], weights: dict) -> str | None:
    if not isinstance(item, dict):
        return "entry is not a mapping"
    try:
        pid = int(item.get("player_id"))
    except (TypeError, ValueError):
        return "player_id is not an integer"
    if pid not in status:
        return f"unknown player_id {pid}"
    if str(item.get("tier")) not in weights:
        return f"unknown tier {item.get('tier')!r}"
    try:
        prob = float(item.get("p_start_override"))
    except (TypeError, ValueError):
        return "probability is not a number"
    if not 0.0 <= prob <= 1.0:
        return f"probability {prob} outside 0..1"
    if not str(item.get("url") or "").strip():
        return "missing url"
    try:
        if int(item.get("until_gw")) != gw:
            return f"until_gw {item.get('until_gw')} is not the current GW {gw}"
    except (TypeError, ValueError):
        return f"until_gw {item.get('until_gw')!r} is not the current GW {gw}"
    if len(str(item.get("quote") or "")) > MAX_QUOTE:
        return f"quote over {MAX_QUOTE} characters"
    if prob <= OUT_THRESHOLD and status[pid] == "a":
        try:
            mentions = int(item.get("mentions", 1))
        except (TypeError, ValueError):
            mentions = 1
        if mentions < 2 and not bool(item.get("club_source", False)):
            return ("'out' on a player FPL shows as available needs mentions >= 2 "
                    "or club_source")
    return None


def merge_news(manual: dict[int, dict],
               sweep: dict[int, dict]) -> tuple[dict[int, dict], list[int]]:
    """Manual entries win. Returns the merged dict and the sweep ids they beat."""
    merged = dict(sweep)
    superseded = sorted(pid for pid in sweep if pid in manual)
    merged.update(manual)
    return merged, superseded


def candidate_ids(xp: pd.DataFrame, squad_ids: list[int], top_n: int = 60) -> list[int]:
    """Who a sweep should look at: the squad, the best projections, the flagged."""
    ids = {int(i) for i in squad_ids}
    ids.update(int(i) for i in xp.nlargest(int(top_n), "xp_next1")["player_id"])
    if "flags" in xp.columns:
        for pid, flags in zip(xp["player_id"], xp["flags"]):
            # flags may be a list, an ndarray (even 0-d) or NaN depending on how
            # the frame was built or round-tripped through parquet
            if any("unused in his last" in str(f) or str(f).startswith("Doubtful")
                   for f in np.atleast_1d(flags)):
                ids.add(int(pid))
    return sorted(ids)


def apply_sweep(path: Path, gw: int, players: pd.DataFrame, weights: dict[str, float],
                manual: dict[int, dict], max_age_hours: float | None = None,
                now: datetime | None = None):
    """What the runner does with a sweep file: (news, sweep_meta, lines to print).

    `news` is the manual overrides plus the sweep's, manual winning. `sweep_meta`
    is None when there is no usable sweep for this gameweek, and then the run
    writes no log -- a sweep that considered players and changed none still
    gets one, because those rows are the control group.
    """
    check = check_sweep(path, gw, players, weights, max_age_hours, now)
    lines = []
    if check.error:
        lines.append(f"WARNING: team-news sweep ignored — {check.error}")
    for item, reason in check.rejected:
        who = item.get("player_id") if isinstance(item, dict) else "?"
        lines.append(f"WARNING: sweep entry for player {who} rejected — {reason}")
    if check.gw is None:
        return dict(manual), None, lines

    news, superseded = merge_news(manual, check.entries)
    for pid in superseded:
        lines.append(f"Sweep: player {pid} skipped — a manual override takes precedence")
    for pid, e in sorted(check.entries.items()):
        if pid in superseded:
            continue
        stale = " STALE" if e["stale"] else ""
        lines.append(f"Sweep: player {pid} p_start -> {e['p_start_override']} "
                     f"[{e['tier']}] (weight {e['weight']}){stale} — {e['quote']}")
    if check.entries:
        lines.append("Team-news sweep is a CHALLENGER until 8 gameweeks are scored "
                     "(data/news_log).")
    meta = {"sweep_id": check.sweep_id, "considered": check.considered,
            "superseded": superseded}
    return news, meta, lines
