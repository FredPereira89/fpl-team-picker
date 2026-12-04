#!/usr/bin/env python3
"""Score the team-news sweep against what happened.

For every gameweek that has a sweep log (data/news_log/gw{n}.jsonl) and whose
fixtures are all final, compares P(start) with the sweep to P(start) without
it (Brier, paired bootstrap), checks the picked XI + captain did not lose
points, and prints the verdict: INSUFFICIENT until 8 gameweeks are scored.
The result is appended to data/news_log/scores.jsonl.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fpl.backtest import manifest
from fpl.backtest.ledger import actuals_from_summaries, gameweek_is_final
from fpl.backtest.news_score import MIN_GWS, score_news
from fpl.config import load_config
from fpl.data.cache import Cache, data_complete_after
from fpl.data.client import FplClient
from fpl.data.news_log import LOG_DIR, read_log

ROOT = Path(__file__).parent.parent
DATA_ROOT = ROOT / "data"


def logged_gameweeks(root: Path) -> list[int]:
    return sorted(int(p.stem[2:]) for p in (root / LOG_DIR).glob("gw*.jsonl")
                  if p.stem[2:].isdigit())


def _fmt(r: dict) -> str:
    return (f"{r['mean']:+.4f}  [{r['lo']:+.4f}, {r['hi']:+.4f}]  n={r['n']}"
            if r["n"] else "n=0")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Score the team-news sweep")
    ap.add_argument("--gw", type=int, default=None,
                    help="score only this gameweek (default: every logged, final one)")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = ap.parse_args()

    gws = logged_gameweeks(DATA_ROOT)
    if args.gw is not None:
        gws = [g for g in gws if g == args.gw]
    if not gws:
        print("No sweep log found. Run the team-news sweep, then run_gameweek.py.")
        return 1

    cfg = load_config(args.config)
    client = FplClient(Cache(DATA_ROOT / "cache"), ttl_hours=cfg.cache_ttl_hours,
                       fetch_workers=cfg.fetch_workers,
                       fetch_rate_per_s=cfg.fetch_rate_per_s)
    fixtures = client.fixtures()
    not_before = data_complete_after(fixtures)

    versions, actuals_by_gw, skipped = {}, {}, []
    for gw in gws:
        chosen = manifest.select_version(DATA_ROOT, gw)
        if chosen is None:
            skipped.append((gw, "no forecast in the ledger"))
        elif not gameweek_is_final(fixtures, gw):
            skipped.append((gw, "not final yet"))
        else:
            versions[gw] = chosen["version"]
    ids = sorted({int(r["player_id"]) for gw in versions for r in read_log(DATA_ROOT, gw)})
    summaries = client.element_summaries(ids, not_before=not_before) if ids else {}
    for gw in versions:
        actuals_by_gw[gw] = actuals_from_summaries(summaries, gw)

    out = score_news(DATA_ROOT, list(versions), actuals_by_gw, versions)
    for gw, why in skipped:
        print(f"GW{gw} skipped: {why}")
    print(f"\nScored GWs: {out['n_gw']} (verdict needs {MIN_GWS})")
    print(f"Brier improvement (sweep helps if > 0): {_fmt(out['primary'])}")
    for tier, r in sorted(out["per_tier"].items()):
        print(f"  {tier}: {_fmt(r)}")
    g = out["guard"]
    print(f"XI+captain points, with - without, per GW: {g['mean_diff']:+.2f} "
          f"[{g['lo']:+.2f}, {g['hi']:+.2f}] over {g['n_gw']} GWs")
    print(f"VERDICT: {out['verdict']}")

    path = DATA_ROOT / LOG_DIR / "scores.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"scored_at": datetime.now(timezone.utc).isoformat(),
                             "gws": list(versions), **out}, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
