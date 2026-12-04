#!/usr/bin/env python3
"""List who a team-news sweep should look at for a gameweek.

The squad (data/state.json), the best projections and anyone flagged as
doubtful or unused, taken from the latest recorded forecast. One per line:
id, name, club, position, in-squad marker, flags.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fpl.backtest.ledger import available_gameweeks, load_predictions
from fpl.data.news_sweep import candidate_ids

ROOT = Path(__file__).parent.parent
DATA_ROOT = ROOT / "data"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gw", type=int, required=True, help="the gameweek being swept")
    ap.add_argument("--top", type=int, default=60, help="best-projected players to include")
    args = ap.parse_args()

    recorded = available_gameweeks(DATA_ROOT)
    if not recorded:
        print("No forecast recorded yet. Run run_gameweek.py once first.")
        return 1
    # The sweep runs before this gameweek's own forecast exists, so fall back
    # to the latest one on record.
    gw = args.gw if args.gw in recorded else max(recorded)
    xp = load_predictions(gw, DATA_ROOT)
    state_path = DATA_ROOT / "state.json"
    squad = ([int(i) for i in json.loads(state_path.read_text(encoding="utf-8")).get("squad", [])]
             if state_path.exists() else [])

    ids = candidate_ids(xp, squad, top_n=args.top)
    print(f"# GW{args.gw} sweep candidates ({len(ids)}), from the GW{gw} forecast")
    rows = xp.set_index(xp["player_id"].astype(int))
    for pid in ids:
        if pid not in rows.index:
            print(f"{pid}\t(not in forecast)\t\t\t{'squad' if pid in squad else ''}\t")
            continue
        r = rows.loc[pid]
        flags = "; ".join(str(f) for f in list(r.get("flags") if r.get("flags") is not None else []))
        print(f"{pid}\t{r['web_name']}\t{r['team']}\t{r['position']}\t"
              f"{'squad' if pid in squad else ''}\t{flags}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
