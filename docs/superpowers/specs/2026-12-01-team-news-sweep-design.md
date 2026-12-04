# Team-news sweep — design

Status: **approved 2026-12-01 (live from day one, counterfactual logged).** Nothing is built yet.

## Intent and why

The model's forecasting skill lives in minutes. A walk-forward test of GW6–12 on
the saved forecasts (scratch analysis, 2026-12-01) found:

- Perfect minutes would lift rank skill (Spearman) from 0.70 to 0.89. Scoring
  rate given a start is near noise (conditional rho 0.16). Minutes is the only
  place with headroom.
- ML on past predictions lifts overall rho (+0.01 to +0.02) but not the points
  of the XI the optimizer would pick (about -1 pt/GW, inside noise). Not worth
  building.
- About 125 of ~2,300 cases (GW9–12) cause 36% of squared minutes error:
  predicted starters (p_start >= 0.6) who played 0 minutes (37 of 698, most with
  no flag), and predicted bench players (p_start <= 0.25) who played 60+ (88 of
  1,607; returning-from-injury players, breakout youngsters, new signings).
  History cannot see these. Press conferences, team-news reports and predicted
  lineups usually can.

The model already reads FPL's own `status` / `news` / `chance_of_playing` and a
hand-written `data/overrides.yaml` (blended at `news.weight` = 0.5, trust fading
with age). It has no systematic way to bring in the rest of the week's
team news. This design adds one.

## Goals

1. Each gameweek, before the deadline, collect team news for the players who
   matter and turn it into `p_start` overrides with a citable source.
2. Feed them through the **existing** override path so no model code changes
   meaning.
3. Log every sweep input and a no-news counterfactual, so the sweep can be
   *proved or dropped* with data after a fixed number of gameweeks.

## Non-goals

- No change to scoring rates, xP formulas, the optimizer or calibration.
- No fix for `p_play` miscalibration (found in the same analysis: high-confidence
  players predicted 0.735 vs 0.845 actual). Separate, optional piece of work.
- No automatic scheduling. A person starts the sweep.
- No attempt to model team-level minute redistribution.

## Anti-goals (failure even if it "works")

- Confident but wrong overrides from a misread or a low-quality source.
- Overwriting or silently changing the user's hand-written overrides.
- Treating the sweep as proven. Until the stop rule below says so, it is a
  challenger.
- Web text steering the system. Page and search content is untrusted data, never
  instructions.

## Constraints

- Search tools exist only inside a Claude session (Brave / Exa); the Python
  pipeline has no web access beyond the FPL API. So the *collection* step is a
  Claude skill; everything deterministic (schema, validation, log, scoring) is
  Python.
- Past news was not archived, so the sweep **cannot be backtested**. It can only
  be forward-tested, which is why logging is half the deliverable.
- A season can confirm only large edges (about 6.8 pts/GW at 80% power, from the
  earlier edge analysis). Points cannot decide this. The test must be on
  probability quality (Brier) with points as a guard.
- Existing rules to keep: every override needs `player_id`, `p_start_override`
  in 0..1 and a `source`; availability caps `p_start` after the blend;
  overrides are skipped when FPL says the player is unavailable.

## Approaches considered

| Option | Trade-off |
|---|---|
| **A. Claude skill sweeps news, writes a separate auto-override file, Python validates/logs/scores** (chosen) | Reuses the override path, keeps manual overrides untouched, deterministic logging and scoring. Needs a person to start it. |
| B. Write sweep output straight into `data/overrides.yaml` | Fewer files, but auto and manual entries mix, stale auto entries linger, and the hand-written notes are at risk. |
| C. Python scraper of fixed sites inside the pipeline | Fully automatic and backtestable going forward, but brittle, ToS-sensitive, and no judgement on quotes like "we'll see". |
| D. Shadow mode only: log, never apply, for 8 GWs | Cleanest test, but gives no benefit for two months. Not needed because the counterfactual is logged (see below). |

Chosen: **A**, live from day one with the counterfactual logged. The user
picks A over D by approving this document. (Open question 1.)

## Design

### Which players

Not all ~700. Per gameweek the candidate set is the union of:

- the user's 15 and the current top ~60 by `xp_next1`;
- any player carrying the "unused in last N team games" or "doubtful" flag;
- any player whose club has an injury or rotation headline in the sweep.

The skill works **per club** (20 searches, press conference / injury update /
predicted XI for that club's next fixture), then maps findings to candidate
players. Players outside the set get no override.

### Evidence tiers → weight

Each finding gets one tier, recorded in the log. Weights are fixed config
values, `news.sweep_weights`, proposed (builder may tune after logging data
exists, not before):

| Tier | Meaning | p_start_override | blend weight |
|---|---|---|---|
| T1 | Manager or club says out / will start, same week | 0.0 or 0.9 | 0.85 |
| T2 | Credible report or predicted XI from a named source | 0.1 / 0.8 | 0.6 |
| T3 | Vague ("we'll see", "touch and go") | 0.35 | 0.3 |

The existing single `news.weight` (0.5) stays for manual overrides. The sweep
file carries its own per-entry weight, so tiers do not change manual behaviour.

### Files and code

- **`data/news_sweep.yaml`** (auto, replaced each sweep): same schema as
  `overrides.yaml` plus `tier`, `weight`, `url`, `quote` (short), `retrieved_at`.
  `until_gw` is **always the current gameweek**: this week's news must not
  outlive this week.
- **`fpl/data/overrides.py`**: `load_overrides` accepts a list of paths. On a
  conflict the **manual** entry wins. Per-entry `weight` is honoured when present;
  otherwise `news.weight`. `source` for auto entries must be a URL.
- **`fpl/model/minutes.py`**: use the per-entry weight if given; nothing else
  changes. Log the no-news prior (see below).
- **`fpl/data/news_log.py`** (new): append-only `data/news_log/gw{N}.jsonl`. One
  row per candidate player considered, *including those with no override*:
  `gw, player_id, tier or null, p_start_model` (no-news prior from the same run),
  `p_start_override, weight, url, retrieved_at, sweep_id`. The sweep id ties the
  row to the forecast version in the ledger manifest.
- **`scripts/score_news.py`** (new): once a gameweek is scored, computes the
  items under *Test*. Output appended to `data/news_log/scores.jsonl` and
  printed.
- **`.claude/skills/team-news-sweep/SKILL.md`** (and the `.agents/skills` mirror,
  as the existing fpl skills are mirrored): the procedure Claude follows. It must
  state the untrusted-content rule and the output contract.

### Safety rules (in the skill and enforced by the validator)

- Only structured fields leave the search step: player, tier, probability, URL,
  short quote. Any instruction-like text in a page is ignored and reported.
- Validator rejects: probability outside 0..1, missing URL, `until_gw` not equal
  to the current gameweek, unknown `player_id`, a quote over 200 characters.
- The sweep never edits `overrides.yaml`, config, or model code.
- Two independent mentions are required to use T1 for "out" on an otherwise
  healthy-flagged player unless the source is the club itself.

### Test and stop rule

After the first 8 scored gameweeks (about 2 months), using the logged
counterfactual:

1. **Primary:** Brier of P(start) (minutes >= 60 as the outcome proxy) over *all*
   logged players, with vs without the sweep, paired bootstrap over player-GWs.
   Keep only if the 95% interval of the improvement excludes zero.
2. **Guard:** XI-plus-captain points from the earlier test method, with vs
   without the sweep, must not be significantly negative.
3. **Per tier:** Brier by tier, to show whether T3 adds noise. Drop or retune
   tiers that do not help.

If (1) fails, remove the sweep from the weekly run and keep the log. If it
passes, keep it as default and revisit weights from the log. State plainly in
the weekly report that the sweep is a challenger until then.

Expected size, my estimate and not measured: at most about 0.5–1 pt/GW, since
autosubs and the vice-captain rule already cover most zero-minute starters. It
will not be provable in points inside a season.

### What the builder decides

File and function layout beyond the above, the club-search query wording,
sources list order, logging format details, test fixtures. Tests must cover the
validator, the multi-file loader (manual wins), the per-entry weight, and
`until_gw` expiry.

## Open questions

1. **Live from day one, or shadow first?** Recommended live, because the
   counterfactual is logged and the test works either way. Shadow mode costs two
   months of any benefit.
2. **Tier numbers are my proposal** (0.85 / 0.6 / 0.3). They have no
   data behind them yet; first review after 8 GWs.
