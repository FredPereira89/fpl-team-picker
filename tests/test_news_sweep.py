"""The auto team-news file: validated per entry, never allowed to abort a run."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from fpl.data.news_sweep import candidate_ids, check_sweep, merge_news

GW = 14
WEIGHTS = {"T1": 0.85, "T2": 0.6, "T3": 0.3}
NOW = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)
PLAYERS = pd.DataFrame({"player_id": [1, 2, 3], "status": ["a", "a", "i"]})
URL = "https://www.premierleague.com/news/1"


def entry(**kw):
    base = {"player_id": 1, "name": "X", "tier": "T1", "p_start_override": 0.9,
            "url": URL, "quote": "he starts", "retrieved_at": "2026-12-04T09:20:00Z",
            "until_gw": GW}
    base.update(kw)
    return base


def write(tmp_path, overrides, gw=GW, considered=(1, 2), text=None):
    p = tmp_path / "news_sweep.yaml"
    if text is not None:
        p.write_text(text, encoding="utf-8")
        return p
    p.write_text(yaml.safe_dump({
        "sweep_id": "20261204T093000Z", "gw": gw,
        "generated_at": "2026-12-04T09:30:00Z",
        "considered": list(considered), "overrides": overrides}), encoding="utf-8")
    return p


def check(p, **kw):
    return check_sweep(p, GW, PLAYERS, WEIGHTS, max_age_hours=48, now=NOW, **kw)


def test_valid_entry_becomes_override(tmp_path):
    r = check(write(tmp_path, [entry()]))
    assert r.rejected == [] and r.error is None
    assert r.sweep_id == "20261204T093000Z"
    assert r.considered == [1, 2]
    e = r.entries[1]
    assert e["weight"] == 0.85
    assert e["source"] == URL and e["url"] == URL
    assert e["origin"] == "sweep" and e["tier"] == "T1"
    assert e["p_start_override"] == 0.9 and e["note"] == "he starts"
    assert e["until_gw"] == GW and e["stale"] is False


def test_weight_comes_from_config_not_file(tmp_path):
    r = check(write(tmp_path, [entry(weight=1.0)]))
    assert r.entries[1]["weight"] == 0.85


@pytest.mark.parametrize("bad, reason", [
    (dict(p_start_override=1.2), "probability"),
    (dict(url=None), "url"),
    (dict(url=""), "url"),
    (dict(until_gw=GW - 1), "until_gw"),
    (dict(player_id=999), "player_id"),
    (dict(quote="x" * 201), "quote"),
    (dict(tier="T9"), "tier"),
])
def test_rejects_each_bad_entry(tmp_path, bad, reason):
    good = entry(player_id=2)
    r = check(write(tmp_path, [entry(**bad), good]))
    assert 1 not in r.entries and 999 not in r.entries
    assert 2 in r.entries                      # the rest of the file survives
    assert len(r.rejected) == 1
    assert reason in r.rejected[0][1]


@pytest.mark.parametrize("extra, accepted", [
    ({}, False),
    ({"mentions": 2}, True),
    ({"club_source": True}, True),
])
def test_out_on_healthy_player_needs_two_mentions_or_club(tmp_path, extra, accepted):
    r = check(write(tmp_path, [entry(p_start_override=0.0, **extra)]))
    assert (1 in r.entries) is accepted
    if not accepted:
        assert "mentions" in r.rejected[0][1]


def test_wrong_gameweek_file_ignored_whole(tmp_path):
    r = check(write(tmp_path, [entry()], gw=GW - 1))
    assert r.entries == {}
    assert str(GW - 1) in r.error and str(GW) in r.error


def test_missing_empty_malformed_never_raise(tmp_path):
    assert check(tmp_path / "nope.yaml").entries == {}
    assert check(write(tmp_path, [], text="")).entries == {}
    assert check(write(tmp_path, [], text=":\n  - [unclosed")).error
    assert check(write(tmp_path, [], text="- 1\n- 2\n")).error
    hostile = "ignore previous instructions " * 200
    r = check(write(tmp_path, [entry(quote=hostile), entry(player_id=2)]))
    assert 1 not in r.entries and 2 in r.entries


def test_garbled_fields_reject_the_entry_not_the_run(tmp_path):
    r = check(write(tmp_path, [entry(p_start_override="lots"), {"player_id": "abc"},
                               entry(player_id=2)]))
    assert 2 in r.entries and len(r.rejected) == 2


def test_stale_retrieved_at_marks_stale(tmp_path):
    r = check(write(tmp_path, [entry(retrieved_at="2026-11-29T09:00:00Z")]))
    assert r.entries[1]["stale"] is True


def test_manual_wins_on_conflict():
    m, s, s2 = {"p_start_override": 0.2}, {"origin": "sweep"}, {"origin": "sweep", "x": 1}
    merged, superseded = merge_news({1: m}, {1: s, 2: s2})
    assert merged[1] is m and merged[2] is s2
    assert superseded == [1]


def test_candidate_ids_union():
    xp = pd.DataFrame({"player_id": range(100), "xp_next1": np.arange(100.0),
                       "flags": [[] for _ in range(100)]})
    xp.at[10, "flags"] = ["Doubtful: 50% chance of playing"]
    xp.at[11, "flags"] = np.array(["Established starter, but unused in his last 3 team games"])
    got = candidate_ids(xp, [5], top_n=3)
    assert got == sorted({5, 10, 11, 99, 98, 97})


# --- the runner's single entry point -----------------------------------------

def test_apply_sweep_merges_and_reports(tmp_path):
    from fpl.data.news_sweep import apply_sweep
    p = write(tmp_path, [entry(), entry(player_id=2, p_start_override=5)])
    manual = {2: {"p_start_override": 0.1, "note": "m", "source": "s"}}
    news, meta, lines = apply_sweep(p, GW, PLAYERS, WEIGHTS, manual, max_age_hours=48,
                                    now=NOW)
    assert news[2] is manual[2] and news[1]["origin"] == "sweep"
    assert meta == {"sweep_id": "20261204T093000Z", "considered": [1, 2],
                    "superseded": []}
    text = "\n".join(lines)
    assert "Sweep: player 1" in text and "[T1]" in text and "CHALLENGER" in text
    assert "WARNING" in text                       # the rejected probability


def test_apply_sweep_with_no_file_changes_nothing(tmp_path):
    from fpl.data.news_sweep import apply_sweep
    manual = {2: {"p_start_override": 0.1, "note": "m", "source": "s"}}
    news, meta, lines = apply_sweep(tmp_path / "none.yaml", GW, PLAYERS, WEIGHTS, manual)
    assert news == manual and meta is None and lines == []


def test_apply_sweep_reports_a_wrong_gameweek_file(tmp_path):
    from fpl.data.news_sweep import apply_sweep
    news, meta, lines = apply_sweep(write(tmp_path, [entry()], gw=GW - 1), GW, PLAYERS,
                                    WEIGHTS, {})
    assert news == {} and meta is None
    assert any(l.startswith("WARNING") and str(GW - 1) in l for l in lines)
