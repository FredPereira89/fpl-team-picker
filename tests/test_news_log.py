"""The sweep's audit trail: what was considered, what was applied, what it did."""
import pandas as pd

from fpl.data.news_log import (counterfactual_frame, log_rows, read_counterfactual,
                               read_log, write_counterfactual, write_log)

URL = "https://example.com/n"


def mins(p1, p2):
    return pd.DataFrame({"player_id": [1, 2], "p_start": [p1, p2]})


def entry(**kw):
    base = {"p_start_override": 0.9, "weight": 0.85, "tier": "T1", "url": URL,
            "checked_at": "2026-12-04T09:20:00Z", "origin": "sweep"}
    base.update(kw)
    return base


def rows(news, considered=(1, 2), superseded=(), with_=(0.8, 0.4), without=(0.5, 0.4)):
    return log_rows(gw=14, forecast_version="V1", sweep_id="S1",
                    considered=list(considered), news=news, superseded=list(superseded),
                    minutes_with=mins(*with_), minutes_without=mins(*without))


def test_log_rows_include_candidates_without_overrides():
    out = {r["player_id"]: r for r in rows({1: entry()})}
    assert sorted(out) == [1, 2]
    assert out[2]["tier"] is None
    assert out[2]["p_start_model"] == out[2]["p_start_final"]


def test_row_carries_counterfactual_and_final():
    r = {r["player_id"]: r for r in rows({1: entry()})}[1]
    assert r["p_start_model"] == 0.5 and r["p_start_final"] == 0.8
    assert r["weight"] == 0.85 and r["url"] == URL and r["tier"] == "T1"
    assert r["p_start_override"] == 0.9 and r["retrieved_at"] == "2026-12-04T09:20:00Z"
    assert r["gw"] == 14 and r["sweep_id"] == "S1" and r["forecast_version"] == "V1"
    assert r["superseded"] is False


def test_superseded_entry_logged_not_applied():
    """A manual override beat this sweep entry; the sweep still gets a row."""
    same = (0.5, 0.4)   # a manual entry sits in both arms, so they cannot differ
    out = {r["player_id"]: r for r in rows({}, considered=[2], superseded=[1],
                                           with_=same, without=same)}
    assert out[1]["superseded"] is True
    assert out[1]["p_start_model"] == out[1]["p_start_final"]


def test_write_log_appends_and_round_trips(tmp_path):
    a, b = rows({1: entry()}), rows({}, considered=[1])
    write_log(tmp_path, 14, a)
    write_log(tmp_path, 14, b)
    assert read_log(tmp_path, 14) == a + b
    assert read_log(tmp_path, 15) == []


def test_counterfactual_round_trip(tmp_path):
    xp_with = pd.DataFrame({"player_id": [1, 2], "position": ["MID", "DEF"],
                            "xp_next1": [5.0, 3.0]})
    xp_without = pd.DataFrame({"player_id": [1, 2], "position": ["MID", "DEF"],
                               "xp_next1": [4.0, 3.0]})
    frame = counterfactual_frame(mins(0.8, 0.4), mins(0.5, 0.4), xp_with, xp_without)
    assert list(frame.columns) == ["player_id", "position", "p_start_with",
                                   "p_start_without", "xp_next1_with", "xp_next1_without"]
    path = write_counterfactual(tmp_path, 14, "V1", frame)
    assert path.parent.name == "counterfactual"
    pd.testing.assert_frame_equal(read_counterfactual(tmp_path, 14, "V1"), frame)
    assert read_counterfactual(tmp_path, 14, "nope") is None
