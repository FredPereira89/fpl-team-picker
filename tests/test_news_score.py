"""Scoring the sweep: Brier primary, XI guard, per tier, stop rule."""
import numpy as np
import pandas as pd
import pytest

from fpl.backtest.news_score import brier_improvement, pick_xi, score_news, xi_points
from fpl.data.news_log import write_counterfactual, write_log

POS = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3          # a 15-man squad


def test_brier_improvement_positive_when_override_helps():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.5, 200).astype(float)
    p_without = np.full(200, 0.5)
    p_with = p_without.copy()
    p_with[:40] = y[:40] * 0.8 + (1 - y[:40]) * 0.2
    r = brier_improvement(p_with, p_without, y)
    assert r["lo"] > 0 and r["mean"] > 0 and r["n"] == 200


def test_brier_improvement_zero_when_identical():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.7, 0.2, 0.6, 0.4])
    r = brier_improvement(p, p, y)
    assert r["mean"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_brier_improvement_of_nothing_is_not_a_number_not_an_error():
    r = brier_improvement(np.array([]), np.array([]), np.array([]))
    assert r["n"] == 0 and np.isnan(r["mean"])


def _squad(scores):
    return pd.DataFrame({"player_id": range(1, 16), "position": POS, "s": scores})


def test_pick_xi_respects_formation():
    # the best eleven by score alone would be 1 GKP + 5 DEF + ... but make DEF
    # dominate: all five DEF and both GKP outscore everyone else
    scores = [50, 1] + [40, 39, 38, 37, 36] + [5, 4, 3, 2, 1] + [30, 20, 10]
    xi, cap = pick_xi(_squad(scores), "s")
    frame = _squad(scores).set_index("player_id")
    pos = frame.loc[xi, "position"].value_counts().to_dict()
    assert len(xi) == 11 and len(set(xi)) == 11
    assert pos["GKP"] == 1 and pos["DEF"] <= 5 and 2 <= pos["MID"] <= 5
    assert 1 <= pos["FWD"] <= 3
    assert cap == max(xi, key=lambda i: frame.loc[i, "s"])


def test_pick_xi_never_exceeds_three_forwards():
    scores = [9, 1] + [1] * 5 + [1] * 5 + [100, 99, 98]
    xi, _ = pick_xi(_squad(scores), "s")
    assert _squad(scores).set_index("player_id").loc[xi, "position"].eq("FWD").sum() == 3


def test_xi_points_counts_captain_twice():
    frame = _squad(list(range(15, 0, -1)))
    xi, cap = pick_xi(frame, "s")
    actual = {i: float(i) for i in range(1, 16)}
    assert xi_points(frame, "s", actual) == sum(actual[i] for i in xi) + actual[cap]


def test_xi_points_gives_a_blank_player_zero():
    frame = _squad(list(range(15, 0, -1)))
    assert xi_points(frame, "s", {}) == 0.0


# --- the scorer ---------------------------------------------------------------

def _gw(root, gw, version="V", p_final=None, p_model=0.5, xp_with=None, xp_without=None,
        tier="T1", extra_rows=()):
    """Log + counterfactual + actuals for one gameweek of 15 players."""
    ids = list(range(1, 16))
    mins = [90 if i % 2 else 0 for i in ids]
    y = [float(m >= 60) for m in mins]
    pf = p_final or (lambda yy: 0.9 * yy + 0.05)
    rows = [{"gw": gw, "forecast_version": version, "sweep_id": "S", "player_id": i,
             "tier": tier, "p_start_model": p_model, "p_start_final": pf(yy),
             "p_start_override": 0.9, "weight": 0.85, "url": "u", "retrieved_at": None,
             "superseded": False} for i, yy in zip(ids, y)] + list(extra_rows)
    write_log(root, gw, rows)
    actual = {i: float(10 - abs(i - 8)) * (1 + gw / 10) for i in ids}
    if xp_with is not None:
        write_counterfactual(root, gw, version, pd.DataFrame({
            "player_id": ids, "position": POS,
            "p_start_with": 0.5, "p_start_without": 0.5,
            "xp_next1_with": xp_with(actual), "xp_next1_without": xp_without(actual)}))
    acts = pd.DataFrame({"player_id": ids, "actual": [actual[i] for i in ids],
                         "minutes": mins, "fixture_count": 1})
    return acts


def _world(root, n_gw, **kw):
    gws = list(range(10, 10 + n_gw))
    acts = {g: _gw(root, g, **kw) for g in gws}
    return gws, acts, {g: "V" for g in gws}


def test_score_uses_only_selected_version(tmp_path):
    acts = _gw(tmp_path, 10, version="A", p_final=lambda y: 0.5)
    other = [{"gw": 10, "forecast_version": "B", "sweep_id": "S", "player_id": 1,
              "tier": "T1", "p_start_model": 0.5, "p_start_final": 1.0,
              "p_start_override": 1.0, "weight": 0.85, "url": "u", "retrieved_at": None,
              "superseded": False}]
    write_log(tmp_path, 10, other)
    out = score_news(tmp_path, [10], {10: acts}, {10: "B"})
    assert out["primary"]["n"] == 1


def test_double_gameweek_and_missing_actuals_dropped(tmp_path):
    acts = _gw(tmp_path, 10)
    acts.loc[acts["player_id"] == 1, "fixture_count"] = 2
    acts = acts[acts["player_id"] != 2]
    out = score_news(tmp_path, [10], {10: acts}, {10: "V"})
    assert out["primary"]["n"] == 15 - 2


def test_verdict_insufficient_below_eight_gws(tmp_path):
    gws, acts, versions = _world(tmp_path, 7)
    assert score_news(tmp_path, gws, acts, versions)["verdict"] == "INSUFFICIENT"


def test_verdict_keep_when_primary_clear_and_guard_flat(tmp_path):
    same = lambda a: [a[i] for i in range(1, 16)]
    gws, acts, versions = _world(tmp_path, 8, xp_with=same, xp_without=same)
    out = score_news(tmp_path, gws, acts, versions)
    assert out["n_gw"] == 8 and out["primary"]["lo"] > 0
    assert out["guard"]["hi"] >= 0 and out["verdict"] == "KEEP"


def test_verdict_drop_when_primary_does_not_clear_zero(tmp_path):
    same = lambda a: [a[i] for i in range(1, 16)]
    gws, acts, versions = _world(tmp_path, 8, p_final=lambda y: 0.5,
                                 xp_with=same, xp_without=same)
    assert score_news(tmp_path, gws, acts, versions)["verdict"] == "DROP"


def test_verdict_drop_when_guard_significantly_negative(tmp_path):
    best = lambda a: [a[i] for i in range(1, 16)]
    worst = lambda a: [-a[i] for i in range(1, 16)]
    gws, acts, versions = _world(tmp_path, 8, xp_with=worst, xp_without=best)
    out = score_news(tmp_path, gws, acts, versions)
    assert out["guard"]["hi"] < 0 and out["primary"]["lo"] > 0
    assert out["verdict"] == "DROP"


def test_gameweeks_with_no_counterfactual_count_as_no_change_in_the_guard(tmp_path):
    gws, acts, versions = _world(tmp_path, 8)             # no parquet at all
    out = score_news(tmp_path, gws, acts, versions)
    assert out["guard"]["mean_diff"] == 0 and out["guard"]["n_gw"] == 8


def test_per_tier_reports_each_tier_present(tmp_path):
    t2 = [{"gw": 10, "forecast_version": "V", "sweep_id": "S", "player_id": 1,
           "tier": "T2", "p_start_model": 0.5, "p_start_final": 0.9,
           "p_start_override": 0.8, "weight": 0.6, "url": "u", "retrieved_at": None,
           "superseded": False}]
    acts = _gw(tmp_path, 10, extra_rows=t2)
    out = score_news(tmp_path, [10], {10: acts}, {10: "V"})
    assert set(out["per_tier"]) == {"T1", "T2"}
    assert out["per_tier"]["T2"]["n"] == 1


def test_a_gameweek_with_no_log_is_not_counted(tmp_path):
    out = score_news(tmp_path, [10], {10: pd.DataFrame(
        columns=["player_id", "actual", "minutes", "fixture_count"])}, {10: "V"})
    assert out["n_gw"] == 0 and out["verdict"] == "INSUFFICIENT"
