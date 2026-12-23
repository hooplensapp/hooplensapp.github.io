"""Offline tests for how much the model counts next to the sportsbooks' price (tracker.fit_blend).

    python3 tests/test_blend.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker writes here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tracker  # noqa: E402

STATS = ["PTS", "REB", "AST", "PRA", "PR"]


def season(games, w_true, seed=0, props=1, gap=0.10):
    """Graded sportsbook rows for `games` player-games whose real P(over) is w_true * model + (1 - w_true) * market.
    props > 1: that many props per player-game with the SAME outcome (as correlated as it gets)."""
    r = np.random.default_rng(seed)
    pm = np.clip(r.normal(0.5, 0.05, games), 0.3, 0.7)
    po = np.clip(pm + r.normal(0, gap, games), 0.05, 0.95)
    y = r.random(games) < w_true * po + (1 - w_true) * pm
    rows = []
    for j in range(props):
        rows.append(pd.DataFrame(dict(game_date="2026-12-23", player=[f"P{i}" for i in range(games)], stat=STATS[j], line=20.5, dfs=False,
                                      pp_type="", over_odds=-110, under_odds=-110, ref_line=np.nan, p_over=po, p_market=pm,
                                      actual=np.where(y, 25, 15), result=np.where(y, "win", "loss"))))
    return pd.concat(rows, ignore_index=True)


def fit(g):
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracker.BLEND_FILE.unlink(missing_ok=True)
    w = tracker.fit_blend(g)
    return w, json.loads(tracker.BLEND_FILE.read_text()) if tracker.BLEND_FILE.exists() else None


def test_default_is_the_prior_and_old_fits_are_ignored():
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracker.BLEND_FILE.unlink(missing_ok=True)
    assert tracker.blend_w() == tracker.BLEND_W_DEFAULT == tracker.BLEND_PRIOR == 0.05
    # what the state branch holds today: the old search stopped at its 0.15 floor
    tracker.BLEND_FILE.write_text('{"w": 0.15, "logloss": 0.6917, "n": 1014, "fitted": "2026-12-22"}')
    assert tracker.blend_w() == 0.05
    w, j = fit(season(400, 0.0))
    assert tracker.blend_w() == w == j["w"]


def test_a_few_hundred_player_games_cannot_swing_it():
    for w_true in (0.0, 1.0):                     # a useless model and a perfect one
        w, j = fit(season(450, w_true, seed=4))
        assert 0.02 <= w <= 0.10, (w_true, w)
    assert j["clusters"] == 450 and j["cap"] == 0.10


def test_a_lot_of_data_does_move_it():
    assert fit(season(20000, 0.6))[0] > 0.35
    assert fit(season(40000, 0.0, seed=2))[0] < 0.04          # below where it starts: no floor any more
    # the cap opens slowly
    caps = [tracker.blend_cap(n) for n in (0, 450, 1000, 2000, 5000, 9000, 50000)]
    assert caps == [0.10, 0.10, 0.10, 0.15, 0.30, 0.50, 0.50]


def test_props_of_one_player_game_count_as_one():
    one, _ = fit(season(8000, 0.5, seed=5))
    five, j = fit(season(8000, 0.5, seed=5, props=5))
    assert one == five and j["n"] == 40000 and j["clusters"] == 8000


def test_the_prizepicks_copy_is_not_counted_twice():
    g = season(6000, 0.4, seed=6)
    pp = g.assign(dfs=True, pp_type="standard", ref_line=20.5, over_odds=np.nan, under_odds=np.nan)
    a, ja = fit(g)
    b, jb = fit(pd.concat([pp, g], ignore_index=True))
    assert a == b and ja["n"] == jb["n"] == 6000


def test_only_lines_with_a_real_price_count():
    g = season(3000, 0.4, seed=7)
    w, j = fit(g)
    flat = season(3000, 1.0, seed=8).assign(player=[f"X{i}" for i in range(3000)], dfs=True, pp_type="standard", p_market=0.5)    # no book line
    zero = flat.assign(player=[f"Z{i}" for i in range(3000)], ref_line=20.5, nb=0)
    gob = flat.assign(player=[f"G{i}" for i in range(3000)], ref_line=20.5, pp_type="goblin")
    push = g.assign(player=[f"U{i}" for i in range(3000)], actual=20.5, result="push")
    pend = g.assign(player=[f"N{i}" for i in range(3000)], actual=np.nan, result="pending")
    assert fit(pd.concat([g, flat, zero, gob, push, pend], ignore_index=True)) == (w, j)
    # rows from before p_market was logged use their own odds
    old = g.assign(p_market=np.nan)
    assert fit(old)[1]["n"] == 3000


def test_nothing_to_learn_from():
    assert fit(None)[0] is None and fit(pd.DataFrame())[0] is None and fit(season(5, 0.5).assign(result="pending"))[0] is None
    assert tracker.blend_w() == 0.05


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
