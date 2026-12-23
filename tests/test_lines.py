"""Offline tests for the odds pipeline: goblins/demons parsing, the 6 pm line-movement pull, CLV.
Uses synthetic Odds-API-shaped JSON in tests/fixtures (no API calls, no credits).

    python3 tests/test_lines.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import odds  # noqa: E402
import tracker  # noqa: E402

FX = HERE / "fixtures"
load = lambda n: json.loads((FX / n).read_text())  # noqa: E731


def rows(name):
    return pd.DataFrame(odds.parse_event(load(name), odds.DEFAULT_BOOKS), columns=odds.LINE_COLS)


def test_parse_goblins_demons():
    d = rows("event_3pm.json")
    book = d[~d["dfs"]]
    lb = book[book.player == "LeBron James"].iloc[0]
    assert (lb.line, lb.book) == (24.5, "DraftKings")                       # main market, not DK's 19.5/29.5 alternates
    assert (lb.over_odds, lb.over_book, lb.under_odds, lb.under_book) == (-105, "FD", -110, "DK")   # best price per side
    assert len(book[book.player == "LeBron James"]) == 1
    pp = d[d["dfs"]]
    std = pp[pp.pp_type == "standard"]
    assert list(std.player) == ["LeBron James"] and std.iloc[0].line == 23.5 and std.iloc[0].ref_line == 24.5
    # Maxey's PrizePicks line is one-sided: never labeled standard; below the book line -> goblin
    mx = pp[pp.player == "Tyrese Maxey"]
    assert list(mx.pp_type) == ["goblin"] and mx.iloc[0].ref_line == 26.5
    lj = pp[(pp.player == "LeBron James") & (pp.pp_type != "standard")].sort_values("line")
    assert list(zip(lj.line, lj.pp_type)) == [(19.5, "goblin"), (28.5, "demon"), (31.5, "demon")]
    assert (lj.ref_line == 24.5).all() and (lj.book == "PrizePicks").all()
    ko = pp[pp.player == "Kelly Oubre Jr."]
    assert list(ko.pp_type) == ["demon"] and ko.ref_line.isna().all()
    assert "Paul George" not in set(pp.player)       # can't tell goblin from demon -> dropped, not guessed
    assert not (d.book == "Underdog").any()          # other apps' alternates are multipliers we can't read
    assert (d.event_id == "ev1").all()


def test_classify_alt():
    c = odds._classify_alt
    assert c(20.5, 23.5, 24.5, 100) == "goblin"      # own standard line wins over the placeholder price
    assert c(23.5, 23.5, None, -137) is None
    assert c(30.5, None, 24.5, None) == "demon"
    assert c(20.5, None, None, -137) == "goblin" and c(20.5, None, None, 100) == "demon"
    assert c(20.5, None, None, None) is None


def test_market_keys_and_budget():
    assert odds.market_key("PTS") == "player_points"
    assert odds.market_key("pra_alt") == "player_points_rebounds_assists_alternate"
    assert odds.market_key("STOCKS_ALT") is None and odds.market_key("XYZ") is None
    assert odds.affordable(["PTS", "REB"], 8, "0", "2026-12-18") == []          # zero credits: nothing
    assert odds.affordable(["PTS", "REB"], 8, "7", "2026-12-18") == []          # fewer credits than games
    assert odds.affordable(["PTS", "REB"], 8, None, "2026-12-18") == ["PTS", "REB"]
    assert odds.move_budget("0", "2026-12-18") == 0 and odds.move_budget(None, "2026-12-18") == 0
    assert odds.move_budget("386", "2026-12-18") == 13                         # 0.5 * (386-10)/14 days
    assert odds.move_budget("10000", "2026-12-18") == 30                       # hard cap
    plan = odds.move_plan({("a", "player_points"): (3, .05), ("b", "player_points"): (1, .09),
                           ("a", "player_rebounds"): (1, .04)}, 2)
    assert plan == {"a": ["player_points"], "b": ["player_points"]}
    assert odds.move_plan({("a", "player_points"): (1, .1)}, 0) == {}


def test_merge_moves():
    old = pd.concat([rows("event_3pm.json"), rows("event2_3pm.json")], ignore_index=True)
    plan = {"ev1": ["player_points"]}
    m, info = odds.merge_moves(old, rows("event_6pm.json"), plan)
    b = m[~m.dfs.astype(bool)].set_index("player")
    assert b.loc["LeBron James", "line"] == 25.5 and b.loc["LeBron James", "open_line"] == 24.5
    assert b.loc["Tyrese Maxey", "over_odds"] == -140 and b.loc["Tyrese Maxey", "open_over"] == -120
    assert pd.isna(b.loc["Jalen Brunson", "open_line"])                    # other game: not re-pulled
    pp = m[m.dfs.astype(bool) & (m.player == "LeBron James")]
    assert (pp.ref_line == 25.5).all() and (pp.open_line == 24.5).all()      # alt rows kept, refs refreshed
    assert sorted(pp.pp_type) == ["demon", "demon", "goblin", "standard"]
    assert len(m) == len(old) and info["moved"] == 2 and info["pairs"] == 1
    # a second re-pull keeps the 3 pm opening price
    m2, _ = odds.merge_moves(m, rows("event_6pm_rerun.json"), plan)
    lb = m2[(~m2.dfs.astype(bool)) & (m2.player == "LeBron James")].iloc[0]
    assert lb.line == 26.5 and lb.open_line == 24.5
    # an older lines file (no pp_type/event_id/open_* columns) still merges (nothing matches -> unchanged)
    legacy = old[["player", "stat", "line", "over_odds", "under_odds", "book", "dfs"]]
    m3, info3 = odds.merge_moves(legacy, rows("event_6pm.json"), plan)
    assert len(m3) >= len(legacy) and set(odds.LINE_COLS) <= set(m3.columns)
    # an empty re-pull changes nothing
    m4, info4 = odds.merge_moves(old, pd.DataFrame(columns=odds.LINE_COLS), plan)
    assert len(m4) == len(old) and info4["gone"] > 0 and m4.open_line.isna().all()


def test_make_pick_types():
    be_g, be_d = tracker.pp_breakeven("goblin"), tracker.pp_breakeven("demon")
    assert be_d < tracker.DFS_BREAKEVEN < be_g
    assert abs(tracker.be_to_american(0.542) - tracker.DFS_ODDS) < 0.01
    side, prob, edge, o, pm, pf = tracker.make_pick(0.2, None, None, True, w=0.35, pm=0.25, pp_type="goblin")
    assert side == "OVER" and edge < 0                                         # More only, even when Less looks good
    side, prob, edge, o, *_ = tracker.make_pick(0.8, None, None, True, w=0.35, pm=0.75, pp_type="goblin")
    assert side == "OVER" and abs(edge - (prob - be_g)) < 1e-9 and abs(tracker.payout(o) - (1 / be_g - 1)) < 1e-3
    assert tracker.make_pick(0.6, None, None, True, w=0.35, pm=0.5)[3] == tracker.DFS_ODDS  # standard unchanged


def test_log_picks_and_clv():
    base = dict(game_date="2026-12-17", player="LeBron James", stat="PTS", dfs=True, pick="OVER", pick_prob=.6,
                pick_odds=-118.34, p_over=.6, p_market=.55, p_blend=.56)
    # an older log without pp_type
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(base, line=23.5, edge=.02)]).to_csv(tracker.PICKS, index=False)
    new = pd.DataFrame([dict(base, line=23.5, edge=.04, pp_type="standard", p_market_open=.50, pick_open="OVER"),
                        dict(base, line=19.5, edge=.05, pp_type="goblin", p_market_open=.80, pick_open="OVER"),
                        dict(base, line=18.5, edge=.07, pp_type="goblin"),
                        dict(base, line=28.5, edge=.01, pp_type="demon"),
                        dict(base, dfs=False, line=24.5, edge=.03, pp_type="", p_market_open=.55, pick_open="UNDER")])
    out = tracker.log_picks(new)
    assert len(out) == 4                                              # old standard replaced; best goblin rung only
    assert out[out.pp_type == "goblin"].iloc[0].line == 18.5
    g = tracker.add_clv(pd.read_csv(tracker.PICKS))
    s = g[g.pp_type == "standard"].iloc[0]
    assert abs(s.clv - .05) < 1e-9 and s.clv_beat == 1.0              # 50% -> 55% toward OVER
    bk = g[~g.dfs.astype(bool)].iloc[0]
    assert bk.clv == 0 and np.isnan(bk.clv_beat)                      # no move -> not counted
    assert tracker.add_clv(pd.DataFrame([dict(pick="OVER")]))["clv"].isna().all()   # old logs: no columns


def _fake_api(remaining, calls):
    ev = load("event_6pm.json")
    def get(url, params):
        calls.append((url, params.get("markets")))
        if url.endswith("/events"):
            return [{"id": "ev1", "commence_time": "2099-01-05T00:10:00Z"},
                    {"id": "ev2", "commence_time": "2099-01-05T00:40:00Z"}], {"x-requests-remaining": str(remaining)}
        return ev, {"x-requests-remaining": str(remaining - 1)}
    return get


def test_move_pull_flow():
    import main
    date = "2099-01-04"
    f = tracker.OUT_DIR / f"props_{date}_lines.csv"
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = pd.concat([rows("event_3pm.json"), rows("event2_3pm.json")], ignore_index=True)
    lines.to_csv(f, index=False)
    # the 3 pm picks: one LeBron play, one off-market PP line; Brunson no edge
    pd.DataFrame([dict(player="LeBron James", stat="PTS", line=24.5, edge=.05, dfs=False, ref_line=None),
                  dict(player="LeBron James", stat="PTS", line=23.5, edge=.01, dfs=True, ref_line=24.5),
                  dict(player="Jalen Brunson", stat="PTS", line=27.5, edge=.01, dfs=False, ref_line=None)]
                 ).to_csv(tracker.OUT_DIR / f"props_{date}.csv", index=False)
    real_get, real_key = odds._get, odds.api_key
    odds.api_key = lambda: "test"
    try:
        calls = []
        odds._get = _fake_api(400, calls)
        main.move_pull(date, f)
        odds_calls = [c for c in calls if "/odds" in c[0]]
        assert odds_calls == [(f"{odds.API}/events/ev1/odds", "player_points")]   # only the game that matters
        m = pd.read_csv(f)
        assert (m[(m.player == "LeBron James") & ~m.dfs].line == 25.5).all() and m.open_line.notna().any()
        # zero budget: skips cleanly, no paid call, file untouched
        before = f.read_text(); calls = []
        odds._get = _fake_api(0, calls)
        main.move_pull(date, f)
        assert not [c for c in calls if "/odds" in c[0]] and f.read_text() == before
        # switched off
        os.environ["HL_MOVE_PULL"] = "0"; calls = []
        main.move_pull(date, f)
        assert calls == []
        os.environ.pop("HL_MOVE_PULL")
        # a lines file from before this update (no event ids) -> clean skip
        legacy = tracker.OUT_DIR / "legacy.csv"
        lines[["player", "stat", "line", "over_odds", "under_odds", "book", "dfs"]].to_csv(legacy, index=False)
        try:
            main.move_pull(date, legacy); raise AssertionError("should skip")
        except SystemExit as e:
            assert "predates" in str(e)
    finally:
        odds._get, odds.api_key = real_get, real_key


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("ok", k)
    print(f"{n} tests passed")
