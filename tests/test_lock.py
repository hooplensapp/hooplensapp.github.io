"""Offline tests for the locked noon card: the day's first run is the official record; later runs only
remove scratched / low-minute players, add keys not logged yet, and record closing prices for CLV.

    python3 tests/test_lock.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
os.environ.pop("HL_LOCK_OVERRIDE", None)
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tracker  # noqa: E402
import main  # noqa: E402

DATE = "2026-12-17"
DISP = {"kind": "norm", "a": 2.0, "b": 0.25}   # simple normal spread: enough to translate a moved line


NOON, SIX = f"{DATE} 11:47", f"{DATE} 18:05"      # when the prices were pulled


def pick_row(player, stat, line, pick, p_market, dfs=False, pp_type="", over=-110, under=-110, edge=0.04, at=NOON):
    p_over = p_market + (edge if pick == "OVER" else -edge)
    return dict(game_date=DATE, player=player, stat=stat, line=line, over_odds=None if dfs else over,
                under_odds=None if dfs else under, projection=line + 1, p_over=round(p_over, 3),
                p_market=p_market, p_blend=p_over, pick=pick, pick_prob=0.55, pick_odds=-110, edge=edge,
                book="PrizePicks" if dfs else "DraftKings", dfs=dfs, pp_type=pp_type,
                ref_line=22.5 if dfs else None, open_line=None, p_market_open=None, pick_open=None, nb=3, pc=p_market,
                pulled_at=at)


def reset():
    if tracker.PICKS.exists():
        tracker.PICKS.unlink()


def noon_card():
    rows = pd.DataFrame([
        pick_row("Alpha Guard", "PTS", 22.5, "OVER", 0.50),                     # line moves to 23.5 later
        pick_row("Bravo Forward", "REB", 8.5, "UNDER", 0.52),                   # ruled OUT at 6 pm
        pick_row("Charlie Center", "AST", 6.5, "UNDER", 0.48),                  # same line, price moves against us
        pick_row("Alpha Guard", "PTS", 21.5, "OVER", 0.58, dfs=True, pp_type="standard"),   # PP line moves too
        pick_row("Delta Wing", "PRA", 30.5, "OVER", 0.50),                      # minutes cut at 6 pm
    ])
    m = tracker.merge_day(DATE, rows)
    assert len(m["added"]) == 5 and len(m["removed"]) == 0
    return rows


def evening_run():
    """The 6 pm board: Bravo out (injury report), Delta down to 12 min, Alpha's book line 22.5 -> 23.5,
    Alpha's PP line 21.5 -> 22.5, Charlie's under price worse, and a brand-new Echo AST line."""
    rows = pd.DataFrame([
        pick_row("Alpha Guard", "PTS", 23.5, "UNDER", 0.50, at=SIX),            # would flip side at the new line
        pick_row("Charlie Center", "AST", 6.5, "UNDER", 0.565, over=-130, under=110, at=SIX),
        pick_row("Alpha Guard", "PTS", 22.5, "OVER", 0.55, dfs=True, pp_type="standard", at=SIX),
        pick_row("Echo Big", "AST", 3.5, "OVER", 0.51, at=SIX),                 # posted after noon
    ])
    pred = pd.DataFrame(dict(PLAYER_NAME=["Alpha Guard", "Charlie Center", "Delta Wing", "Echo Big"],
                             MIN=[34.0, 30.0, 12.0, 25.0]))
    k = lambda pl, st, dfs=False, t="": tracker.key_of(dict(game_date=DATE, player=pl, stat=st, dfs=dfs, pp_type=t))  # noqa: E731
    q = lambda ln, o=-110, u=-110: [("DK", ln, o, u), ("FD", ln, o, u)]  # noqa: E731
    market = {  # the books now: quotes, the lines posted, when they were pulled
        k("Alpha Guard", "PTS"): dict(stat="PTS", mins=34.0, quotes=q(23.5), lines=[23.5], at=SIX),
        k("Charlie Center", "AST"): dict(stat="AST", mins=30.0, quotes=q(6.5, -130, 110), lines=[6.5], at=SIX),
        k("Alpha Guard", "PTS", True, "standard"): dict(stat="PTS", mins=34.0, quotes=q(23.5), lines=[22.5], at=SIX),
        k("Echo Big", "AST"): dict(stat="AST", mins=25.0, quotes=q(3.5), lines=[3.5], at=SIX),
    }
    outs = [("Bravo Forward", "ruled Out/Doubtful (injury report)")]
    return rows, pred, outs, market


def test_noon_lock_then_evening_merge():
    reset()
    noon = noon_card()
    logged = tracker.day_picks(DATE)
    rows, pred, outs, market = evening_run()
    remove, close = main.lock_updates(DATE, logged, pred, outs, market, {"PTS": DISP, "AST": DISP})
    assert remove == {"Bravo Forward": "ruled Out/Doubtful (injury report)", "Delta Wing": "projected 12 min"}
    m = tracker.merge_day(DATE, rows, remove, close)
    after = pd.read_csv(tracker.PICKS)
    assert set(after["player"]) == {"Alpha Guard", "Charlie Center", "Echo Big"}
    assert set(m["removed"]["player"]) == {"Bravo Forward", "Delta Wing"}
    assert set(m["removed"]["reason"]) == {"ruled Out/Doubtful (injury report)", "projected 12 min"}
    # moved line: the locked pick is untouched (line, side, odds, probabilities)
    a = after[(after.player == "Alpha Guard") & ~after.dfs.astype(bool)]
    assert len(a) == 1
    a = a.iloc[0]
    n0 = noon.iloc[0]
    for c in ("line", "pick", "over_odds", "under_odds", "p_over", "p_market", "p_blend", "pick_prob", "pick_odds", "edge"):
        assert a[c] == n0[c], c
    assert a.p_market_open == 0.50 and a.pick_open == "OVER" and a.close_line == 23.5
    assert a.p_market_close > 0.53     # books moved the line up past our over: market P(over 22.5) rose
    pp = after[(after.player == "Alpha Guard") & after.dfs.astype(bool)].iloc[0]
    assert pp.line == 21.5 and pp.close_line == 22.5 and pp.p_market == 0.58
    # new key: added at its current price, CLV starts at its own logged price
    e = after[after.player == "Echo Big"].iloc[0]
    assert e.line == 3.5 and e.p_market_open == e.p_market == 0.51 and e.pick_open == "OVER"
    assert len(m["added"]) == 1 and m["kept"] == 3 and m["closed"] == 3
    # CLV from the locked noon price to the latest price; positive = market moved toward our pick
    g = tracker.add_clv(after).set_index(["player", "stat", "dfs"])
    assert g.loc[("Alpha Guard", "PTS", False), "clv"] > 0.03 and g.loc[("Alpha Guard", "PTS", False), "clv_beat"] == 1
    c = g.loc[("Charlie Center", "AST", False)]
    expect = -(tracker.shrink_pc(["AST"], [tracker.market_over(-130, 110)])[0] - 0.48)            # under pick, books moved toward the over
    assert abs(c.clv - expect) < 1e-3 and c.clv < 0 and c.clv_beat == 0
    assert np.isnan(g.loc[("Echo Big", "AST", False), "clv"])       # no later price yet: unknown, not "no move"
    assert (after.close_at.dropna() == SIX).all() and (after.close_nb.dropna() == 2).all()


def test_no_close_from_the_same_pull():
    """A later run on the same saved lines (every backup trigger does that) learns nothing about the closing price."""
    reset()
    noon_card()
    rows, pred, outs, market = evening_run()
    same = {k: dict(v, at=NOON) for k, v in market.items()}
    remove, close = main.lock_updates(DATE, tracker.day_picks(DATE), pred, [], same, {"PTS": DISP, "AST": DISP})
    m = tracker.merge_day(DATE, None, {}, close)
    after = pd.read_csv(tracker.PICKS)
    assert m["closed"] == 0 and after.p_market_close.isna().all()
    assert tracker.add_clv(after)["clv"].isna().all()                   # it used to say 0
    # merge_day refuses one by itself too, whatever it is handed
    k = next(iter(market))
    assert tracker.merge_day(DATE, None, {}, {k: dict(p=0.7, nb=5, line=23.5, at=NOON)})["closed"] == 0
    assert tracker.merge_day(DATE, None, {}, {k: dict(p=0.7, nb=5, line=23.5, at=SIX)})["closed"] == 1
    # a pick logged before the pull time was stored: later than the moment it was logged counts
    p = pd.read_csv(tracker.PICKS).drop(columns=["pulled_at"])
    p["logged_at"], p["p_market_close"], p["close_at"] = f"{DATE} 14:31", np.nan, np.nan
    p.to_csv(tracker.PICKS, index=False)
    assert tracker.merge_day(DATE, None, {}, {k: dict(p=0.7, nb=5, line=23.5, at=f"{DATE} 14:30")})["closed"] == 0
    assert tracker.merge_day(DATE, None, {}, {k: dict(p=0.7, nb=5, line=23.5, at=SIX)})["closed"] == 1


def test_a_consensus_close_needs_a_consensus():
    reset()
    noon_card()
    _, pred, _, market = evening_run()
    thin = {k: dict(v, quotes=v["quotes"][:1]) for k, v in market.items()}       # one book left at 6 pm
    _, close = main.lock_updates(DATE, tracker.day_picks(DATE), pred, [], thin, {"PTS": DISP, "AST": DISP})
    assert tracker.merge_day(DATE, None, {}, close)["closed"] == 0


def test_the_same_player_spelled_two_ways_is_one_pick():
    reset()
    a, b = (pick_row(n, "PTS", 27.5, "OVER", 0.5, at=t) for n, t in (("Nikola Jokic", NOON), ("Nikola Jokić", SIX)))
    tracker.merge_day(DATE, pd.DataFrame([a]))
    assert len(tracker.merge_day(DATE, pd.DataFrame([b]))["added"]) == 0 and len(tracker.day_picks(DATE)) == 1


def test_rerun_is_idempotent_and_never_reprices():
    reset()
    noon_card()
    rows, pred, outs, market = evening_run()
    for _ in range(2):   # 6 pm scratch check, then a manual rerun with the same board
        logged = tracker.day_picks(DATE)
        remove, close = main.lock_updates(DATE, logged, pred, outs, market, {"PTS": DISP, "AST": DISP})
        tracker.merge_day(DATE, rows, remove, close)
    after = pd.read_csv(tracker.PICKS)
    assert len(after) == 4 and after.duplicated(tracker.PICK_KEY).sum() == 0
    assert after.set_index(["player", "dfs"]).loc[("Alpha Guard", False), "line"] == 22.5
    # a second noon-style run (fetchprops rerun at 1 pm) with a new price adds nothing for existing keys
    tracker.merge_day(DATE, pd.DataFrame([pick_row("Charlie Center", "AST", 7.5, "OVER", 0.40)]))
    ch = pd.read_csv(tracker.PICKS).query("player == 'Charlie Center'")
    assert len(ch) == 1 and ch.iloc[0].line == 6.5 and ch.iloc[0].pick == "UNDER"


def test_other_days_untouched_and_names_loose():
    reset()
    other = pick_row("Bravo Forward", "REB", 9.5, "OVER", 0.5)
    other["game_date"] = "2026-12-16"
    tracker.merge_day("2026-12-16", pd.DataFrame([other]))
    noon_card()
    logged = tracker.day_picks(DATE)
    # injury report spells it differently: accents / suffix
    remove, _ = main.lock_updates(DATE, logged, None, [("Bravó Forward Jr.", "ruled Out/Doubtful (injury report)")], {}, {})
    assert list(remove) == ["Bravo Forward"]
    tracker.merge_day(DATE, None, remove)
    after = pd.read_csv(tracker.PICKS)
    assert len(after[after.player == "Bravo Forward"]) == 1            # yesterday's pick stays
    assert after[after.player == "Bravo Forward"].iloc[0].game_date == "2026-12-16"
    # an unknown player (not in pred, not on the out list) is never removed
    remove, _ = main.lock_updates(DATE, tracker.day_picks(DATE), pd.DataFrame(dict(PLAYER_NAME=[], MIN=[])), [], {}, {})
    assert remove == {}


def test_goblin_rungs_locked_by_key():
    reset()
    g1 = pick_row("Alpha Guard", "PTS", 19.5, "OVER", 0.7, dfs=True, pp_type="goblin", edge=0.05)
    g2 = pick_row("Alpha Guard", "PTS", 18.5, "OVER", 0.75, dfs=True, pp_type="goblin", edge=0.03)
    tracker.merge_day(DATE, pd.DataFrame([g1, g2]))   # best-edge rung per key
    better = pick_row("Alpha Guard", "PTS", 17.5, "OVER", 0.8, dfs=True, pp_type="goblin", edge=0.09)
    tracker.merge_day(DATE, pd.DataFrame([better]))    # later rung never replaces the locked one
    d = tracker.day_picks(DATE)
    assert len(d) == 1 and d.iloc[0].line == 19.5


def test_clock_lock_and_override():
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")  # noqa: E731
    assert not main.picks_locked(DATE, ny("2026-12-17 11:47"))
    assert not main.picks_locked(DATE, ny("2026-12-17 18:07"))
    assert main.picks_locked(DATE, ny("2026-12-17 18:50"))
    assert main.picks_locked(DATE, ny("2026-12-18 09:00"))
    assert not main.picks_locked("2026-12-18", ny("2026-12-17 23:00"))
    os.environ["HL_LOCK_OVERRIDE"] = "1"
    try:
        assert not main.picks_locked(DATE, ny("2026-12-18 09:00"))
    finally:
        os.environ.pop("HL_LOCK_OVERRIDE", None)


def test_dashboard_logged_map():
    reset()
    noon_card()
    import dashboard
    m = dashboard.logged_picks(DATE)
    assert m["Alpha Guard|PTS|book"] == {"line": 22.5, "side": "OVER"}
    assert m["Alpha Guard|PTS|pp"] == {"line": 21.5, "side": "OVER"}
    assert dashboard.logged_picks("") == {} and dashboard.logged_picks("2026-01-01") == {}


def test_old_logs_clv_still_works():
    # rows logged before the lock (no close column): p_market was the 6 pm price
    g = tracker.add_clv(pd.DataFrame([dict(pick="OVER", pick_open="OVER", p_market_open=0.5, p_market=0.55)]))
    assert abs(g.iloc[0].clv - 0.05) < 1e-9 and g.iloc[0].clv_beat == 1


def test_legacy_locked_rows_get_clv_from_logged_price():
    # a card logged before p_market_open was stored: once a later run records a close, CLV runs from p_market
    g = tracker.add_clv(pd.DataFrame([dict(pick="UNDER", p_market=0.50, p_market_open=np.nan, p_market_close=0.56),
                                      dict(pick="OVER", p_market=0.50, p_market_open=np.nan, p_market_close=np.nan)]))
    assert abs(g.iloc[0].clv + 0.06) < 1e-9 and g.iloc[0].clv_beat == 0
    assert np.isnan(g.iloc[1].clv)                                    # no open, no close: unknown, as before


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
