"""Offline tests for the consensus price: every sportsbook's line and price turned into one fair P(over) at any line.

    python3 tests/test_consensus.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import model  # noqa: E402
import tracker  # noqa: E402

T = [0, 18, 26, 32, 99]
DISP = {"PTS": dict(kind="nb", k=3.3, tiers=T, kt=[1.0, 2.9, 5.2, 10.4], pa=0.99, pb=0.11),
        "AST": dict(kind="nb", k=11.7, tiers=T, kt=[2.0, 7.4, 16.7, 33.5], pa=1.01, pb=0.0),
        "STL": dict(kind="nb", k=7.4, tiers=T, kt=[2.0, 5.8, 13.2, 13.2], pa=1.02, pb=-0.04),
        "FPTS": dict(kind="normal", a=7.4, b=0.19)}


def p1(stat, line, quotes, minutes=34.0):
    """One row: (pc, nb, fl)."""
    r = tracker.price(DISP, [stat], [line], [minutes], [quotes]).iloc[0]
    return float(r.pc), int(r.nb), float(r.fl)


def even(code, line):
    return (code, line, -110, -110)


def test_one_book_reproduces_the_old_number():
    rng = np.random.default_rng(3)
    prices = [(-110, -110), (-142, 108), (112, -148), (-125, -105), (-105, -125), (150, -200)]
    S, L, M, Q, want = [], [], [], [], []
    for stat, lo, hi in (("PTS", 6, 32), ("AST", 2, 10), ("STL", 0, 2), ("FPTS", 15, 55)):
        for _ in range(40):
            ref = float(rng.integers(lo, hi)) + 0.5
            line = max(0.5, ref + rng.choice([0, 0, -1, 1, -0.5, 0.5, -6, 5]))   # same line, near it, whole numbers, goblins and demons
            o, u = prices[rng.integers(len(prices))]
            m = float(rng.uniform(12, 38))
            S.append(stat), L.append(line), M.append(m), Q.append([("DK", ref, o, u)])
            want.append(model.implied_over(DISP[stat], ref, tracker.market_over(o, u), line, m))
    got = tracker.price(DISP, S, L, M, Q)
    assert np.allclose(got["pc"], want, atol=1e-9) and (got["nb"] == 1).all()
    # and exactly the vig-free price when the lines match
    assert p1("PTS", 24.5, [("DK", 24.5, -142, 108)])[0] == tracker.market_over(-142, 108)


def test_books_that_agree_change_nothing():
    q = [(c, 24.5, -120, 100) for c in ("DK", "FD", "MGM", "CZR")]
    pc, nb, _ = p1("PTS", 24.5, q)
    assert abs(pc - tracker.market_over(-120, 100)) < 1e-12 and nb == 4


def test_books_are_averaged_whatever_line_they_hang():
    # same line: halfway between the two prices
    a, b = tracker.market_over(-130, 104), tracker.market_over(-104, -120)
    pc, nb, _ = p1("PTS", 24.5, [("DK", 24.5, -130, 104), ("FD", 24.5, -104, -120)])
    assert nb == 2 and abs(pc - (a + b) / 2) < 1e-3
    # different lines, same opinion: FanDuel's 25.5 is priced exactly where DraftKings' 24.5 says it should be
    p255 = model.implied_over(DISP["PTS"], 24.5, 0.5, 25.5, 34.0)
    u = -100 * (1 - p255) / p255                      # a vig-free price for it, as American odds
    q = [("DK", 24.5, 100, -100), ("FD", 25.5, -u, u)]
    assert abs(p1("PTS", 24.5, q)[0] - 0.5) < 1e-6
    assert abs(p1("PTS", 22.5, q)[0] - model.implied_over(DISP["PTS"], 24.5, 0.5, 22.5, 34.0)) < 1e-6


def test_a_clear_outlier_is_left_out():
    fresh = [even("DK", 27.5), even("FD", 27.5), ("MGM", 27.5, -108, -112), even("BR", 27.5)]
    stale = ("BOV", 24.5, -110, -110)                                   # didn't move with the news
    pc, nb, fl = p1("PTS", 27.5, fresh + [stale])
    base = p1("PTS", 27.5, fresh)
    assert nb == 4 and abs(pc - base[0]) < 1e-9 and fl == base[2]
    # the same call on every row of that player+stat, also on a goblin far below the books' line
    assert p1("PTS", 20.5, fresh + [stale])[1] == 4
    # three books: the odd one out goes
    assert p1("PTS", 27.5, fresh[:2] + [stale])[1] == 2
    # two books: no telling who is right, so both count
    pc, nb, _ = p1("PTS", 27.5, [fresh[0], stale])
    lone = p1("PTS", 27.5, [stale])[0]
    assert nb == 2 and min(lone, 0.5) < pc < max(lone, 0.5)
    # books split down the middle: nobody is the outlier, everyone counts
    assert p1("PTS", 27.5, fresh[:2] + [stale, ("TSB", 24.5, -110, -110)])[1] == 4
    # an ordinary half-point disagreement is not an outlier
    assert p1("PTS", 27.5, fresh + [("BOV", 28.5, -110, -110)])[1] == 5


def test_fair_line():
    assert abs(p1("PTS", 24.5, [even("DK", 24.5)])[2] - 24.5) < 1e-6
    over = p1("PTS", 24.5, [("DK", 24.5, -140, 110)])[2]
    under = p1("PTS", 24.5, [("DK", 24.5, 110, -140)])[2]
    assert 24.5 < over < 26.5 and 22.5 < under < 24.5
    # it belongs to the player, not to the row it is printed on
    assert abs(p1("PTS", 19.5, [("DK", 24.5, -140, 110)])[2] - over) < 1e-9
    two = p1("PTS", 24.5, [even("DK", 24.5), even("FD", 26.5)])[2]
    assert 25.3 < two < 25.7
    steals = p1("STL", 0.5, [("DK", 0.5, 130, -165)])[2]                 # less than even money to get one steal
    assert 0 < steals < 0.5


def test_no_book_no_price():
    r = tracker.price(DISP, ["PTS", "XYZ"], [24.5, 3.5], [30.0, 30.0], [[], [even("DK", 3.5)]])
    assert r["pc"].isna().all() and r["fl"].isna().all() and list(r["nb"]) == [0, 0]


def test_price_lines_rounds_for_the_board():
    d = pd.DataFrame([
        dict(player="A B", stat="PTS", line=24.5, over_odds=-105, under_odds=-110, book="DraftKings", dfs=False,
             books_json='[["DK",24.5,-110,-110],["FD",24.5,-105,-115]]'),
        dict(player="A B", stat="PTS", line=23.5, dfs=True, books_json='[["DK",24.5,-110,-110],["FD",24.5,-105,-115]]'),
        dict(player="A B", stat="PTS", line=23.5, dfs=True, ref_line=24.5, ref_over=-110, ref_under=-110, ref_book="DraftKings"),
        dict(player="C D", stat="PTS", line=9.5, dfs=True)], index=[7, 3, 9, 1])
    out = tracker.price_lines(d, DISP, [34.0, 34.0, 34.0, 20.0])
    assert list(out.index) == [7, 3, 9, 1] and list(out["nb"]) == [2, 2, 1, 0]
    assert out["pc"].iloc[1] > out["pc"].iloc[0] and round(out["pc"].iloc[0], 4) == out["pc"].iloc[0]
    assert out["fl"].iloc[0] == out["fl"].iloc[1] == round(out["fl"].iloc[0], 1)
    assert out["bk"].iloc[0] == [["DK", 24.5, -110, -110], ["FD", 24.5, -105, -115]] and out["bk"].iloc[3] == []
    assert out["pc"].iloc[3] is None and out["fl"].iloc[3] is None      # null in the app's data, never a made-up 50%


def test_a_full_slate_prices_in_seconds():
    rng = np.random.default_rng(1)
    S, L, M, Q = [], [], [], []
    codes = ["DK", "FD", "MGM", "CZR", "TSB", "FAN", "HR", "BR", "BOV"]
    for i in range(1250):                                               # 1,250 player+stats, a book row and a PrizePicks row each
        stat = ("PTS", "AST", "STL")[i % 3]
        ref = float(rng.integers(*dict(PTS=(6, 32), AST=(2, 10), STL=(0, 2))[stat])) + 0.5
        q = [(c, ref + int(rng.integers(0, 2)), int(rng.choice([-125, -115, -110, -105, 100])), -115) for c in codes]
        m = float(rng.uniform(18, 38))
        for line in (ref, ref + 0.5):
            S.append(stat), L.append(line), M.append(m), Q.append(q)
    t = time.time()
    r = tracker.price(DISP, S, L, M, Q)
    took = time.time() - t
    assert len(r) == 2500 and r["pc"].between(0.01, 0.99).all()
    assert took < 8, f"{took:.1f} s"                                    # about 1 s on a quiet laptop; one at a time takes minutes


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
