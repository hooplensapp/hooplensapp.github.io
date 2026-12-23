"""Offline tests for how a line becomes a logged pick: the consensus price decides, one book is never a play, no book at
all is never a play, and nothing logged before Dec 23 is counted differently.

    python3 tests/test_picks.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dashboard  # noqa: E402
import main  # noqa: E402
import odds  # noqa: E402
import tracker  # noqa: E402
from test_books import event  # noqa: E402

DATE = "2026-12-26"
T = [0, 18, 26, 32, 99]
DISP = {"PTS": dict(kind="nb", k=3.3, tiers=T, kt=[1.0, 2.9, 5.2, 10.4], pa=1.0, pb=0.0)}
FUT = pd.DataFrame(dict(PLAYER_ID=[1, 2, 3, 4], PLAYER_NAME=["Jalen Brunson", "Trae Young", "Herbert Jones", "Deep Bench"],
                        TEAM=["NYK", "WAS", "NOP", "NYK"], OPP=["SAS", "POR", "BKN", "SAS"], GAME_DATE=pd.Timestamp(DATE)))
PRED = pd.DataFrame(dict(PTS=[25.0, 24.0, 10.0, 4.0], MIN=[34.0, 34.0, 28.0, 9.0]))
KNOWN = list(zip(FUT.PLAYER_ID, FUT.PLAYER_NAME))


def lines(*events):
    d = pd.concat([pd.DataFrame(odds.parse_event(e, odds.DEFAULT_BOOKS), columns=odds.LINE_COLS) for e in events], ignore_index=True)
    d["pulled_at"] = d["books_at"] = f"{DATE} 14:30"
    return d


def picks(d, w=0.05):
    L = main.slate_lines(d, KNOWN, FUT, PRED, DISP)
    res = main.pick_rows(L, FUT, DISP, w=w)
    return res[res["pick"].notna()].reset_index(drop=True)


def slate(books, pp=22.5):
    b = {k: {"Jalen Brunson": [(24.5, -110, -110)]} for k in books}
    b["prizepicks"] = {"Jalen Brunson": [(pp, -137, -137)]}
    return lines(event(b))


def reset():
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in (tracker.PICKS, tracker.OUT_DIR / "tracker_graded.csv", tracker.BLEND_FILE):
        f.unlink(missing_ok=True)


def test_books_two_points_higher_is_a_play():
    p = picks(slate(["draftkings", "fanduel", "betmgm"]))
    r = p[p.dfs].iloc[0]
    assert (r["pick"], r.nb, r.fl) == ("OVER", 3, 24.5) and 0.56 < r.pc < 0.60 and r.play
    assert abs(r.p_blend - (0.05 * r.p_over + 0.95 * r.pc)) < 1e-3
    assert r.edge == r.edge_raw == round(r.edge, 4) and tracker.PLAY_EDGE <= r.edge <= 0.15
    assert r.commence == "2026-12-24T00:30:00Z" and r.event_id == "e1" and r.pulled_at == f"{DATE} 14:30"
    assert tracker.play_mask(p[p.dfs]).all()


def test_one_book_is_a_lean_at_most():
    p = picks(slate(["draftkings"]))
    r = p[p.dfs].iloc[0]
    assert r.nb == 1 and r.edge_raw >= tracker.PLAY_EDGE and r.edge < tracker.PLAY_EDGE       # the real number is kept next to it
    assert not tracker.play_mask(p).any()


def test_too_good_to_be_true_is_not_a_play():
    books = ["draftkings", "fanduel", "betmgm"]
    r = picks(slate(books, pp=20.5)).set_index("dfs").loc[True]           # four points off: PrizePicks knows something
    assert r.pc >= 0.60 and r.nb == 3 and not r.play and r.edge < 0.03 <= r.edge_raw
    r = picks(slate(books, pp=28.5)).set_index("dfs").loc[True]
    assert r["pick"] == "UNDER" and r.pc <= 0.40 and not r.play and r.edge < 0.03


def test_no_book_at_all_is_never_a_play():
    p = picks(slate([]), w=0.9)                       # even if the model were trusted almost completely
    r = p.iloc[0]
    assert r.nb == 0 and pd.isna(r.pc) and r.p_market == 0.5 and r.edge < tracker.PLAY_EDGE and not tracker.play_mask(p).any()
    # goblins and demons without a book price are skipped, as before
    d = lines(event({"prizepicks:alt": {"Jalen Brunson": [(18.5, -137, None)]}}))
    assert len(picks(d)) == 0


def test_a_sportsbook_pick_is_logged_at_the_best_price_and_the_book_that_offers_it():
    d = lines(event({"draftkings": {"Jalen Brunson": [(24.5, -110, -110)]}, "fanduel": {"Jalen Brunson": [(24.5, -112, -108)]},
                     "betmgm": {"Jalen Brunson": [(24.5, -108, -112)]}, "bovada": {"Jalen Brunson": [(24.5, 118, -150)]}}))
    r = picks(d).iloc[0]
    assert (r["pick"], r.pick_odds, r.book) == ("OVER", 118, "Bovada") and r.nb >= 3
    assert abs(r.edge_raw - (r.p_blend - tracker.american_to_prob(118))) < 1e-3


def test_edge_never_rounds_up_into_a_play():
    e = tracker.log_edge
    assert e(0.05, 5, 0.59, "OVER") == 0.05 and e(0.05, 5, 0.60, "OVER") < 0.03 and e(0.05, 5, 0.40, "UNDER") < 0.03   # too good
    assert e(0.09, 5, 0.75, "OVER", "goblin") == 0.09 and e(0.09, 1, 0.75, "OVER", "goblin") < 0.03
    assert e(0.02996, 5) < 0.03 and e(0.03, 5) == 0.03 and e(0.05123, 2) == 0.0512 and e(0.2, 4) == 0.2
    assert e(0.05, 1) < 0.03 and e(0.05, 0) < 0.03 and e(-0.021, 1) == -0.021 and e(0.012, 1) == 0.012


def test_play_mask():
    e = [.03, .15, .151, .029, .05, .05, .05, np.nan]
    m = tracker.play_mask(pd.DataFrame(dict(edge=e, play=[np.nan, np.nan, np.nan, np.nan, False, "False", True, np.nan])))
    assert list(m) == [True, True, False, False, False, False, True, False]     # no `play` = logged before Dec 23: the old rule
    f = tracker.is_play
    assert f(.03, 2, .57) and f(.15, 2, .57) and not f(.0299, 9, .57) and not f(.151, 9, .57) and not f(.05, 1, .57) and not f(.05, 0, None)
    assert f(.05, 5, .5999) and not f(.05, 5, .60) and not f(.05, 5, .40, "UNDER") and f(.05, 5, .41, "UNDER") and not f(.05, 5, .57, "OVER", "goblin")
    assert list(tracker.play_mask(pd.DataFrame(dict(edge=[.05, .01])))) == [True, False]


def graded(n=1, **kw):
    r = dict(game_date=DATE, player="P", stat="PTS", line=22.5, pick="OVER", pick_prob=.6, pick_odds=tracker.DFS_ODDS, edge=.04, dfs=True,
             pp_type="standard", p_over=.6, p_market=.59, p_blend=.59, actual=30, result="win", units=.845)
    return [dict(r, player=f"{kw.get('player', 'P')}{i}", **{k: v for k, v in kw.items() if k != "player"}) for i in range(n)]


def test_the_public_record_counts_old_picks_as_before_and_new_one_book_picks_never():
    reset()
    old = graded(3, player="Old", game_date="2026-12-20")                                                      # no nb column yet
    one = [dict(r, edge=tracker.log_edge(.06, 1), edge_raw=.06, nb=1, play=False) for r in graded(4, player="One")]
    two = [dict(r, edge=tracker.log_edge(.06, 2), edge_raw=.06, nb=2, play=True) for r in graded(2, player="Two")]
    pd.DataFrame(old).to_csv(tracker.OUT_DIR / "tracker_graded.csv", index=False)
    before = dashboard.load_record()
    pd.DataFrame(old + one + two).to_csv(tracker.OUT_DIR / "tracker_graded.csv", index=False)
    after = dashboard.load_record()                                                                             # not our file: it picks by edge
    assert len(before["picks"]) == 3 and [p["player"][:3] for p in after["picks"]] == ["Old"] * 3 + ["Two"] * 2
    assert [p for p in after["picks"] if p["player"].startswith("Old")] == before["picks"]
    assert tracker.tune(pd.DataFrame(old + one + two))["n"] == 5


def test_names_minutes_and_duplicates():
    d = lines(event({"prizepicks": {"Herb Jones": [(8.5, -137, -137)], "Deep Bench": [(3.5, -137, -137)], "Not Playing": [(9.5, -137, -137)]},
                     "draftkings": {"Herbert Jones": [(9.5, -110, -110)]}, "fanduel": {"Herbert Jones": [(9.5, -110, -110)]}}))
    L = main.slate_lines(d, KNOWN, FUT, PRED, DISP)
    res = main.pick_rows(L, FUT, DISP)
    assert set(res[res["pick"].notna()].player) == {"Herbert Jones"}
    notes = dict(zip(res.player, res["note"]))
    assert notes["Not Playing"] == "not found" and "projected 9 min" in notes["Deep Bench"]
    # the same line twice under two spellings (an older pull still in the file): the newer one is the pick, once
    old = d[d.player == "Herb Jones"].copy()
    old["player"], old["line"], old["pulled_at"] = "Herbert Jones", 11.5, f"{DATE} 02:30"
    p = picks(pd.concat([d, old], ignore_index=True))
    assert len(p) == 2 and list(p[p.dfs].line) == [8.5]


def test_a_logged_row_goes_through_the_csv_and_the_grader():
    reset()
    p = picks(slate(["draftkings", "fanduel"]))
    tracker.merge_day(DATE, p)
    box = pd.DataFrame([dict(GAME_DATE=DATE, PLAYER_NAME="Jalen Brunson", MIN=35, PTS=31, REB=4, AST=7, FG3M=3, STL=1, BLK=0, TOV=2)])
    g, _ = tracker.grade_picks(box)
    r = g[g.dfs].iloc[0]
    assert r.result == "win" and r.nb == 2 and r.pc == p[p.dfs].iloc[0].pc and r.fl == 24.5 and r.edge == p[p.dfs].iloc[0].edge
    assert len(dashboard.load_record()["picks"]) == 1


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
