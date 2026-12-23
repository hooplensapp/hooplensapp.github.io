"""Offline tests for the official card, what the board gets, and grading by loose player name.

    python3 tests/test_card.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import dashboard  # noqa: E402
import main  # noqa: E402
import tracker  # noqa: E402
from test_picks import DATE, DISP, FUT, KNOWN, PRED, lines, reset  # noqa: E402
from test_books import event  # noqa: E402


def logged(player, stat="PTS", edge=.04, nb=3, dfs=True, kind=None, **kw):
    return dict(dict(game_date=DATE, player=player, stat=stat, line=20.5, pick="OVER", pick_prob=.58, pick_odds=tracker.DFS_ODDS, edge=edge, nb=nb,
                     p_market=.58, p_blend=.58, dfs=dfs, pp_type=kind or ("standard" if dfs else "")), **kw)


def put(*rows):
    reset()
    real, tracker.stamp_et = tracker.stamp_et, lambda: f"{DATE} 14:31"
    try:
        tracker.merge_day(DATE, pd.DataFrame(rows))
    finally:
        tracker.stamp_et = real


def test_plays_first_then_the_best_leans():
    put(logged("Lean Low", edge=.004), logged("Play Small", edge=.031), logged("Pass", edge=-.02), logged("One Book", edge=.029, nb=1),
        logged("Play Big", edge=.06, dfs=False), logged("Lean High", edge=.02), logged("No Book", edge=.02, nb=0),
        logged("Way Off", edge=.3), logged("Too Good", edge=.029, pc=.63, play=False), logged("Gob", edge=.09, kind="goblin"))
    c = tracker.official_card(DATE)
    assert [x["player"] for x in c] == ["Play Small", "Play Big", "Lean High", "Lean Low", "One Book"]
    assert c[0] == dict(player="Play Small", stat="PTS", line=20.5, pick="OVER", prob=.58, edge=.031, pp=True, nb=3, at="14:31")
    assert c[1]["pp"] is False and tracker.official_card("2026-01-01") == []


def test_plays_are_not_ranked_by_edge():
    put(logged("Bigger edge", edge=.09, nb=2, play=True), logged("More books", edge=.031, nb=8, play=True))
    assert [x["player"] for x in tracker.official_card(DATE)] == ["More books", "Bigger edge"]


def test_card_is_short_and_shows_a_lean_once():
    put(*[logged(f"P{i}", edge=.001 * i) for i in range(20)], logged("P19", edge=.018, dfs=False), logged("Star", edge=.05), logged("Star", edge=.04, dfs=False))
    c = tracker.official_card(DATE)
    assert len(c) == 12 and [x["player"] for x in c[:4]] == ["Star", "Star", "P19", "P18"]      # both plays count in the record, so both show
    assert len({(x["player"], x["stat"]) for x in c[2:]}) == 10


def test_picks_from_before_the_book_count_was_logged():
    put({k: v for k, v in logged("Old").items() if k != "nb"})
    assert tracker.official_card(DATE)[0]["nb"] is None


def test_what_the_board_gets():
    d = lines(event({"prizepicks": {"Jalen Brunson": [(22.5, -137, -137)]}, "prizepicks:alt": {"Jalen Brunson": [(18.5, -137, None)]},
                     "draftkings": {"Jalen Brunson": [(24.5, -110, -110)]}, "fanduel": {"Jalen Brunson": [(24.5, -105, -115)]}}),
              event({"prizepicks": {"Trae Young": [(23.5, -137, -137)]}}, eid="e2"))
    d = d.astype(object)
    d.loc[d.player == "Jalen Brunson", "open_line"] = 23.5
    d.loc[d.player == "Jalen Brunson", "open_books"] = '[["DK",23.5,-110,-110]]'
    d.loc[d.player == "Trae Young", "pulled_at"] = f"{DATE} 18:05"          # one small re-pull must not date the whole board
    L = main.slate_lines(d, KNOWN, FUT, PRED, DISP)
    put(logged("Jalen Brunson"))
    got = {}
    real = dashboard.build_payload, dashboard.render
    dashboard.build_payload = lambda df, model, pred, props, roster: got.update(props=props) or dict(slate_date=DATE)
    dashboard.render = lambda payload, path, scoring: payload
    try:
        out = main.make_dashboard(FUT.assign(FUTURE=1), SimpleNamespace(disp=DISP), L, pred=PRED)
    finally:
        dashboard.build_payload, dashboard.render = real
    p = got["props"]
    b, pp, g, t = p[("jalen brunson", "PTS")], p[("jalen brunson", "PTS", "pp")], p[("jalen brunson", "PTS", "alt")][0], p[("trae young", "PTS", "pp")]
    assert b["nb"] == pp["nb"] == g["nb"] == 2 and g["pc"] > pp["pc"] > b["pc"] and b["bk"] == [["DK", 24.5, -110, -110], ["FD", 24.5, -105, -115]]
    assert (b["obk"], b["ubk"], b["over"], b["under"]) == ("FD", "DK", -105, -110) and "obk" not in pp and g["type"] == "goblin"
    assert pp["mv"]["dl"] == 1.0 and pp["mv"]["dp"] > 0.03
    assert t["pc"] is None and t["nb"] == 0 and t["bk"] == [] and "rl" not in t
    assert out["tips"] == {k: "2026-12-24T00:30:00Z" for k in ("NYK", "SAS", "WAS", "POR")}
    assert [c["player"] for c in out["card"]] == ["Jalen Brunson"] and out["lines_at"] == f"{DATE} 14:30"


def box(name, pts, **kw):
    return dict(dict(GAME_DATE=DATE, PLAYER_NAME=name, MIN=30, PTS=pts, REB=4, AST=7, FG3M=3, STL=1, BLK=0, TOV=2), **kw)


def test_grading_finds_the_player_however_the_box_score_spells_him():
    put(logged("Nikola Jokić"), logged("Jalen Williams"), logged("Ties Player", line=20.0))
    g, s = tracker.grade_picks(pd.DataFrame([box("Nikola Jokic", 28), box("Nikola Jokić", 0, MIN=0), box("Jaylin Williams", 30), box("Ties Player", 20)]))
    r = g.set_index("player")
    assert len(g) == 3 and r.loc["Nikola Jokić", "result"] == "win" and r.loc["Nikola Jokić", "actual"] == 28
    assert r.loc["Jalen Williams", "result"] == "pending" and r.loc["Ties Player", "result"] == "push" and r.loc["Ties Player", "units"] == 0


def test_the_tracker_page_leads_with_plays():
    put(logged("A"), logged("B", edge=.01), logged("C", edge=.029, nb=1))
    _, s = tracker.grade_picks(pd.DataFrame([box("A", 28), box("B", 2), box("C", 3)]))
    assert list(s.group[:2]) == ["PLAYS", "ALL LINES"] and (s.wins[0], s.losses[0], s.picks[1]) == (1, 0, 3)
    put(logged("B", edge=.01))
    g, s = tracker.grade_picks(pd.DataFrame([box("B", 2)]))
    assert "No graded plays yet" in tracker.report_html(s, g, None, tracker.OUT_DIR / "t.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
