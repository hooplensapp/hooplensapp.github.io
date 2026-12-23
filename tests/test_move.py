"""Offline tests for the evening re-pull, run the way GitHub runs it: a fresh machine that only has what the state branch
gives back (the lines file and tracker_picks.csv - no props_<date>.csv).

    python3 tests/test_move.py
"""
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
for v in ("HL_LOCK_OVERRIDE", "HL_MOVE_PULL"):
    os.environ.pop(v, None)
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import main  # noqa: E402
import odds  # noqa: E402
import tracker  # noqa: E402
from config import DATA_DIR  # noqa: E402
from test_books import event  # noqa: E402

DAY = "2026-12-26"
TIP = {"e1": "2026-12-27T00:00:00Z", "e2": "2026-12-27T00:30:00Z", "e3": "2026-12-27T03:00:00Z", "early": "2026-12-26T22:00:00Z"}
T = [0, 18, 26, 32, 99]
DISP = {s: dict(kind="nb", k=5.0, tiers=T, kt=[2.0, 5.0, 8.0, 12.0], pa=1.0, pb=0.0) for s in ("PTS", "AST")}
NAMES = ["Jalen Brunson", "Trae Young", "Nikola Jokić", "Herbert Jones"]
FUT = pd.DataFrame(dict(PLAYER_ID=range(4), PLAYER_NAME=NAMES, TEAM=["NYK", "WAS", "DEN", "NOP"], OPP=["SAS", "POR", "GSW", "BKN"],
                        GAME_DATE=pd.Timestamp(DAY)))
PRED = pd.DataFrame(dict(PTS=[25.0, 24.0, 28.0, 10.0], AST=[7.0, 10.0, 10.0, 3.0], MIN=[34.0] * 4))
FILE = tracker.OUT_DIR / f"props_{DAY}_lines.csv"
MK = {"PTS": "player_points", "AST": "player_assists"}


@contextmanager
def clock(hm):
    now = pd.Timestamp(f"{DAY} {hm}", tz="America/New_York")
    saved = main.now_et, odds.now_utc, odds.stamp_et, tracker.stamp_et, odds._get, odds.api_key
    main.now_et, odds.now_utc = (lambda: now), (lambda: now.tz_convert("UTC"))
    odds.stamp_et = tracker.stamp_et = lambda: now.strftime("%Y-%m-%d %H:%M")
    odds.api_key = lambda: "k"
    try:
        yield
    finally:
        main.now_et, odds.now_utc, odds.stamp_et, tracker.stamp_et, odds._get, odds.api_key = saved


def game(eid, who, stat, book, pp=None, n=3):
    """One market of one game: n sportsbooks at `book`, PrizePicks at `pp`."""
    b = {k: {who: [(book, -110, -110)]} for k in ("draftkings", "fanduel", "betmgm")[:n]}
    if pp is not None:
        b["prizepicks"] = {who: [(pp, -137, -137)]}
    return event(b, eid=eid, tip=TIP[eid], market=MK[stat])


NOON = [game("e1", "Jalen Brunson", "PTS", 24.5, 22.5),         # a play: the books are two points higher
        game("e1", "Jalen Brunson", "AST", 6.5, 6.5),           # nothing: same line, even price
        game("e2", "Trae Young", "PTS", 24.5, 23.0),            # a lean: a point and a half
        game("e3", "Nikola Jokic", "PTS", 28.5, 28.0, n=0),     # no sportsbook: nothing to compare
        game("e3", "Herb Jones", "PTS", 24.5, 24.0)]            # differs, but not enough to clear the break-even


def noon_run():
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in (tracker.PICKS, FILE, tracker.OUT_DIR / f"props_{DAY}.csv", tracker.BLEND_FILE):
        f.unlink(missing_ok=True)
    d = pd.concat([pd.DataFrame(odds.parse_event(e, odds.DEFAULT_BOOKS), columns=odds.LINE_COLS) for e in NOON], ignore_index=True)
    d["pulled_at"] = d["books_at"] = f"{DAY} 14:30"
    d.to_csv(FILE, index=False)
    with clock("14:31"):
        return props_run()


def props_run():
    L = main.slate_lines(pd.read_csv(FILE), list(zip(FUT.PLAYER_ID, FUT.PLAYER_NAME)), FUT, PRED, DISP)
    return main.log_day(DAY, L, main.pick_rows(L, FUT, DISP), FUT, PRED, DISP)


def api(answers, left=400, tips=TIP):
    """answers: {(event, market): response}. Returns (_get, the paid calls made)."""
    calls = []

    def get(url, params):
        if url.endswith("/events"):
            return [dict(id=e, commence_time=t) for e, t in tips.items()], {"x-requests-remaining": str(left)}
        eid = url.split("/")[-2]
        for mk in params["markets"].split(","):
            calls.append((eid, mk))
        got = [answers[(eid, mk)] for mk in params["markets"].split(",") if (eid, mk) in answers]
        js = dict(got[0], bookmakers=[b for g in got for b in g["bookmakers"]]) if got else dict(id=eid, commence_time=tips[eid], bookmakers=[])
        return js, {"x-requests-remaining": str(left - 1)}
    return get, calls


def test_the_picks_we_start_from():
    m = noon_run()
    p = m["added"].set_index(["player", "stat", "dfs"])
    assert tracker.play_mask(m["added"]).sum() == 1 and p.loc[("Jalen Brunson", "PTS", True), "edge"] >= 0.03
    assert 0 < p.loc[("Trae Young", "PTS", True), "edge"] < 0.03 and p.loc[("Herbert Jones", "PTS", True), "edge"] < 0


def test_plays_then_leans_then_lines_that_differ():
    noon_run()
    want = main.repull_wants(pd.read_csv(FILE), tracker.day_picks(DAY))
    order = [next(iter(odds.move_plan({k: v for k, v in want.items() if k not in done}, 1).items())) for done in (
        [], [("e1", "player_points")], [("e1", "player_points"), ("e2", "player_points")])]
    assert order == [("e1", ["player_points"]), ("e2", ["player_points"]), ("e3", ["player_points"])]
    assert set(want) == {("e1", "player_points"), ("e2", "player_points"), ("e3", "player_points")}     # not the even Brunson assists
    # the pick log can't be read (or a first run that never logged): the lines that differ still count
    assert set(main.repull_wants(pd.read_csv(FILE), tracker.day_picks("2026-01-01"))) == set(want)
    # picks logged before the game id was stored are found by name, whatever the spelling
    old = tracker.day_picks(DAY).drop(columns=["event_id"])
    assert main.repull_wants(pd.read_csv(FILE), old) == want


def test_a_fresh_runner_repulls_and_the_close_is_real():
    noon_run()
    (tracker.OUT_DIR / f"props_{DAY}.csv").unlink(missing_ok=True)              # what stopped it in production
    locked = tracker.day_picks(DAY)
    up = {("e1", "player_points"): game("e1", "Jalen Brunson", "PTS", 26.5, 24.5), ("e2", "player_points"): game("e2", "Trae Young", "PTS", 24.5, 23.0)}
    with clock("18:05"):
        odds._get, calls = api(up)
        main.move_pull(DAY, FILE)
        assert calls == [("e1", "player_points"), ("e2", "player_points"), ("e3", "player_points")]
        L = pd.read_csv(FILE)
        b = L[~L.dfs & (L.player == "Jalen Brunson") & (L.stat == "PTS")].iloc[0]
        assert b.line == 26.5 and b.open_line == 24.5 and b.pulled_at == f"{DAY} 18:05"
        assert (L[(L.stat == "AST")].pulled_at == f"{DAY} 14:30").all()
        m = props_run()
    now = tracker.day_picks(DAY).set_index(["player", "stat", "dfs"])
    play = now.loc[("Jalen Brunson", "PTS", True)]
    assert play.line == 22.5 and play.p_market == locked[locked.dfs & (locked.stat == "PTS") & (locked.player == "Jalen Brunson")].iloc[0].p_market
    assert play.close_at == f"{DAY} 18:05" and play.close_line == 24.5 and play.close_nb == 3 and play.p_market_close > play.p_market + 0.05
    assert m["closed"] == 4 and len(m["added"]) == 0                             # both rows of the two players that came back
    assert now.loc[("Jalen Brunson", "AST", True)].isna()["p_market_close"]      # not re-pulled: no closing price
    g = tracker.add_clv(tracker.day_picks(DAY)).set_index(["player", "stat", "dfs"])
    assert g.loc[("Jalen Brunson", "PTS", True), "clv"] > 0.05 and g.loc[("Jalen Brunson", "PTS", True), "clv_beat"] == 1
    assert pd.isna(g.loc[("Jalen Brunson", "AST", True), "clv"])
    # the backup triggers rebuild from the same file: nothing new is learned, nothing changes
    before = tracker.PICKS.read_text()
    with clock("18:35"):
        assert props_run()["closed"] == 0
    assert tracker.PICKS.read_text() == before


def test_budget_decides_how_many():
    noon_run()
    for left, n in ((12, 1), (13, 2), (400, 3)):     # Dec 26 with no schedule file: about 38 games still to come this month
        with clock("18:05"):
            odds._get, calls = api({}, left=left)
            real, odds.move_budget = odds.move_budget, lambda r, d, g, **k: int(float(r)) - 11
            try:
                main.move_pull(DAY, FILE)
            finally:
                odds.move_budget = real
        assert len(calls) == n and calls[0] == ("e1", "player_points")
        noon_run()


def test_no_credits_switched_off_or_too_soon():
    noon_run()
    before = FILE.read_text()
    with clock("18:05"):
        odds._get, calls = api({}, left=0)
        main.move_pull(DAY, FILE)
        assert calls == [] and FILE.read_text() == before
        odds._get, calls = api({})
        os.environ["HL_MOVE_PULL"] = "0"
        main.move_pull(DAY, FILE)
        os.environ.pop("HL_MOVE_PULL")
        assert calls == []
    with clock("14:50"):                              # the first pull ran late: 20 minutes later there is nothing to learn
        odds._get, calls = api({})
        main.move_pull(DAY, FILE)
        assert calls == [] and FILE.read_text() == before


def test_started_games_are_left_alone():
    noon_run()
    with clock("19:26"):                              # e1 is on, e2 starts in four minutes, e3 is at 10 pm
        odds._get, calls = api({})
        main.move_pull(DAY, FILE)
    assert calls == [("e3", "player_points")]


def test_a_lines_file_from_before_game_ids():
    noon_run()
    old = tracker.OUT_DIR / "legacy.csv"
    pd.read_csv(FILE)[["player", "stat", "line", "over_odds", "under_odds", "book", "dfs"]].to_csv(old, index=False)
    with clock("18:05"):
        odds._get, calls = api({})
        try:
            main.move_pull(DAY, old)
            raise AssertionError("should skip")
        except SystemExit as e:
            assert "predates" in str(e) and calls == []


def test_tip_offs_are_filled_in_for_an_older_file():
    noon_run()
    pd.read_csv(FILE).drop(columns=["commence", "books_json", "over_book", "under_book"]).to_csv(FILE, index=False)
    with clock("18:05"):
        odds._get, _ = api({("e1", "player_points"): game("e1", "Jalen Brunson", "PTS", 26.5, 24.5)})
        main.move_pull(DAY, FILE)
    L = pd.read_csv(FILE)
    assert dict(zip(L.event_id, L.commence)) == {k: v for k, v in TIP.items() if k != "early"}


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
