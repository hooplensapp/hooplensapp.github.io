"""Offline tests for the per-game lock: a pick is final once it's logged, and nothing is logged or removed for a game that
has tipped off. Christmas has games from noon to 10:30 pm ET, so a fixed 6:50 pm lock would be wrong all day.

    python3 tests/test_tipoff.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
os.environ.pop("HL_LOCK_OVERRIDE", None)
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import main  # noqa: E402
import odds  # noqa: E402
import tracker  # noqa: E402
from config import DATA_DIR  # noqa: E402
from test_books import event  # noqa: E402

XMAS = "2026-12-25"
NOON, NIGHT = "2026-12-25T17:00:00Z", "2026-12-26T03:30:00Z"            # noon and 10:30 pm Eastern
T = [0, 18, 26, 32, 99]
DISP = {"PTS": dict(kind="nb", k=3.3, tiers=T, kt=[1.0, 2.9, 5.2, 10.4], pa=1.0, pb=0.0)}
FUT = pd.DataFrame(dict(PLAYER_ID=[1, 2, 3, 4], PLAYER_NAME=["Jalen Brunson", "Victor Wembanyama", "Stephen Curry", "Nikola Jokić"],
                        TEAM=["NYK", "SAS", "GSW", "DEN"], OPP=["SAS", "NYK", "DEN", "GSW"], GAME_DATE=pd.Timestamp(XMAS)))
PRED = pd.DataFrame(dict(PTS=[25.0, 24.0, 26.0, 28.0], MIN=[34.0] * 4))
KNOWN = list(zip(FUT.PLAYER_ID, FUT.PLAYER_NAME))


def et(s):
    return pd.Timestamp(f"{XMAS} {s}", tz="America/New_York")


def reset():
    tracker.OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for f in (tracker.PICKS, DATA_DIR / "tips.csv"):
        f.unlink(missing_ok=True)


def books(name, line):
    return {k: {name: [(line, -110, -110)]} for k in ("draftkings", "fanduel")}


def lines(at, players=("Jalen Brunson", "Stephen Curry"), line=24.5):
    where = {"Jalen Brunson": ("e1", NOON), "Victor Wembanyama": ("e1", NOON), "Stephen Curry": ("e2", NIGHT), "Nikola Jokic": ("e2", NIGHT)}
    d = pd.concat([pd.DataFrame(odds.parse_event(event(books(p, line), eid=where[p][0], tip=where[p][1]), odds.DEFAULT_BOOKS),
                                columns=odds.LINE_COLS) for p in players], ignore_index=True)
    d["pulled_at"] = d["books_at"] = f"{XMAS} {at}"
    return d


def run(now, d, outs=(), pred=PRED):
    """One `props` run at that Eastern time."""
    real, main.now_et = main.now_et, lambda: et(now)
    try:
        L = main.slate_lines(d, KNOWN, FUT, pred, DISP)
        return main.log_day(XMAS, L, main.pick_rows(L, FUT, DISP), FUT, pred, DISP, outs)
    finally:
        main.now_et = real


def test_each_game_locks_at_its_own_tip_off():
    lock = main.picks_locked
    assert not lock(XMAS, et("11:59"), NOON) and lock(XMAS, et("12:00"), NOON)
    assert not lock(XMAS, et("19:30"), NIGHT) and lock(XMAS, et("22:30"), NIGHT)          # 6:50 pm means nothing here
    assert lock(XMAS, pd.Timestamp("2026-12-26 00:30", tz="America/New_York"), NIGHT)
    # no tip-off time: the old rule
    assert not lock(XMAS, et("18:49"), None) and lock(XMAS, et("18:50"), None) and lock(XMAS, et("18:50"), float("nan"))
    os.environ["HL_LOCK_OVERRIDE"] = "1"
    try:
        assert not lock(XMAS, et("23:00"), NOON)
    finally:
        os.environ.pop("HL_LOCK_OVERRIDE")


def test_a_late_first_run_only_logs_games_that_have_not_started():
    reset()
    m = run("14:20", lines("11:20"))                    # GitHub started the 11:17 run three hours late
    assert list(m["added"].player.unique()) == ["Stephen Curry"]
    assert set(tracker.day_picks(XMAS).player) == {"Stephen Curry"}


def test_a_later_run_adds_new_lines_but_only_for_games_still_to_come():
    reset()
    run("11:30", lines("11:20", players=["Jalen Brunson"]))
    m = run("18:55", lines("18:52", players=["Jalen Brunson", "Victor Wembanyama", "Stephen Curry", "Nikola Jokic"]))   # after the old 6:50 lock
    assert sorted(m["added"].player.unique()) == ["Nikola Jokić", "Stephen Curry"]
    assert set(tracker.day_picks(XMAS).player) == {"Jalen Brunson", "Stephen Curry", "Nikola Jokić"}


def test_nothing_is_removed_once_the_game_has_started():
    reset()
    run("11:30", lines("11:20"))
    m = run("12:10", lines("11:20"), outs=["Jalen Brunson", "Stephen Curry"])
    assert set(m["removed"].player) == {"Stephen Curry"} and set(tracker.day_picks(XMAS).player) == {"Jalen Brunson"}
    # same for a minutes cut
    reset()
    run("11:30", lines("11:20"))
    run("12:10", lines("11:20"), pred=PRED.assign(MIN=[5.0, 34.0, 5.0, 34.0]))
    assert set(tracker.day_picks(XMAS).player) == {"Jalen Brunson"}


def test_a_scratched_player_is_not_in_the_pool_any_more_but_his_tip_off_is_known():
    # ruled out = gone from tonight's players AND maybe from the lines: the logged pick remembers its own tip-off
    reset()
    run("11:30", lines("11:20"))
    real, main.now_et = main.now_et, lambda: et("12:10")
    try:
        fut, pred = FUT.iloc[1:2].reset_index(drop=True), PRED.iloc[1:2].reset_index(drop=True)
        L = main.slate_lines(lines("11:20", players=["Victor Wembanyama"]), KNOWN, fut, pred, DISP)
        m = main.log_day(XMAS, L, main.pick_rows(L, fut, DISP), fut, pred, DISP, ["Jalen Brunson", "Stephen Curry"])
    finally:
        main.now_et = real
    assert set(m["removed"].player) == {"Stephen Curry"}


def test_old_prices_do_not_become_new_picks():
    reset()
    run("11:30", lines("11:20", players=["Jalen Brunson"]))
    # 5 pm rebuild from the saved file: Curry's minutes are back up, but his price is from 11:20
    assert len(run("17:00", lines("11:20"))["added"]) == 0
    assert len(run("17:00", lines("16:40"))["added"]) == 1
    # the day's first card is logged whatever the delay (a run that crashed after the pull)
    reset()
    assert len(run("17:00", lines("11:20"))["added"]) == 1


def test_tip_offs_from_espn_when_the_lines_file_has_none():
    reset()
    old = lines("11:20").drop(columns=["commence"])
    pd.DataFrame([dict(GAME_DATE=XMAS, HOME="NYK", AWAY="SAS", TIP_UTC="2026-12-25T17:00Z"),
                  dict(GAME_DATE="2026-12-26", HOME="GSW", AWAY="DEN", TIP_UTC="2026-12-27T01:00Z")]).to_csv(DATA_DIR / "tips.csv", index=False)
    m = run("12:30", old)
    assert list(m["added"].player.unique()) == ["Stephen Curry"]         # Brunson's game is on; Curry's tip isn't known: 6:50 pm rule
    reset()
    assert len(run("18:55", old)["added"]) == 0                          # nothing known at all: 6:50 pm for everyone


def test_tips_by_team():
    reset()
    L = main.slate_lines(lines("11:20", players=["Jalen Brunson", "Victor Wembanyama", "Stephen Curry"]), KNOWN, FUT, PRED, DISP)
    assert main.tips_of(L, XMAS) == {"NYK": NOON, "SAS": NOON, "GSW": NIGHT, "DEN": NIGHT}
    # one mismatched player can't move his team's tip-off
    bad = L[L.who == "Victor Wembanyama"].assign(commence=NIGHT)
    more = pd.concat([L, L[L.who == "Jalen Brunson"].assign(who="Mikal Bridges"), bad], ignore_index=True)
    assert main.tips_of(more, XMAS)["NYK"] == NOON
    pd.DataFrame([dict(GAME_DATE=XMAS, HOME="BOS", AWAY="MIA", TIP_UTC="2026-12-25T19:30Z")]).to_csv(DATA_DIR / "tips.csv", index=False)
    assert main.tips_of(L, XMAS)["MIA"] == "2026-12-25T19:30:00Z" and main.tips_of(None, XMAS) == {"BOS": "2026-12-25T19:30:00Z", "MIA": "2026-12-25T19:30:00Z"}
    assert main.tips_of(None, "2026-12-24") == {}


def test_a_close_can_still_be_read_after_tip_off_if_the_price_is_from_before():
    reset()
    run("11:30", lines("11:20"))
    late = lines("11:50", line=26.5)
    m = run("12:03", late)                               # pulled 11:50, tipped off at noon while the run was working
    assert m["closed"] == 2 and len(m["added"]) == 0
    p = tracker.day_picks(XMAS).set_index("player")
    assert (p.line == 24.5).all() and (p.close_line == 26.5).all() and (p.p_market_close > p.p_market).all()
    # a price from after tip-off (it can't happen with our pulls) is not a closing price
    reset()
    run("11:30", lines("11:20"))
    assert run("12:30", lines("12:10", line=26.5))["closed"] == 1        # Curry only


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
