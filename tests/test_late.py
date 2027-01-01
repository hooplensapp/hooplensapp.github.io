"""A line that wasn't a play in the morning becomes one when the books move and PrizePicks doesn't (tracker.late_plays)."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

import main  # noqa: E402
import tracker  # noqa: E402
from test_lock import DATE, NOON, SIX, pick_row  # noqa: E402


def pp(edge, play, at, line=6.5, pick="UNDER", player="Alpha Guard", **k):
    return dict(pick_row(player, "RA", line, pick, 0.45, dfs=True, pp_type="standard", edge=edge, at=at), play=play, **k)


def day(first, *later):
    m = None
    tracker.PICKS.parent.mkdir(parents=True, exist_ok=True)
    tracker.PICKS.unlink(missing_ok=True)
    tracker.merge_day(DATE, pd.DataFrame(first))
    for rows in later:
        m = tracker.merge_day(DATE, pd.DataFrame(rows))
    return m, tracker.day_picks(DATE)


def test_a_lean_becomes_a_play_at_the_later_price():
    m, d = day([pp(0.01, False, NOON)], [pp(0.04, True, SIX, line=6.0)])
    assert m["late"] == 1 and len(d) == 1 and tracker.play_mask(d).all()
    r = d.iloc[0]
    assert r["line"] == 6.0 and r["pulled_at"] == SIX and r["p_market_open"] == r["p_market"]
    assert r["first_line"] == 6.5 and r["first_pick"] == "UNDER"           # what we said first is kept


def test_a_play_is_never_taken_back_or_repriced():
    for later in (pp(0.01, False, SIX, line=5.5), pp(0.06, True, SIX, line=7.5)):
        m, d = day([pp(0.04, True, NOON)], [later])
        assert m["late"] == 0 and len(d) == 1 and d.iloc[0]["line"] == 6.5 and tracker.play_mask(d).all()
    m, d = day([pp(0.01, False, NOON)], [pp(0.04, True, SIX)], [pp(0.05, True, f"{DATE} 18:40", line=7.5)])
    assert m["late"] == 0 and d.iloc[0]["line"] == 6.5                     # once it is a play, it is locked too


def test_only_a_later_pull_of_a_standard_prizepicks_line_counts():
    assert day([pp(0.01, False, NOON)], [pp(0.04, True, NOON)])[0]["late"] == 0          # the same prices read again
    book = lambda e, play, at: dict(pick_row("Alpha Guard", "RA", 6.5, "UNDER", 0.45, edge=e, at=at), play=play)  # noqa: E731
    assert day([book(0.01, False, NOON)], [book(0.04, True, SIX)])[0]["late"] == 0
    gob = lambda e, play, at: dict(pp(e, play, at), pp_type="goblin")  # noqa: E731
    assert day([gob(0.01, False, NOON)], [gob(0.04, True, SIX)])[0]["late"] == 0


def test_a_player_ruled_out_does_not_come_back_as_a_late_play():
    day([pp(0.01, False, NOON)])
    m = tracker.merge_day(DATE, pd.DataFrame([pp(0.04, True, SIX)]), {"Alpha Guard": "out"})
    assert m["late"] == 0 and len(tracker.day_picks(DATE)) == 0


def test_a_line_prizepicks_took_down_leaves_the_board():
    r = lambda **k: NS(**{**dict(dfs=True, kind="standard", pulled_at=NOON, books_at=SIX), **k})  # noqa: E731
    assert main.taken_down(r())
    assert not main.taken_down(r(pulled_at=SIX)) and not main.taken_down(r(kind="goblin")) and not main.taken_down(r(dfs=False))
    assert not main.taken_down(r(books_at=None)) and not main.taken_down(r(pulled_at=float("nan")))


def test_a_line_prizepicks_took_down_is_never_logged():
    """Jan 1, 2027: a teammate was ruled out, the books moved, and the line PrizePicks had just pulled became a 'play'."""
    L = pd.DataFrame([dict(who="Alpha Guard", stat="RA", dfs=True, kind="standard", pulled_at=NOON, books_at=SIX),
                      dict(who="Echo Big", stat="RA", dfs=True, kind="standard", pulled_at=SIX, books_at=SIX)])
    book = dict(pick_row("Alpha Guard", "RA", 6.5, "UNDER", 0.45, at=SIX), play=False)
    rows = pd.DataFrame([pp(0.04, True, NOON), pp(0.04, True, SIX, player="Echo Big"), book])
    out = main.still_posted(rows, L)
    assert list(zip(out["player"], out["dfs"])) == [("Echo Big", True), ("Alpha Guard", False)]     # the sportsbook row stays
    assert len(main.still_posted(rows.iloc[:0], L)) == 0
