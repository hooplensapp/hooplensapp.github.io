"""Offline tests for the all-books capture: every sportsbook's main line is kept, the board row carries the best
price, PrizePicks rows carry the same list, and old lines files (one book, no new columns) still work.
Synthetic Odds-API-shaped JSON only (no API calls, no credits).

    python3 tests/test_books.py
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import odds  # noqa: E402
import tracker  # noqa: E402

TITLE = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
         "espnbet": "theScore Bet", "fanatics": "Fanatics", "hardrockbet": "Hard Rock Bet", "betrivers": "BetRivers",
         "bovada": "Bovada", "prizepicks": "PrizePicks"}
TIP = "2026-12-24T00:30:00Z"


def event(books, eid="e1", tip=TIP, market="player_points"):
    """books: {api key: {player: [(line, over, under), ...]}}; None for a price = that side isn't offered.
    A key like "prizepicks:alt" puts the quotes in the _alternate market."""
    out = {}
    for key, players in books.items():
        key, _, alt = key.partition(":")
        oc = []
        for who, qs in players.items():
            for ln, o, u in qs:
                if o is not None:
                    oc.append(dict(name="Over", description=who, point=ln, price=o))
                if u is not None:
                    oc.append(dict(name="Under", description=who, point=ln, price=u))
        out.setdefault(key, dict(key=key, title=TITLE.get(key, key.title()), markets=[]))["markets"].append(
            dict(key=market + ("_alternate" if alt else ""), outcomes=oc))
    return dict(id=eid, commence_time=tip, bookmakers=list(out.values()))


def rows(ev, books=odds.DEFAULT_BOOKS):
    return pd.DataFrame(odds.parse_event(ev, books), columns=odds.LINE_COLS)


def one(d, dfs, player="Jalen Brunson"):
    x = d[(d["dfs"] == dfs) & (d["player"] == player)]
    assert len(x) == 1, x.to_string()
    return x.iloc[0]


def test_every_book_is_kept_in_order_with_codes(books=odds.OLD_BOOKS):
    q = {k: {"Jalen Brunson": [(27.5, -110 - i, -110 + 0)]} for i, k in enumerate(
        ["bovada", "betrivers", "hardrockbet", "fanatics", "espnbet", "williamhill_us", "betmgm", "fanduel", "draftkings"])}
    q["lowvig"] = {"Jalen Brunson": [(27.5, -105, -105)]}                  # a book we have no short code for
    b = json.loads(one(rows(event(q), books), False).books_json)
    assert [x[0] for x in b] == ["DK", "FD", "MGM", "CZR", "TSB", "FAN", "HR", "BR", "BOV", "LOWVIG"]
    assert b[0] == ["DK", 27.5, -118, -110] and all(isinstance(v, int) for x in b for v in x[2:])
    assert " " not in one(rows(event(q)), False).books_json                 # compact


def test_main_line_is_the_most_common_one_with_the_best_prices():
    d = rows(event({"draftkings": {"Jalen Brunson": [(28.5, 105, -135)]},
                    "fanduel": {"Jalen Brunson": [(27.5, -115, -105)]},
                    "betmgm": {"Jalen Brunson": [(27.5, -108, -118)]},
                    "bovada": {"Jalen Brunson": [(27.5, -120, 100)]}}))
    r = one(d, False)
    assert r.line == 27.5                                                    # 3 of 4 books, even though DK is first
    assert (r.over_odds, r.over_book) == (-108, "MGM") and (r.under_odds, r.under_book) == (100, "BOV")
    assert r.book == "FanDuel"                                               # one real book at that line, by our order
    assert r.commence == TIP and r.event_id == "e1"


def test_tie_goes_to_the_line_closest_to_the_fair_line():
    # 27.5 is priced 58/42 to the over, 28.5 close to even: the fair line sits near 28.5
    d = rows(event({"draftkings": {"Jalen Brunson": [(27.5, -150, 120)]}, "fanduel": {"Jalen Brunson": [(28.5, -108, -112)]}}))
    assert one(d, False).line == 28.5
    # still level: the first book's line
    d = rows(event({"fanduel": {"Jalen Brunson": [(28.5, -110, -110)]}, "draftkings": {"Jalen Brunson": [(27.5, -110, -110)]}}))
    assert one(d, False).line == 27.5


def test_a_books_own_main_line_is_the_one_priced_closest_to_even():
    d = rows(event({"draftkings": {"Jalen Brunson": [(24.5, -220, 170), (27.5, -112, -112), (30.5, 180, -240)]},
                    "fanduel": {"Jalen Brunson": [(27.5, -110, -114)]}}))
    b = json.loads(one(d, False).books_json)
    assert b == [["DK", 27.5, -112, -112], ["FD", 27.5, -110, -114]]


def test_prizepicks_row_carries_the_books_and_one_real_quote():
    d = rows(event({"prizepicks": {"Jalen Brunson": [(26.5, -137, -137)]},
                    "prizepicks:alt": {"Jalen Brunson": [(21.5, -137, None), (31.5, 100, None)]},
                    "draftkings": {"Jalen Brunson": [(28.5, 105, -135)]},
                    "fanduel": {"Jalen Brunson": [(27.5, -115, -105)]},
                    "betmgm": {"Jalen Brunson": [(27.5, -108, -118)]}}))
    pp = d[d["dfs"]]
    assert sorted(pp.pp_type) == ["demon", "goblin", "standard"]
    for r in pp.itertuples():
        assert (r.ref_line, r.ref_over, r.ref_under, r.ref_book) == (27.5, -115, -105, "FanDuel")   # one book's own quote
        assert json.loads(r.books_json) == json.loads(one(d, False).books_json) and r.commence == TIP
        assert pd.isna(r.over_book) and pd.isna(r.under_book)


def test_no_sportsbook_quote_means_an_empty_list():
    r = one(rows(event({"prizepicks": {"Jalen Brunson": [(26.5, -137, -137)]}})), True)
    assert r.books_json == "[]" and pd.isna(r.ref_line)


def test_one_sided_and_junk_prices_are_ignored():
    d = rows(event({"draftkings": {"Jalen Brunson": [(27.5, -110, None)]}, "fanduel": {"Jalen Brunson": [(27.5, 0, -110)]},
                    "betmgm": {"Jalen Brunson": [(27.5, -110, -110)]}}))
    assert json.loads(one(d, False).books_json) == [["MGM", 27.5, -110, -110]]


def test_spellings_of_one_player_become_one_row():
    d = rows(event({"prizepicks": {"Herb Jones": [(9.5, -137, -137)], "Jimmy Butler III": [(18.5, -137, -137)]},
                    "draftkings": {"Herbert Jones": [(9.5, -110, -110)], "Jimmy Butler": [(18.5, -110, -110)]},
                    "fanduel": {"Herb Jones": [(10.5, -110, -110)], "Jimmy Butler III": [(18.5, -115, -105)]}}))
    assert set(d.player) == {"Herb Jones", "Jimmy Butler III"} and len(d) == 4      # one book row + one PrizePicks row each
    assert [x[0] for x in json.loads(one(d, True, "Herb Jones").books_json)] == ["DK", "FD"]
    # two different players never merge
    d = rows(event({"draftkings": {"Jalen Williams": [(21.5, -110, -110)], "Jaylin Williams": [(6.5, -110, -110)]}}))
    assert set(d.player) == {"Jalen Williams", "Jaylin Williams"}


def test_two_both_way_prizepicks_lines_keep_the_one_next_to_the_books():
    d = rows(event({"prizepicks": {"Jalen Brunson": [(21.5, -137, -137), (27.0, -137, -137)]},
                    "draftkings": {"Jalen Brunson": [(27.5, -110, -110)]}}))
    assert one(d, True).line == 27.0


def test_quotes_survive_the_csv_and_old_files_still_read():
    d = rows(event({"prizepicks": {"Jalen Brunson": [(26.5, -137, -137)]}, "draftkings": {"Jalen Brunson": [(27.5, -115, -105)]},
                    "fanduel": {"Jalen Brunson": [(27.5, -110, -110)]}}))
    back = pd.read_csv(io.StringIO(d.to_csv(index=False)))
    want = [("DK", 27.5, -115, -105), ("FD", 27.5, -110, -110)]
    assert [tracker.quotes_of(r) for r in back.itertuples()] == [want, want]
    # a file from before this update: the one book we kept is the whole list
    old = back[["player", "stat", "line", "over_odds", "under_odds", "book", "dfs", "ref_line", "ref_over", "ref_under", "ref_book"]].copy()
    old.loc[old["dfs"], "ref_book"] = "theScore Bet"
    got = {bool(r.dfs): tracker.quotes_of(r) for r in old.itertuples()}
    assert got[True] == [("TSB", 27.5, -115, -105)] and [q[0] for q in got[False]] == ["DK"]
    # no book at all (PrizePicks only), or a hand-made props.csv with no prices
    bare = pd.DataFrame([dict(player="A B", stat="PTS", line=9.5, dfs=True), dict(player="A B", stat="PTS", line=9.5)])
    assert [tracker.quotes_of(r) for r in bare.itertuples()] == [[], []]
    # one-sided old rows keep the side they had
    assert tracker.quotes_of(dict(line=9.5, over_odds=-120, under_odds=None, book="FanDuel", dfs=False)) == [("FD", 9.5, -120, None)]


def stamped(d, at):
    d = d.copy()
    d["pulled_at"] = d["books_at"] = at
    return d


def csv(d):   # what a later run really sees: the saved file, not the frame in memory
    return pd.read_csv(io.StringIO(d.to_csv(index=False)))


def noon_and_six():
    noon = pd.concat([
        rows(event({"prizepicks": {"Jalen Brunson": [(26.5, -137, -137)]}, "prizepicks:alt": {"Jalen Brunson": [(21.5, -137, None)]},
                    "draftkings": {"Jalen Brunson": [(27.5, -110, -110)]}, "fanduel": {"Jalen Brunson": [(27.5, -115, -105)]}})),
        rows(event({"draftkings": {"Trae Young": [(24.5, -110, -110)]}}, eid="e2"))], ignore_index=True)
    six = rows(event({"prizepicks": {"Jalen Brunson": [(27.5, -137, -137)]}, "draftkings": {"Jalen Brunson": [(28.5, -120, 100)]},
                      "fanduel": {"Jalen Brunson": [(28.5, -112, -112)]}, "betmgm": {"Jalen Brunson": [(28.5, -110, -110)]}}))
    return csv(stamped(noon, "2026-12-23 14:30")), stamped(six, "2026-12-23 18:05")


def test_repull_refreshes_every_book_and_keeps_the_first_price():
    old, new = noon_and_six()
    m, info = odds.merge_moves(old, new, {"e1": ["player_points"]})
    b, pp = one(m, False), m[m.dfs & (m.player == "Jalen Brunson")].set_index("pp_type")
    assert b.line == 28.5 and [q[0] for q in tracker.quotes_of(b)] == ["DK", "FD", "MGM"]
    assert b.open_line == 27.5 and json.loads(b.open_books) == [["DK", 27.5, -110, -110], ["FD", 27.5, -115, -105]]
    assert b.pulled_at == "2026-12-23 18:05"
    s, g = pp.loc["standard"], pp.loc["goblin"]
    assert s.line == 27.5 and s.ref_line == 28.5 and s.pulled_at == "2026-12-23 18:05" and s.open_line == 27.5
    # the goblin itself wasn't re-pulled: its line is still the 2:30 one, but the books behind it are the 6:05 ones
    assert g.line == 21.5 and g.pulled_at == "2026-12-23 14:30" and g.books_at == "2026-12-23 18:05"
    assert (g.ref_line, g.ref_over, g.ref_under, g.ref_book) == (28.5, -120, 100, "DraftKings")      # one book's own quote
    assert tracker.quotes_of(g) == tracker.quotes_of(b)
    # the other game: untouched, and it still knows when it was pulled
    t = one(m, False, "Trae Young")
    assert t.line == 24.5 and t.pulled_at == "2026-12-23 14:30" and pd.isna(t.open_line) and t.commence == TIP
    assert info["moved"] == 1 and info["rows"] == 2 and info["gone"] == 0


def test_repull_links_a_player_the_books_spell_differently_now():
    old, new = noon_and_six()
    new["player"] = "Jalen Brunson Jr."
    m, _ = odds.merge_moves(old, new, {"e1": ["player_points"]})
    x = m[m.event_id == "e1"]
    assert len(x) == 3 and (x.open_line == 27.5).all() and (x.ref_line.dropna() == 28.5).all()


def test_a_second_full_pull_keeps_started_games_and_the_first_price():
    old, new = noon_and_six()            # the second pull came back without e2: that game has tipped off
    plan = odds.plan_of(new)
    assert plan == {"e1": ["player_points"]}
    m, _ = odds.merge_moves(old, new, plan)
    assert set(m.player) == {"Jalen Brunson", "Trae Young"} and one(m, False).open_line == 27.5
    alt = rows(event({"prizepicks:alt": {"Jalen Brunson": [(21.5, -137, None)]}, "draftkings": {"Jalen Brunson": [(27.5, -110, -110)]}}))
    assert odds.plan_of(alt) == {"e1": ["player_points", "player_points_alternate"]}


def test_repull_into_a_file_from_before_every_book_was_kept():
    old, new = noon_and_six()
    legacy = old[[c for c in old if c not in ("books_json", "commence", "over_book", "under_book", "open_books", "pulled_at", "books_at")]]
    m, _ = odds.merge_moves(csv(legacy), new, {"e1": ["player_points"]})
    b = one(m, False)
    assert b.line == 28.5 and json.loads(b.open_books) == [["DK", 27.5, -110, -105]]       # all that file knew
    assert pd.isna(one(m, False, "Trae Young").pulled_at)


def test_the_books_we_ask_for():
    assert len(odds.DEFAULT_BOOKS) == len(odds.OLD_BOOKS) == 10          # 10 names cost the same credit as one
    assert [tracker.book_code(b) for b in odds.DEFAULT_BOOKS[1:]] == ["DK", "FD", "MGM", "TSB", "HR", "BR", "BOL", "PIN", "NOV"]


def test_fair_price_books_never_set_the_price_or_the_line():
    d = rows(event({"prizepicks": {"Jalen Brunson": [(27.5, -137, -137)]}, "draftkings": {"Jalen Brunson": [(27.5, -115, -105)]},
                    "pinnacle": {"Jalen Brunson": [(28.5, 104, -118)]}, "novig": {"Jalen Brunson": [(28.5, 110, -112)]},
                    "betonlineag": {"Jalen Brunson": [(27.5, 105, -125)]}}))
    b, pp = one(d, False), one(d, True)
    assert (b.line, b.over_odds, b.over_book, b.under_odds, b.under_book, b.book) == (27.5, -115, "DK", -105, "DK", "DraftKings")
    assert [x[0] for x in json.loads(b.books_json)] == [x[0] for x in json.loads(pp.books_json)] == ["DK", "BOL", "PIN", "NOV"]
    # nobody to bet with: no sportsbook row, but PrizePicks' line still has a fair price behind it
    d = rows(event({"prizepicks": {"Jalen Brunson": [(27.5, -137, -137)]}, "pinnacle": {"Jalen Brunson": [(28.5, -110, -110)]}}))
    assert d.dfs.all() and one(d, True).ref_line == 28.5 and one(d, True).ref_book == "Pinnacle"


def test_a_quote_with_a_huge_vig_is_not_an_opinion():
    d = rows(event({"novig": {"Jalen Brunson": [(27.5, -175, -175)]}, "draftkings": {"Jalen Brunson": [(27.5, -115, -115)]},
                    "fanduel": {"Jalen Brunson": [(27.5, -122, -122)]}, "betmgm": {"Jalen Brunson": [(27.5, -123, -123)]}}))
    assert [x[0] for x in json.loads(one(d, False).books_json)] == ["DK", "FD"]         # 107.0%, 109.9%, 110.3%, 127%


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")


def test_far_off_leftover_quotes_are_not_opinions():
    import json as _j
    import tracker as _t
    junk, good = ["NOV", 29.5, 2028, -19900], ["DK", 15.5, -115, -111]
    assert not _t.real_quote(2028, -19900) and not _t.real_quote(-99900, 900) and _t.real_quote(-115, -111) and _t.real_quote(230, -310)
    assert [q[0] for q in _t.quotes_of(dict(books_json=_j.dumps([good, junk]), line=15.5, dfs=True))] == ["DK"]
    assert _t.quotes_of(dict(books_json=_j.dumps([junk]), line=15.5, dfs=True)) == []


def test_a_pull_for_one_game_leaves_the_others_alone(monkeypatch):
    import pandas as _pd
    import odds as _o
    day = _pd.Timestamp.now(tz="America/New_York").normalize() + _pd.Timedelta(days=1)
    ev = [dict(id=i, home_team=h, away_team=a, commence_time=(day + _pd.Timedelta(hours=19)).tz_convert("UTC").isoformat())
          for i, h, a in (("e1", "Indiana Pacers", "Orlando Magic"), ("e2", "Atlanta Hawks", "Milwaukee Bucks"), ("e3", "Utah Jazz", "Miami Heat"))]
    asked = []
    monkeypatch.setattr(_o, "api_key", lambda: "k")
    monkeypatch.setattr(_o, "_events_with_headers", lambda k: (ev, {"x-requests-remaining": "5"}))
    monkeypatch.setattr(_o, "games_later", lambda d: 0)
    monkeypatch.setattr(_o, "_odds_for", lambda ids, m, b, k: (asked.extend(ids), (_pd.DataFrame(), 3))[1])
    monkeypatch.setenv("HL_SPLURGE", "1")
    monkeypatch.setenv("HL_GAMES", "pacers, Hawks")
    _o.fetch_props(_pd.Timestamp(day.date()), ["RA"], ["draftkings"])
    assert asked == ["e1", "e2"]
