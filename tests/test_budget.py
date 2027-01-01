"""Offline tests for how the month's odds credits are spent: by games still to play, not by days on the calendar.

    python3 tests/test_budget.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import main  # noqa: E402
import odds  # noqa: E402
from config import DATA_DIR  # noqa: E402
from test_books import event  # noqa: E402

M = odds.DEFAULT_MARKETS
# the real schedule from Dec 22, 2026: games per night
DEC = {22: 3, 23: 15, 25: 5, 26: 8, 27: 12, 28: 4, 29: 9, 30: 6, 31: 9}


def schedule(nights=DEC, month="2026-12"):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = [dict(GAME_ID=f"{d}{i}", GAME_DATE=f"{month}-{d:02d}", HOME="AAA", AWAY="BBB") for d, n in nights.items() for i in range(n)]
    rows += [dict(GAME_ID=f"j{i}", GAME_DATE="2027-01-02", HOME="AAA", AWAY="BBB") for i in range(10)]     # next month: new credits
    pd.DataFrame(rows).to_csv(DATA_DIR / "schedule.csv.gz", index=False)


def test_market_order_is_shared():
    assert M == ["PTS", "RA", "REB", "PR", "PRA", "AST", "FG3M", "PA", "STOCKS", "STL", "BLK"]
    assert main.DEFAULT_STATS == ",".join(M)


def test_games_left_this_month():
    schedule()
    assert odds.games_later("2026-12-23") == 53 and odds.games_later("2026-12-31") == 0 and odds.games_later("2026-12-22") == 68
    (DATA_DIR / "schedule.csv.gz").unlink()
    assert 45 <= odds.games_later("2026-12-23") <= 75             # no schedule file: the season's average night


def test_a_big_night_gets_points_and_a_rebound_market():
    schedule()
    got = odds.affordable(M, 15, "208", "2026-12-23")
    assert len(got) == 2 and got[0] == "PTS" and got[1] in ("RA", "REB")       # a quarter is kept for the check before tip-off
    # the old split by calendar day bought one on a 15-game night and everything on a 3-game night
    assert len(odds.affordable(M, 4, "95", "2026-12-28")) in (2, 3)


def test_the_month_lasts():
    schedule()
    left, spent = 208, {}
    for day, n in DEC.items():
        if day < 23:
            continue
        d = f"2026-12-{day}"
        k = len(odds.affordable(M, n, str(left), d))
        assert k * n <= left - 10 and k >= 2, (day, left, k)
        left -= k * n
        b = odds.move_budget(str(left), d, n)
        assert 0 <= b <= left - 10 and b <= max(2, 0.45 * k * n) or day == 31, (day, left, b)
        left -= b
        spent[day] = (k, b)
    assert left == 10, (left, spent)                              # everything but the reserve is used by the 31st
    assert spent[23][1] >= 4                                      # and the 6 pm re-pull gets a real slice tonight


def test_a_full_month_from_500_credits():
    nights = {d: (3 if d % 7 == 3 else 11 if d % 2 else 6) for d in range(1, 32)}        # 243 games
    schedule(nights, "2027-01")
    left = 500
    for day, n in nights.items():
        k = len(odds.affordable(M, n, str(left), f"2027-01-{day:02d}"))
        assert k >= 1, (day, left)
        left -= k * n
        left -= odds.move_budget(str(left), f"2027-01-{day:02d}", n)
    assert left >= 10


def test_month_end_one_game_nights_and_an_empty_account():
    schedule()
    a = odds.affordable
    assert len(a(M, 9, "36", "2026-12-31")) == 2                  # 26 to spend on 9 games
    assert a(M, 9, "18", "2026-12-31") == ["PTS"]                 # last slate before the reset: the reserve may buy one
    assert a(M, 9, "18", "2026-12-29") == []                      # not on a night with more to come
    schedule({10: 1, 11: 8, 12: 12})
    assert len(a(M, 1, "208", "2026-12-10")) == 7                 # one game: a market costs one credit
    assert a(M, 1, "11", "2026-12-10") == ["PTS"] and a(M, 1, "10", "2026-12-10") == []
    for left in ("0", "7", 0, "0.0"):
        assert a(M, 8, left, "2026-12-11") == [] and odds.move_budget(left, "2026-12-11", 8) == 0
    assert a(M, 8, None, "2026-12-11") == M[:2]                   # the API didn't say: stay small


def test_the_last_slot_takes_turns():
    schedule({d: 10 for d in range(1, 32)})
    three = [odds.pick_markets(M, 3, f"2026-12-{d:02d}") for d in range(1, 29)]
    assert all(x[:2] == ["PTS", "RA"] and len(set(x)) == 3 for x in three)
    assert {x[2] for x in three} == {"PR", "REB", "PRA", "AST"}
    assert odds.pick_markets(M, 3, "2026-12-23") == odds.pick_markets(M, 3, "2026-12-23")      # a re-run asks for the same
    assert {tuple(odds.pick_markets(M, 2, f"2026-12-{d:02d}")) for d in range(1, 29)} == {("PTS", "RA"), ("PTS", "REB")}
    assert odds.pick_markets(M, 1, "2026-12-23") == ["PTS"] and odds.pick_markets(M, 11, "2026-12-23") == M
    assert "PTS_ALT" not in odds.pick_markets(M + ["PTS_ALT"], 11, "2026-12-23")


def test_repull_budget():
    schedule()
    b = odds.move_budget
    assert b("163", "2026-12-23", 15) == 10                       # a quarter of what these games are worth
    assert b("18", "2026-12-31", 9) == 8                          # last slate: whatever is left over
    assert b("190", "2026-12-28", 4) >= 1 and b("120", "2026-12-22", 3) == 1      # a small night still gets one check
    assert b("60", "2026-12-22", 3) == 0                          # but not out of the later games' only market
    assert b("10000", "2026-12-23", 15) == 30 and b(None, "2026-12-23", 15) == 0
    os.environ["HL_REPULL_SHARE"] = "0"
    try:
        assert b("163", "2026-12-23", 15) == 0
    finally:
        os.environ.pop("HL_REPULL_SHARE")


# ------------------------------------------------------------------ the pull itself
def fake_api(events, answers, left=208):
    calls = []

    def get(url, params):
        calls.append((url.rsplit("/", 2)[-2] if url.endswith("/odds") else "events", params.get("markets")))
        if url.endswith("/events"):
            return events, {"x-requests-remaining": str(left)}
        a = answers[url.rsplit("/", 2)[-2]]
        if isinstance(a, BaseException):
            raise a
        return a, {"x-requests-remaining": "1"}
    return get, calls


def pull(events, answers, date="2026-12-25", now="2026-12-25 14:28", stats=("PTS",), left=208):
    real = odds._get, odds.api_key, odds.now_utc
    odds._get, calls = fake_api(events, answers, left)
    odds.api_key, odds.now_utc = (lambda: "k"), (lambda: pd.Timestamp(now, tz="America/New_York").tz_convert("UTC"))
    try:
        return odds.fetch_props(pd.Timestamp(date), list(stats)), calls
    finally:
        odds._get, odds.api_key, odds.now_utc = real


def ev(i, tip):
    return dict(id=i, commence_time=tip), event({"draftkings": {f"Player {i}": [(20.5, -110, -110)]}}, eid=i, tip=tip)


def test_started_games_are_not_paid_for():
    schedule({25: 5})
    games = dict(noon=ev("noon", "2026-12-25T17:00:00Z"), soon=ev("soon", "2026-12-25T19:30:00Z"), five=ev("five", "2026-12-25T22:00:00Z"),
                 late=ev("late", "2026-12-26T03:30:00Z"), tomorrow=ev("tomorrow", "2026-12-27T00:00:00Z"))
    d, calls = pull([g[0] for g in games.values()], {k: g[1] for k, g in games.items()})
    assert [c[0] for c in calls] == ["events", "five", "late"]          # noon is on, 2:30 starts within five minutes
    assert set(d.event_id) == {"five", "late"} and (d.pulled_at == d.books_at).all() and d.pulled_at.notna().all()
    try:
        pull([games["noon"][0]], {})
        raise AssertionError("should stop")
    except SystemExit as e:
        assert "started" in str(e)


def test_an_answer_we_cannot_read_does_not_lose_the_games_already_paid_for():
    schedule({25: 3})
    a, b, c = (ev(i, "2026-12-25T22:00:00Z") for i in "abc")
    for odd in (dict(id="b", bookmakers=None), dict(id="b", bookmakers=[dict(key="draftkings", markets=None)]), ["?"]):
        d, _ = pull([a[0], b[0], c[0]], {"a": a[1], "b": odd, "c": c[1]})
        assert set(d.event_id) == {"a", "c"}


def test_asking_too_fast_is_not_being_out_of_credits():
    """429 = too many requests a second. Read as 'credits used up' it cost the whole day's pull."""
    def answer(code, body):
        r = requests.Response(); r.status_code, r._content = code, body.encode()
        return r
    real, naps = (odds.requests.get, odds.time.sleep), []
    busy, fine = answer(429, '{"error_code": "EXCEEDED_FREQ_LIMIT"}'), answer(200, "[]")
    try:
        odds.time.sleep = naps.append
        queue = [busy, fine]
        odds.requests.get = lambda *a, **k: queue.pop(0)
        assert odds._get("u", {})[0] == [] and naps == [2]
        for r, kind, says in ((busy, requests.HTTPError, "429"), (answer(401, '{"error_code": "OUT_OF_USAGE_CREDITS"}'), SystemExit, "credits are used up")):
            odds.requests.get = lambda *a, r=r, **k: r
            try:
                odds._get("u", {})
                raise AssertionError("should stop")
            except kind as e:
                assert says in str(e)
    finally:
        odds.requests.get, odds.time.sleep = real


def test_one_bad_answer_does_not_lose_the_pull():
    schedule({25: 3})
    a, b, c = (ev(i, "2026-12-25T22:00:00Z") for i in "abc")
    d, _ = pull([a[0], b[0], c[0]], {"a": a[1], "b": requests.ConnectionError("reset"), "c": c[1]})
    assert set(d.event_id) == {"a", "c"}
    # credits ran out half way: what we paid for is kept
    d, _ = pull([a[0], b[0], c[0]], {"a": a[1], "b": SystemExit("credits used up"), "c": c[1]})
    assert set(d.event_id) == {"a"}
    try:
        pull([a[0], b[0]], {"a": SystemExit("credits used up"), "b": b[1]})
        raise AssertionError("should stop")
    except SystemExit as e:
        assert "credits" in str(e)


def test_the_key_never_reaches_the_log():
    real = requests.get
    for boom in (lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("Max retries exceeded with url: /v4/x?apiKey=SECRET")),
                 lambda *a, **k: type("R", (), dict(status_code=500, text="oops", headers={}, url="https://x/?apiKey=SECRET"))()):
        requests.get = boom
        try:
            odds._get("https://x", {"apiKey": "SECRET"})
            raise AssertionError("should raise")
        except requests.RequestException as e:
            assert "SECRET" not in str(e) and e.__suppress_context__ | (e.__context__ is None)
        finally:
            requests.get = real


def test_a_refused_book_list_falls_back_to_the_old_one(capsys=None):
    schedule({25: 2})
    a, b = (ev(i, "2026-12-25T22:00:00Z") for i in "ab")
    asked = []
    real = odds._get, odds.api_key, odds.now_utc

    def get(url, params):
        if url.endswith("/events"):
            return [a[0], b[0]], {"x-requests-remaining": "208"}
        asked.append(params["bookmakers"])
        return (None if "novig" in params["bookmakers"] else dict(a=a[1], b=b[1])[url.split("/")[-2]]), {}
    odds._get, odds.api_key, odds.now_utc = get, (lambda: "k"), (lambda: pd.Timestamp("2026-12-25T15:00Z"))
    try:
        d = odds.fetch_props(pd.Timestamp("2026-12-25"), ["PTS"])
    finally:
        odds._get, odds.api_key, odds.now_utc = real
    assert set(d.event_id) == {"a", "b"} and asked == [",".join(x) for x in (odds.DEFAULT_BOOKS, odds.OLD_BOOKS, odds.OLD_BOOKS)]
    # what counts as a refusal; a bad key still stops the pull
    answer = lambda code, text: lambda *a, **k: type("R", (), dict(status_code=code, text=text, headers={}))()  # noqa: E731
    real = requests.get
    try:
        for code, text in ((422, "INVALID"), (400, "Unknown bookmaker novig"), (401, "bookmakers not available on your plan")):
            requests.get = answer(code, text)
            assert odds._get("u", {})[0] is None
        requests.get = answer(401, "invalid api key")
        try:
            odds._get("u", {})
            raise AssertionError("should stop")
        except SystemExit:
            pass
    finally:
        requests.get = real


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
