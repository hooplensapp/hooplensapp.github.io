"""Tests for tennis/board.py (plain script: python3 tests/test_tennis_board.py).

Offline: synthetic history (tennis/synth.py) + fixture ESPN JSON; no network.
"""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import io
import json
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tennis import board, live  # noqa: E402
from tennis.model import fit  # noqa: E402
from tennis.synth import make_history, make_players  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
TODAY = "2027-01-20"
TESTS = []
TIMINGS = {}


def test(fn):
    TESTS.append(fn)
    return fn


def _lab(i):
    s = ""
    for _ in range(4):
        s = chr(ord("b") + i % 25) + s
        i //= 25
    return s.capitalize()


_CACHE = {}


def synth_history():
    """Synthetic tour whose players have letter-only names ("Andy Bbbc") so ESPN-style
    name resolution works; ends ~2026-12-31 so there is a gap before TODAY."""
    if "h" not in _CACHE:
        players = make_players(n_per_tour=120, seed=3)
        players["name"] = [("Andy " if t == "atp" else "Wendy ") + _lab(int(pid[1:]))
                           for t, pid in zip(players.tour, players.id)]
        hist, _ = make_history(players, n_matches=12000, start="2024-01-01", years=3.0, seed=4)
        hist["level"] = "A"
        _CACHE["h"] = hist
        tmp = Path(tempfile.mkdtemp(prefix="tb_hist_"))
        import atexit
        atexit.register(shutil.rmtree, tmp, True)
        hist.to_csv(tmp / "hist.csv.gz", index=False)
        _CACHE["path"] = tmp / "hist.csv.gz"
        _CACHE["ratings"] = fit(hist, TODAY)
    return _CACHE["h"], _CACHE["path"], _CACHE["ratings"]


def fixture():
    return json.loads((FIX / "espn_board_scoreboard.json").read_text())


def run_board(fixture_payloads: dict | None = None, today=TODAY, extra=(), fetch=None, cache_dir=None):
    """Run the CLI in-process; fixture_payloads: {filename: payload}.  Returns (rc, board, log)."""
    _, hist_path, _ = synth_history()
    tmp = Path(tempfile.mkdtemp(prefix="tb_run_"))
    out = tmp / "board.json"
    argv = ["--history", str(hist_path), "--out", str(out), "--today", today, "--n", "2000"]
    if fixture_payloads is not None:
        fx = tmp / "fx"
        fx.mkdir()
        for name, p in fixture_payloads.items():
            (fx / name).write_text(json.dumps(p))
        argv += ["--fixture-dir", str(fx)]
    argv += ["--cache-dir", str(cache_dir or tmp / "cache")]
    argv += list(extra)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = board.main(argv, fetch=fetch)
    b = json.loads(out.read_text())          # must always be valid JSON
    shutil.rmtree(tmp, ignore_errors=True)
    return rc, b, buf.getvalue()


def check_dist(d, n):
    lo, counts = d
    assert isinstance(lo, int) and all(isinstance(c, int) for c in counts)
    assert sum(counts) == n, (sum(counts), n)
    assert counts[0] > 0 and counts[-1] > 0, "leading/trailing zeros must be trimmed"


# ============================================================ tests
@test
def compact_sums_to_n_and_reproduces_mean():
    _, _, r = synth_history()
    n = 10000
    p = r.predict("a0001", "a0002", "Hard", 3, "atp", n=n, seed=7)
    for key in ("games_won_a", "aces_b", "dfs_a", "bp_won_b", "sets_won_a", "tb_won_b", "total_games", "total_sets"):
        d = board.compact(p[key])
        check_dist(d, n)
        v, pr = board.decode(d)
        assert abs((v * pr).sum() - np.mean(p[key])) < 1e-9, key
        # exact distribution, not just the mean
        assert abs((v ** 2 * pr).sum() - np.mean(np.asarray(p[key], float) ** 2)) < 1e-6
    assert board.compact(np.array([3, 3, 5])) == [3, [2, 0, 1]]


@test
def fantasy_half_units_decode():
    _, _, r = synth_history()
    n = 10000
    p = r.predict("b0003", "b0004", "Clay", 3, "wta", n=n, seed=1)
    f = np.asarray(p["fantasy_a"])
    assert np.allclose(f * 2, np.rint(f * 2)), "fantasy is a multiple of 0.5"
    d = board.compact(f, half=True)
    check_dist(d, n)
    v, pr = board.decode(d, half=True)
    assert abs((v * pr).sum() - f.mean()) < 1e-9
    # every decoded value with mass is a value that occurred, at the right frequency
    vals, cnt = np.unique(f, return_counts=True)
    m = dict(zip(v[pr > 0], pr[pr > 0] * n))
    assert set(vals) == set(m) and all(abs(m[x] - c) < 1e-6 for x, c in zip(vals, cnt))
    assert board.compact(np.array([-1.5, 0.0, 0.5])) is not None
    assert board.compact(np.array([-1.5, 0.0, 0.5]), half=True) == [-3, [1, 0, 0, 1, 1]]
    assert list(board.decode([-3, [1, 0, 0, 1, 1]], half=True)[0]) == [-1.5, -1.0, -0.5, 0.0, 0.5]


@test
def board_end_to_end_with_fixture():
    rc, b, log = run_board({"atp.json": fixture()})
    assert rc == 0, log
    assert set(b) >= {"generated", "data_through", "n_sims", "fantasy_formula", "matches", "results"}
    assert "error" not in b, b.get("error")
    assert b["n_sims"] == 2000 and len(b["generated"]) == 16
    ids = {m["id"] for m in b["matches"]}
    # b1 (ATP singles), b7 (WTA singles); not b2 (TBD), b3 (Qualifier), b5/b6 (doubles),
    # c1 (challenger), b4 (completed)
    assert ids == {"atp-20270120-andy-bbbb-andy-bbbc", "wta-20270121-wendy-bbbb-wendy-bbbc"}, ids
    m = next(x for x in b["matches"] if x["tour"] == "atp")
    assert m["best_of"] == 3 and m["surface"] == "Hard" and m["round"] == "R16"
    assert m["start"] == "2027-01-20T09:00Z" and m["espn_id"] == "b1"
    assert m["a"]["id"] == "a0000" and m["b"]["id"] == "a0001", (m["a"], m["b"])   # resolved to history ids
    assert m["a"]["n"] > 0 and 0 < m["a"]["conf"] < 1 and 0 < m["p_win_a"] < 1
    for side in ("a", "b"):
        assert set(m["dist"][side]) == {"games_won", "aces", "dfs", "bp_won", "sets_won", "tb_won", "fantasy"}
        for d in m["dist"][side].values():
            check_dist(d, 2000)
    assert set(m["dist"]["match"]) == {"total_games", "total_sets", "total_tb"}
    for d in m["dist"]["match"].values():
        check_dist(d, 2000)
    # total_games distribution consistent with the two games_won marginals' means
    mean = lambda d: float((board.decode(d)[0] * board.decode(d)[1]).sum())
    assert abs(mean(m["dist"]["match"]["total_games"])
               - mean(m["dist"]["a"]["games_won"]) - mean(m["dist"]["b"]["games_won"])) < 1e-6
    w = next(x for x in b["matches"] if x["tour"] == "wta")
    assert w["a"]["name"] == "Wendy Bbbb" and w["best_of"] == 3
    # completed b4 shows up in results (a = alphabetical first = Andy Bbbf, lost)
    r = next(x for x in b["results"] if x["espn_id"] == "b4")
    assert r["id"] == "atp-20270119-andy-bbbf-andy-bbbg" and r["winner"] == "b"
    assert r["games"] == [10, 13] and r["sets"] == [0, 2] and r["tb"] == [0, 1]
    assert r["score"] == "7-6(5) 6-4" and r["retired"] == 0 and r["walkover"] == 0
    assert r["aces"] is None and r["dfs"] is None and r["bp_won"] is None
    assert "gap: +1 results-only rows" in log, log      # b4 appended to history
    assert b["data_through"] == "2027-01-19"


@test
def doubles_tbd_qualifier_skipped():
    recs, st = board.collect_records([("atp", fixture())])
    assert st["doubles"] == 2 and st["placeholder"] == 2, st
    names = {p["name"] for r in recs.values() for p in r["players"]}
    assert not any(live.is_placeholder(x) for x in names)
    assert "Team Red" not in str(names) and "Andy Bbbh" not in names
    for nm in ("TBD", "Qualifier", "Q2", "Lucky Loser", "Winner of R16 M3", "tba", "Bye"):
        assert live.is_placeholder(nm), nm
    for nm in ("Andy Bbbb", "Player One", "Qinwen Zheng", "Daniel Altmaier"):
        assert not live.is_placeholder(nm), nm


@test
def id_scheme_stable_between_upcoming_and_results():
    assert board.match_id("atp", "2026-12-20", "Jannik Sinner", "Carlos Alcaraz") == \
        ("atp-20261220-carlos-alcaraz-jannik-sinner", True)
    assert board.match_id("atp", "2026-12-20", "Carlos Alcaraz", "Jannik Sinner")[0] == \
        "atp-20261220-carlos-alcaraz-jannik-sinner"
    assert board.slug("Félix Auger-Aliassime") == "felix-auger-aliassime"
    # day 1: b1 scheduled;  day 2: same competition finished, ESPN order flipped
    pre = fixture()
    _, b1, _ = run_board({"atp.json": pre})
    mid = next(m["id"] for m in b1["matches"] if m["espn_id"] == "b1")
    post = copy.deepcopy(pre)
    c = post["events"][0]["groupings"][0]["competitions"][0]
    c["status"] = {"type": {"state": "post", "completed": True, "description": "Final"}}
    a, bb = c["competitors"]
    a.update(winner=False, linescores=[{"value": 4}, {"value": 3}], order=2)
    bb.update(winner=True, linescores=[{"value": 6}, {"value": 6}], order=1)
    _, b2, _ = run_board({"atp.json": post}, today="2027-01-21")
    r = next(x for x in b2["results"] if x["espn_id"] == "b1")
    assert r["id"] == mid, (r["id"], mid)
    # side a is the same player in both, so a logged pick on "a" grades correctly
    m1 = next(m for m in b1["matches"] if m["id"] == mid)
    assert r["a"] == m1["a"]["name"] == "Andy Bbbb" and r["winner"] == "b"
    assert r["games"] == [7, 12] and r["sets"] == [0, 2] and r["score"] == "6-4 6-3"
    assert mid not in {m["id"] for m in b2["matches"]}


@test
def empty_espn_writes_valid_file_with_error():
    rc, b, log = run_board({})                         # fixture dir with no files
    assert rc == 0 and b["matches"] == [] and b["results"] == [] and "error" in b, b
    assert b["fantasy_formula"].startswith("10 + games won")
    rc, b, _ = run_board({"atp.json": {"weird": 1}, "wta.json": {"events": None}})
    assert b["matches"] == [] and "error" in b
    # network down: fetch always fails
    rc, b, log = run_board(None, fetch=lambda t, d: None)
    assert b["matches"] == [] and "error" in b and "network calls" in log
    # crash inside the build still writes a file (rc=1)
    orig = board.simulate_board
    board.simulate_board = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        rc, b, log = run_board({"atp.json": fixture()})
    finally:
        board.simulate_board = orig
    assert rc == 1 and b["matches"] == [] and "boom" in b["error"]
    assert any(r["espn_id"] == "b4" for r in b["results"]), "results built before the crash are kept"
    # missing history file: priors only, still a board
    tmp = Path(tempfile.mkdtemp())
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = board.main(["--history", str(tmp / "nope.csv.gz"), "--out", str(tmp / "o.json"),
                         "--today", TODAY, "--n", "500", "--fixture-dir", str(FIX / "nonexistent")])
    b = json.loads((tmp / "o.json").read_text())
    shutil.rmtree(tmp, ignore_errors=True)
    assert "matches" in b and "error" in b
    # shape logging: unexpected payloads are reported once, with keys
    live._NOTED.clear()
    buf = io.StringIO()
    with redirect_stdout(buf):
        live.match_records({"sports": []}, "atp")
        live.match_records({"events": [{"id": 1, "name": "X", "venues": []}]}, "atp")
        live.match_records({"events": [{"groupings": [{"competitions": [{"competitors": [1, 2, 3]}]}]}]}, "atp")
        live.match_records([1, 2], "atp")
    out = buf.getvalue()
    for kind in ("payload-without-events", "event-without-groupings-or-competitions",
                 "competition-without-2-competitors", "payload-not-dict"):
        assert kind in out, (kind, out)
    assert "keys=['sports']" in out


@test
def cache_only_refetches_recent_days():
    calls = []

    def fake(tour, day):
        calls.append((tour, day))
        return fixture() if tour == "atp" else {"events": []}
    cache = Path(tempfile.mkdtemp(prefix="tb_cache_"))
    rc, b1, log1 = run_board(None, fetch=fake, cache_dir=cache)
    first = len(calls)
    files = sorted(p.name for p in cache.glob("*.json.gz"))
    assert files and all(f.endswith(".json.gz") for f in files)
    newest = max(dt.datetime.strptime(f.split("-")[1][:8], "%Y%m%d").date() for f in files)
    assert newest <= dt.date(2027, 1, 18), newest        # only days >= 2 days old are cached
    with gzip.open(cache / files[0], "rt") as f:
        assert "events" in json.load(f)
    calls.clear()
    rc, b2, log2 = run_board(None, fetch=fake, cache_dir=cache)
    # second run: only today-1, today, and the upcoming days (x2 tours)
    assert len(calls) == 2 * (1 + 1 + 2), (len(calls), first)
    assert first > len(calls)
    assert b1["matches"] == b2["matches"] and b1["results"] == b2["results"]
    shutil.rmtree(cache, ignore_errors=True)


@test
def runtime_40_matches_n10000():
    _, _, r = synth_history()
    rng = np.random.default_rng(0)
    recs = []
    for k in range(40):
        tour = "atp" if k % 2 == 0 else "wta"
        i, j = rng.choice(120, 2, replace=False)
        pre = "Andy " if tour == "atp" else "Wendy "
        na, nb = pre + _lab(int(i)), pre + _lab(int(j))
        mid, sw = board.match_id(tour, TODAY, na, nb)
        recs.append(dict(id=mid, swapped=sw, espn_id=str(k), tour=tour, date=TODAY,
                         start="2027-01-20T09:00Z", tourney="Australian Open" if k < 10 else "Adelaide",
                         slam=k < 10, round="R32", players=[{"name": na}, {"name": nb}]))
    hist, _, _ = synth_history()
    t0 = time.time()
    matches = board.simulate_board(r, recs, board.Resolver(hist), board.Surfaces(hist), n=10000)
    el = time.time() - t0
    TIMINGS["simulate 40 matches x 10000 (10 bo5)"] = round(el, 2)
    assert len(matches) == 40 and el < 30, el
    assert sum(m["best_of"] == 5 for m in matches) == 5      # atp slam matches only
    for m in matches:
        check_dist(m["dist"]["a"]["fantasy"], 10000)
    s = len(json.dumps({"matches": matches}, separators=(",", ":")))
    TIMINGS["json bytes per match"] = s // 40
    json.dumps(matches, allow_nan=False)


def main():
    t0 = time.time()
    failed = 0
    for fn in TESTS:
        try:
            t1 = time.time()
            fn()
            print(f"  ok  {fn.__name__} ({time.time() - t1:.1f}s)")
        except Exception:
            failed += 1
            import traceback
            print(f"  FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"timings: {TIMINGS}  total {time.time() - t0:.1f}s")
    if failed:
        print(f"{failed} of {len(TESTS)} tests FAILED")
        sys.exit(1)
    print(f"{len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
