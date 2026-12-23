"""Offline tests for the caption pack (make_captions.py): the rules hold for every kind of day, on every date.

    python3 tests/test_captions.py
"""
import json
import re
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import make_captions as mc  # noqa: E402

START = date(2026, 12, 20)
DAYS = [START + timedelta(days=i) for i in range(45)]


def play(player="Alex Sarr", side="LESS", line=8.5, stat="RA", prob=.593, book_line=7.5, dfs=True, **kw):
    lab = {"RA": ("R+A", "rebounds + assists"), "PRA": ("PRA", "pts + reb + ast"), "PTS": ("PTS", "points"),
           "PR": ("P+R", "points + rebounds")}[stat]
    return dict(dict(player=player, team="WAS", opp="TOR", home=True, stat=stat, label=lab[0], long=lab[1], line=line, side=side, dfs=dfs,
                     prob=prob, edge=round(prob - .542, 4), nb=7, book_line=book_line, lean=[6, 7], last10=[9, 10]), **kw)


LONGEST = play("Nickeil Alexander-Walker", "MORE", 38.5, "PRA", .5749, 39.5)


def top(plays, d, checked=215, **kw):
    return dict(dict(slate="Tue Dec 22", date=d.isoformat(), mode="picks" if plays else "none", total=len(plays), checked=checked, differ=64,
                     near=33, games=3, bar=.572, need=.542, plays=plays, closest=None if plays else play("Isaiah Hartenstein", "LESS", 9.5, "PTS", .5687, 8.5, reason="x"),
                     record=dict(w=1, l=3, p=0, since="2026-12-20")), **kw)


def recap(rows, d):
    n = lambda r: sum(x["result"] == r for x in rows)  # noqa: E731
    return dict(day=(d - timedelta(days=1)).isoformat(), w=n("win"), l=n("loss"), p=n("push"), n=len(rows), tw=11, tl=13, tp=0, since="2026-12-20",
                rows=rows)


def graded(player, side, line, actual, result, long="points"):
    return dict(player=player, side=side, line=line, actual=actual, result=result, long=long, label="PTS", stat="PTS", prob=.58, dfs=True)


WIN, LOSS = graded("Alex Sarr", "Less", 8.5, 6, "win"), graded("Nickeil Alexander-Walker", "More", 38.5, 15, "loss", "pts + reb + ast")
TIE = graded("Jalen Green", "More", 4, 4, "push")
TOPS = {"one": [play()], "two": [play(), LONGEST], "three": [play(), LONGEST, play("Daniss Jenkins", "MORE", 14.5, "PTS", .574, 15.5)],
        "same number": [play(book_line=8.5)], "sportsbook only": [play(side="UNDER", dfs=False)], "bare": [dict(player="Al Horford", side="MORE", line=7.5, stat="PTS", prob=.58)],
        "none": []}
NIGHTS = {"split": [WIN, LOSS], "all missed": [LOSS, LOSS], "all hit": [WIN], "tie": [TIE], "big": [WIN, LOSS, TIE, LOSS, WIN, LOSS]}


def packs():
    """(name, block, its inputs) for every kind of day on every date."""
    for d in DAYS:
        for name, plays in TOPS.items():
            t = top(plays, d)
            yield name, mc.build(t, None, d)["today"], t
        for name, rows in NIGHTS.items():
            r = recap(rows, d)
            yield name, mc.build(None, r, d)["recap"], r


def texts(b):
    return [*b["hooks"], *b["captions"], b["pinned"]]


def test_three_hooks_three_captions_eight_tags_one_pinned():
    for name, b, _ in packs():
        assert len(set(b["hooks"])) == 3 == len(b["hooks"]), (name, b["hooks"])
        assert len(set(b["captions"])) == 3 == len(b["captions"]), (name, b["captions"])
        assert len({t.lower() for t in b["hashtags"]}) == 8 == len(b["hashtags"]), (name, b["hashtags"])
        assert all(re.fullmatch(r"#[a-z0-9]+", t) for t in b["hashtags"]), b["hashtags"]
        assert isinstance(b["pinned"], str) and b["pinned"]


def test_captions_and_pinned_fit_and_carry_age_and_helpline():
    for name, b, _ in packs():
        for t in [*b["captions"], b["pinned"]]:
            assert len(t) < 150, (name, len(t), t)
            assert "21+" in t and "1-800-GAMBLER" in t, (name, t)
        assert all(len(h) <= 70 for h in b["hooks"]), (name, b["hooks"])


def test_no_hype_words_and_house_style():
    for name, b, _ in packs():
        for t in [*texts(b), *b["hashtags"]]:
            assert not mc.banned(t), (name, mc.banned(t), t)
            assert "\u2014" not in t and "!" not in t and "None" not in t and "nan" not in t.lower().split() and "  " not in t, (name, t)


def test_the_ban_list_catches_hype():
    for bad in ("Lock of the day", "LOCKS", "guaranteed winner", "free money", "can't lose", "can\u2019t lose", "hammer this", "easy money", "sure thing", "risk-free",
                "100% hit", "bet the house", "beat the house", "we beat PrizePicks", "cash this", "#freepicks"):
        assert mc.banned(bad), bad
    for fine in ("Gambling problem? Call 1-800-GAMBLER.", "Alex Caruso", "Every pick is graded.", "Isaiah Hartenstein", "Lonzo Ball blocked 4"):
        assert not mc.banned(fine), fine


def numbers(t):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", t.replace("1-800-GAMBLER", "").replace("21+", ""))}


def test_only_true_numbers():
    """Every number in every text has to come from the payload (or be the break-even, our bar, or a plain 100)."""
    for name, b, src in packs():
        ok = {54.0, 54.2, 57.2, 100.0, 10.0}
        def add(o):
            if isinstance(o, dict):
                [add(v) for v in o.values()]
            elif isinstance(o, (list, tuple)):
                [add(v) for v in o]
            elif isinstance(o, bool) or o is None:
                pass
            elif isinstance(o, (int, float)):
                ok.update({float(o), round(o * 100), round(o * 100, 1), 100 - round(o * 100)})
            elif isinstance(o, str):
                ok.update(float(x) for x in re.findall(r"\d+", o))
        add(src)
        if "plays" in src:
            for p in src["plays"] + ([src["closest"]] if src["closest"] else []):
                if p.get("book_line") is not None:
                    ok.add(abs(p["book_line"] - p["line"]))
        else:
            ok.update({float(src["tw"] + src["tl"])})
        for t in texts(b):
            assert numbers(t) <= ok, (name, numbers(t) - ok, t)


def test_same_day_same_words_next_day_new_words():
    a, b = (mc.build(top(TOPS["two"], DAYS[3]), recap(NIGHTS["split"], DAYS[3]), DAYS[3]) for _ in range(2))
    assert a == b
    for kind, rows in (("today", TOPS), ("recap", NIGHTS)):
        for name, x in rows.items():
            seen = [mc.build(top(x, d) if kind == "today" else None, recap(x, d) if kind == "recap" else None, d)[kind] for d in DAYS[:8]]
            assert all(p["hooks"] != q["hooks"] or p["captions"] != q["captions"] for p, q in zip(seen, seen[1:])), (kind, name)


def test_a_bad_night_is_said_plainly():
    for d in DAYS:
        b = mc.build(None, recap(NIGHTS["all missed"], d), d)["recap"]
        assert any("missed" in h for h in b["hooks"]) and sum("missed" in c for c in b["captions"]) >= 2, b
        assert "11-13" in " ".join([*b["captions"], b["pinned"]]), b


def test_every_pick_day_caption_admits_it_can_miss_or_shows_the_record():
    for d in DAYS:
        b = mc.build(top(TOPS["two"], d), None, d)["today"]
        assert re.search(r"miss|estimate|1-3", b["pinned"]), b["pinned"]


def test_no_lines_yet_means_no_picks_captions():
    d = DAYS[0]
    assert mc.build(top([], d, checked=0, mode="waiting", closest=None), None, d)["today"] is None
    assert mc.build(None, None, d) ["today"] is None
    # a board for another day is not "today"
    assert mc.build(top(TOPS["one"], d + timedelta(days=1)), None, d)["today"] is None


def test_old_recap_is_not_last_night():
    d = DAYS[10]
    assert mc.build(None, recap(NIGHTS["split"], d - timedelta(days=5)), d)["recap"] is None
    two_ago = mc.build(None, recap(NIGHTS["split"], d - timedelta(days=1)), d)["recap"]
    assert two_ago and not any("last night" in t.lower() for t in texts(two_ago)), two_ago


def test_works_from_data_json_alone():
    """If the share images didn't run there is no top3.json: the same facts come from data.json."""
    D = dict(slate="Tue Dec 22", slate_date="2026-12-22", meta=dict(matchups=3), ppbe=dict(standard=.542),
             card=[dict(player="Alex Sarr", stat="RA", line=8.5, pick="UNDER", prob=.593, edge=.051, pp=True, nb=7, at="15:31"),
                   dict(player="One Book", stat="PTS", line=8.5, pick="OVER", prob=.593, edge=.051, pp=True, nb=1, at="15:31"),
                   dict(player="Thin Edge", stat="PTS", line=8.5, pick="OVER", prob=.55, edge=.008, pp=True, nb=6, at="15:31")],
             players=[dict(name="Alex Sarr", team="WAS", opp="TOR", home=1, proj=dict(MIN=30), pp=dict(RA=dict(line=8.5, rl=7.5, pc=.4, nb=7), PTS=dict(line=14.5, rl=14.5, pc=.5, nb=7)))],
             record=dict(picks=[dict(date="2026-12-21", player="X Y", stat="PTS", line=4.5, pick="OVER", prob=.58, actual=2, result="loss", units=-1, pp=True)]))
    t, r = mc.from_data(D)
    assert [p["player"] for p in t["plays"]] == ["Alex Sarr"] and t["checked"] == 2 and t["differ"] == 1 and t["mode"] == "picks"
    assert r["day"] == "2026-12-21" and (r["w"], r["l"]) == (0, 1)
    pack = mc.build(t, r, date(2026, 12, 22))
    assert pack["today"]["mode"] == "picks" and pack["recap"]["mode"] == "recap"
    assert mc.from_data(dict(D, card=None))[0]["mode"] == "none"      # nothing logged: nothing to post as a pick
    assert mc.from_data(dict(D, card=None, players=[]))[0]["mode"] == "waiting"


def test_command_line_never_fails():
    def run(folder, *a):
        r = subprocess.run([sys.executable, str(HERE.parent / "make_captions.py"), str(folder), *a], capture_output=True, text=True,
                           env={"HL_NOW": "2026-12-22T15:40", "PATH": "/usr/bin:/bin"})
        assert r.returncode == 0, r.stderr
        return r.stdout
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        run(t / "missing")                                                     # nothing there at all
        (t / "top3.json").write_text("{broken")
        run(t)
        (t / "top3.json").write_text(json.dumps(top(TOPS["two"], date(2026, 12, 22))))
        (t / "recap.json").write_text(json.dumps(recap(NIGHTS["split"], date(2026, 12, 22))))
        run(t)
        pack, txt = json.loads((t / "captions.json").read_text()), (t / "captions.txt").read_text()
        assert pack["date"] == "2026-12-22" and pack["today"]["mode"] == "picks" and pack["recap"]["mode"] == "recap"
        for x in texts(pack["today"]) + texts(pack["recap"]):
            assert x in txt


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok ", k)
