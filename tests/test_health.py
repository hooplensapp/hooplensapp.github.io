"""health.py: what counts as a real problem, and what the public health.json says."""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import health  # noqa: E402

ET = ZoneInfo("America/New_York")
D = "2026-12-23"


def g(d, hour, status="pre"):
    return dict(home="ATL", away="DET", tip=datetime(int(d[:4]), int(d[5:7]), int(d[8:]), hour, tzinfo=ET).isoformat(), status=status)


def at(h, m=0, d=23):
    return datetime(2026, 12, d, h, m, tzinfo=ET)


@pytest.fixture
def out(tmp_path):
    (tmp_path / f"props_{D}_lines.csv").write_text('player,event_id,pulled_at,books_json\na,1,2026-12-23 00:19,"[[""DK"",1.5,-110,-110],[""FD"",1.5,-110,-110]]"\nb,2,2026-12-23 00:19,\n')
    (tmp_path / "tracker_picks.csv").write_text(f"game_date,player,edge\n{D},a,0.05\n{D},b,0.01\n2026-12-22,c,0.09\n")
    state = dict(days={"2026-12-21": dict(grade="x"), "2026-12-22": dict(grade="x"), D: dict(pull="x")}, live=dict(slate=D, at="x"), credits=dict(left=180, at="x"),
                 last=dict(board="x"), slates={"2026-12-20": [], "2026-12-21": [g("2026-12-21", 19, "final")], "2026-12-22": [g("2026-12-22", 19, "final")], D: [g(D, 19), g(D, 22)],
                                               "2026-12-24": [], "2026-12-25": [g("2026-12-25", 12)]})
    (tmp_path / "runs.json").write_text(json.dumps(state))
    return tmp_path


def check(out, now=at(17, 40), slate=D, age=0.2, change=None, **k):
    if change:
        st = json.loads((out / "runs.json").read_text()); change(st); (out / "runs.json").write_text(json.dumps(st))
    return health.assess(out, now, slate, injury_age=age, **k)


def test_a_good_evening(out):
    h = check(out, waiting=["ATL"])
    assert h["ok"] and h["problems"] == [] and h["today"] == D and h["games_today"] == 2 and h["slate"] == D and h["next_slate"] == "2026-12-25"
    assert h["lines"] == dict(rows=2, games=2, pulled_at="2026-12-23 00:19", age_hours=17.4, books_median=2) and h["picks"] == dict(card=2, plays=1)
    assert h["credits"]["left"] == 180 and h["last_graded"] == "2026-12-22" and h["last_success"]["board"].startswith("2026-12-23T17:40") and h["injuries"]["not_reported"] == ["ATL"]


@pytest.mark.parametrize("now, age, bad", [(at(17, 40), 3.5, True), (at(17, 40), None, True), (at(10), 9, False), (at(20), 4, True), (at(22, 30), 9, False)])
def test_stale_injuries_matter_within_three_hours_of_a_tip(out, now, age, bad):
    assert any("njury" in p for p in check(out, now, age=age)["problems"]) is bad


def test_two_ungraded_nights_fail_one_only_warns(out):
    h = check(out, at(9, 30), change=lambda s: s["days"].pop("2026-12-22"))
    assert h["ok"] and any("2026-12-22" in w for w in h["warnings"])
    h = check(out, at(9, 30), change=lambda s: s["days"].pop("2026-12-21"))
    assert not h["ok"] and "2 nights" in h["problems"][0]


def test_no_lines_close_to_the_first_tip(out):
    (out / f"props_{D}_lines.csv").unlink()
    un = lambda s: s["days"].update({D: {}})  # noqa: E731
    assert check(out, at(10), change=un)["ok"] and not check(out, at(17, 40), change=un)["ok"]
    h = check(out, at(17, 40), change=lambda s: s["days"].update({D: dict(broke="x")}))
    assert h["ok"] and any("credit" in w for w in h["warnings"]), "out of credits is expected, not a fault"


def test_wrong_board(out):
    assert not check(out, at(9, 30), slate="2026-12-22")["ok"] and not check(out, at(9, 30), slate="2026-12-25")["ok"]
    late = lambda s: s["slates"].update({"2026-12-22": [g("2026-12-22", 22, "in")]})  # noqa: E731
    assert check(out, at(0, 40), slate="2026-12-22", change=late)["ok"], "last night's games are still on"


def test_a_day_without_games_is_fine(out):
    h = check(out, at(9, 30, 24), slate="2026-12-25", age=30, change=lambda s: s["days"].update({D: dict(grade="x")}))
    assert h["ok"] and h["games_today"] == 0 and h["note"] == "No games today"


def test_lines_but_no_picks(out):
    (out / "tracker_picks.csv").write_text("game_date,player,edge\n")
    assert not check(out)["ok"]


def test_problems_from_the_build_are_passed_on(out):
    assert check(out, extra=["the pull used 30 credits but saved no lines"])["problems"] == ["the pull used 30 credits but saved no lines"]


def test_command_line(out, tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"; shutil.copytree(out, home / "output", ignore=lambda d, n: ["home"])
    s = tmp_path / "summary.md"
    for k, v in dict(NBA_HOME=str(home), HL_NOW=f"{D}T17:40", SLATE=D, GITHUB_STEP_SUMMARY=str(s), PROBLEMS="").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(health, "injuries_now", lambda day: (0.2, []))
    health.main(["write", str(tmp_path / "health.json")])
    health.main(["verdict", str(tmp_path / "health.json")])
    assert "All good" in s.read_text()
    monkeypatch.setattr(health, "injuries_now", lambda day: (9, []))
    health.main(["write", str(tmp_path / "health.json")])
    with pytest.raises(SystemExit):
        health.main(["verdict", str(tmp_path / "health.json")])
    monkeypatch.setattr(health, "injuries_now", lambda day: (0.2, []))
    health.main(["write", str(tmp_path / "health.json")])
    monkeypatch.setenv("DEPLOYED", "false")
    with pytest.raises(SystemExit) as e:
        health.main(["verdict", str(tmp_path / "health.json")])
    assert "published" in str(e.value)


def test_nights_graded_in_this_run_count(out):
    """The first run ever: nothing is marked yet, everything was just graded."""
    h = check(out, at(9, 30), change=lambda s: s.update(days={D: dict(pull="x")}), graded=["2026-12-21", "2026-12-22"])
    assert h["ok"] and h["last_graded"] == "2026-12-22"
