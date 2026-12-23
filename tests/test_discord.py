"""discord_post.py: what gets posted when. Nothing is sent."""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import discord_post as dp  # noqa: E402

ET = ZoneInfo("America/New_York")
D = "2026-12-23"
RECAP = dict(day="2026-12-22", w=1, l=2, p=0, units=-1.2, tw=4, tl=6, tu=-2.0, n=3)


def play(name="Ann Lee", tip="2026-12-24T00:30:00Z", **k):
    return {**dict(player=name, team="NYK", opp="UTA", home=True, side="MORE", line=20.5, label="PTS", prob=.58, edge=.04, dfs=True, tip=tip), **k}


def top(*plays, date=D, lines_at="2026-12-23 00:19"):
    return dict(slate="Wed Dec 23", date=date, lines_at=lines_at, plays=list(plays))


def plan(hm, log=None, t=None, r=RECAP, out=(), d=23):
    now = datetime(2026, 12, d, *hm, tzinfo=ET)
    return [(p["cmd"], p["key"]) for p in dp.plan(now, log or {}, top(play()) if t is None else t, r, list(out))]


def test_quiet_at_night():
    """Lines are pulled just after midnight: the posts wait for the morning."""
    assert plan((0, 25)) == [] and plan((1, 15)) == []


def test_morning_posts_recap_and_picks_once():
    assert plan((9, 35)) == [("recap", "2026-12-22"), ("picks", D)]
    assert plan((14, 5), {"recap": {"2026-12-22": "x"}, "picks": {D: "x"}}) == []


def test_post_hour_is_a_setting(monkeypatch):
    monkeypatch.setenv("HL_POST_FROM", "10:00")
    assert plan((9, 35)) == [] and plan((10, 5))


def test_no_picks_for_another_day_or_without_plays():
    assert plan((9, 35), t=top(play(), date="2026-12-25"), r={}) == []
    assert plan((9, 35), t=top(play(edge=.01)), r={}) == [] and plan((9, 35), t=top(), r={}) == []


def test_picks_only_while_their_games_are_ahead():
    """Christmas: a noon game can't be posted at 2 pm, the 8 pm one can."""
    t = top(play("Noon", "2026-12-25T17:00:00Z"), play("Night", "2026-12-26T01:00:00Z"), date="2026-12-25")
    p = dp.plan(datetime(2026, 12, 25, 14, 5, tzinfo=ET), {}, t, {}, [])
    assert "Night" in p[0]["embed"]["description"] and "Noon" not in p[0]["embed"]["description"]
    assert plan((23, 0), t=t, r={}, d=25) == []
    assert plan((18, 40), t=top(play(tip=None)), r={}) == [("picks", D)] and plan((18, 55), t=top(play(tip=None)), r={}) == []


def test_ruled_out_players_are_announced_once_each():
    log = {"recap": {"2026-12-22": "x"}, "picks": {D: "x"}, "picks_players": {D: ["Ann Lee", "Bo Ray Jr."]}}
    t = top(play(), play("Bo Ray Jr."))
    assert plan((14, 5), log, t, out=["Bo Ray"]) == [("scratch", D)]
    log["scratch_players"] = {D: ["Bo Ray Jr."]}
    assert plan((17, 35), log, t, out=["Bo Ray"]) == []
    assert plan((17, 35), log, t, out=["Bo Ray", "Ann Lee"]) == [("scratch", D)], "a second player later in the day"


def test_a_player_already_ruled_out_is_not_posted_as_a_pick():
    assert plan((9, 35), r={}, out=["Ann Lee"]) == []


def test_old_recaps_are_not_posted():
    assert plan((9, 35), t={}, r={**RECAP, "day": "2026-12-18"}) == []


def test_picks_say_when_the_price_was_taken():
    e = dp.plan(datetime(2026, 12, 23, 9, 35, tzinfo=ET), {}, top(play()), {}, [])[0]["embed"]
    foot = e["footer"]["text"]
    assert "12:19 AM" in foot and "noon" not in foot
    assert "21+" in foot and "1-800-GAMBLER" in foot and "Not affiliated with PrizePicks" in foot


def test_dry_run_from_the_command_line(tmp_path, monkeypatch, capsys):
    (tmp_path / "top3.json").write_text(json.dumps(top(play()))); (tmp_path / "recap.json").write_text(json.dumps(RECAP))
    monkeypatch.setenv("HL_NOW", f"{D}T09:35"); monkeypatch.setattr(dp, "out_now", lambda: [])
    monkeypatch.setattr(sys, "argv", ["x", "auto", "--share", str(tmp_path), "--log", str(tmp_path / "log.json"), "--dry-run"])
    dp.main()
    assert capsys.readouterr().out.count("DRY RUN") == 2 and not (tmp_path / "log.json").exists()
