"""gate.decide(): which work is due right now. Real slates of Dec 20-25, 2026; no network, no clock."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gate  # noqa: E402

ET = ZoneInfo("America/New_York")
UTC = timezone.utc


def et(s):
    return datetime.fromisoformat(s).replace(tzinfo=ET)


def day(d, *tips, status="pre"):
    """Games of a day from their Eastern tip-off times ('19:30')."""
    return [dict(tip=et(f"{d}T{t}").astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), status=status) for t in tips]


D20 = ("15:00", "15:30", "16:00", "18:00", "18:00", "19:00", "19:00", "20:00", "20:00", "22:00")
D21 = ("19:00", "19:00", "19:00", "19:30", "19:30", "20:00", "20:00", "20:00", "22:00", "22:30")
D22 = ("19:00", "20:00", "22:30")
D23 = ("19:00",) * 3 + ("19:30",) * 5 + ("20:00",) * 3 + ("21:00", "22:00", "22:00", "22:30")
D25 = ("12:00", "14:30", "17:00", "20:00", "22:30")


def slate(d22="final", d23="pre", d25="pre"):
    return {"2026-12-20": day("2026-12-20", *D20, status="final"), "2026-12-21": day("2026-12-21", *D21, status="final"),
            "2026-12-22": day("2026-12-22", *D22, status=d22), "2026-12-23": day("2026-12-23", *D23, status=d23),
            "2026-12-24": [], "2026-12-25": day("2026-12-25", *D25, status=d25),
            "2026-12-26": day("2026-12-26", "17:00", "19:00", "20:00")}


GRADED = {"2026-12-20": {"grade": "x"}, "2026-12-21": {"grade": "x"}}


def done(live=None, at=None, **days):
    """State file: done(live='2026-12-23', at='2026-12-23T00:24', d23=dict(pull=...))"""
    out = {"days": {**{k: dict(v) for k, v in GRADED.items()}, **{f"2026-12-{k[1:]}": dict(v) for k, v in days.items()}}}
    if live:
        out["live"] = {"slate": live, "at": et(at).isoformat()}
    return out


NIGHT = dict(live="2026-12-22", at="2026-12-22T21:05", d22=dict(pull="x", recheck="x"))          # Dec 22's board is up
PULLED = dict(live="2026-12-23", at="2026-12-23T00:24", d22=dict(grade="x"), d23=dict(pull=et("2026-12-23T00:20").isoformat()))


def run(now, state, sl=None, **kw):
    return gate.decide(et(now) if isinstance(now, str) else now, state, sl or slate(), **kw)


# ------------------------------------------------------------------ (a) overnight grade
def test_grades_as_soon_as_last_nights_games_are_final():
    a = run("2026-12-23T01:10", done(**NIGHT))
    assert a["run"] and "grade" in a["do"] and a["grade_days"] == ["2026-12-22"]


def test_no_grade_while_a_game_is_still_on():
    sl = slate(); sl["2026-12-22"][-1]["status"] = "in"
    a = run("2026-12-23T00:40", done(**NIGHT), sl)
    assert "grade" not in a["do"]


def test_grade_runs_once():
    assert "grade" not in run("2026-12-23T01:30", done(**PULLED))["do"]


def test_stuck_score_feed_does_not_block_the_grade():
    """ESPN never says 'final': 4.5 hours after the last tip we grade anyway."""
    sl = slate(d22="in")
    assert "grade" not in run("2026-12-23T02:50", done(**NIGHT), sl)["do"]
    assert "grade" in run("2026-12-23T03:05", done(**NIGHT), sl)["do"]


def test_grades_before_midnight_when_every_game_is_over():
    sl = slate(d23="final")
    a = run("2026-12-23T23:30", done(**{**PULLED, "at": "2026-12-23T21:10"}), sl)
    assert a["grade_days"] == ["2026-12-23"]
    assert a["show"] == "2026-12-25", "tonight is over: the site moves on to the next slate"


def test_a_missed_night_is_still_graded():
    a = run("2026-12-23T12:00", {"days": {"2026-12-20": {"grade": "x"}}})
    assert a["grade_days"] == ["2026-12-21", "2026-12-22"]


def test_postponed_games_need_no_grade():
    sl = slate(); sl["2026-12-22"] = day("2026-12-22", "19:00", status="off")
    assert run("2026-12-23T01:10", done(**NIGHT), sl)["grade_days"] == []


def test_one_postponed_game_does_not_hold_up_the_grade():
    sl = slate(); sl["2026-12-22"][-1]["status"] = "off"
    assert run("2026-12-23T00:05", done(**NIGHT), sl)["wait"] == 10 * 60, "the pull opens in 10 minutes: one run does both"
    assert run("2026-12-23T00:16", done(**NIGHT), sl)["do"] == ["grade", "pull", "board"]


def test_an_incomplete_grade_is_retried_but_not_on_every_trigger():
    st = done(**{**PULLED, "d22": dict(tries=dict(grade=[et("2026-12-23T01:10").isoformat()]))})
    assert "grade" not in run("2026-12-23T01:30", st)["do"]
    assert "grade" in run("2026-12-23T01:52", st)["do"]


# ------------------------------------------------------------------ (b) line pull
def test_pull_is_due_from_the_target_time():
    a = run("2026-12-23T00:20", done(**NIGHT), slate(d22="in"))
    assert a["do"] == ["pull"] and a["show"] == "2026-12-23", "no lines yet = no new board: last night's games are still on"


def test_a_run_just_before_the_target_waits_instead_of_pulling_early():
    a = run("2026-12-23T00:02", done(**NIGHT), slate(d22="in"))
    assert not a["run"] and a["wait"] == 13 * 60


def test_the_wait_works_across_midnight():
    a = run("2026-12-22T23:58", done(**NIGHT), slate(d22="in"))
    assert not a["run"] and a["wait"] == 17 * 60


def test_no_wait_when_the_lines_were_already_pulled_by_hand():
    st = done(**{**NIGHT, "d23": dict(pull=et("2026-12-23T00:05").isoformat())})
    assert run("2026-12-23T00:08", st, slate(d22="in"))["wait"] == 0


def test_the_wait_is_bounded():
    a = run("2026-12-22T23:50", done(**NIGHT), slate(d22="in"))
    assert not a["run"] and a["wait"] == 0


def test_no_wait_the_night_before_a_day_without_games():
    assert run("2026-12-23T23:58", done(**PULLED), slate(d23="in"))["wait"] == 0


def test_only_one_pull_a_day_whatever_triggers_arrive():
    for hm in ("00:21", "00:21", "03:00", "09:31", "11:47", "18:07", "22:20"):
        assert "pull" not in run(f"2026-12-23T{hm}", done(**PULLED))["do"], hm


def test_a_first_trigger_that_arrives_in_the_afternoon_still_pulls():
    assert "pull" in run("2026-12-23T14:36", done(**NIGHT))["do"]


def test_nothing_that_costs_credits_after_the_last_tip():
    for hm in ("22:21", "22:31", "23:55"):
        a = run(f"2026-12-23T{hm}", done(**NIGHT), slate(d23="in"))
        assert not {"pull", "recheck"} & set(a["do"]), hm


def test_no_games_means_no_pull():
    a = run("2026-12-24T00:20", done(**PULLED), slate(d23="in"))
    assert not {"pull", "recheck"} & set(a["do"])


def test_lines_not_posted_yet_are_retried_later_not_at_once():
    st = done(**{**NIGHT, "d23": dict(tries=dict(pull=[et("2026-12-23T00:20").isoformat()]))})
    assert "pull" not in run("2026-12-23T00:40", st, slate(d22="in"))["do"]
    assert "pull" in run("2026-12-23T01:05", st, slate(d22="in"))["do"]


def test_a_pull_that_burned_credits_without_lines_is_not_repeated():
    st = done(**{**NIGHT, "d23": dict(paid_fail=1)})
    assert "pull" not in run("2026-12-23T09:30", st)["do"]


def test_no_more_pulls_today_once_the_months_credits_are_gone():
    st = done(**{**NIGHT, "d23": dict(broke="x")})
    assert "pull" not in run("2026-12-23T09:30", st)["do"]


def test_a_thin_first_pull_gets_one_second_try():
    """Lines were up for only a few games: one more pull 2+ hours later, never a third."""
    first = dict(thin=et("2026-12-23T00:20").isoformat())
    st = lambda **k: done(**{**PULLED, "d23": {**first, **k}})  # noqa: E731
    assert "pull" not in run("2026-12-23T01:30", st())["do"]
    assert "pull" in run("2026-12-23T09:31", st())["do"]
    assert "pull" not in run("2026-12-23T12:31", st(pull="x"))["do"]


def test_the_target_time_is_one_setting():
    cfg = gate.config({"HL_PULL_FROM": "10:45"})
    assert "pull" not in run("2026-12-23T09:31", done(**NIGHT), cfg=cfg)["do"]
    assert run("2026-12-23T10:30", done(live="2026-12-23", at="2026-12-23T09:30", d22=dict(grade="x")), cfg=cfg)["wait"] == 15 * 60
    assert "pull" in run("2026-12-23T10:46", done(**NIGHT), cfg=cfg)["do"]


def test_a_bad_setting_falls_back_to_the_default():
    assert gate.config({"HL_PULL_FROM": "noonish"})["pull_from"] == (0, 15)


# ------------------------------------------------------------------ (c) free rebuilds
def test_morning_refresh():
    a = run("2026-12-23T09:35", done(**PULLED))
    assert a["do"] == ["board"] and a["show"] == "2026-12-23"


def test_a_refresh_may_start_a_few_minutes_early():
    assert run("2026-12-23T09:21", done(**PULLED))["do"] == ["board"]
    assert not run("2026-12-23T09:15", done(**PULLED))["run"]


def test_a_board_made_shortly_before_counts_for_the_slot():
    assert not run("2026-12-23T09:40", done(**{**PULLED, "at": "2026-12-23T09:10"}))["run"]


def test_missed_refreshes_collapse_into_one():
    assert run("2026-12-23T14:10", done(**PULLED))["do"] == ["board"]
    assert not run("2026-12-23T14:30", done(**{**PULLED, "at": "2026-12-23T14:13"}))["run"]


def test_refresh_ninety_minutes_before_the_first_tip():
    st = done(**{**PULLED, "at": "2026-12-23T14:03", "d23": dict(pull="x", recheck="x")})
    assert not run("2026-12-23T17:15", st)["run"]
    assert run("2026-12-23T17:31", st)["do"] == ["board"]


def test_late_games_get_their_own_injury_check():
    """Every group of games that tips 90+ min after the last group: 7 pm, 9 pm, 10:30 pm on Dec 23."""
    st = lambda at: done(**{**PULLED, "at": at, "d23": dict(pull="x", recheck="x")})  # noqa: E731
    sl = slate(d23="in")
    assert not run("2026-12-23T18:50", st("2026-12-23T17:33"), sl)["run"]
    assert run("2026-12-23T19:31", st("2026-12-23T17:33"), sl)["do"] == ["board"]
    assert not run("2026-12-23T20:30", st("2026-12-23T19:33"), sl)["run"]
    assert run("2026-12-23T21:01", st("2026-12-23T19:33"), sl)["do"] == ["board"]


def test_no_rebuild_after_the_last_tip():
    st = done(**{**PULLED, "at": "2026-12-23T14:03", "d23": dict(pull="x")})
    assert not run("2026-12-23T22:35", st, slate(d23="in"))["run"]


def test_yesterdays_board_is_gone_by_the_morning_even_if_scores_are_stuck():
    sl = slate(d22="in")
    st = done(**{**NIGHT, "d23": dict(tries=dict(pull=[et("2026-12-23T02:40").isoformat()]))})
    assert not run("2026-12-23T02:50", st, sl)["run"]
    a = run("2026-12-23T03:05", st, sl)
    assert a["do"] == ["grade", "board"] and a["show"] == "2026-12-23"


def test_late_games_keep_last_nights_board_up_until_there_is_something_new():
    """12:45 am, lines aren't posted, two games are still on: leave the board alone."""
    st = done(**{**NIGHT, "d23": dict(tries=dict(pull=[et("2026-12-23T00:20").isoformat()]))})
    assert not run("2026-12-23T00:45", st, slate(d22="in"))["run"]


# ------------------------------------------------------------------ days without games (Dec 24)
def test_no_games_today_shows_the_next_slate():
    a = run("2026-12-24T01:10", done(**{**PULLED, "at": "2026-12-23T19:33"}), slate(d23="final"))
    assert a["do"] == ["grade", "board"] and a["show"] == "2026-12-25" and a["grade_days"] == ["2026-12-23"]


def test_a_day_without_games_gets_one_morning_refresh_and_no_more():
    st = lambda at: done(live="2026-12-25", at=at, d22=dict(grade="x"), d23=dict(grade="x", pull="x"))  # noqa: E731
    sl = slate(d23="final")
    assert run("2026-12-24T09:31", st("2026-12-24T01:13"), sl)["do"] == ["board"]
    for hm in ("14:05", "17:31", "21:00"):
        assert not run(f"2026-12-24T{hm}", st("2026-12-24T09:33"), sl)["run"], hm


def test_all_star_break_finds_the_next_slate():
    sl = {"2027-02-18": day("2027-02-18", "19:00", status="final"), **{f"2027-02-{d}": [] for d in range(19, 25)},
          "2027-02-25": day("2027-02-25", "19:00")}
    a = gate.decide(et("2027-02-19T01:00"), {}, sl)
    assert a["show"] == "2027-02-25"


def test_unknown_next_slate_is_left_to_the_build():
    a = gate.decide(et("2026-12-24T09:31"), {}, {"2026-12-23": day("2026-12-23", "19:00", status="final"), "2026-12-24": []})
    assert a["run"] and a["show"] == ""


def test_unknown_next_slate_is_not_rebuilt_all_day():
    st = done(live="2026-12-25", at="2026-12-24T09:33", d23=dict(grade="x"))
    sl = {"2026-12-23": day("2026-12-23", "19:00", status="final"), "2026-12-24": []}
    assert not gate.decide(et("2026-12-24T12:00"), st, sl)["run"]


# ------------------------------------------------------------------ (d) line re-check
def test_recheck_opens_two_hours_before_the_main_tips():
    st = done(**{**PULLED, "at": "2026-12-23T14:03"})
    assert "recheck" not in run("2026-12-23T17:15", st)["do"]
    a = run("2026-12-23T17:22", st)
    assert a["do"] == ["recheck", "board"], "main tips are 7:30 pm (the middle of the 15 games)"


def test_recheck_needs_a_first_pull():
    assert "recheck" not in run("2026-12-23T17:40", done(**{**PULLED, "d23": dict(broke="x")}))["do"]


def test_recheck_runs_once():
    st = done(**{**PULLED, "at": "2026-12-23T17:35", "d23": dict(pull="x", recheck="x")})
    assert not run("2026-12-23T18:00", st)["run"]


def test_recheck_is_skipped_when_the_pull_was_just_made():
    st = done(**{**PULLED, "at": "2026-12-23T17:20", "d23": dict(pull=et("2026-12-23T17:15").isoformat())})
    assert "recheck" not in run("2026-12-23T18:00", st)["do"]


def test_recheck_gives_up_after_two_failures():
    tries = [et("2026-12-23T17:32").isoformat(), et("2026-12-23T18:14").isoformat()]
    st = lambda t: done(**{**PULLED, "at": "2026-12-23T18:14", "d23": dict(pull="x", tries=dict(recheck=t))})  # noqa: E731
    assert "recheck" in run("2026-12-23T18:15", st(tries[:1]))["do"]
    assert "recheck" not in run("2026-12-23T19:00", st(tries))["do"]


# ------------------------------------------------------------------ Christmas (first tip at noon)
XMAS = dict(live="2026-12-25", at="2026-12-25T00:24", d22=dict(grade="x"), d23=dict(grade="x", pull="x"))


def xmas(at="2026-12-25T00:24", **d25):
    return done(**{**XMAS, "at": at, "d25": dict(pull="x", **d25)})


def test_christmas_day():
    sl = slate(d23="final")
    assert run("2026-12-25T00:20", done(**{**XMAS, "at": "2026-12-24T09:33"}), sl)["do"] == ["pull"]
    assert run("2026-12-25T09:31", xmas(), sl)["do"] == ["board"]
    assert run("2026-12-25T10:31", xmas("2026-12-25T09:33"), sl)["do"] == ["board"], "90 min before the noon game"
    assert "recheck" not in run("2026-12-25T14:05", xmas("2026-12-25T13:03"), sl)["do"]
    a = run("2026-12-25T15:02", xmas("2026-12-25T14:03"), sl)
    assert a["do"] == ["recheck", "board"], "the middle game is at 5 pm"
    assert "pull" in run("2026-12-25T11:20", done(**{**XMAS, "at": "2026-12-25T09:33"}), sl)["do"], "late first trigger"


def test_afternoon_first_tip():
    """Dec 20: first tip at 3 pm. The check comes at 1:30 pm, not in the evening."""
    sl = slate(); sl["2026-12-20"] = day("2026-12-20", *D20)
    st = {"days": {"2026-12-20": dict(pull="x")}, "live": dict(slate="2026-12-20", at=et("2026-12-20T09:35").isoformat())}
    assert run("2026-12-20T13:31", st, sl)["do"] == ["board"]


# ------------------------------------------------------------------ odd inputs
def test_first_run_ever():
    a = run("2026-12-23T09:35", {})
    assert a["run"] and {"pull", "board"} <= set(a["do"])


def test_unknown_slate_is_treated_as_an_ordinary_evening():
    """No schedule at all (ESPN and the saved copy both missing): keep working, spend nothing after the usual last tip."""
    assert {"pull", "board"} <= set(gate.decide(et("2026-12-23T09:35"), {}, {})["do"])
    assert "pull" not in gate.decide(et("2026-12-23T22:35"), {}, {})["do"]


def test_unknown_tip_time_counts_as_seven_pm():
    sl = {"2026-12-23": [dict(tip=None, status="pre")]}
    st = {"days": {"2026-12-23": dict(pull="x", recheck="x")}, "live": dict(slate="2026-12-23", at=et("2026-12-23T14:03").isoformat())}
    assert run("2026-12-23T17:31", st, sl)["do"] == ["board"]


def test_all_of_tonights_games_postponed():
    sl = slate(d23="off")
    a = run("2026-12-23T09:35", done(**{**PULLED, "at": "2026-12-23T00:24"}), sl)
    assert a["show"] == "2026-12-25" and "recheck" not in a["do"]


def test_repeated_failures_back_off():
    """A broken build shouldn't fail (and email) every 20 minutes."""
    fails = [et("2026-12-23T09:32"), et("2026-12-23T09:52")]
    assert run("2026-12-23T09:52", done(**PULLED), fails=fails[:1])["run"]
    a = run("2026-12-23T10:12", done(**PULLED), fails=fails)
    assert not a["run"] and "failed" in a["why"]
    assert run("2026-12-23T10:33", done(**PULLED), fails=fails)["run"], "40 minutes later it tries again"
    many = [et("2026-12-23T08:00") + timedelta(minutes=30 * i) for i in range(5)]
    assert not run("2026-12-23T11:00", done(**PULLED), fails=many)["run"]
    assert run("2026-12-23T12:01", done(**PULLED), fails=many)["run"], "after four failures: every two hours"


# ------------------------------------------------------------------ manual runs
def test_a_manual_run_always_rebuilds():
    a = run("2026-12-23T12:00", done(**{**PULLED, "at": "2026-12-23T11:55"}), event="workflow_dispatch")
    assert a["run"] and a["do"] == ["board"]


def test_manual_board_only_never_spends_credits():
    a = run("2026-12-23T12:00", done(**NIGHT), event="workflow_dispatch", want="board")
    assert a["run"] and not {"pull", "recheck"} & set(a["do"])


def test_manual_pull_ignores_the_target_time_but_not_the_daily_limit():
    cfg = gate.config({"HL_PULL_FROM": "10:45"})
    assert "pull" in run("2026-12-23T08:00", done(**NIGHT), cfg=cfg, event="workflow_dispatch", want="pull")["do"]
    assert "pull" not in run("2026-12-23T12:00", done(**PULLED), event="workflow_dispatch", want="pull")["do"]


def test_manual_recheck_needs_a_pull_and_runs_once():
    assert "recheck" in run("2026-12-23T12:00", done(**PULLED), event="workflow_dispatch", want="recheck")["do"]
    st = done(**{**PULLED, "d23": dict(pull="x", recheck="x")})
    assert "recheck" not in run("2026-12-23T12:00", st, event="workflow_dispatch", want="recheck")["do"]


def test_a_manual_run_never_waits_and_never_backs_off():
    a = run("2026-12-23T00:02", done(**NIGHT), slate(d22="in"), event="workflow_dispatch", fails=[et("2026-12-22T23:50")] * 5)
    assert a["run"] and a["wait"] == 0


def test_an_upload_from_the_chromebook_rebuilds_the_board():
    assert run("2026-12-23T12:00", done(**{**PULLED, "at": "2026-12-23T11:55"}), event="repository_dispatch")["do"] == ["board"]


# ------------------------------------------------------------------ daylight saving time
def test_spring_forward():
    """Mar 14, 2027: 2 am becomes 3 am. 9:30 am is 13:30 UTC that day (14:30 the day before)."""
    sl = {"2027-03-13": day("2027-03-13", "19:00", "22:00", status="final"), "2027-03-14": day("2027-03-14", "13:00", "19:00")}
    st = {"days": {"2027-03-13": {"grade": "x"}, "2027-03-14": {"pull": "x"}},
          "live": {"slate": "2027-03-14", "at": "2027-03-14T05:20:00+00:00"}}
    at = lambda h, m: datetime(2027, 3, 14, h, m, tzinfo=UTC)  # noqa: E731
    assert not gate.decide(at(13, 15), st, sl)["run"]
    assert gate.decide(at(13, 31), st, sl)["do"] == ["board"]
    st = {"days": {"2027-03-13": {"pull": "x", "recheck": "x"}}, "live": {"slate": "2027-03-13", "at": "2027-03-14T02:05:00+00:00"}}
    a = gate.decide(datetime(2027, 3, 14, 4, 58, tzinfo=UTC), st, {**sl, "2027-03-13": day("2027-03-13", "22:30", status="in")})
    assert a["wait"] == 17 * 60, "00:15 is still standard time: 05:15 UTC"


def test_spring_forward_measures_real_hours():
    """Last tip 11:30 pm; 4.5 real hours later the clock reads 5 am, not 4 am."""
    sl = {"2027-03-13": day("2027-03-13", "23:30", status="in"), "2027-03-14": day("2027-03-14", "19:00")}
    st = {"days": {"2027-03-14": {"pull": "x"}}, "live": {"slate": "2027-03-14", "at": "2027-03-14T05:20:00+00:00"}}
    assert "grade" not in gate.decide(et("2027-03-14T04:30"), st, sl)["do"]
    assert "grade" in gate.decide(et("2027-03-14T05:01"), st, sl)["do"]


def test_fall_back():
    """Nov 1, 2026: 1:00-2:00 am happens twice. Retry gaps are real minutes, and nothing runs twice."""
    sl = {"2026-10-31": day("2026-10-31", "19:00", "22:00", status="final"), "2026-11-01": day("2026-11-01", "15:30", "19:00")}
    first = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)          # 1:30 am EDT
    st = {"days": {"2026-10-31": {"grade": "x"}, "2026-11-01": {"tries": {"pull": [first.isoformat()]}}},
          "live": {"slate": "2026-11-01", "at": first.isoformat()}}
    assert "pull" not in gate.decide(first + timedelta(minutes=20), st, sl)["do"]
    assert "pull" in gate.decide(first + timedelta(minutes=45), st, sl)["do"], "1:15 am EST, the second time around"
    st["days"]["2026-11-01"]["pull"] = "x"
    assert not gate.decide(first + timedelta(minutes=60), st, sl)["run"]
    assert gate.decide(datetime(2026, 11, 1, 14, 31, tzinfo=UTC), st, sl)["do"] == ["board"], "9:31 am EST"


# ------------------------------------------------------------------ reading ESPN's scoreboard
def ev(home, away, date="2026-12-24T00:30Z", name="STATUS_SCHEDULED", state="pre", completed=False, **comp):
    side = lambda t, h: dict(homeAway=h, team=dict(abbreviation=t))  # noqa: E731
    st = dict(type=dict(name=name, state=state, completed=completed))
    return dict(id="4017", date=date, status=st, competitions=[dict(date=date, competitors=[side(home, "home"), side(away, "away")], status=st, **comp)])


def test_espn_games():
    g = gate.espn_games({"events": [
        ev("NY", "UTAH"), ev("GS", "DEN", name="STATUS_FINAL", state="post", completed=True),
        ev("WSH", "SA", name="STATUS_POSTPONED", state="post"), ev("NO", "OKC", name="STATUS_CANCELED", state="post"),
        ev("LAL", "PHX", name="STATUS_HALFTIME", state="in"), ev("BOS", "MIA", timeValid=False)]})
    assert [(x["home"], x["away"], x["status"]) for x in g] == [
        ("NYK", "UTA", "pre"), ("GSW", "DEN", "final"), ("WAS", "SAS", "off"), ("NOP", "OKC", "off"), ("LAL", "PHX", "in"), ("BOS", "MIA", "pre")]
    assert g[0]["tip"] == "2026-12-24T00:30:00Z" and g[5]["tip"] is None


def test_espn_games_skips_all_star_and_broken_events():
    assert gate.espn_games({"events": [ev("EAST", "WEST"), dict(id="1"), ev("BOS", "MIA")]})[0]["home"] == "BOS"
    assert gate.espn_games({}) == []


# ------------------------------------------------------------------ gathering the facts (a fake web)
import json  # noqa: E402
import urllib.error  # noqa: E402

import pytest  # noqa: E402

REPO = "o/r"
NOW = et("2026-12-23T09:35")


class Web:
    """pages: {part of the url: text, or an Exception to raise}. Counts calls."""
    def __init__(self, **pages):
        self.pages, self.calls = pages, []

    def __call__(self, url, headers=None, timeout=10):
        self.calls.append(url)
        for k, v in self.pages.items():
            if k in url:
                if isinstance(v, Exception):
                    raise v
                return v
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def board(*events):
    return json.dumps({"events": list(events)})


def web(state=None, **k):
    pages = {"runs.json": json.dumps(state) if isinstance(state, dict) else state} if state is not None else {}
    return Web(**{**pages, "dates=20261222": board(ev("GS", "DAL", "2026-12-23T03:30Z", "STATUS_FINAL", "post", True)),
                  "dates=20261223": board(ev("ATL", "DET", "2026-12-24T00:00Z")), "dates=20261224": board(), "status=failure": '{"workflow_runs": []}', **k})


def gather(w, now=NOW):
    return gate.gather(now, REPO, "tok", get=w, nap=lambda s: None)


def test_gather_reads_state_scores_and_failures():
    st, sl, fails = gather(web({"days": {"2026-12-22": {"grade": "x"}}}))
    assert st["days"]["2026-12-22"]["grade"] == "x" and fails == []
    assert sl["2026-12-22"][0]["status"] == "final" and sl["2026-12-23"][0]["home"] == "ATL" and sl["2026-12-24"] == []


def test_the_first_run_also_looks_at_the_two_nights_before():
    """Without this they stayed ungraded in the first run, and the health check called a good first deploy broken."""
    pages = {f"dates=202612{d}": board(ev("BOS", "MIA", f"2026-12-{d + 1}T00:30Z", "STATUS_FINAL", "post", True)) for d in (20, 21)}
    st, sl, _ = gather(web(**pages))
    assert gate.decide(NOW, st, sl)["grade_days"] == ["2026-12-20", "2026-12-21", "2026-12-22"]
    w = web({"slates": sl}, **pages)
    gather(w)
    assert not any("20261220" in u or "20261221" in u for u in w.calls)     # known from then on


def test_no_state_file_yet_is_a_fresh_start():
    assert gather(web())[0] == {}


def test_unreadable_state_stops_the_gate():
    """GitHub down is not the same as 'nothing done yet': guessing could pay for lines twice."""
    with pytest.raises(SystemExit):
        gather(web(state=urllib.error.HTTPError("u", 502, "Bad gateway", {}, None)))
    with pytest.raises(SystemExit):
        gather(web(state=TimeoutError("slow")))


def test_a_short_outage_is_retried():
    w, real, n = web({"days": {}}), None, []

    def flaky(url, headers=None, timeout=10):
        if "runs.json" in url and len(n) < 2:
            n.append(1); raise urllib.error.URLError("reset")
        return w(url, headers, timeout)
    assert gate.gather(NOW, REPO, "tok", get=flaky, nap=lambda s: None)[0] == {"days": {}}


def test_a_damaged_state_file_allows_free_work_only():
    st, sl, _ = gather(web(state="{oops"))
    a = gate.decide(NOW, st, sl)
    assert a["run"] and not {"pull", "recheck"} & set(a["do"])


def test_scores_down_uses_the_saved_schedule():
    saved = {"2026-12-23": [dict(home="ATL", away="DET", tip="2026-12-24T00:00:00Z", status="pre")]}
    down = {f"dates=202612{d}": urllib.error.URLError("x") for d in (22, 23, 24)}
    assert gather(web({"slates": saved}, **down))[1] == saved
    assert gather(web({}, **down))[1] == {}


def test_an_empty_scoreboard_does_not_cancel_games_we_know_about():
    saved = {"2026-12-23": [dict(home="ATL", away="DET", tip="2026-12-24T00:00:00Z", status="pre")]}
    assert gather(web({"slates": saved}, **{"dates=20261223": board()}))[1]["2026-12-23"] == saved["2026-12-23"]


def test_saved_schedule_fills_the_days_ahead():
    saved = {"2026-12-25": [dict(tip="2026-12-25T17:00:00Z", status="pre")], "2026-12-22": [dict(tip=None, status="pre")]}
    sl = gather(web({"slates": saved}))[1]
    assert sl["2026-12-25"] == saved["2026-12-25"] and sl["2026-12-22"][0]["status"] == "final", "fresh scores win"


def test_recent_failures_are_counted_and_optional():
    runs = {"workflow_runs": [{"updated_at": "2026-12-23T14:12:00Z"}, {"updated_at": "2026-12-23T13:52:00Z"}]}
    assert len(gather(web({}, **{"status=failure": json.dumps(runs)}))[2]) == 2
    assert gather(web({}, **{"status=failure": urllib.error.HTTPError("u", 403, "no", {}, None)}))[2] == []


def test_how_late_a_trigger_was():
    now = datetime(2026, 12, 22, 21, 2, tzinfo=UTC)
    assert round(gate.lag("47 15 * * *", now) / 60, 2) == 5.25
    assert round(gate.lag("37 23 * * *", datetime(2026, 12, 23, 3, 33, tzinfo=UTC)) / 60, 1) == 3.9
    assert gate.lag("", now) is None and gate.lag("*/5 * * * *", now) is None


# ------------------------------------------------------------------ the job itself
def cli(tmp_path, monkeypatch, w, now, **env):
    """Run `gate.py decide` with a fake web and a clock that moves when it sleeps. Returns (outputs, minutes slept)."""
    clock = [et(now)]
    out = tmp_path / "out"; out.write_text("")
    for k, v in {"GITHUB_OUTPUT": str(out), "GITHUB_REPOSITORY": REPO, "GH_TOKEN": "tok", "HL_EVENT": "schedule", "HL_CRON": "7 0 * * *", **env}.items():
        monkeypatch.setenv(k, v)
    slept = []

    def nap(s):
        slept.append(s); clock[0] += timedelta(seconds=s)
    gate.main(["decide"], get=w, nap=nap, clock=lambda: clock[0])
    return dict(x.split("=", 1) for x in out.read_text().splitlines()), sum(slept) / 60


def test_cli_waits_for_the_target_time_then_pulls(tmp_path, monkeypatch):
    st = done(**NIGHT)
    w = web(st, **{"dates=20261222": board(ev("GS", "DAL", "2026-12-23T03:30Z", "STATUS_IN_PROGRESS", "in"))})
    o, slept = cli(tmp_path, monkeypatch, w, "2026-12-23T00:02")
    assert 13 <= slept < 14 and o["run"] == "true" and o["do"] == "pull" and o["show"] == "2026-12-23" and o["day"] == "2026-12-23"


def test_cli_nothing_due(tmp_path, monkeypatch):
    o, slept = cli(tmp_path, monkeypatch, web(done(**PULLED)), "2026-12-23T03:00")
    assert o["run"] == "false" and o["do"] == "" and slept == 0


def test_cli_manual_choice_is_checked(tmp_path, monkeypatch):
    env = dict(HL_EVENT="workflow_dispatch", HL_WANT="board; rm -rf /")
    o, _ = cli(tmp_path, monkeypatch, web(done(**NIGHT)), "2026-12-23T12:00", **env)
    assert o["run"] == "true" and "rm" not in " ".join(o.values()), "unknown choices fall back to auto"


def test_cli_retrain_and_extra_markets_always_run(tmp_path, monkeypatch):
    for k in ("HL_RETRAIN", "HL_SPLURGE_STATS"):
        o, _ = cli(tmp_path, monkeypatch, web(done(**PULLED)), "2026-12-23T03:00", HL_EVENT="workflow_dispatch", **{k: "true"})
        assert o["run"] == "true" and "board" in o["do"]


def test_outputs_are_single_lines(tmp_path, monkeypatch):
    """GITHUB_OUTPUT is key=value per line: a line break inside a value would forge another output."""
    o, _ = cli(tmp_path, monkeypatch, web(done(**NIGHT)), "2026-12-23T01:10")
    assert set(o) == {"run", "do", "day", "show", "grade_days", "why"}


def test_lag_report(capsys):
    """The run list shows each run's cron (run-name), so the lateness can be measured any day."""
    runs = [dict(display_title="Check 7 14 * * *", created_at="2026-12-23T19:20:00Z"), dict(display_title="manual", created_at="2026-12-23T19:00:00Z"),
            dict(display_title="Check 27 13 * * *", created_at="2026-12-23T18:57:00Z")]
    gate.main(["lags"], get=Web(**{"event=schedule": json.dumps({"workflow_runs": runs})}), nap=None, clock=None)
    o = capsys.readouterr().out
    assert "5.2 h" in o and "5.5 h" in o and "2 runs" in o and "longest gap 23 min" in o


def test_an_early_pull_by_hand_is_that_days_one_pull():
    now = datetime(2026, 12, 24, 4, 20, tzinfo=ET)
    slate = {"2026-12-24": [], "2026-12-25": [{"tip": "2026-12-25T17:00:00Z", "status": "pre"}], "2026-12-26": []}
    base = gate.decide(now, {}, slate, None, "workflow_dispatch", "pull")
    a = gate.early(base, now, "2026-12-25", {}, slate, "pull")
    assert a["run"] and "pull" in a["do"] and a["day"] == a["show"] == "2026-12-25"
    for day, want, done in (("2026-12-26", "pull", {}), ("2026-12-24", "pull", {}), ("2026-12-29", "pull", {}), ("x; rm", "pull", {}), ("", "pull", {}),
                            ("2026-12-25", "board", {}), ("2026-12-25", "pull", {"days": {"2026-12-25": {"pull": "2026-12-24T04:00:00-05:00"}}})):
        assert gate.early(base, now, day, done, slate, want) == base
    later = gate.decide(datetime(2026, 12, 25, 0, 30, tzinfo=ET), {"days": {"2026-12-25": {"pull": "2026-12-24T04:25:00-05:00"}}}, slate)
    assert "pull" not in later["do"]
