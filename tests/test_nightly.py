"""nightly.py: the full run's steps with a fake main.py. Which command runs, what is marked done, what is paid for."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nightly  # noqa: E402

ET = ZoneInfo("America/New_York")
D, NEXT = "2026-12-23", "2026-12-25"
NOW = datetime(2026, 12, 23, 0, 20, tzinfo=ET)
NO_LINES = (False, "No prop lines posted yet - books usually post them by the afternoon.")


def games(d, n, hour=19):
    return [dict(home=f"H{i}", away=f"A{i}", tip=datetime(int(d[:4]), int(d[5:7]), int(d[8:]), hour, tzinfo=ET).isoformat(), status="pre") for i in range(n)]


class Site:
    """A fake checkout: main.py's effects are given per command; every call is recorded."""
    def __init__(self, tmp, state=None, credits=(200, 180), **does):
        self.out, self.does, self.calls = tmp / "output", does, []
        self.out.mkdir(exist_ok=True)
        self.st = {"slates": {"2026-12-22": [dict(home="OKC", away="DET", tip="2026-12-23T01:00:00Z", status="final")], D: games(D, 15), "2026-12-24": [], NEXT: games(NEXT, 5, 12)}, **(state or {})}
        (self.out / "runs.json").write_text(json.dumps(self.st))
        self.left = iter(credits)

    def lines(self, n, d=D):
        (self.out / f"props_{d}_lines.csv").write_text("player,event_id\n" + "".join(f"p,{i}\n" for i in range(n)))

    def build(self, slate):
        (self.out / "dashboard.html").write_text("<html>"); (self.out / "data.json").write_text(json.dumps(dict(slate_date=slate)))

    def main(self, *a):
        self.calls.append(" ".join(a))
        r = self.does.get(a[0], True)
        if callable(r):
            r = r(self, *a)
        if r is True:
            self.build(a[a.index("--date") + 1])
            r = (True, "")
        return r

    def run(self, do, show=D, now=NOW):
        return nightly.board(do.split(), D, show, self.out, now, self.main, lambda: next(self.left, None))

    @property
    def today(self):
        return json.loads((self.out / "runs.json").read_text())["days"].get(D, {})


def pulls(n):
    return lambda s, *a: s.lines(n) or True


# ------------------------------------------------------------------ the pull
def test_pull(tmp_path):
    s = Site(tmp_path, fetchprops=pulls(15))
    r = s.run("pull")
    assert s.calls == [f"fetchprops --date {D}"] and r["built"] and r["slate"] == D
    assert s.today["pull"].startswith("2026-12-23T00:20")
    st = json.loads((s.out / "runs.json").read_text())
    assert st["credits"]["left"] == 180 and s.today["spent"] == 20


def test_no_lines_yet_changes_nothing_on_the_site(tmp_path):
    s = Site(tmp_path, fetchprops=NO_LINES, credits=(200, 200))
    r = s.run("pull")
    assert not r["built"] and len(s.calls) == 1 and "pull" not in s.today and len(s.today["tries"]["pull"]) == 1 and not r["problems"]


def test_no_lines_yet_but_a_board_is_due(tmp_path):
    s = Site(tmp_path, fetchprops=NO_LINES, credits=(200, 200))
    assert s.run("grade pull board")["built"] and s.calls[1:] == [f"project --date {D}"]


def test_lines_for_few_games_leave_room_for_one_more_pull(tmp_path):
    s = Site(tmp_path, fetchprops=pulls(3))
    s.run("pull")
    assert "thin" in s.today and "pull" not in s.today
    s.run("pull", now=NOW + timedelta(hours=9))
    assert "pull" in s.today


def test_never_pays_when_the_lines_are_already_there(tmp_path):
    """The marker was lost but the file is on the branch."""
    s = Site(tmp_path); s.lines(15)
    r = s.run("pull")
    assert s.calls == [f"props --file {s.out / f'props_{D}_lines.csv'} --date {D}"] and r["built"] and s.today["pull"]


def test_never_pays_twice_even_if_the_gate_says_so(tmp_path):
    s = Site(tmp_path, {"days": {D: {"pull": "2026-12-23T00:18:00-05:00"}}}); s.lines(15)
    s.run("pull recheck")
    assert not [c for c in s.calls if c.startswith("fetchprops")]


def test_credits_gone_without_lines_is_a_problem(tmp_path):
    s = Site(tmp_path, fetchprops=(False, "KeyError"), credits=(200, 170))
    r = s.run("pull")
    assert s.today["paid_fail"] == 1 and "30 credits" in r["problems"][0]


def test_out_of_credits_stops_asking_today(tmp_path):
    s = Site(tmp_path, fetchprops=(False, "Credit budget: 8 credits left this month - not enough for one market on 15 games."), credits=(8, 8))
    r = s.run("pull board")
    assert s.today["broke"] and r["built"] and not r["problems"]


def test_the_pull_worked_but_the_board_crashed(tmp_path):
    s = Site(tmp_path, fetchprops=lambda s, *a: s.lines(15) or (False, "Traceback"))
    r = s.run("pull")
    assert s.today["pull"] and s.calls[1].startswith("props") and r["built"], "the lines are kept and the board is tried again from them"


# ------------------------------------------------------------------ the re-check
def test_recheck(tmp_path):
    s = Site(tmp_path, {"days": {D: {"pull": "x"}}}); s.lines(15)
    r = s.run("recheck board")
    assert s.calls[0].startswith("movepull --file") and len(s.calls) == 1 and s.today["recheck"] and r["built"]


def test_a_failed_recheck_still_builds_the_board(tmp_path):
    s = Site(tmp_path, {"days": {D: {"pull": "x"}}}, movepull=(False, "boom")); s.lines(15)
    assert s.run("recheck board")["built"] and "recheck" not in s.today and len(s.today["tries"]["recheck"]) == 1


# ------------------------------------------------------------------ the board
def test_board_uses_saved_lines(tmp_path):
    s = Site(tmp_path); s.lines(15)
    assert s.run("board")["built"] and s.calls[0].startswith("props --file")


def test_no_games_today_builds_the_next_slate(tmp_path):
    s = Site(tmp_path)
    assert s.run("board", show=NEXT)["slate"] == NEXT and s.calls == [f"project --date {NEXT}"]


def test_unknown_next_slate_is_looked_up(tmp_path):
    s = Site(tmp_path, {"slates": {D: [], "2026-12-24": [], NEXT: games(NEXT, 5)}})
    assert s.run("board", show="")["slate"] == NEXT


def test_all_games_already_played_moves_on(tmp_path):
    s = Site(tmp_path, props=(False, "No unplayed games found on 2026-12-23")); s.lines(15)
    assert s.run("board")["slate"] == NEXT


def test_a_crash_keeps_the_good_board_up(tmp_path):
    s = Site(tmp_path, {"live": dict(slate=D, at="x")}, props=(False, "Traceback")); s.lines(15)
    r = s.run("board")
    assert not r["built"] and r["problems"], "today's board is already live: don't swap it for a poorer one"


def test_a_crash_with_an_old_board_up_falls_back_to_projections(tmp_path):
    s = Site(tmp_path, {"live": dict(slate="2026-12-22", at="x")}, props=(False, "Traceback")); s.lines(15)
    r = s.run("board")
    assert r["built"] and s.calls[1] == f"project --date {D}" and r["problems"]


def test_a_stale_dashboard_file_is_not_mistaken_for_a_new_one(tmp_path):
    s = Site(tmp_path, project=(False, "Traceback")); s.build("2026-12-21")
    assert not s.run("board")["built"]


# ------------------------------------------------------------------ after the site is live
def test_finish_marks_only_complete_nights(tmp_path):
    s = Site(tmp_path)
    nightly.finish(s.out, NOW, D, ["2026-12-21", "2026-12-22"], {"2026-12-21": ["A @ B"], "2026-12-22": []}.get)
    st = json.loads((s.out / "runs.json").read_text())
    assert st["days"]["2026-12-22"]["grade"] and "grade" not in st["days"]["2026-12-21"] and st["days"]["2026-12-21"]["tries"]["grade"]
    assert st["live"]["slate"] == D and set(st["last"]) == {"board", "grade"}


def test_state_file_is_trimmed(tmp_path):
    s = Site(tmp_path, {"days": {"2026-12-01": {"grade": "x"}, "2026-12-22": {"grade": "x"}}})
    nightly.finish(s.out, NOW, D, [], lambda d: [])
    assert list(json.loads((s.out / "runs.json").read_text())["days"]) == ["2026-12-22"]


def test_a_damaged_state_file_is_rebuilt_from_the_lines_file(tmp_path):
    s = Site(tmp_path); s.lines(15); (s.out / "runs.json").write_text("{oops")
    s.run("board")
    assert s.today["pull"]


def test_slates_from_tips_and_schedule(tmp_path):
    (tmp_path / "tips.csv").write_text("GAME_DATE,HOME,AWAY,TIP_UTC,STATUS\n2026-12-23,NYK,UTA,2026-12-24T00:30:00Z,pre\n2026-12-23,BOS,MIA,,pre\n")
    import gzip
    with gzip.open(tmp_path / "schedule.csv.gz", "wt") as f:
        f.write("GAME_ID,GAME_DATE,HOME,AWAY\n1,2026-12-23,XXX,YYY\n2,2026-12-25,NYK,SAS\n3,2027-02-01,A,B\n")
    sl = nightly.slates(tmp_path, D)
    assert [g["home"] for g in sl[D]] == ["NYK", "BOS"] and sl[D][1]["tip"] is None
    assert sl["2026-12-24"] == [] and sl[NEXT][0]["tip"] is None and "2027-02-01" not in sl


# ------------------------------------------------------------------ share images and videos
def test_media_key_changes_with_the_card_only(tmp_path):
    out = tmp_path; cols = "game_date,player,stat,line,pick,edge,dfs\n"
    key = lambda rows: ((out / "tracker_picks.csv").write_text(cols + rows), nightly.media_key(out, D))[1]  # noqa: E731
    a = key(f"{D},A,PTS,20.5,OVER,0.05,True\n{D},B,PTS,9.5,OVER,0.01,True\n")
    assert a == key(f"{D},A,PTS,20.5,OVER,0.05,True\n{D},C,PTS,9.5,OVER,0.02,True\n"), "picks below the 3% bar aren't on the card"
    assert a != key(f"{D},A,PTS,21.5,OVER,0.05,True\n") and a != key("")
    (out / "tracker_graded.csv").write_text("game_date,player,stat,line,pick,edge,dfs,result\n2026-12-22,A,PTS,1,OVER,0.05,True,loss\n")
    assert a != key(f"{D},A,PTS,20.5,OVER,0.05,True\n"), "a new recap"


def test_a_build_that_writes_nothing_is_not_a_success(tmp_path):
    s = Site(tmp_path, project=(True, "")); s.build("2026-12-21")
    assert not s.run("board")["built"]


def test_no_second_recheck(tmp_path):
    s = Site(tmp_path, {"days": {D: {"pull": "x", "recheck": "x"}}}); s.lines(15)
    s.run("recheck board")
    assert not [c for c in s.calls if c.startswith("movepull")]


def test_credit_message_with_an_unknown_balance(tmp_path):
    s = Site(tmp_path, fetchprops=(False, "this month's credits are used up"), credits=())
    s.run("pull")
    assert s.today["broke"]


def test_unknown_scores_do_not_count_as_graded(tmp_path):
    s = Site(tmp_path)
    nightly.finish(s.out, NOW, D, ["2026-12-22"], lambda d: None)
    assert "grade" not in json.loads((s.out / "runs.json").read_text())["days"]["2026-12-22"]


def test_next_slate_skips_postponed_days():
    st = {"slates": {"2026-12-24": [dict(status="off")], NEXT: [dict(status="pre")]}}
    assert nightly.next_slate(st, D) == NEXT


def test_media_key_changes_when_the_lines_come_in(tmp_path):
    """A no-pick day still gets its 'nothing today' card once lines are in."""
    a = nightly.media_key(tmp_path, D)
    (tmp_path / f"props_{D}_lines.csv").write_text("x")
    assert nightly.media_key(tmp_path, D) != a


def test_a_normal_budget_line_is_not_out_of_credits(tmp_path):
    """The real output when no lines are posted yet: the plan for the credits is printed first."""
    text = ("Credit budget: 163 left for 15 games tonight and 53 later this month -> pulling PTS, PR (skipping RA)\nGot 0 player props. Credits left this month: 163\n"
            "No prop lines posted yet - books usually post them by the afternoon.")
    s = Site(tmp_path, fetchprops=(False, text), credits=(163, 163))
    s.run("pull")
    assert "broke" not in s.today and s.today["tries"]["pull"]
