"""espn.py / pbp.py / fetch.load: tip-off times, statuses, missing games. Small fixtures in the shape the parsers expect; no network."""
import gzip
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import espn  # noqa: E402
import fetch  # noqa: E402
import pbp  # noqa: E402

NOW = pd.Timestamp("2026-12-23 01:10", tz="America/New_York")


def ev(home, away, date, state="pre", name="STATUS_SCHEDULED", completed=False, eid="1", **comp):
    st = dict(type=dict(name=name, state=state, completed=completed))
    c = dict(date=date, status=st, competitors=[dict(homeAway="home", team=dict(id="1", abbreviation=home)), dict(homeAway="away", team=dict(id="2", abbreviation=away))], **comp)
    return dict(id=eid, date=date, status=st, competitions=[c])


FINAL = dict(state="post", name="STATUS_FINAL", completed=True)


class ESPN:
    """days: {'20261222': [events]}; a missing day raises, like a timeout."""
    def __init__(self, days, summaries=None):
        self.days, self.sums, self.asked = days, summaries or {}, []

    def get(self, url, params=None, **k):
        self.asked.append(params)
        js = self.sums[params["event"]] if "event" in params else dict(events=self.days[params["dates"]])
        return type("R", (), dict(json=lambda s: js, status_code=200, raise_for_status=lambda s: None))()


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (espn, fetch, pbp):
        monkeypatch.setattr(m, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pbp, "OUT", tmp_path / "shots.csv.gz")
    return tmp_path


def tips(web, now=NOW):
    espn.tips(web, now)
    return pd.read_csv(espn.DATA_DIR / "tips.csv", dtype=str, keep_default_na=False)


# ------------------------------------------------------------------ data/tips.csv
def test_tips_file(data):
    """The 10:30 pm game is on the 23rd in UTC but belongs to the 22nd's slate; ESPN's short codes become NBA codes."""
    t = tips(ESPN({"20261222": [ev("GS", "DAL", "2026-12-23T03:30Z", **FINAL)], "20261223": [ev("NY", "UTAH", "2026-12-24T00:30Z")]}))
    assert t.columns[:4].tolist() == ["GAME_DATE", "HOME", "AWAY", "TIP_UTC"]
    assert t.values.tolist() == [["2026-12-22", "GSW", "DAL", "2026-12-23T03:30:00Z", "final"], ["2026-12-23", "NYK", "UTA", "2026-12-24T00:30:00Z", "pre"]]


def test_tip_not_set_and_postponed(data):
    t = tips(ESPN({"20261223": [ev("BOS", "MIA", "2026-12-23T05:00Z", timeValid=False), ev("LAL", "DEN", "2026-12-24T03:00Z", "post", "STATUS_POSTPONED")]}))
    assert t.TIP_UTC.tolist() == ["", "2026-12-24T03:00:00Z"] and t.STATUS.tolist() == ["pre", "off"]


def test_a_failed_or_empty_day_keeps_what_we_knew(data):
    tips(ESPN({"20261223": [ev("NY", "UTAH", "2026-12-24T00:30Z")], "20261225": [ev("NY", "SA", "2026-12-25T17:00Z")]}))
    t = tips(ESPN({"20261223": []}))
    assert t.GAME_DATE.tolist() == ["2026-12-23", "2026-12-25"]


def test_old_tips_expire(data):
    tips(ESPN({"20261222": [ev("GS", "DAL", "2026-12-23T03:30Z", **FINAL)]}))
    t = tips(ESPN({"20270110": [ev("NY", "UTAH", "2027-01-11T00:30Z")]}), pd.Timestamp("2027-01-10 09:00", tz="America/New_York"))
    assert t.GAME_DATE.tolist() == ["2027-01-10"]


def test_each_scoreboard_is_asked_for_once(data):
    web = ESPN({"20261223": [ev("NY", "UTAH", "2026-12-24T00:30Z")]})
    b = espn.Boards(web)
    b.day("2026-12-23"); b.day("2026-12-23")
    assert len(web.asked) == 1


# ------------------------------------------------------------------ box scores still to come
def logs(data, rows):
    d = pd.DataFrame(rows, columns=["GAME_DATE", "TEAM_ABBREVIATION", "GAME_ID"]).assign(SEASON_ID=22026, TEAM_ID=1, SOURCE=None)
    d.to_csv(data / "team_logs.csv.gz", index=False)
    d.assign(PLAYER_ID=1, PLAYER_NAME="A B").to_csv(data / "player_logs.csv.gz", index=False)


def test_missing_finals(data):
    """A night counts as graded only when every final game's box score is in the logs."""
    tips(ESPN({"20261222": [ev("GS", "DAL", "2026-12-23T03:30Z", **FINAL), ev("OKC", "DET", "2026-12-23T01:00Z", **FINAL), ev("WSH", "TOR", "2026-12-23T00:00Z", "post", "STATUS_POSTPONED")]}))
    logs(data, [("2026-12-22", "OKC", "E1"), ("2026-12-22", "DET", "E1")])
    assert espn.missing_finals("2026-12-22") == ["DAL @ GSW"]
    logs(data, [("2026-12-22", t, "E1") for t in ("OKC", "DET", "GSW", "DAL")])
    assert espn.missing_finals("2026-12-22") == []


def test_missing_finals_without_scores_is_unknown(data):
    logs(data, [("2026-12-21", "OKC", "E1")])
    assert espn.missing_finals("2026-12-22") is None


# ------------------------------------------------------------------ shots: ask only about days that lack games
def test_shots_only_ask_for_days_with_missing_games(data):
    logs(data, [(d, t, "E1") for d in ("2026-12-19", "2026-12-20", "2026-12-21", "2026-12-22") for t in ("OKC", "DET")])
    pd.DataFrame([dict(date=d, eid=d, team=t, opp="X", player="p", x=1, y=1, made=1, val=2, ast="") for d in ("2026-12-19", "2026-12-20", "2026-12-21") for t in ("OKC", "DET")]).to_csv(data / "shots.csv.gz", index=False)
    web = ESPN({"20261222": []})
    pbp.update(web=web)
    assert web.asked == [dict(dates="20261222")]


# ------------------------------------------------------------------ mixed column types
def test_load_reads_ids_as_text_without_warnings(data):
    """62,000 rows: older pandas parsers guess the type per chunk, so ids came back half numbers, half text."""
    with gzip.open(data / "player_logs.csv.gz", "wt") as f:
        f.write("GAME_ID,SOURCE,PTS\n" + "22400001,,5\n" * 60000 + "E401910169,espn,7\n" * 3000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = fetch.load("player_logs")
    assert d["GAME_ID"].iloc[0] == "0022400001" and d["GAME_ID"].iloc[-1] == "E401910169"
    assert d["PTS"].sum() == 321000 and d["SOURCE"].iloc[-1] == "espn"
