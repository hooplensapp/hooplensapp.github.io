"""injuries.py: the official report's text, names, teams that haven't reported, staleness. No network."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import injuries  # noqa: E402

# How pypdf runs the columns together: date time matchup team, then "Last, First Status Reason" (a space after every hyphen)
TEXT = """Injury Report: 12/22/26 11:45 PM Page 1 of 3 Game Date Game Time Matchup Team Player Name Current Status Reason
12/22/2026 10:30 (ET) DAL@GSW Dallas Mavericks Irving, Kyrie Out Rest Lively II, Dereck Out Injury/Illness - Right Ankle; Sprain
Golden State Warriors Jackson- Davis, Trayce Out Injury/Illness - Left Knee Sprain Moody, Moses Questionable Injury/Illness - Right Knee; Soreness
12/23/2026 07:00 (ET) DET@ATL Detroit Pistons Harris, Tobias Doubtful Injury/Illness - Left Hip; Strain Atlanta Hawks NOT YET SUBMITTED
07:30 (ET) SAS@BKN San Antonio Spurs Shannon Jr, Terrence Out G League - Two- Way Castle, Stephon Probable Illness
10:00 (ET) DAL@SAC Dallas Mavericks Irving, Kyrie Available Return from rest Sacramento Kings NOT YET SUBMITTED
10:30 (ET) GSW@LAC Golden State Warriors NOT YET SUBMITTED LA Clippers Towns, Karl- Anthony Out Trade Pending
Gilgeous- Alexander, Shai Out Injury/Illness - Back; Spasms Page 3 of 3"""
KNOWN = ["Kyrie Irving", "Dereck Lively II", "Trayce Jackson-Davis", "Moses Moody", "Tobias Harris", "Terrence Shannon Jr.", "Stephon Castle",
         "Karl-Anthony Towns", "Shai Gilgeous-Alexander", "Luka Dončić", "Jimmy Butler"]


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(injuries, "DATA_DIR", tmp_path)
    monkeypatch.setattr(injuries, "known_players", lambda: KNOWN)
    monkeypatch.delenv("HL_SLATE", raising=False)
    return tmp_path


def store(data, text=TEXT, report="2026-12-22 11:45PM", fetched="2026-12-22 23:50"):
    df = injuries.parse_pdf_text(text)
    df["source"], df["report"], df["fetched"] = "NBA official", report, fetched
    df.to_csv(data / "injuries.csv", index=False)
    return df


def test_hyphenated_names_match(data):
    """'Jackson- Davis' never matched 'Jackson-Davis': he stayed in the projections while ruled out (Dec 17)."""
    names = set(injuries.parse_pdf_text(TEXT)["player"])
    assert {"Trayce Jackson-Davis", "Karl-Anthony Towns", "Shai Gilgeous-Alexander"} <= names


def test_names_come_out_as_the_game_logs_spell_them(data):
    p = lambda row: injuries.parse_pdf_text(row)["player"].tolist()  # noqa: E731
    assert p("Shannon Jr, Terrence Out Rest") == ["Terrence Shannon Jr."]
    assert p("Butler III, Jimmy Out Rest") == ["Jimmy Butler"]
    assert p("Doncic, Luka Out Rest") == p("Dončić, Luka Out Rest") == ["Luka Dončić"]
    assert p("Left Knee Sprain Moody, Moses Out Rest") == ["Moses Moody"]


def test_an_unknown_player_is_kept_not_guessed(data):
    assert "Dak Newman" in injuries.parse_pdf_text("Newman, Dak Out Rest")["player"].tolist()


def test_rows_know_their_game_and_team(data):
    d = injuries.parse_pdf_text(TEXT).set_index("player")
    assert d.loc["Trayce Jackson-Davis", "team"] == "GSW" and d.loc["Trayce Jackson-Davis", "game_date"] == "2026-12-22"
    assert d.loc["Terrence Shannon Jr.", "team"] == "SAS" and d.loc["Terrence Shannon Jr.", "game_date"] == "2026-12-23"
    assert d.loc["Shai Gilgeous-Alexander", "team"] == "LAC"


def test_last_nights_rest_is_not_tonights_absence(data):
    """A midnight pull reads a report that lists both days."""
    store(data)
    now = pd.Timestamp("2026-12-23 00:20", tz="America/New_York")
    out, flags = injuries.out_and_flags("2026-12-23", now)
    assert "Kyrie Irving" not in out and {"Tobias Harris", "Terrence Shannon Jr.", "Shai Gilgeous-Alexander"} <= set(out)
    assert flags == {"Stephon Castle": "Probable"}


def test_a_team_that_has_not_reported_keeps_its_known_injuries(data):
    """Golden State plays both nights and hasn't reported for the second: the knee sprain carries over, rest wouldn't."""
    store(data)
    out, _ = injuries.out_and_flags("2026-12-23", pd.Timestamp("2026-12-23 00:20", tz="America/New_York"))
    assert "Trayce Jackson-Davis" in out
    assert injuries.waiting("2026-12-23") == ["ATL", "GSW", "SAC"]


def test_rest_does_not_carry_over(data):
    store(data, TEXT.replace("Injury/Illness - Left Knee Sprain", "Rest"))
    assert "Trayce Jackson-Davis" not in injuries.out_and_flags("2026-12-23", pd.Timestamp("2026-12-23 00:20", tz="America/New_York"))[0]


def test_slate_comes_from_the_workflow(data, monkeypatch):
    store(data)
    monkeypatch.setenv("HL_SLATE", "2026-12-22")
    assert "Kyrie Irving" in injuries.out_and_flags(now=pd.Timestamp("2026-12-23 00:20", tz="America/New_York"))[0]


def test_old_files_without_dates_still_work(data):
    pd.DataFrame([dict(player="Kyrie Irving", status="Out", row=0, source="NBA official", report="2026-12-23 05:30PM", fetched="2026-12-23 17:35")]).to_csv(data / "injuries.csv", index=False)
    assert injuries.out_and_flags("2026-12-23", pd.Timestamp("2026-12-23 18:00", tz="America/New_York"))[0] == ["Kyrie Irving"]


# ------------------------------------------------------------------ staleness: by the report's own time
def test_age_is_the_reports_age_not_the_downloads(data):
    """If the NBA renames its files we'd keep 'downloading' an old report and call it fresh."""
    store(data, report="2026-12-22 11:45PM", fetched="2026-12-23 17:30")
    now = pd.Timestamp("2026-12-23 17:35", tz="America/New_York")
    assert round(injuries.age_hours(now), 1) == 17.8
    assert injuries.load(now=now) is not None and injuries.load(now=now + pd.Timedelta(hours=3)) is None


def test_hourly_report_names(data):
    store(data, report="2026-12-23 05PM")
    assert injuries.age_hours(pd.Timestamp("2026-12-23 18:30", tz="America/New_York")) == 1.5


def test_unreadable_times_count_as_stale(data):
    store(data, report="?", fetched="?")
    assert injuries.age_hours() is None and injuries.load() is None


# ------------------------------------------------------------------ ESPN fallback
def test_espn_statuses(monkeypatch, data):
    st = ["Out", "Day-To-Day", "Out For Season", "Suspension", "Injured Reserve", "Doubtful"]
    js = dict(injuries=[dict(injuries=[dict(athlete=dict(displayName=n), status=s) for n, s in zip(KNOWN, st)])])
    monkeypatch.setattr(injuries.requests, "get", lambda *a, **k: type("R", (), dict(json=lambda s: js, raise_for_status=lambda s: None))())
    assert injuries.from_espn()["status"].tolist() == ["Out", "Questionable", "Out", "Out", "Out", "Doubtful"]


def test_a_failed_refresh_keeps_the_last_report(data, monkeypatch):
    store(data)
    monkeypatch.setattr(injuries, "from_nba", lambda: None)
    monkeypatch.setattr(injuries, "from_espn", lambda: None)
    before = (data / "injuries.csv").read_text()
    assert injuries.update() is None and (data / "injuries.csv").read_text() == before


def test_yesterdays_rows_survive_the_midnight_rollover(data, monkeypatch):
    """At midnight the report lists only the new day; a team that hasn't reported yet still needs its last one."""
    now = pd.Timestamp.now(tz="America/New_York")
    y, t = (now - pd.Timedelta(days=1)).strftime("%m/%d/%Y"), now.strftime("%m/%d/%Y")
    old = TEXT.replace("12/22/2026", "@@").replace("12/23/2026", t).replace("@@", y)
    rep = now.strftime("%Y-%m-%d %I:%M%p")
    store(data, old, rep, now.strftime("%Y-%m-%d %H:%M"))
    new = injuries.parse_pdf_text(f"{t} 10:30 (ET) GSW@LAC Golden State Warriors NOT YET SUBMITTED LA Clippers Towns, Karl- Anthony Out Rest").assign(source="NBA official", report=rep)
    monkeypatch.setattr(injuries, "from_nba", lambda: new)
    injuries.update()
    assert set(injuries.out_and_flags(now.strftime("%Y-%m-%d"))[0]) == {"Karl-Anthony Towns", "Trayce Jackson-Davis"}


def test_report_without_the_slate_uses_the_last_known_injuries(data):
    """Dec 24: no games, so nothing is listed for Dec 25 yet."""
    store(data, report="2026-12-24 09:30AM", fetched="2026-12-24 09:33")
    out, _ = injuries.out_and_flags("2026-12-25", pd.Timestamp("2026-12-24 09:35", tz="America/New_York"))
    assert "Tobias Harris" in out and "Kyrie Irving" not in out and "Terrence Shannon Jr." not in out
