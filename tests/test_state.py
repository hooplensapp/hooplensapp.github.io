"""state.py: the pick history on the `state` branch and the game data on the `data` branch. Real git, local bare remote."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import state  # noqa: E402

TODAY = "2026-12-23"


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A checkout like the one in the workflow: `origin` is a bare repo; output/ and data/ are git-ignored."""
    git(tmp_path, "init", "-q", "--bare", "origin.git")
    work = tmp_path / "work"
    git(tmp_path, "init", "-q", "-b", "main", "work")
    git(work, "remote", "add", "origin", str(tmp_path / "origin.git"))
    (work / ".gitignore").write_text("output/\ndata/\n")
    git(work, "add", "."); git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "code")
    git(work, "push", "-q", "origin", "main")
    (work / "output").mkdir(); (work / "data").mkdir()
    return work


def table(path, rows, cols=("game_date", "player", "stat", "result")):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)


def picks(n, d, result=""):       # the picks file has no results; the graded file does
    return [(d, f"P{i}", "PTS", result) for i in range(n)]


def graded(n, d):
    return picks(n, d, "win")


def on_branch(repo, branch="state"):
    git(repo, "fetch", "-q", "origin", branch)
    return set(git(repo, "ls-tree", "-r", "--name-only", "FETCH_HEAD").splitlines())


def show(repo, path, branch="state"):
    git(repo, "fetch", "-q", "origin", branch)
    return git(repo, "show", f"FETCH_HEAD:{path}")


def save(repo, prev, lease, **k):
    return state.save(repo, repo / "output", prev, lease, TODAY, nap=lambda s: None, **k)


@pytest.fixture
def seeded(repo, tmp_path):
    """A state branch with three nights of picks. Returns (repo, prev copy, sha) as restore() leaves them."""
    o = repo / "output"
    table(o / "tracker_picks.csv", picks(400, "2026-12-21") + picks(300, "2026-12-22") + picks(100, TODAY))
    table(o / "tracker_graded.csv", graded(400, "2026-12-21") + graded(300, "2026-12-22") + picks(100, TODAY, "pending"))
    table(o / "tracker_projections.csv", picks(200, "2026-12-22"))
    (o / f"props_{TODAY}_lines.csv").write_text("player\na\n")
    save(repo, tmp_path / "none", "")
    prev = tmp_path / "prev"
    return repo, prev, state.restore(repo, "state", "output", prev, nap=lambda s: None)


# ------------------------------------------------------------------ restore
def test_restore_brings_back_the_files_and_a_clean_copy(seeded):
    repo, prev, sha = seeded
    (repo / "output" / "tracker_picks.csv").unlink()
    sha2 = state.restore(repo, "state", "output", prev, nap=lambda s: None)
    assert sha2 == sha and len(sha) == 40
    assert (repo / "output" / "tracker_picks.csv").read_text() == (prev / "output" / "tracker_picks.csv").read_text()
    assert git(repo, "status", "--porcelain") == "", "the code checkout is untouched"


def test_restore_without_a_branch_is_a_fresh_start(repo, tmp_path):
    assert state.restore(repo, "state", "output", tmp_path / "prev", nap=lambda s: None) == ""


def test_restore_stops_when_github_cannot_be_reached(repo, tmp_path):
    git(repo, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    with pytest.raises(SystemExit) as e:
        state.restore(repo, "state", "output", tmp_path / "prev", nap=lambda s: None)
    assert "Couldn't load" in str(e.value)


# ------------------------------------------------------------------ what is saved
def test_saves_the_first_pull_picks_file_and_anything_new(seeded):
    """props_<date>.csv was never saved, so the evening re-check never worked. New state files must not need a list."""
    repo, prev, sha = seeded
    o = repo / "output"
    for n in (f"props_{TODAY}.csv", f"closing_{TODAY}.csv", "runs.json", "calibration.json", "discord_posted.json", f"movepull_{TODAY}.done"):
        (o / n).write_text("x\n")
    save(repo, prev, sha)
    assert {f"output/{n}" for n in (f"props_{TODAY}.csv", f"props_{TODAY}_lines.csv", f"closing_{TODAY}.csv", "runs.json", "calibration.json",
                                    "discord_posted.json", "tracker_picks.csv", f"movepull_{TODAY}.done")} <= on_branch(repo)


def test_does_not_save_what_every_build_remakes(seeded):
    repo, prev, sha = seeded
    o = repo / "output"
    for n in ("dashboard.html", "data.json", "summary.json", "share.html", "recap.html", "tracker.html", f"projections_{TODAY}.csv", "backtest.csv"):
        (o / n).write_text("x")
    save(repo, prev, sha)
    assert not [f for f in on_branch(repo) if f.endswith(".html") or "projections_2026" in f or f in ("output/data.json", "output/summary.json", "output/backtest.csv")]


def test_keeps_two_weeks_of_dated_files_by_their_name(seeded):
    """Not by file time: a checkout makes every file look new, so nothing ever expired."""
    repo, prev, sha = seeded
    o = repo / "output"
    for d in ("2026-12-08", "2026-12-09", "2026-12-22"):
        (o / f"props_{d}_lines.csv").write_text("x")
    save(repo, prev, sha)
    f = on_branch(repo)
    assert "output/props_2026-12-09_lines.csv" in f and "output/props_2026-12-22_lines.csv" in f
    assert "output/props_2026-12-08_lines.csv" not in f


def test_the_branch_never_grows(seeded):
    repo, prev, sha = seeded
    for i in range(3):
        (repo / "output" / "runs.json").write_text(str(i))
        sha = save(repo, prev, sha)
    git(repo, "fetch", "-q", "--unshallow", "origin", "state") if (repo / ".git" / "shallow").exists() else git(repo, "fetch", "-q", "origin", "state")
    assert git(repo, "rev-list", "--count", "FETCH_HEAD") == "1"


def test_nothing_changed_nothing_pushed(seeded):
    repo, prev, sha = seeded
    assert save(repo, prev, sha) == sha


# ------------------------------------------------------------------ never lose history
def refused(repo, prev, sha):
    with pytest.raises(SystemExit) as e:
        save(repo, prev, sha)
    return str(e.value)


@pytest.mark.parametrize("bad", ["missing", "empty", "header only", "one night gone", "one night shorter"])
def test_a_shorter_history_is_never_saved(seeded, bad):
    repo, prev, sha = seeded
    f = repo / "output" / "tracker_picks.csv"
    if bad == "missing":
        f.unlink()
    elif bad == "empty":
        f.write_text("")
    else:
        keep = {"header only": [], "one night gone": picks(400, "2026-12-21") + picks(100, TODAY),
                "one night shorter": picks(399, "2026-12-21") + picks(300, "2026-12-22") + picks(100, TODAY)}[bad]
        table(f, keep)
    msg = refused(repo, prev, sha)
    assert "tracker_picks.csv" in msg
    assert show(repo, "output/tracker_picks.csv") == (prev / "output" / "tracker_picks.csv").read_text().strip()


def test_lines_we_paid_for_are_saved_even_when_the_history_is_refused(seeded):
    repo, prev, sha = seeded
    (repo / "output" / "tracker_picks.csv").unlink()
    (repo / "output" / f"props_{TODAY}_lines.csv").write_text("player\nnew,paid\n")
    refused(repo, prev, sha)
    assert "paid" in show(repo, f"output/props_{TODAY}_lines.csv")


def test_todays_card_may_lose_ruled_out_players_but_not_half_of_it(seeded):
    repo, prev, sha = seeded
    old = picks(400, "2026-12-21") + picks(300, "2026-12-22")
    table(repo / "output" / "tracker_picks.csv", old + picks(80, TODAY))
    sha = save(repo, prev, sha)
    table(repo / "output" / "tracker_picks.csv", old + picks(40, TODAY))
    assert TODAY in refused(repo, prev, sha)


def test_graded_results_cannot_turn_back_into_pending(seeded):
    """Losing the box scores would quietly un-grade picks, losses included."""
    repo, prev, sha = seeded
    table(repo / "output" / "tracker_graded.csv", graded(400, "2026-12-21") + picks(300, "2026-12-22", "pending") + picks(100, TODAY, "pending"))
    assert "2026-12-22" in refused(repo, prev, sha)


def test_a_scratch_in_the_last_run_of_a_night_does_not_block_the_next_day(repo, tmp_path):
    """Grading writes tonight's pending rows, then the board drops a ruled-out player from the pick log. The next day's
    grading leaves him out: that isn't lost history. Losing a pick that is still in the log is."""
    o, prev = repo / "output", tmp_path / "prev"
    table(o / "tracker_picks.csv", picks(95, TODAY)); table(o / "tracker_graded.csv", picks(100, TODAY, "pending"))
    save(repo, tmp_path / "none", "")
    sha = state.restore(repo, "state", "output", prev, nap=lambda s: None)
    nxt = str(state.date.fromisoformat(TODAY) + state.timedelta(days=1))
    table(o / "tracker_graded.csv", graded(94, TODAY))
    assert "95 rows to 94" in state.shrunk(prev / "output", o, nxt)["tracker_graded.csv"]
    table(o / "tracker_graded.csv", graded(95, TODAY))
    assert state.save(repo, o, prev, sha, nxt, nap=lambda s: None) != sha


def test_grading_more_and_adding_picks_is_fine(seeded):
    repo, prev, sha = seeded
    table(repo / "output" / "tracker_picks.csv", picks(400, "2026-12-21") + picks(300, "2026-12-22") + picks(140, TODAY))
    table(repo / "output" / "tracker_graded.csv", graded(400, "2026-12-21") + graded(300, "2026-12-22") + graded(140, TODAY))
    assert save(repo, prev, sha) != sha


def test_going_back_to_an_earlier_content_still_saves(seeded):
    """Same files, same second, same commit id: git then refused the push."""
    repo, prev, sha = seeded
    f = repo / "output" / "runs.json"
    for i in range(6):
        if i % 2:
            f.write_text("x")
        else:
            f.unlink(missing_ok=True)
        sha = save(repo, prev, sha)
    assert ("output/runs.json" in on_branch(repo)) is True


def test_a_changed_branch_is_not_overwritten(seeded, tmp_path):
    """Someone fixed the history by hand while this run was going."""
    repo, prev, sha = seeded
    (repo / "output" / "note.json").write_text("by hand")
    newer = save(repo, prev, sha)
    (repo / "output" / "note.json").write_text("robot")
    assert "changed" in refused(repo, prev, sha)
    assert show(repo, "output/note.json") == "by hand" and newer


def test_push_failures_are_retried_then_loud(seeded, tmp_path):
    repo, prev, sha = seeded
    (repo / "output" / "runs.json").write_text("1")
    git(repo, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    naps = []
    with pytest.raises(SystemExit):
        state.save(repo, repo / "output", prev, sha, TODAY, nap=naps.append)
    assert len(naps) >= 2


# ------------------------------------------------------------------ game data branch
@pytest.fixture
def data(repo, tmp_path):
    table(repo / "data" / "player_logs.csv", [(i,) for i in range(500)], cols=("PTS",))
    (repo / "data" / "injuries.csv").write_text("player\n")
    state.save_data(repo, repo / "data", tmp_path / "none", "", nap=lambda s: None)
    prev = tmp_path / "prevd"
    return repo, prev, state.restore(repo, "data", "data", prev, nap=lambda s: None)


def test_data_round_trip(data):
    repo, prev, sha = data
    (repo / "data" / "tips.csv").write_text("GAME_DATE\n")
    assert state.save_data(repo, repo / "data", prev, sha, nap=lambda s: None) != sha
    assert "data/tips.csv" in on_branch(repo, "data")


def test_a_fresh_upload_from_the_chromebook_is_not_overwritten(data):
    repo, prev, sha = data
    (repo / "data" / "injuries.csv").write_text("player\nchromebook\n")
    newer = state.save_data(repo, repo / "data", prev, sha, nap=lambda s: None)
    (repo / "data" / "injuries.csv").write_text("player\nrobot\n")
    assert state.save_data(repo, repo / "data", prev, sha, nap=lambda s: None) == "", "skipped, not an error"
    assert "chromebook" in show(repo, "data/injuries.csv", "data") and newer


def test_a_truncated_game_log_is_not_uploaded(data):
    repo, prev, sha = data
    table(repo / "data" / "player_logs.csv", [(i,) for i in range(100)], cols=("PTS",))
    with pytest.raises(SystemExit) as e:
        state.save_data(repo, repo / "data", prev, sha, nap=lambda s: None)
    assert "player_logs" in str(e.value)


# ------------------------------------------------------------------ command line, as the workflow calls it
def test_command_line(seeded, tmp_path, monkeypatch, capsys):
    repo, prev, sha = seeded
    out = tmp_path / "gh"; out.write_text("")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out)); monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "rt")); monkeypatch.setenv("NBA_HOME", str(repo))
    monkeypatch.setenv("HL_NOW", f"{TODAY}T09:35")
    monkeypatch.chdir(repo)
    state.main(["restore", "state"])
    (repo / "output" / "runs.json").write_text("{}")
    state.main(["save", "state"]); state.main(["save", "state"])
    assert "output/runs.json" in on_branch(repo)
    with pytest.raises(SystemExit):
        state.main(["save", "data"])      # never restored: refuse
