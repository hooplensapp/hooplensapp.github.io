"""Saves the pick history (branch `state`, folder output/) and the game data (branch `data`, folder data/).

  python state.py restore state|data    # at the start of a run
  python state.py save state|data       # any time later, as often as needed

Each branch holds one commit that is replaced on every save, so the repo doesn't grow. A save is refused, loudly, when
  * the history got shorter: a past night has fewer picks, fewer graded results, or a file is gone;
  * the branch changed since this run loaded it (a fix by hand, or a fresh upload from the Chromebook).
Lines we paid for are saved even when the history is refused. HL_ALLOW_SHRINK=1 skips the length check (deliberate clean-ups).
Standard library only.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

KEEP_DAYS = 14
HISTORY = ("tracker_picks.csv", "tracker_graded.csv", "tracker_projections.csv")
LOGS = ("player_logs", "team_logs", "shots")
# remade by every build; everything else in output/ is saved, so a new state file can't be forgotten
REMADE = re.compile(r".*\.(html|png|jpg|mp4|log)|(data|summary)\.json|(projections|startsit|demo|tuning)_.*|backtest\.csv")
BOT = {k: v for who in ("AUTHOR", "COMMITTER") for k, v in ((f"GIT_{who}_NAME", "hoop-lens-bot"),
                                                          (f"GIT_{who}_EMAIL", "41898282+github-actions[bot]@users.noreply.github.com"))}


def git(repo, *a, data=None, env=None, check=True):
    r = subprocess.run(["git", *a], cwd=repo, input=data, capture_output=True, env={**os.environ, **(env or {})})
    if check and r.returncode:
        raise RuntimeError(f"git {a[0]}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r


def restore(repo, branch, folder, prev, nap=time.sleep) -> str:
    """Load `folder` from the branch into the checkout, plus an untouched copy under `prev` to compare with later.
    Returns the commit it came from ('' when the branch doesn't exist yet). Stops the run if GitHub can't be reached."""
    for i in range(3):
        r = git(repo, "fetch", "-q", "--depth", "1", "origin", f"refs/heads/{branch}", check=False)
        if r.returncode == 0:
            break
        if git(repo, "ls-remote", "--exit-code", "--heads", "origin", branch, check=False).returncode == 2:
            return ""
        nap(10 * (i + 1))
    else:
        raise SystemExit(f"::error::Couldn't load the '{branch}' branch: {r.stderr.decode(errors='replace').strip()[-200:]}. Stopping, so it isn't overwritten.")
    sha = git(repo, "rev-parse", "FETCH_HEAD").stdout.decode().strip()
    tar = git(repo, "archive", "--format=tar", sha, folder).stdout
    for to in (Path(repo), Path(prev)):
        to.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(to, filter="data")
    return sha


def push(repo, branch, files: dict, lease, msg, nap=time.sleep) -> str:
    """Make `files` ({path in the branch: local file}) the branch's only commit. Returns its id, or '' if somebody
    else changed the branch since `lease`."""
    names = sorted(files)
    blobs = git(repo, "hash-object", "-w", "--no-filters", "--stdin-paths", data="\n".join(str(Path(files[n]).resolve()) for n in names).encode()).stdout.decode().split()
    with tempfile.TemporaryDirectory() as d:
        env = {"GIT_INDEX_FILE": str(Path(d) / "index")}
        git(repo, "update-index", "--add", "--index-info", data="".join(f"100644 {b}\t{n}\n" for b, n in zip(blobs, names)).encode(), env=env)
        tree = git(repo, "write-tree", env=env).stdout.decode().strip()
    if lease and git(repo, "rev-parse", f"{lease}^{{tree}}").stdout.decode().strip() == tree:
        return lease
    # the time makes every save a different commit, so "has the branch changed?" can never be fooled by equal content
    sha = git(repo, "commit-tree", tree, "-m", msg, "-m", f"saved {time.time_ns()}", env=BOT).stdout.decode().strip()
    for i in range(3):
        r = git(repo, "push", "-q", f"--force-with-lease=refs/heads/{branch}:{lease}", "origin", f"{sha}:refs/heads/{branch}", check=False)
        if r.returncode == 0:
            return sha
        err = r.stderr.decode(errors="replace")
        if "stale info" in err or "fetch first" in err:
            return ""
        nap(10 * (i + 1))
    raise SystemExit(f"::error::Couldn't save the '{branch}' branch: {err.strip()[-200:]}")


# ------------------------------------------------------------------ the pick history
def nights(path):
    """({date: rows}, {date: rows with a result}) of a history file."""
    rows, graded = {}, {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                d = str(r.get("game_date") or "")[:10]
                rows[d] = rows.get(d, 0) + 1
                if r.get("result") in ("win", "loss", "push"):
                    graded[d] = graded.get(d, 0) + 1
    return rows, graded


def shrunk(prev: Path, out: Path, today: str) -> dict:
    """{history file: what's wrong with it} compared with the copy loaded at the start of the run."""
    bad = {}
    for name in HISTORY:
        (a, ga), (b, gb) = nights(prev / name), nights(out / name)
        if name == "tracker_graded.csv":    # written before the board drops ruled-out players: the pick log is what counts
            log = nights(prev / "tracker_picks.csv")[0]
            a = {d: min(n, log.get(d, 0)) for d, n in a.items()}
        for d, n in sorted(a.items()):
            # today's card may lose players who were ruled out, never most of it; a past night never changes size
            if b.get(d, 0) < (n if d < today else max(1, n / 2)):
                bad.setdefault(name, f"{name}: {d} went from {n} rows to {b.get(d, 0)}")
        for d, n in sorted(ga.items()):
            if gb.get(d, 0) < 0.98 * n:
                bad.setdefault(name, f"{name}: {d} went from {n} graded picks to {gb.get(d, 0)}")
    return bad


def keep(out: Path, today: str) -> dict:
    """{path in the branch: file} - everything a later run needs; dated files for two weeks (by the date in their name)."""
    oldest = str(date.fromisoformat(today) - timedelta(days=KEEP_DAYS))
    got = {}
    for f in sorted(out.iterdir()) if out.exists() else []:
        d = re.search(r"20\d\d-\d\d-\d\d", f.name)
        if f.is_file() and not REMADE.fullmatch(f.name) and not (d and d[0] < oldest):
            got[f"output/{f.name}"] = f
    return got


def save(repo, out, prev, lease, today, msg="", nap=time.sleep) -> str:
    out, prev = Path(out), Path(prev) / "output"
    files = keep(out, today)
    bad = {} if os.environ.get("HL_ALLOW_SHRINK") == "1" else shrunk(prev, out, today)
    for name in bad:
        files[f"output/{name}"] = prev / name
    if not files:
        return lease
    sha = push(repo, "state", files, lease, msg or f"state {today}", nap)
    if not sha:
        raise SystemExit("::error::The state branch changed while this run was going. Nothing was overwritten; the next run starts from the new version.")
    if bad:
        raise SystemExit("::error::The pick history got shorter, so the old one was kept: " + "; ".join(bad.values())
                         + ". If that is on purpose, run once with HL_ALLOW_SHRINK=1.")
    return sha


# ------------------------------------------------------------------ the game data
def lines(folder: Path, name):
    for f in (folder / f"{name}.csv.gz", folder / f"{name}.csv"):
        if f.exists():
            with (gzip.open(f, "rb") if f.suffix == ".gz" else f.open("rb")) as h:
                return sum(1 for _ in h)
    return 0


def save_data(repo, data, prev, lease, nap=time.sleep) -> str:
    data, prev = Path(data), Path(prev) / "data"
    for name in LOGS:
        a, b = lines(prev, name), lines(data, name)
        if b < 0.98 * a:
            raise SystemExit(f"::error::{name} went from {a} lines to {b}: the game data was not saved.")
    sha = push(repo, "data", {f"data/{f.name}": f for f in sorted(data.iterdir()) if f.is_file()}, lease, f"games {date.today()} (robot)", nap)
    if not sha:
        print("::notice::Newer game data was uploaded while this run was going: kept that one.")
    return sha


def main(argv):
    if len(argv) != 2 or argv[0] not in ("restore", "save") or argv[1] not in ("state", "data"):
        sys.exit(__doc__)
    cmd, branch = argv
    home, tmp = Path(os.environ.get("NBA_HOME") or Path(__file__).parent), Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "hoop-lens"
    prev, mark = tmp / branch, tmp / f"{branch}.sha"
    if cmd == "restore":
        sha = restore(home, branch, "output" if branch == "state" else "data", prev)
        if branch == "data" and not sha:
            sys.exit("::error::No game data yet. Run 'bash ~/nba_predictor/hooplens.sh' on the Chromebook to upload it.")
        tmp.mkdir(parents=True, exist_ok=True)
        mark.write_text(sha)
        print(f"Loaded '{branch}' ({sha[:7] or 'new'})")
        return
    if not mark.exists():
        sys.exit(f"::error::'{branch}' was never loaded in this run, so it can't be saved safely.")
    if branch == "data":
        sha = save_data(home, home / "data", prev, mark.read_text())
    else:
        now = os.environ.get("HL_NOW", "")[:10] or str(datetime.now(ZoneInfo("America/New_York")).date())
        today = os.environ.get("HL_DAY") or now
        sha = save(home, home / "output", prev, mark.read_text(), today, f"state {now} ({os.environ.get('HL_DO') or 'run'})")
    if sha:
        mark.write_text(sha)
        print(f"Saved '{branch}' ({sha[:7]})")


if __name__ == "__main__":
    main(sys.argv[1:])
