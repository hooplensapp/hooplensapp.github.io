"""The full run's steps that need judgement (the light first job is gate.py, saving is state.py).

  python nightly.py board     # lines + board: pulls / re-checks / rebuilds what DO asks for, with its own guards on credits
  python nightly.py finish    # after the site is live: marks what is done, so later triggers skip it

Env from the workflow: DO ("grade pull board"), DAY, SHOW, GRADE_DAYS. State: output/runs.json
  days.<date>: grade, pull, recheck (when done), thin (first pull covered few games), broke (out of credits), paid_fail,
               spent (credits), tries; live: the board on the site; slates: the schedule; credits; last: last success of each step
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from gate import CLOSE, ET, MIN, _now, parse

ENOUGH = 0.6     # a pull that found lines for fewer of the games still to come than this may be topped up once
KEEP = 14


def load(out: Path) -> dict:
    try:
        st = json.loads((out / "runs.json").read_text())
    except (OSError, ValueError):
        st = {}
    st = st if isinstance(st, dict) else {}
    st.setdefault("days", {})
    return st


def dump(out: Path, st: dict):
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(st, indent=1, sort_keys=False))


def stamp(now):
    return now.astimezone(ET).isoformat(timespec="seconds")


def games_in(f: Path) -> int:
    """How many games a lines file covers."""
    if not f.exists():
        return 0
    with f.open(newline="", encoding="utf-8") as h:
        return len({r.get("event_id") or "?" for r in csv.DictReader(h)})


def slates(data: Path, day: str) -> dict:
    """{date: games} from three nights ago to ten days ahead: ESPN's times and statuses, else the official schedule."""
    d0, got, plan = date.fromisoformat(day), {}, {}
    if (data / "tips.csv").exists():
        with (data / "tips.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                got.setdefault(r["GAME_DATE"], []).append(dict(home=r["HOME"], away=r["AWAY"], tip=r["TIP_UTC"] or None, status=r.get("STATUS") or "pre"))
    if (data / "schedule.csv.gz").exists():
        with gzip.open(data / "schedule.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                plan.setdefault(r["GAME_DATE"][:10], []).append(dict(home=r["HOME"], away=r["AWAY"], tip=None, status="pre"))
    days = [str(d0 + timedelta(days=n)) for n in range(-3, 11)]
    # past the schedule's end (or without one) an empty day means "unknown", not "no games"
    return {d: got.get(d) or plan.get(d, []) for d in days if d in got or d in plan or (plan and d <= max(plan))}


def next_slate(st: dict, day: str) -> str:
    """The first date after `day` with a game that isn't postponed."""
    return next((d for d in sorted(st.get("slates") or {}) if d > day and any(g["status"] != "off" for g in st["slates"][d])), "")


def board(do, day, show, out: Path, now, main, credits) -> dict:
    """main(*args) -> (ok, text) runs main.py; credits() -> credits left (a free call) or None."""
    st, f = load(out), out / f"props_{day}_lines.csv"
    m = st["days"].setdefault(day, {})
    res = dict(built=False, slate="", problems=[])
    for old in ("dashboard.html", "data.json"):
        (out / old).unlink(missing_ok=True)

    def run(*a):
        ok, text = main(*a)
        made = out / "data.json"
        if ok and made.exists() and (out / "dashboard.html").exists():
            res.update(built=True, slate=json.loads(made.read_text()).get("slate_date") or "")
        return ok and res["built"], text

    def paid(what, *a):
        """Run something that may cost credits; note the try before, the cost after. Saved at once, whatever happens next."""
        m.setdefault("tries", {}).setdefault(what, []).append(stamp(now))
        dump(out, st)
        before = credits()
        ok, text = run(*a)
        after = credits()
        cost = max(0, before - after) if None not in (before, after) else 0
        if after is not None:
            st["credits"] = dict(left=after, at=stamp(now))
        m["spent"] = m.get("spent", 0) + cost
        return ok, text, before, cost

    have = games_in(f)
    if have and not (m.get("pull") or m.get("thin")):
        m["pull"] = stamp(now)      # the file is the proof; the marker got lost
    ahead = [g for g in (st.get("slates") or {}).get(day, []) if g["status"] == "pre" and (parse(g["tip"]) is None or parse(g["tip"]) > now + CLOSE * MIN)]
    if "pull" in do and not m.get("pull"):
        was = f.read_bytes() if have else b""
        ok, text, before, cost = paid("pull", "fetchprops", "--date", day)
        have = games_in(f)
        if have and (ok or f.read_bytes() != was):
            full = m.get("thin") or not ahead or have >= ENOUGH * len(ahead)
            m["pull" if full else "thin"] = stamp(now)
            st.setdefault("last", {})["pull"] = stamp(now)
            print(f"Lines for {have} of {len(ahead)} games" + ("" if full else ": few, so one more pull is allowed later"))
        elif cost:
            m["paid_fail"] = m.get("paid_fail", 0) + 1
            res["problems"].append(f"the pull used {cost} credits but saved no lines; no more pulls today")
        elif re.search(r"not enough for|credits are used up", text) or (before is not None and before < max(1, len(ahead))):
            m["broke"] = stamp(now)
            print("Not enough credits for today: projections only.")
        else:
            print("No lines yet: a later trigger tries again (no credits used).")
    if "recheck" in do and have and not m.get("recheck"):
        ok, *_ = paid("recheck", "movepull", "--file", str(f), "--date", day)
        if ok:
            m["recheck"] = st.setdefault("last", {})["recheck"] = stamp(now)

    if not res["built"] and ("board" in do or ("pull" in do and have)):
        show = show or next_slate(st, day)
        g = out / f"props_{show}_lines.csv"      # lines pulled early for the next slate stay on its board
        cmd = ("props", "--file", str(g), "--date", show) if show and games_in(g) else ("project", "--date", show)
        ok, text = run(*cmd) if show else (False, "no upcoming games on the schedule")
        if not ok and "No unplayed games" in text and show == day and next_slate(st, day):
            ok, text = run("project", "--date", next_slate(st, day))
        elif not ok:
            res["problems"].append(f"building the board for {show or day} failed")
            if (st.get("live") or {}).get("slate") != show and cmd[0] == "props":     # better than yesterday's board
                run("project", "--date", show)
    dump(out, st)
    return res


def finish(out: Path, now, slate, grade_days, missing):
    """The site is live. missing(day) -> final games without a box score ([] = the night is complete, None = unknown)."""
    st = load(out)
    st["live"], last = dict(slate=slate, at=stamp(now)), st.setdefault("last", {})
    last["board"] = stamp(now)
    for d in grade_days:
        m, gone = st["days"].setdefault(d, {}), missing(d)
        if gone == []:
            m["grade"] = last["grade"] = stamp(now)
        else:
            m.setdefault("tries", {}).setdefault("grade", []).append(stamp(now))
            print(f"{d} isn't fully graded yet: " + ("no scores" if gone is None else "waiting for " + ", ".join(gone)))
    oldest = str(now.astimezone(ET).date() - timedelta(days=KEEP))
    st["days"] = {d: m for d, m in sorted(st["days"].items()) if d >= oldest and m}
    dump(out, st)


def media_key(out: Path, slate: str) -> str:
    """A fingerprint of what the share images and videos show: the card's plays and the last graded night."""
    def rows(name, keep, cols):
        if not (out / name).exists():
            return []
        with (out / name).open(newline="", encoding="utf-8") as f:
            return sorted(tuple(r.get(c, "") for c in cols) for r in csv.DictReader(f) if keep(r))

    def play(r):
        try:
            return float(r["edge"]) >= 0.03
        except (KeyError, TypeError, ValueError):
            return False
    card = rows("tracker_picks.csv", lambda r: r["game_date"][:10] == slate and play(r), ("player", "stat", "line", "pick", "dfs"))
    done = rows("tracker_graded.csv", lambda r: r.get("result") in ("win", "loss", "push") and play(r), ("game_date", "player", "stat", "line", "result"))
    now = {}      # where PrizePicks has each pick's line now: a moved line needs a new graphic
    f = out / f"props_{slate}_lines.csv"
    if card and f.exists():
        with f.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                if r.get("dfs") == "True" and (r.get("pp_type") or "standard") == "standard":
                    now[r["player"], r["stat"]] = r["line"]
    moved = [now.get((c[0], c[1]), "") for c in card if c[4] == "True"]
    return hashlib.sha1(json.dumps([slate, f.exists(), card, done, moved]).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ command line
def _main_py(*a):
    p = subprocess.Popen([sys.executable, "main.py", *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    text = ""
    for line in p.stdout:
        print(line, end="", flush=True); text += line
    return p.wait() == 0, text


def _credits():
    """Credits left, from the header of a free call. Never prints the error: it would contain the key."""
    try:
        import odds
        return int(float(odds._events_with_headers(odds.api_key())[1].get("x-requests-remaining")))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print("Credits left: unknown", f"({type(e).__name__})")
        return None


def main(argv):
    env, home = os.environ, Path(os.environ.get("NBA_HOME") or Path(__file__).parent)
    out, now = home / "output", _now()
    day = env.get("DAY") or str(now.astimezone(ET).date())
    if argv == ["board"]:
        st = load(out)
        st["slates"] = {**(st.get("slates") or {}), **slates(home / "data", day)}
        st["slates"] = {d: g for d, g in sorted(st["slates"].items()) if d >= str(date.fromisoformat(day) - timedelta(days=3))}
        dump(out, st)
        do = (env.get("DO") or "board").split()
        if not env.get("ODDS_API_KEY"):
            print("No ODDS_API_KEY: projections only."); do = [x for x in do if x not in ("pull", "recheck")]
        r = board(do, day, env.get("SHOW", ""), out, now, _main_py, _credits)
        for p in r["problems"]:
            print(f"::warning::{p}")
        if env.get("GITHUB_OUTPUT"):
            with open(env["GITHUB_OUTPUT"], "a") as f:
                f.write(f"built={str(r['built']).lower()}\nslate={r['slate']}\nmedia={media_key(out, r['slate']) if r['built'] else ''}\nproblems={'; '.join(r['problems'])}\n")
    elif argv == ["finish"]:
        import espn
        finish(out, now, env.get("SLATE", ""), (env.get("GRADE_DAYS") or "").split(), espn.missing_finals)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
