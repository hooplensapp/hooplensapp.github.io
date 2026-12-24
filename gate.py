"""What is due right now?

GitHub starts our scheduled runs hours late (2.5-8.7 h measured Dec 19-22, in order, none dropped), so no trigger is
tied to a job. nightly.yml sends many light triggers all day; each one asks decide() what the New York clock, tonight's
games and what's already done call for. Nothing due: the run ends in seconds. Late, doubled or out-of-order triggers
are harmless because only the state file (output/runs.json on the state branch) says what is done.

  python gate.py decide     # the workflow's first job: reads state + ESPN, waits a little if the pull is about to open
  python gate.py lags       # how late the last triggers were (needs GH_TOKEN, reads only)

Standard library only: this runs before anything is installed.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ET, UTC, MIN = ZoneInfo("America/New_York"), timezone.utc, timedelta(minutes=1)
PULL_FROM, REFRESH_AT, PRE_TIP, RECHECK = (0, 15), ((9, 30), (14, 0)), 90, 120   # defaults; nightly.yml's env sets them
GROUP = 90     # a tip-off this many minutes after a group's first one starts a new group (each gets its own injury check)
EARLY = 10     # free work may start this many minutes before its time ...
COUNTS = 25    # ... and a board made up to this long before a slot counts for that slot
WAIT = 18      # longest wait inside a run for the pull to open
RETRY = 40     # minutes between two tries of the same thing
THIN = 120     # a first pull that found lines for few games may be followed by one more, this much later
OVER = 270     # this long after the last tip-off a night is over, whatever the score feed says
CLOSE = 10     # paid work stops this long before a tip-off
USUAL = ((19, 0), (19, 30), (22, 0))   # an ordinary evening: assumed when no source knows the schedule
TEAM = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BK": "BKN"}   # ESPN -> NBA codes
TEAMS = set("ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split())


# ------------------------------------------------------------------ small helpers
def parse(s):
    """ISO time -> aware UTC datetime, or None."""
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=ET)).astimezone(UTC)


def at(day: date, hm) -> datetime:
    """Eastern wall-clock time on a day, in UTC (all arithmetic is done in UTC, so clock changes can't bend it)."""
    return datetime(day.year, day.month, day.day, *hm, tzinfo=ET).astimezone(UTC)


def config(env) -> dict:
    """Settings from the workflow's env. Anything unreadable falls back to the default."""
    def hm(v):
        m = re.fullmatch(r"\s*(\d{1,2}):(\d\d)\s*", str(v or ""))
        return (int(m[1]), int(m[2])) if m and int(m[1]) < 24 and int(m[2]) < 60 else None

    def num(k, d):
        return int(env[k]) if str(env.get(k, "")).strip().isdigit() else d
    refresh = tuple(t for t in map(hm, str(env.get("HL_REFRESH_AT", "")).split(",")) if t)
    return dict(pull_from=hm(env.get("HL_PULL_FROM")) or PULL_FROM, refresh=refresh or REFRESH_AT,
                pre_tip=num("HL_PRE_TIP_MIN", PRE_TIP), recheck=num("HL_RECHECK_MIN", RECHECK),
                move=str(env.get("HL_MOVE_PULL", "1")).strip() != "0")


def espn_games(js: dict) -> list[dict]:
    """ESPN scoreboard JSON -> [{home, away, tip (UTC, None when not set yet), status: pre / in / final / off}]."""
    out = []
    for e in js.get("events") or []:
        try:
            c = e["competitions"][0]
            side = {x["homeAway"]: x["team"]["abbreviation"] for x in c["competitors"]}
            home, away = (TEAM.get(side[h], side[h]) for h in ("home", "away"))
            t = (e.get("status") or c["status"])["type"]
            name = str(t.get("name", "")).upper()
            off = any(w in name for w in ("POSTPONED", "CANCELED", "CANCELLED", "FORFEIT"))
            status = "off" if off else "final" if t.get("completed") else {"in": "in", "post": "in"}.get(t.get("state"), "pre")
            tip = None if c.get("timeValid") is False else parse(c.get("date") or e["date"])
        except (KeyError, IndexError, TypeError):
            continue
        if {home, away} <= TEAMS:   # not the All-Star teams
            out.append(dict(home=home, away=away, tip=tip.strftime("%Y-%m-%dT%H:%M:%SZ") if tip else None, status=status))
    return out


# ------------------------------------------------------------------ the decision
def decide(now: datetime, done: dict, slate: dict, cfg: dict | None = None, event="schedule", want="auto", fails=()) -> dict:
    """now: aware time. done: runs.json. slate: {"2026-12-23": [{"tip": iso, "status": ...}]} ([] = no games, missing = unknown).
    want: auto / board / pull / recheck (manual runs). fails: when recent runs failed.
    Returns {run, do: [grade, pull, recheck, board], grade_days, day, show, wait (seconds), why}.
      grade    a finished night isn't graded yet
      pull     today's lines (credits): once a day, from pull_from until the last tip-off
      recheck  the re-check of the lines that matter (credits): once, from 2 h before the main tip-offs
      board    rebuild and publish for free; without it a pull that finds no lines leaves the site alone
      show     the slate the site should show: today, or the next one when there's nothing left to play today"""
    c, now = cfg or config({}), now.astimezone(UTC)
    today = now.astimezone(ET).date()
    days, manual = done.get("days") or {}, event == "workflow_dispatch"
    why = []

    def mark(d):
        return days.get(str(d)) or {}

    def live(d):
        """[(tip, status)] by tip-off, postponed games left out. None = the schedule is unknown."""
        g = slate.get(str(d))
        return None if g is None else sorted((parse(x.get("tip")) or at(d, (19, 0)), x.get("status") or "pre")
                                             for x in g if x.get("status") != "off")

    def games(d):
        g = live(d)
        return [(at(d, hm), "pre") for hm in USUAL] if g is None else g

    def over(d):
        g = games(d)
        return all(s == "final" for _, s in g) or now >= g[-1][0] + OVER * MIN

    def rested(d, what, gap=RETRY):
        tries = [t for t in map(parse, (mark(d).get("tries") or {}).get(what, [])) if t]
        return not tries or now >= max(tries) + gap * MIN

    tonight, m = games(today), mark(today)
    left = [t for t, s in tonight if s == "pre" and t > now + CLOSE * MIN]     # games we could still get lines for
    paid = want in ("auto", "pull", "recheck") and bool(left) and not done.get("bad")

    grade = [str(d) for d in (today - timedelta(days=n) for n in (3, 2, 1, 0))
             if live(d) and over(d) and not mark(d).get("grade")
             and rested(d, "grade", RETRY if len((mark(d).get("tries") or {}).get("grade", [])) < 5 else 180)]
    if grade:
        why.append("grade " + ", ".join(grade))

    opens = at(today, c["pull_from"])
    blocked = m.get("broke") or m.get("paid_fail") or not rested(today, "pull")
    thin = parse(m.get("thin"))
    pull = paid and not m.get("pull") and (
        (manual and want == "pull") or (now >= opens and not blocked and (not thin or now >= thin + THIN * MIN)))
    if pull:
        why.append("pull today's lines" + (" (the first pull covered few games)" if thin else ""))

    recheck = False
    if paid and c["move"] and (m.get("pull") or thin) and not m.get("recheck") and not pull:
        main, pulled = tonight[(len(tonight) - 1) // 2][0], parse(m.get("pull")) or thin
        recheck = (manual and want == "recheck") or (
            now >= main - (c["recheck"] + EARLY) * MIN and len((m.get("tries") or {}).get("recheck", [])) < 2
            and rested(today, "recheck") and (not pulled or now >= pulled + 90 * MIN))
        if recheck:
            why.append(f"re-check the lines (main tip-offs {main.astimezone(ET):%-I:%M %p})")

    playing = bool(tonight) and not over(today)
    show = str(today) if playing else ""
    if not playing:
        for n in range(1, 12):
            g = live(today + timedelta(days=n))
            if g is None:
                break       # not in our copy of the schedule: the build looks it up
            if g:
                show = str(today + timedelta(days=n)); break
    up, up_at = str((done.get("live") or {}).get("slate") or ""), parse((done.get("live") or {}).get("at"))
    stale = up != show if show else up <= str(today)
    slots = []
    if playing:
        first = None
        for t, _ in tonight:
            if first is None or t >= first + GROUP * MIN:
                first = t
                slots.append(t - c["pre_tip"] * MIN)
        slots = [t for t in slots + [at(today, hm) for hm in c["refresh"]] if t < tonight[-1][0]] if now < tonight[-1][0] else []
    elif not tonight:
        slots = [at(today, c["refresh"][0])]
    slot = [t for t in slots if t - EARLY * MIN <= now and (up_at is None or up_at < t - COUNTS * MIN)]
    board = bool(grade or recheck)
    if stale and over(today - timedelta(days=1)):   # last night's board stays up while its games are on
        board = True; why.append(f"the site shows {up or 'nothing yet'}, should show {show or 'the next slate'}")
    elif slot:
        board = True; why.append(f"{max(slot).astimezone(ET):%-I:%M %p} refresh")
    if manual or event == "repository_dispatch":
        board = True; why.append("manual run" if manual else "new games uploaded")

    do = [k for k, v in dict(grade=grade, pull=pull, recheck=recheck, board=board).items() if v]
    out = dict(run=bool(do), do=do, grade_days=grade, day=str(today), show=show, wait=0, why="; ".join(why) or "nothing is due")
    if event != "schedule":
        return out
    recent = [f for f in (x.astimezone(UTC) for x in fails) if now - f < timedelta(hours=6)]
    if do and len(recent) > 1:      # something is broken: don't fail (and e-mail) every 20 minutes
        again = max(recent) + (RETRY if len(recent) < 4 else 120) * MIN
        if now < again:
            return {**out, "run": False, "do": [], "why": f"the last {len(recent)} runs failed: next try after {again.astimezone(ET):%-I:%M %p} ({out['why']})"}
    for d in (today, today + timedelta(days=1)):
        t = at(d, c["pull_from"])
        if now < t <= now + WAIT * MIN and games(d) and not {"pull", "thin", "broke", "paid_fail"} & set(mark(d)):
            return {**out, "run": False, "wait": math.ceil((t - now).total_seconds()), "why": f"the pull opens at {t.astimezone(ET):%-I:%M %p}"}
    return out


# ------------------------------------------------------------------ the workflow's first job
SCORES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates="
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def fetch(url, headers=None, timeout=10):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as r:
        return r.read().decode()


def _api(repo, token):
    return f"https://api.github.com/repos/{repo}", {"Authorization": f"Bearer {token}", "User-Agent": "hoop-lens", "Accept": "application/vnd.github+json"}


def gather(now, repo, token, get=fetch, nap=time.sleep):
    """(what's done, the schedule with live statuses, when recent runs failed)."""
    api, head = _api(repo, token)
    for i in range(3):
        try:
            txt = get(f"{api}/contents/output/runs.json?ref=state", {**head, "Accept": "application/vnd.github.raw+json"})
            break
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:   # first run ever
                txt = "{}"; break
            err = e
            nap(5 * (i + 1))
    else:   # never guess "nothing done yet": that could pay for the same lines twice
        raise SystemExit(f"::error::Couldn't read what is already done (state branch): {err}. Nothing was run; the next trigger tries again.")
    try:
        done = json.loads(txt)
        assert isinstance(done, dict)
    except (ValueError, AssertionError):
        print("::warning::runs.json is damaged: free work only until a full run has rebuilt it")
        done = {"bad": True}
    slate = dict(done.get("slates") or {})
    today = now.astimezone(ET).date()
    # yesterday to tomorrow every time; the two nights before only when we've never heard of them (the first run)
    for d in [d for n in (-3, -2, -1, 0, 1) if (d := str(today + timedelta(days=n))) and (n >= -1 or d not in slate)]:
        try:
            g = espn_games(json.loads(get(SCORES + d.replace("-", ""), {"User-Agent": UA})))
        except Exception as e:  # noqa: BLE001
            print(f"ESPN scoreboard for {d} unavailable ({e}): using the saved schedule"); continue
        if g or not slate.get(d):     # an empty answer never cancels games we know about
            slate[d] = g
    try:
        runs = json.loads(get(f"{api}/actions/workflows/nightly.yml/runs?status=failure&per_page=10", head))["workflow_runs"]
        fails = [t for t in (parse(r.get("updated_at")) for r in runs) if t]
    except Exception:  # noqa: BLE001 - only used to slow down after repeated failures
        fails = []
    return done, slate, fails


def lag(cron, now):
    """Minutes since a once-a-day cron ('47 15 * * *', UTC) was due. None for anything else."""
    m = re.fullmatch(r"\s*(\d+) (\d+) \* \* \*\s*", str(cron or ""))
    if not m:
        return None
    now = now.astimezone(UTC)
    due = now.replace(hour=int(m[2]), minute=int(m[1]), second=0, microsecond=0)
    return (now - (due if due <= now else due - timedelta(days=1))).total_seconds() / 60


def lags(repo, token, get=fetch):
    api, head = _api(repo, token)
    rows = []
    for r in json.loads(get(f"{api}/actions/workflows/nightly.yml/runs?event=schedule&per_page=100", head))["workflow_runs"]:
        m, t = re.search(r"\d+ \d+ \* \* \*", r.get("display_title", "")), parse(r["created_at"])
        if m and t:
            rows.append((t, m[0], lag(m[0], t) / 60))
    rows.sort()
    for t, cron, h in rows:
        print(f"{t.astimezone(ET):%a %b %d %I:%M %p} ET   due {(t - timedelta(hours=h)).astimezone(ET):%I:%M %p}   {h:4.1f} h late")
    gaps = [(b[0] - a[0]).total_seconds() / 60 for a, b in zip(rows, rows[1:])]
    if gaps:
        print(f"{len(rows)} runs, median {sorted(h for *_, h in rows)[len(rows) // 2]:.1f} h late, longest gap {max(gaps):.0f} min")


def early(a, now, day, done, slate, want):
    """A pull run by hand for a slate one or two days ahead (HL_FOR): it becomes that day's one pull, so nothing is bought twice."""
    try:
        d = date.fromisoformat((day or "").strip())
    except ValueError:
        return a
    today = now.astimezone(ET).date()
    if want != "pull" or not today < d <= today + timedelta(days=2) or done.get("bad"):
        return a
    m = (done.get("days") or {}).get(str(d)) or {}
    if not [g for g in slate.get(str(d)) or [] if g.get("status") != "off"] or {"pull", "thin", "broke", "paid_fail"} & set(m):
        return a
    do = [x for x in a["do"] if x == "grade"] + ["pull", "board"]
    return {**a, "run": True, "do": do, "day": str(d), "show": str(d), "wait": 0, "why": f"early pull for {d}"}


def _now():
    fake = os.environ.get("HL_NOW", "").strip()      # tests and dry runs only
    return (datetime.fromisoformat(fake).replace(tzinfo=ET) if fake else datetime.now(ET))


def main(argv, get=fetch, nap=time.sleep, clock=_now):
    env = os.environ
    repo, token = env.get("GITHUB_REPOSITORY", "hooplensapp/hooplensapp.github.io"), env.get("GH_TOKEN", "")
    if argv[:1] == ["lags"]:
        return lags(repo, token, get)
    if argv[:1] != ["decide"]:
        sys.exit(__doc__)
    event, want = env.get("HL_EVENT") or "schedule", env.get("HL_WANT") or "auto"
    want = want if want in ("auto", "board", "pull", "recheck") else "auto"

    def ask():
        now = clock()
        done, slate, fails = gather(now, repo, token, get, nap)
        return now, early(decide(now, done, slate, config(env), event, want, fails), now, env.get("HL_FOR") if event == "workflow_dispatch" else "", done, slate, want)
    now, a = ask()
    late = lag(env.get("HL_CRON"), now)
    if late is not None:
        print(f"This trigger was due {(now - late * MIN).astimezone(ET):%-I:%M %p} ET and arrived {late / 60:.1f} h late.")
    if a["wait"]:
        print(f"{a['why']}: waiting {a['wait'] / 60:.0f} min.", flush=True)
        nap(a["wait"] + 5)
        now, a = ask()
    line = f"{now.astimezone(ET):%a %b %-d, %-I:%M %p} ET: " + (f"**{', '.join(a['do'])}** ({a['why']})" if a["run"] else a["why"])
    print(line.replace("*", ""))
    keep = dict(run=str(a["run"]).lower(), do=" ".join(a["do"]), day=a["day"], show=a["show"], grade_days=" ".join(a["grade_days"]), why=a["why"])
    if env.get("GITHUB_OUTPUT"):
        with open(env["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{k}={' '.join(v.split())}\n" for k, v in keep.items())
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
