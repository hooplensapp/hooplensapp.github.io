"""Replays Dec 20-25 with the delays GitHub really gave us, the real tip-off times and the triggers in nightly.yml.
`python tests/test_replay.py` prints the timetable.

Delays were measured for triggers due 12:37-23:37 UTC. In between (7 pm - 7 am ET) nothing was scheduled, so the start time is
interpolated, order kept; `stall` replaces that by a worse guess: GitHub starts nothing until just before the next measured one."""
import json
import random
import sys
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import gate  # noqa: E402
from test_gate import D20, D21, D22, D23, D25, day  # noqa: E402

UTC, H = timezone.utc, timedelta(hours=1)
SEEN = [tuple(datetime.fromisoformat(x.replace("Z", "+00:00")) for x in r) for r in json.loads((ROOT / "tests/fixtures/trigger_delays.json").read_text())["runs"]]
SLATE = {"2026-12-19": [], "2026-12-20": day("2026-12-20", *D20), "2026-12-21": day("2026-12-21", *D21), "2026-12-22": day("2026-12-22", *D22),
         "2026-12-23": day("2026-12-23", *D23), "2026-12-24": [], "2026-12-25": day("2026-12-25", *D25), "2026-12-26": day("2026-12-26", "17:00", "19:00"), "2026-12-27": day("2026-12-27", "19:00")}


def start(due, stall=False):
    """When a trigger due at `due` starts. After the last measurement the pattern of the day before repeats."""
    while due > SEEN[-1][0]:
        return start(due - 24 * H, stall) + 24 * H
    i = bisect_right(SEEN, (due, datetime.max.replace(tzinfo=UTC)))
    if not i:
        return due + (SEEN[0][1] - SEEN[0][0])
    (d0, s0), (d1, s1) = SEEN[i - 1], SEEN[min(i, len(SEEN) - 1)]
    if d1 <= d0 or due == d0:
        return s0
    if stall and d1 - d0 > 6 * H:
        return s1 - (d1 - due) / 60
    return s0 + (s1 - s0) * ((due - d0) / (d1 - d0))


def triggers(first, last):
    crons = [c["cron"].split() for c in yaml.safe_load((ROOT / ".github/workflows/nightly.yml").read_text())[True]["schedule"]]
    n = (last - first).days + 1
    return sorted(datetime(first.year, first.month, first.day, int(h), int(m), tzinfo=UTC) + timedelta(days=i) for i in range(n) for m, h, *_ in crons)


def replay(arrivals, posted="00:10", length=2.5):
    """The queue and the state file, minute by minute. Returns [(time ET, what was done, slate shown)] and the gate count."""
    done, log, free, checks = {"days": {}, "live": {"slate": "2026-12-19", "at": "2026-12-19T21:00:00-05:00"}}, [], arrivals[0], 0
    ph, pm = map(int, posted.split(":"))
    for t in arrivals:
        t = max(t, free) + timedelta(seconds=20)
        checks += 1
        for _ in range(2):
            now_slate = {d: [{**g, "status": "final" if t >= gate.parse(g["tip"]) + 2.4 * H else "in" if t >= gate.parse(g["tip"]) else "pre"} for g in gs] for d, gs in SLATE.items()}
            a = gate.decide(t, done, now_slate)
            if not a["wait"]:
                break
            t += timedelta(seconds=a["wait"])
        free = t
        if not a["run"]:
            continue
        free, did, m = t + 3 * timedelta(minutes=1), [], done["days"].setdefault(a["day"], {})
        for k in ("pull", "recheck"):
            if k in a["do"]:
                m.setdefault("tries", {}).setdefault(k, []).append(t.isoformat())
                if k == "recheck" or t >= gate.at(date.fromisoformat(a["day"]), (ph, pm)):
                    m[k] = t.isoformat(); did.append(k)
        for d in a["grade_days"]:
            done["days"].setdefault(d, {})["grade"] = t.isoformat(); did.append("grade " + d[5:])
        if "board" in a["do"] or "pull" in did:
            done["live"] = dict(slate=a["show"], at=free.isoformat()); did.append("board")
        log.append((free.astimezone(gate.ET), did, done["live"]["slate"]))
    return log, checks


def real(stall=False, last=date(2026, 12, 26)):
    return sorted(start(d, stall) for d in triggers(date(2026, 12, 19), last))


def when(log, what, d=None):
    return [t for t, did, _ in log if what in did and (d is None or str(t.date()) == d)]


def tips(d):
    return [gate.parse(g["tip"]) for g in SLATE[d]]


GAME_DAYS = ["2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-25"]


def safe(log):
    """What must hold whatever GitHub does with the triggers."""
    for d, gs in SLATE.items():
        for k in ("pull", "recheck"):
            w = when(log, k, d)
            assert len(w) <= 1, (d, k)
            assert not w or (gs and w[0] < max(tips(d))), (d, k, "after the last tip or no games")
        assert len(when(log, "grade " + d[5:])) <= 1
    for t, did, shown in log:
        if t.hour >= 6 and "board" in did:
            assert shown >= str(t.date())


def test_measured_delays():
    log, _ = replay(real())
    safe(log)
    for d in GAME_DAYS:
        tip = sorted(tips(d))
        assert when(log, "pull", d)[0].hour < 2, d
        assert any(tip[0] - 2 * H <= t.astimezone(UTC) <= tip[0] - H / 2 for t in when(log, "board", d)), f"{d}: no check before the first tip"
        r, main = when(log, "recheck", d)[0].astimezone(UTC), tip[(len(tip) - 1) // 2]
        assert main - 2.2 * H <= r <= main - H / 2, d
    for d in GAME_DAYS:
        assert when(log, "grade " + d[5:])[0].hour < 4 or when(log, "grade " + d[5:])[0].hour > 21, d
    assert any(s == "2026-12-25" for t, _, s in log if str(t.date()) == "2026-12-24" and t.hour < 4)


def test_worst_case_nothing_starts_overnight():
    """GitHub frozen from evening to noon: still one pull, a check before the evening games, the re-check, the grade."""
    log, _ = replay(real(stall=True))
    safe(log)
    for d in GAME_DAYS[:4]:
        assert when(log, "pull", d) and when(log, "recheck", d) and when(log, "grade " + d[5:]), d


def test_on_time_triggers():
    log, checks = replay(triggers(date(2026, 12, 20), date(2026, 12, 25)))
    safe(log)
    assert all(when(log, "pull", d)[0].strftime("%H:%M") <= "00:25" for d in GAME_DAYS[1:])
    assert len(log) / 6 <= 9, "full runs a day"


@pytest.mark.parametrize("seed", range(25))
def test_random_chaos(seed):
    """Lost, doubled and shuffled triggers with delays of 0-14 hours; lines posted at a random hour."""
    r = random.Random(seed)
    arr = [t + r.random() * 14 * H for t in triggers(date(2026, 12, 19), date(2026, 12, 26)) for _ in range(r.choice([0, 1, 1, 2]))]
    log, _ = replay(sorted(arr), posted=f"{r.randrange(0, 12):02d}:{r.randrange(60):02d}")
    safe(log)
    for d in GAME_DAYS:
        assert when(log, "pull", d) and when(log, "grade " + d[5:]), d


def test_lines_posted_late_are_picked_up_within_the_hour():
    log, _ = replay(triggers(date(2026, 12, 20), date(2026, 12, 25)), posted="10:30")
    assert all("10:30" <= when(log, "pull", d)[0].strftime("%H:%M") <= "11:30" for d in GAME_DAYS)


if __name__ == "__main__":
    for title, arr in (("measured delays (nights interpolated)", real()), ("same, but nothing starts overnight", real(True))):
        log, checks = replay(arr)
        print(f"\n{title}: {len(arr)} triggers, {len(log)} full runs")
        for t, did, shown in log:
            if t.date() <= date(2026, 12, 25):
                print(f"  {t:%a %d %I:%M %p}  {', '.join(did):42} site: {shown[5:]}")
