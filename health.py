"""Health check of a full run.

  python health.py write site/health.json     # before the upload: the public status file
  python health.py verdict site/health.json   # last step: summary on the run's page; fails the run on real problems

Problems (the run turns red, GitHub e-mails): the board on the site is for the wrong day; injuries older than 3 hours within
3 hours of a tip-off; two or more finished nights not graded; no lines within 2 hours of the first tip-off although
there are credits; lines but no picks; a failed deploy; credits spent for nothing. Everything else is a warning.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from gate import CLOSE, ET, MIN, OVER, _now, at, parse
from nightly import load, next_slate


def _rows(f: Path):
    if not f.exists():
        return []
    with f.open(newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def _lines(rows, now):
    if not rows:
        return None
    when = max((r.get("pulled_at") or "" for r in rows), default="")
    n = sorted(len(json.loads(r["books_json"])) for r in rows if (r.get("books_json") or "").startswith("["))
    t = parse(when)
    return dict(rows=len(rows), games=len({r.get("event_id") for r in rows}), pulled_at=when or None,
                age_hours=round((now - t) / timedelta(hours=1), 1) if t else None, books_median=n[len(n) // 2] if n else None)


def assess(out: Path, now: datetime, slate: str, injury_age=None, waiting=(), extra=(), graded=()) -> dict:
    """graded: nights completed in this run (they are marked only once the site is live)."""
    st, today = load(out), now.astimezone(ET).date()
    day, bad, warn = str(today), list(extra), []
    slates, days = st.get("slates") or {}, st["days"]
    for d in graded:
        days.setdefault(d, {})["grade"] = "now"
    games = lambda d: [x for x in slates.get(d) or [] if x["status"] != "off"]  # noqa: E731
    tip = lambda d, x: parse(x["tip"]) or at(datetime.fromisoformat(d).date(), (19, 0))  # noqa: E731
    over = lambda d: all(x["status"] == "final" or now >= tip(d, x) + OVER * MIN for x in games(d))  # noqa: E731
    tonight, m = games(day), days.get(day, {})
    tips = sorted(tip(day, x) for x in tonight)
    ahead = [t for t in tips if t > now + CLOSE * MIN]

    yesterday = str(today - timedelta(days=1))
    nxt = next_slate(st, day)
    right = {day} if tonight and not over(day) else {nxt} if nxt else {slate}
    if not over(yesterday):
        right.add(yesterday)
    if slate not in right:
        bad.append(f"the site shows {slate or 'no slate'}, it should show {day if tonight else nxt}")
    if ahead and ahead[0] - now <= timedelta(hours=3) and (injury_age is None or injury_age > 3):
        bad.append("injury report " + ("missing" if injury_age is None else f"{injury_age:.0f} h old") + f" with a tip-off at {ahead[0].astimezone(ET):%-I:%M %p}")

    lines = _lines(_rows(out / f"props_{day}_lines.csv"), now)
    if tips and not lines and ahead:
        if m.get("broke"):
            warn.append("no lines today: not enough credits left this month")
        elif tips[0] - now <= timedelta(hours=2) and not m.get("paid_fail"):
            bad.append("no lines yet, and the first game is less than 2 hours away")
        else:
            warn.append("no lines for today yet")
    card = [r for r in _rows(out / "tracker_picks.csv") if (r.get("game_date") or "")[:10] == day]

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0
    if lines and not card:
        bad.append("there are lines but no picks were logged")

    played = [d for d in sorted(slates) if d < day and games(d) and over(d)]
    open_ = [d for d in played if not (days.get(d) or {}).get("grade")]
    if len(open_) >= 2:
        bad.append(f"{len(open_)} nights not graded: {', '.join(open_)}")
    elif open_:
        warn.append(f"{open_[0]} isn't fully graded yet")
    if waiting:
        warn.append("no injury report yet from " + ", ".join(waiting))
    return dict(ok=not bad, problems=bad, warnings=warn, checked=now.astimezone(ET).isoformat(timespec="seconds"),
                note=None if tonight else "No games today", today=day, games_today=len(tonight),
                first_tip=tips[0].isoformat() if tips else None, last_tip=tips[-1].isoformat() if tips else None,
                slate=slate, next_slate=nxt, lines=lines, picks=dict(card=len(card), plays=sum(num(r.get("edge")) >= 0.03 for r in card)),
                injuries=dict(age_hours=None if injury_age is None else round(injury_age, 1), not_reported=list(waiting)),
                last_graded=max((d for d in days if days[d].get("grade")), default=None), credits=st.get("credits"),
                last_success={**(st.get("last") or {}), "board": now.astimezone(ET).isoformat(timespec="seconds")})   # this file is only online if this publish worked


def injuries_now(day):
    import injuries
    return injuries.age_hours(), injuries.waiting(day)


def graded_now(days):
    import espn
    return [d for d in days if espn.missing_finals(d) == []]


def main(argv):
    env = os.environ
    if len(argv) != 2 or argv[0] not in ("write", "verdict"):
        sys.exit(__doc__)
    cmd, f = argv[0], Path(argv[1])
    if cmd == "write":
        now = _now()
        age, wait = injuries_now(str(now.astimezone(ET).date()))
        h = assess(Path(env.get("NBA_HOME") or Path(__file__).parent) / "output", now, env.get("SLATE", ""), age, wait, [p for p in env.get("PROBLEMS", "").split("; ") if p],
                   graded_now(env.get("GRADE_DAYS", "").split()))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(h, indent=1))
        return
    h = json.loads(f.read_text())
    if env.get("DEPLOYED") == "false":
        h["problems"].insert(0, "the site could not be published")
    ln, inj = h["lines"], h["injuries"]
    left = (h["credits"] or {}).get("left")
    show = lambda t: f"{parse(t).astimezone(ET):%a %-I:%M %p}" if parse(t) else "never"  # noqa: E731
    rows = [("Board", f"{h['slate']}" + (f" ({h['note'].lower()})" if h["note"] else f", {h['games_today']} games")),
            ("Lines", f"{ln['games']} games, {ln['rows']} rows, pulled {ln['pulled_at']}, {ln['books_median'] or '?'} books per line" if ln else "none"),
            ("Card", f"{h['picks']['plays']} plays, {h['picks']['card']} picks"), ("Injury report", f"{inj['age_hours']} h old"),
            ("Graded through", h["last_graded"] or "nothing yet"), ("Credits left", "unknown" if left is None else left),
            ("Last success", ", ".join(f"{k} {show(v)}" for k, v in h["last_success"].items()) or "first run")]
    text = "\n".join([f"### {'All good' if not h['problems'] else 'Needs a look'}", *(f"- ❌ {p}" for p in h["problems"]), *(f"- ⚠️ {w}" for w in h["warnings"]),
                      "", "| | |", "|---|---|", *(f"| {a} | {b} |" for a, b in rows)]) + "\n"
    print(text)
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a") as s:
            s.write(text)
    if h["problems"]:
        sys.exit("::error::" + "; ".join(h["problems"]))


if __name__ == "__main__":
    main(sys.argv[1:])
