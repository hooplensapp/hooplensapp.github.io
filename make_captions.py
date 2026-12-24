"""Words to go with the day's pictures: hooks, captions, hashtags and a comment to pin. Copy and paste, nothing is posted.

    python make_captions.py site/share [--data site/data.json]   -> share/captions.txt + captions.json

Two blocks, each there only when it's true: "today" (picks, or an honest no-pick day; needs lines on today's board) and
"recap" (the last graded day, up to 3 days old). Every block has 3 hooks, 3 captions under 150 characters, 8 hashtags and
1 comment to pin, also under 150 (TikTok's limit for a comment). Every caption carries 21+ and the helpline.

The facts come from top3.json + recap.json (make_share.py), or straight from data.json when those are missing. The wording
turns with the date, never at random: the same day and the same facts always give the same words.
HL_NOW=2026-12-22T15:40 (Eastern) pretends it's that time. Never fails the build.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
MAX = 149
TAIL = " 21+. Gambling problem? Call 1-800-GAMBLER."
TAGS = ["#prizepicks", "#nba", "#playerprops", "#hooplens"]
MORE_TAGS = ["#nbaprops", "#basketball", "#nbastats", "#nbatonight", "#prizepicksnba", "#nbaplayerprops", "#nbadata", "#hoops", "#nbaresearch",
             "#sportsdata", "#nbabasketball"]
LONG = {"PTS": "points", "REB": "rebounds", "AST": "assists", "PRA": "pts + reb + ast", "PR": "points + rebounds", "PA": "points + assists",
        "RA": "rebounds + assists", "FG3M": "threes", "STL": "steals", "BLK": "blocks", "STOCKS": "steals + blocks", "TOV": "turnovers"}
# words that promise something we can't. The helpline's own name is the one place "gambl" is allowed.
BAN = re.compile(r"\block(?:s|ed)?\b|guarant|free\s?(?:money|picks?)|can.?t (?:lose|miss)|hammer|slam|easy money|sure (?:thing|bet)|risk.?free|100%|"
                 r"bet the house|beat(?:s|ing)? (?:the house|the books|prizepicks)|\bcash|\bbets?\b|betting|gambl|winners?\b|must.play|max bet|bankroll|\bprofit", re.I)


def banned(text: str) -> list:
    return BAN.findall(text.replace("Gambling problem? Call 1-800-GAMBLER", ""))


# ------------------------------------------------------------------ small helpers
def num(v) -> str:
    return f"{float(v):.1f}".rstrip("0").rstrip(".") if v is not None else ""


def nice(day: str) -> str:
    return datetime.strptime(day, "%Y-%m-%d").strftime("%b %-d")


def s(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def call(p) -> str:
    """'Less 8.5 rebounds + assists'"""
    return f"{str(p['side']).capitalize()} {num(p['line'])} {p.get('long') or LONG.get(p.get('stat'), p.get('label') or p.get('stat') or '')}".strip()


def wl(w, l, p=0) -> str:
    return f"{w}-{l}" + (f"-{p}" if p else "")


def choose(pool, k, limit, n=3, tail="", why=lambda t: True):
    """n different lines from the pool, starting at a place that moves with the date; anything too long (a long name) or
    untrue today (None) is passed over."""
    pool = [t for t in dict.fromkeys(pool) if t]
    start = k * n % max(1, len(pool))
    out = [t + tail for t in pool[start:] + pool[:start] if len(t + tail) <= limit and not banned(t)]
    first = [t for t in out if why(t)]
    return (first + [t for t in out if t not in first])[:n]


def tags(k):
    i = k * 4 % len(MORE_TAGS)
    return TAGS + (MORE_TAGS + MORE_TAGS)[i:i + 4]


# ------------------------------------------------------------------ the words
def pick_day(t, k):
    ps, n, c, r = t["plays"], t.get("total") or len(t["plays"]), t.get("checked") or 0, t.get("record") or {}
    p = ps[0]
    who, what, pct, need = p["player"], call(p), round(p["prob"] * 100), round((p["prob"] - (p.get("edge") if p.get("edge") is not None else p["prob"] - .542)) * 100)
    pp, bl = p.get("dfs", True), p.get("book_line")
    if any(q.get("now") is not None for q in ps):      # don't advertise a number people can't get any more
        q = next(q for q in ps if q.get("now") is not None)
        whoq, w, z = q["player"], call(q), num(q["now"])
        r0 = f"Record since {nice(r['since'])}: {wl(r['w'], r['l'], r.get('p'))}. " if r.get("since") and r["w"] + r["l"] else ""
        return ([f"We logged {whoq} at {num(q['line'])}. Now it's {z}.", "The lines moved after we logged them.", "Check the line before you play it.", f"{whoq}: {num(q['line'])} is now {z}."],
                [f"Logged: {whoq}, {w}. PrizePicks is at {z} now.", "Our picks keep the line we logged. Yours may be different now.", "Lines move. Check the number in your app first.", f"{whoq} moved from {num(q['line'])} to {z}. We grade the line we logged."],
                [f"{r0}Misses stay up. These are estimates.", f"{r0}We grade the line we logged, hit or miss."])
    gap = pp and bl is not None and bl != p["line"]
    rec = f"Record since {nice(r['since'])}: {wl(r['w'], r['l'], r.get('p'))}. " if r.get("since") and r["w"] + r["l"] else ""
    them = "it does" if n == 1 else "they do"
    hooks = [
        c and f"We checked {c} PrizePicks lines. {n} made it.",
        gap and f"PrizePicks says {num(p['line'])}. The sportsbooks say {num(bl)}.",
        f"{who}: {what}",
        c and f"{s(n, 'pick')} out of {c} lines today.",
        gap and f"This {who} line doesn't match the sportsbooks.",
        f"{s(n, 'pick')} today. Here's the reason for {'it' if n == 1 else 'the top one'}.",
        f"We think this hits {pct} times in 100. It needs {need}.",
        f"{who} tonight. Look at the line first.",
        f"{s(n, 'pick')} today, and we'll show you how {them}.",
    ]
    caps = [
        gap and f"{who}, {what}. The sportsbooks are at {num(bl)}.",
        f"{who}, {what}. {pct}% by our estimate.",
        c and f"{c} lines checked, {s(n, 'pick')} saved before tip-off.",
        f"Our top pick should miss {100 - pct} times in 100. That's the honest math.",
        f"{s(n, 'pick')} today. We'll post how {them}, hit or miss.",
        rec and f"{rec}Today: {who}, {what}.",
        gap and f"Sportsbooks at {num(bl)}, PrizePicks at {num(p['line'])}. That gap is why we picked it.",
        f"{pct}% to hit by our estimate. It needs {need}% to break even.",
        "The reasons and the full record are on our site. Link in bio.",
    ]
    pins = [f"{rec}Misses stay up. These are estimates.", f"{rec}Even a good estimate misses a lot. Check the line in your app first.",
            f"{rec}We grade each pick, hit or miss.", "These are estimates and some will miss. We post each result."]
    return hooks, caps, pins


def quiet_day(t, k):
    c, d, near, b, r = t.get("checked") or 0, t.get("differ") or 0, t.get("near") or 0, t.get("closest"), t.get("record") or {}
    p1 = lambda v: num(round(v * 100, 1))  # noqa: E731
    bar = p1(t.get("bar") or .572)
    rec = f"Record since {nice(r['since'])}: {wl(r['w'], r['l'], r.get('p'))}. " if r.get("since") and r["w"] + r["l"] else ""
    close = b and b["prob"] < (t.get("bar") or .572)      # else it was passed on for another reason, not the number
    hooks = [
        f"We checked {c} PrizePicks lines and picked none.",
        "No picks today. Here's why.",
        d and f"{d} lines didn't match the sportsbooks. We still passed.",
        "The best pick today is no pick.",
        b and f"The closest one today: {b['player']}",
        f"{c} lines. 0 picks.",
        near and f"{near} lines came close. We passed on all of them.",
    ]
    caps = [
        f"{c} lines checked, none good enough. We'd rather post nothing than force one.",
        close and f"Closest: {b['player']}, {call(b)}. We had {p1(b['prob'])}% and want {bar}%.",
        "Some days there's nothing worth picking. We post that too.",
        d and f"{d} of {c} lines didn't match the sportsbooks. We passed on all of them.",
        "No picks today. The research is still up on our site.",
        rec and f"No pick today. {rec}".strip(),
    ]
    pins = [f"{rec}A day with no picks is normal here.", f"{rec}Most lines are a pass, and we say so.", "Most lines match the sportsbooks. When nothing stands out, we pass."]
    return hooks, caps, pins


def recap_day(r, k, last):
    w, l, p, rows = r["w"], r["l"], r.get("p") or 0, r["rows"]
    when = "Last night" if last else nice(r["day"])
    res = f"{w} hit, {l} missed" + (f", {p} tied" if p else "")
    total, N = wl(r["tw"], r["tl"], r.get("tp")), r["tw"] + r["tl"]
    word = {"win": "hit", "loss": "missed", "push": "tied"}
    # the example is a miss whenever there was one: the hits get enough attention
    x = next((y for y in rows if y["result"] == "loss"), rows[0])
    since = nice(r["since"]) if r.get("since") else ""
    hooks = [
        f"{when}: {res}.",
        l and f"We missed {l if l > 1 else 'one'}. Here {'they are' if l > 1 else 'it is'}.",
        f"{x['player']} finished with {num(x['actual'])}." if x.get("actual") is not None else None,
        f"How our picks did {'last night' if last else 'on ' + nice(r['day'])}: {res}",
        f"Results are in. {res}.",
        f"Our record is {total}. Here's the latest.",
        f"We had {x['player']}, {call(x)}. It {word[x['result']]}.",
    ]
    caps = [
        f"{when}: {res}. Record since {since}: {total}.",
        f"{x['player']}, {call(x)}: finished with {num(x['actual'])}, {word[x['result']]}." if x.get("actual") is not None else None,
        f"{res}. We post each result, good or bad.",
        f"{total} so far. " + (f"{N} picks is too few to judge, so we keep counting." if N < 50 else f"That's {round(100 * r['tw'] / N)}%, and a pick needs at least 54%."),
        f"{when}: {res}. Graded on the box score.",
        f"Our pick on {x['player']} {word[x['result']]}. The full night: {res}.",
    ]
    pins = [f"Record since {since}: {total}. Misses stay up.", f"{total} since {since}. Each pick was saved before tip-off.", f"Full record, hits and misses: {total} since {since}."]
    return hooks, caps, pins


def block(mode, words, k, plain=lambda t: True):
    hooks, caps, pins = words
    return dict(mode=mode, hooks=choose(hooks, k, 70, why=plain), captions=choose(caps, k, MAX, tail=TAIL, why=plain), hashtags=tags(k),
                pinned=choose([" ".join(x.split()) for x in pins], k, MAX, 1, TAIL)[0])


def build(top, recap, today: date) -> dict:
    """{"date", "today": block or None, "recap": block or None}"""
    k, out = today.toordinal(), dict(date=today.isoformat(), today=None, recap=None)
    if top and top.get("date") == out["date"]:
        if top.get("mode") == "picks" and top.get("plays"):
            out["today"] = block("picks", pick_day(top, k), k)
        elif top.get("mode") == "none" and top.get("checked"):
            out["today"] = block("none", quiet_day(top, k), k)
    if recap and recap.get("rows"):
        age = (today - date.fromisoformat(recap["day"])).days
        if 0 < age <= 3:
            # when something missed, lines that say so go first
            out["recap"] = block("recap", recap_day(recap, k, age == 1), k, (lambda t: "missed" in t) if recap["l"] else (lambda t: True))
    return out


# ------------------------------------------------------------------ the facts, without the pictures
def from_data(D):
    """(top, recap) from data.json, for the days make_share.py couldn't run. Official picks only: if none are logged,
    there are none, whatever the board shows."""
    rec = [r for r in ((D.get("record") or {}).get("picks") or []) if r.get("result") in ("win", "loss", "push")]
    n = lambda a, k: sum(r["result"] == k for r in a)  # noqa: E731
    lines = [b for p in D.get("players") or [] for b in (p.get("pp") or {}).values() if b.get("pc") is not None or b.get("rl") is not None]
    side = lambda pick, pp: {("OVER", True): "More", ("UNDER", True): "Less", ("OVER", False): "Over", ("UNDER", False): "Under"}[(pick, bool(pp))]  # noqa: E731
    plays = [dict(player=c["player"], side=side(c["pick"], c.get("pp")), line=c["line"], stat=c["stat"], long=LONG.get(c["stat"], c["stat"]), prob=c["prob"],
                  edge=c["edge"], dfs=bool(c.get("pp")), nb=c.get("nb")) for c in D.get("card") or []
             if .03 <= (c.get("edge") or 0) <= .15 and (c.get("nb") is None or c["nb"] >= 2)]
    plays.sort(key=lambda p: (not p["dfs"], -p["edge"]))
    days = sorted(r["date"] for r in rec)
    top = dict(slate=D.get("slate"), date=D.get("slate_date"), mode="picks" if plays else "none" if lines else "waiting", total=len(plays), checked=len(lines),
               differ=sum(b.get("rl") is not None and b["rl"] != b["line"] for b in lines), plays=plays[:3], closest=None,
               record=dict(w=n(rec, "win"), l=n(rec, "loss"), p=n(rec, "push"), since=days[0] if days else None))
    if not rec:
        return top, None
    g = [r for r in rec if r["date"] == days[-1]]
    return top, dict(day=days[-1], w=n(g, "win"), l=n(g, "loss"), p=n(g, "push"), n=len(g), tw=n(rec, "win"), tl=n(rec, "loss"), tp=n(rec, "push"), since=days[0],
                     rows=[dict(r, side=side(r["pick"], r.get("pp", True)), long=LONG.get(r["stat"], r["stat"])) for r in g])


def to_text(pack) -> str:
    out = [f"Hoop Lens captions for {nice(pack['date'])}", ""]
    for k, title in (("today", "TODAY'S POST"), ("recap", "RESULTS POST")):
        b = pack[k]
        if not b:
            continue
        out += [title, "", "Hooks (first words on screen)", *(f"- {h}" for h in b["hooks"]), "", "Captions (pick one)", *(f"- {c}" for c in b["captions"]), "",
                "Hashtags", " ".join(b["hashtags"]), "", "Comment to pin", b["pinned"], "", ""]
    if not (pack["today"] or pack["recap"]):
        out.append("Nothing to post yet. Captions show up once today's lines or last night's results are in.")
    return "\n".join(out).rstrip() + "\n"


def load(f: Path):
    try:
        return json.loads(f.read_text())
    except Exception:  # noqa: BLE001
        return None


def main():
    a = sys.argv[1:]
    data = Path(a.pop(a.index("--data") + 1)) if "--data" in a[:-1] else None
    share = Path(next((x for x in a if not x.startswith("--")), "site/share"))
    fake = os.environ.get("HL_NOW", "").strip()
    today = (datetime.fromisoformat(fake) if fake else datetime.now(ET)).date()
    try:
        top, recap = load(share / "top3.json"), load(share / "recap.json")
        D = load(data or share.parent / "data.json") if not top else None
        if D:
            t, r = from_data(D)
            top, recap = t, recap or r
        pack = build(top, recap, today)
        share.mkdir(parents=True, exist_ok=True)
        (share / "captions.json").write_text(json.dumps(pack, indent=1))
        (share / "captions.txt").write_text(to_text(pack))
        print("captions:", ", ".join(k for k in ("today", "recap") if pack[k]) or "nothing to post yet")
    except Exception as e:  # noqa: BLE001  words are an extra: never break the build
        print("captions skipped:", repr(e))


if __name__ == "__main__":
    main()
