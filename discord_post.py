"""Post Hoop Lens to a Discord channel through a webhook (no bot server needed).

    python discord_post.py auto  [--share site/share] [--log output/discord_posted.json] [--dry-run]
    python discord_post.py picks|recap|scratch [--force] [--dry-run]

auto runs after every publish and posts what is due, from 8 am Eastern (HL_POST_FROM; lines are pulled around midnight,
nobody wants a ping then):
  recap    last night's W-L + recap-story.png, once
  picks    the plays on the card whose games are still ahead + story.png, once per slate
  scratch  a posted player is now Out/Doubtful: one short update per player, any time before the game
What was posted is kept in output/discord_posted.json, which travels with the pick history.
HL_NOW=2026-12-18T11:50 (Eastern) pretends it's that time - for testing.
Reads share/top3.json + story.png and share/recap.json + recap-story.png (made by make_share.py).
The webhook URL comes from the DISCORD_WEBHOOK env var (a GitHub Actions secret). Without it nothing is sent.
--dry-run prints the message instead of sending it.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
URL = "https://" + os.environ.get("HL_URL", "hooplensapp.github.io")
PURPLE, TEAL, PINK = 0xB44DFF, 0x29F3DD, 0xFF3D7F
LOCK = (18, 50)     # only for plays whose tip-off time is unknown
PLAY_EDGE = 0.03
FOOT = "Estimates, not guarantees. 21+. Not affiliated with PrizePicks. Gambling problem? Call 1-800-GAMBLER."
HOOK_RE = re.compile(r"^https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+$")


def now_et() -> datetime:
    """Eastern time now; HL_NOW (ISO, Eastern if no offset) overrides it for tests."""
    fake = os.environ.get("HL_NOW", "").strip()
    if fake:
        t = datetime.fromisoformat(fake)
        return t.replace(tzinfo=ET) if t.tzinfo is None else t.astimezone(ET)
    return datetime.now(ET)


def post_from() -> tuple:
    m = re.fullmatch(r"(\d{1,2}):(\d\d)", os.environ.get("HL_POST_FROM", "").strip())
    return (int(m[1]), int(m[2])) if m else (8, 0)


def ahead(play: dict, now: datetime) -> bool:
    """The play's game hasn't started (tip-off unknown: before 6:50 pm ET)."""
    try:
        return datetime.fromisoformat(str(play.get("tip")).replace("Z", "+00:00")) > now
    except (ValueError, TypeError):
        return (now.hour, now.minute) < LOCK


def _norm(name: str) -> str:
    import unicodedata
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[^a-z ]", "", n.replace("-", " "))
    return " ".join(w for w in n.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def ruled_out(players, out_names) -> list:
    """Posted Top-3 players that are now on the injury report as Out/Doubtful (book spelling kept)."""
    out = {_norm(n) for n in out_names}
    return [p for p in players if _norm(p) in out]


def scratch_message(slate: str, gone: list):
    if not gone:
        return None
    who = ", ".join(gone[:-1]) + (" and " if len(gone) > 1 else "") + gone[-1]
    embed = {"title": f"Update: {who} ruled out - removed",
             "url": f"{URL}/app/", "color": PINK,
             "description": f"{'They are' if len(gone) > 1 else 'Listed as'} Out/Doubtful on the latest injury report, "
                            f"so {'those plays are' if len(gone) > 1 else 'that play is'} off tonight's Top 3"
                            f"{' (' + slate + ')' if slate else ''}. Updated board: {URL}/app/",
             "footer": {"text": FOOT}}
    return embed, None


def load(f: Path, default):
    try:
        return json.loads(f.read_text())
    except Exception:  # noqa: BLE001
        return default


def picks_message(top: dict):
    plays = [p for p in top.get("plays", []) if (p.get("edge") or 0) >= PLAY_EDGE][:3]
    if not plays:
        return None
    lines = []
    for i, p in enumerate(plays, 1):
        up = p["side"] in ("MORE", "OVER")
        where = f'{"vs" if p.get("home") else "@"} {p["opp"]}'
        price = "" if p.get("dfs") else f' ({int(round(p["odds"])):+d} {p.get("book", "")})' if isinstance(p.get("odds"), (int, float)) else ""
        lines.append(f'**{i}. {p["player"]}** · `{p["team"]}` {where}\n'
                     f'{"🟢" if up else "🔴"} **{p["side"]} {p["line"]} {p["label"]}**{price} · '
                     f'{round(p["prob"] * 100)}% · edge +{round(p["edge"] * 100)}%'
                     + (f'\n{p["why"]}' if p.get("why") else ""))
    try:
        at = datetime.strptime(str(top.get("lines_at"))[11:16], "%H:%M").strftime("%-I:%M %p")
    except ValueError:
        at = ""
    when = top.get("slate") or datetime.now(ET).strftime("%a %b %-d")
    embed = {"title": f"Daily picks · {when}", "url": f"{URL}/app/", "color": PURPLE,
             "description": "\n\n".join(lines) + f"\n\nFull board, player research and the graded record: {URL}/app/",
             "image": {"url": "attachment://story.png"},
             "footer": {"text": (f"Logged at the {at} ET price. " if at else "") + FOOT}}
    return embed, "story.png"


def recap_message(r: dict):
    if not r.get("day"):
        return None
    up = r["units"] >= 0
    rec = f'{r["w"]}-{r["l"]}' + (f'-{r["p"]}' if r.get("p") else "")
    dt = datetime.strptime(r["day"], "%Y-%m-%d").strftime("%a %b %-d")
    hit = round(r["w"] / (r["w"] + r["l"]) * 100) if r["w"] + r["l"] else 0
    embed = {"title": f'Last night: {rec} ({r["units"]:+.1f}u)', "url": f"{URL}/app/", "color": TEAL if up else PINK,
             "description": f'**{dt}** · hit rate {hit}% · {r["n"]} graded plays\n'
                            f'All-time **{r["tw"]}-{r["tl"]}** ({r["tu"]:+.1f}u)\n\n'
                            f'Every pick is logged before tip-off and graded on the box score: {URL}/app/',
             "image": {"url": "attachment://recap-story.png"},
             "footer": {"text": FOOT}}
    return embed, "recap-story.png"


def send(hook: str, embed: dict, image: Path | None, dry: bool) -> bool:
    payload = {"username": "Hoop Lens", "avatar_url": f"{URL}/icon-512.png", "embeds": [embed],
               "allowed_mentions": {"parse": []}}
    if image is not None and image.exists():
        payload["attachments"] = [{"id": 0, "filename": image.name}]
    else:
        embed.pop("image", None)
        image = None
    if dry:
        print("DRY RUN - would POST to the webhook:")
        print(json.dumps(payload, indent=1, ensure_ascii=False))
        print("with file:", image if image else "(none)")
        return True
    import requests
    for attempt in range(3):
        if image:
            with image.open("rb") as fh:
                r = requests.post(hook + "?wait=true", data={"payload_json": json.dumps(payload)},
                                  files={"files[0]": (image.name, fh, "image/png")}, timeout=30)
        else:
            r = requests.post(hook + "?wait=true", json=payload, timeout=30)
        if r.status_code == 429 and attempt < 2:  # rate limited: wait what Discord asks
            time.sleep(min(10.0, float(r.json().get("retry_after", 2)) + 0.5))
            continue
        if r.ok:
            print("Discord: posted", embed["title"])
            return True
        print(f"Discord: post failed ({r.status_code}) {r.text[:200]}")
        return False
    return False


def out_now() -> list:
    try:
        import injuries
        return injuries.out_and_flags()[0]
    except Exception as e:  # noqa: BLE001
        print("Discord: no injury report -", e)
        return []


def plan(now: datetime, log: dict, top: dict, recap: dict, out: list, only=None, force=False) -> list[dict]:
    """What to post now: [{cmd, key, embed, image, players}]. only/force: one kind, whatever the hour or the log says."""
    todo, today = [], now.strftime("%Y-%m-%d")
    if not force and (now.hour, now.minute) < post_from():
        return todo

    def add(cmd, key, msg, players=()):
        if msg and only in (None, cmd) and (force or key not in log.get(cmd, {}) or cmd == "scratch"):
            todo.append(dict(cmd=cmd, key=key, embed=msg[0], image=msg[1], players=list(players)))
    day = recap.get("day") or ""
    if day and (force or day >= (now - timedelta(days=3)).strftime("%Y-%m-%d")):
        add("recap", day, recap_message(recap))
    date = top.get("date") or ""
    plays = [p for p in top.get("plays") or [] if (p.get("edge") or 0) >= PLAY_EDGE][:3]
    posted = log.get("picks_players", {}).get(today, [])
    if date and (force or date == today) and date not in log.get("picks", {}) or (force and only == "picks"):
        gone = ruled_out([p["player"] for p in plays], out)
        plays = [p for p in plays if force or (ahead(p, now) and p["player"] not in gone)]
        add("picks", date, picks_message({**top, "plays": plays}), [p["player"] for p in plays])
    elif posted:
        tips = {p["player"]: p for p in top.get("plays") or []}
        new = [p for p in ruled_out(posted, out) if p not in log.get("scratch_players", {}).get(today, []) and (force or ahead(tips.get(p, {}), now))]
        add("scratch", today, scratch_message(top.get("slate") or "", new), new)
    return todo


def main():
    args = sys.argv[1:]
    opt = lambda k, d: args[args.index(k) + 1] if k in args and args.index(k) + 1 < len(args) else d  # noqa: E731
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--share", "--log"))]
    cmd = pos[0] if pos else "auto"
    if cmd not in ("auto", "picks", "recap", "scratch"):
        sys.exit(__doc__)
    share, logf = Path(opt("--share", "site/share")), Path(opt("--log", "output/discord_posted.json"))
    dry, force = "--dry-run" in args, "--force" in args
    hook = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not dry and not hook:
        print("Discord: no webhook set"); return
    if not dry and not HOOK_RE.match(hook):
        print("Discord: DISCORD_WEBHOOK doesn't look like a Discord webhook URL - not sending"); return
    now, log = now_et(), load(logf, {})
    todo = plan(now, log, load(share / "top3.json", {}), load(share / "recap.json", {}), out_now(), None if cmd == "auto" else cmd, force)
    if not todo:
        print("Discord: nothing to post now"); return
    for p in todo:
        if not send(hook, p["embed"], share / p["image"] if p["image"] else None, dry) or dry:
            continue
        log.setdefault(p["cmd"], {})[p["key"]] = now.isoformat(timespec="minutes")
        if p["players"]:   # who was posted, and who was already announced as out
            k = f"{p['cmd']}_players"
            log.setdefault(k, {})[p["key"]] = log.get(k, {}).get(p["key"], []) + p["players"]
        for k in log:  # keep the last 30 days
            log[k] = dict(sorted(log[k].items())[-30:])
        logf.parent.mkdir(parents=True, exist_ok=True)
        logf.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
