"""Post Hoop Lens to a Discord channel through a webhook (no bot server needed).

    python discord_post.py auto  [--share site/share] [--log output/discord_posted.json] [--dry-run]
    python discord_post.py picks [--force] [--dry-run]     # Tonight's Top 3 + story.png
    python discord_post.py recap [--force] [--dry-run]     # last night's W-L + recap-story.png

auto (Eastern time): picks between 6:00 pm and the 6:50 pm lock (the ~6:07 pm scratch-check run: picks are final),
the recap before noon (the ~8:37 am grading run). Each slate / recap is posted once: what was posted is kept in
output/discord_posted.json, which the workflow saves to the state branch with the pick history.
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
PLAY_EDGE = 0.03
FOOT = "Model estimates, not guarantees. Not financial advice. Age limits and legality vary by state. 1-800-GAMBLER"
HOOK_RE = re.compile(r"^https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+$")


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
                     f'{round(p["prob"] * 100)}% · edge +{round(p["edge"] * 100)}%')
    when = top.get("slate") or datetime.now(ET).strftime("%a %b %-d")
    embed = {"title": f"Tonight's Top {len(plays)} · {when}", "url": f"{URL}/app/", "color": PURPLE,
             "description": "\n\n".join(lines) + f"\n\nFull board, player research and the graded record: {URL}/app/",
             "image": {"url": "attachment://story.png"},
             "footer": {"text": "PrizePicks lines · picks lock 6:50 pm ET · " + FOOT}}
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


def main():
    args = sys.argv[1:]
    opt = lambda k, d: args[args.index(k) + 1] if k in args and args.index(k) + 1 < len(args) else d  # noqa: E731
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--share", "--log"))]
    cmd = pos[0] if pos else "auto"
    share, logf = Path(opt("--share", "site/share")), Path(opt("--log", "output/discord_posted.json"))
    dry, force = "--dry-run" in args, "--force" in args

    now = datetime.now(ET)
    today, hm = now.strftime("%Y-%m-%d"), (now.hour, now.minute)
    if cmd == "auto":
        cmd = "picks" if (18, 0) <= hm < (18, 50) else "recap" if now.hour < 12 else None
        if cmd is None:
            print("Discord: nothing to post at this hour (picks post ~6 pm ET, recap ~8:30 am ET)")
            return
    if cmd not in ("picks", "recap"):
        sys.exit(__doc__)

    hook = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not dry:
        if not hook:
            print("Discord: no webhook set")
            return
        if not HOOK_RE.match(hook):
            print("Discord: DISCORD_WEBHOOK doesn't look like a Discord webhook URL - not sending")
            return

    log = load(logf, {})
    if cmd == "picks":
        top = load(share / "top3.json", {})
        key = top.get("date") or ""
        if not force:
            if key != today:
                print(f"Discord: board is for {key or '?'}, not tonight - not posting picks"); return
            if hm >= (18, 50):
                print("Discord: picks are locked (6:50 pm ET) - not posting"); return
        msg = picks_message(top)
    else:
        r = load(share / "recap.json", {})
        key = r.get("day") or ""
        if not force and key and key < (now - timedelta(days=3)).strftime("%Y-%m-%d"):
            print(f"Discord: last graded night is {key} - too old to post"); return
        msg = recap_message(r)
    if not msg:
        print(f"Discord: no {cmd} to post"); return
    if key in log.get(cmd, {}) and not force:
        print(f"Discord: {cmd} for {key} already posted"); return

    embed, img = msg
    if send(hook, embed, share / img, dry) and not dry:
        log.setdefault(cmd, {})[key] = now.isoformat(timespec="minutes")
        for k in log:  # keep the last 30 days
            log[k] = dict(sorted(log[k].items())[-30:])
        logf.parent.mkdir(parents=True, exist_ok=True)
        logf.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
