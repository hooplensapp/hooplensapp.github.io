"""Shot locations + who-assisted-whom from ESPN play-by-play (reachable from GitHub).

Writes data/shots.csv.gz, one row per field-goal attempt:
  date, eid, team, opp, player, x, y, made, val, ast
x runs 0-50 across the court, y is feet from the baseline (half court), ast = assister's name.
Free throws are skipped. Fills the whole season once (a capped number of games per run),
then just the new games each night.
"""
from __future__ import annotations

import re
import time

import pandas as pd

from config import DATA_DIR
from espn import API, HEAD, TEAM, Boards
from fetch import load

OUT = DATA_DIR / "shots.csv.gz"
COLS = ["date", "eid", "team", "opp", "player", "x", "y", "made", "val", "ast"]


def parse(js) -> list[dict]:
    comp = js["header"]["competitions"][0]
    if not comp["status"]["type"].get("completed"):
        return []
    date = pd.Timestamp(comp["date"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    tid = {c["team"]["id"]: TEAM.get(c["team"]["abbreviation"], c["team"]["abbreviation"]) for c in comp["competitors"]}
    names, team_of = {}, {}
    for block in js.get("boxscore", {}).get("players", []):
        tri = TEAM.get(block["team"]["abbreviation"], block["team"]["abbreviation"])
        for a in block["statistics"][0]["athletes"]:
            ath = a.get("athlete", {})
            names[str(ath.get("id"))] = ath.get("displayName")
            team_of[str(ath.get("id"))] = tri
    teams = list(tid.values())
    rows = []
    for p in js.get("plays", []):
        if not p.get("shootingPlay") or "free throw" in str(p.get("type", {}).get("text", "")).lower():
            continue
        c, parts = p.get("coordinate") or {}, p.get("participants") or []
        if not parts or c.get("x") is None or c.get("y") is None or not (0 <= c["x"] <= 50) or not (0 <= c["y"] <= 47):
            continue
        sid = str(parts[0]["athlete"]["id"])
        team = team_of.get(sid) or tid.get(str(p.get("team", {}).get("id")))
        if not team or sid not in names:
            continue
        made = bool(p.get("scoringPlay"))
        three = "three point" in p.get("text", "").lower()
        ast = names.get(str(parts[1]["athlete"]["id"])) if made and len(parts) > 1 and "assist" in p.get("text", "").lower() else ""
        rows.append(dict(date=date, eid=str(js["header"]["id"]), team=team, opp=[t for t in teams if t != team][0],
                         player=names[sid], x=int(c["x"]), y=int(c["y"]), made=int(made), val=3 if three else 2, ast=ast or ""))
    return rows


def update(max_games=200, web=None):
    old = pd.read_csv(OUT, dtype={"eid": str}) if OUT.exists() else pd.DataFrame(columns=COLS)
    done = set(old["eid"].astype(str))
    tl = load("team_logs")
    if tl is None:
        raise SystemExit("No base data yet.")
    d = pd.to_datetime(tl["GAME_DATE"])
    if "SEASON_ID" in tl:
        cur = tl["SEASON_ID"].astype(str) == tl["SEASON_ID"].astype(str).max()
    else:
        cur = d >= d.max() - pd.Timedelta(days=60)
    # only days with a game whose shots we don't have (asking for every day of the season took most of this step's time)
    got = set(old["date"].astype(str) + "|" + old["team"].astype(str))
    day = d[cur].dt.strftime("%Y-%m-%d")
    need = sorted(set(day[~(day + "|" + tl["TEAM_ABBREVIATION"][cur]).isin(got)]), reverse=True)
    boards, new, n = Boards(web), [], 0
    s = boards.web
    for day in need:  # newest first, so tonight's research is never the part that's missing
        if n >= max_games:
            break
        for ev in (boards.day(day) or {}).get("events", []):
            if str(ev["id"]) in done or not ev.get("status", {}).get("type", {}).get("completed"):
                continue
            try:
                new += parse(s.get(f"{API}/summary", params={"event": ev["id"]}, headers=HEAD, timeout=20).json())
                n += 1
                time.sleep(0.15)
            except Exception as e:  # noqa: BLE001
                print("  pbp failed", ev.get("id"), e)
            if n >= max_games:
                break
    if not new:
        print(f"Shots: up to date ({len(done)} games)."); return 0
    out = pd.concat([old, pd.DataFrame(new, columns=COLS)], ignore_index=True).drop_duplicates()
    out.to_csv(OUT, index=False)
    print(f"Shots: +{n} games ({len(new)} shots); {out['eid'].nunique()} games on file.")
    return n


if __name__ == "__main__":
    update()
