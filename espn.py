"""Backup box-score source: ESPN's public NBA feed, which GitHub's servers can reach
(NBA.com blocks them). Fills in any finished games missing from data/ so the nightly
robot can grade picks and update form without the Chromebook.

ESPN players are matched to existing NBA player IDs by name (then last name within the
team), so every player's history stays one continuous record. When the Chromebook later
uploads the NBA.com version of the same game, that version wins (see dedupe()).
"""
from __future__ import annotations

import re
import unicodedata
import zlib

import pandas as pd
import requests

from config import DATA_DIR
from fetch import load, season_of

API = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HEAD = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
TEAM = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BK": "BKN"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z ]", "", s).split()


def _pair(v):
    a, b = (str(v).split("-") + ["0"])[:2]
    return int(a or 0), int(b or 0)


def parse(js):
    comp = js["header"]["competitions"][0]
    if not comp["status"]["type"].get("completed"):
        return [], []
    date = pd.Timestamp(comp["date"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    side = {c["homeAway"]: c for c in comp["competitors"]}
    code = {h: TEAM.get(side[h]["team"]["abbreviation"], side[h]["team"]["abbreviation"]) for h in ("home", "away")}
    score = {h: int(side[h].get("score") or 0) for h in ("home", "away")}
    gid = "E" + str(js["header"]["id"])
    prow, trow = [], []
    for block in js["boxscore"]["players"]:
        tri = TEAM.get(block["team"]["abbreviation"], block["team"]["abbreviation"])
        h = "home" if tri == code["home"] else "away"
        o = "away" if h == "home" else "home"
        matchup = f"{tri} vs. {code[o]}" if h == "home" else f"{tri} @ {code[o]}"
        wl = "W" if score[h] > score[o] else "L"
        st = block["statistics"][0]
        keys = st["keys"]
        tot = dict(PTS=0, FGM=0, FGA=0, FG3M=0, FG3A=0, FTM=0, FTA=0, OREB=0, DREB=0, REB=0, AST=0, STL=0, BLK=0, TOV=0, PF=0, MIN=0.0)
        for a in st["athletes"]:
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            v = dict(zip(keys, a["stats"]))
            mins = float(re.sub(r"[^0-9.]", "", str(v.get("minutes", "0"))) or 0)
            if mins <= 0:
                continue
            fgm, fga = _pair(v.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
            tpm, tpa = _pair(v.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
            ftm, fta = _pair(v.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
            num = lambda k: int(re.sub(r"[^0-9-]", "", str(v.get(k, "0"))) or 0)  # noqa: E731
            r = dict(PTS=num("points"), FGM=fgm, FGA=fga, FG3M=tpm, FG3A=tpa, FTM=ftm, FTA=fta,
                     OREB=num("offensiveRebounds"), DREB=num("defensiveRebounds"), REB=num("rebounds"),
                     AST=num("assists"), STL=num("steals"), BLK=num("blocks"), TOV=num("turnovers"), PF=num("fouls"))
            for k in tot:
                tot[k] += r.get(k, 0) if k != "MIN" else mins
            ath = a["athlete"]
            pos = (ath.get("position") or {}).get("abbreviation", "")
            prow.append(dict(SEASON_ID="2" + season_of(date)[:4], ESPN_ID=str(ath.get("id")), PLAYER_NAME=ath.get("displayName"),
                             TEAM_ID=None, TEAM_ABBREVIATION=tri, TEAM_NAME=tri, GAME_ID=gid, GAME_DATE=date, MATCHUP=matchup,
                             WL=wl, MIN=mins, POSITION=pos[-1:] if pos else "", JERSEY=ath.get("jersey", ""),
                             STARTER=(1 if a.get("starter") else 0) if "starter" in a else None,
                             PLUS_MINUS=num("plusMinus"), SOURCE="espn", **r))
        tm = tot.pop("MIN")
        trow.append(dict(SEASON_ID="2" + season_of(date)[:4], TEAM_ID=None, TEAM_ABBREVIATION=tri, TEAM_NAME=tri, GAME_ID=gid,
                         GAME_DATE=date, MATCHUP=matchup, WL=wl, MIN=max(240, int(round(tm / 5.0)) * 5), SOURCE="espn", **tot))
    return prow, trow


def map_players(new, old):
    """Give ESPN rows the NBA PLAYER_ID/TEAM_ID already used in the logs."""
    old = old.sort_values("GAME_DATE")
    last = old.drop_duplicates("PLAYER_ID", keep="last")
    by_full = {" ".join(norm(n)): pid for n, pid in zip(last["PLAYER_NAME"], last["PLAYER_ID"])}
    names = dict(zip(last["PLAYER_ID"], last["PLAYER_NAME"]))
    recent = old[pd.to_datetime(old["GAME_DATE"]) >= pd.to_datetime(old["GAME_DATE"]).max() - pd.Timedelta(days=60)]
    team_ids = old.dropna(subset=["TEAM_ID"]).drop_duplicates("TEAM_ABBREVIATION", keep="last").set_index("TEAM_ABBREVIATION")["TEAM_ID"]
    ids, nm, hit = [], [], 0
    for r in new.itertuples():
        t = norm(r.PLAYER_NAME)
        pid = by_full.get(" ".join(t))
        if pid is None and t:
            same = recent[recent["TEAM_ABBREVIATION"] == r.TEAM_ABBREVIATION].drop_duplicates("PLAYER_ID")
            cand = [p for p, n in zip(same["PLAYER_ID"], same["PLAYER_NAME"]) if norm(n) and norm(n)[-1] == t[-1]]
            if len(cand) == 1:
                pid = cand[0]
        if pid is None:
            ids.append(-(zlib.crc32(("espn" + str(r.ESPN_ID)).encode()) % 10**9))  # new player: stable id
            nm.append(r.PLAYER_NAME)
        else:
            ids.append(pid); nm.append(names.get(pid, r.PLAYER_NAME)); hit += 1
    new = new.assign(PLAYER_ID=ids, PLAYER_NAME=nm, TEAM_ID=new["TEAM_ABBREVIATION"].map(team_ids))
    return new, hit


def dedupe(df):
    """If NBA.com and ESPN both have a team's game on a date, keep the NBA.com one."""
    if "SOURCE" not in df:
        return df
    key = df["GAME_DATE"].astype(str) + "|" + df["TEAM_ABBREVIATION"].astype(str)
    nba = set(key[df["SOURCE"].fillna("nba") != "espn"])
    return df[(df["SOURCE"].fillna("nba") != "espn") | ~key.isin(nba)]


def update(max_days=21):
    pl, tl = load("player_logs"), load("team_logs")
    if pl is None:
        raise SystemExit("No base data yet.")
    have = set(pd.to_datetime(tl["GAME_DATE"]).dt.strftime("%Y-%m-%d") + "|" + tl["TEAM_ABBREVIATION"])
    last = pd.to_datetime(pl["GAME_DATE"]).max()
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    days = pd.date_range(max(last - pd.Timedelta(days=2), today - pd.Timedelta(days=max_days)), today)
    s = requests.Session()
    P, T = [], []
    for d in days:
        try:
            sb = s.get(f"{API}/scoreboard", params={"dates": d.strftime("%Y%m%d")}, headers=HEAD, timeout=20).json()
        except Exception as e:  # noqa: BLE001
            print("  ESPN scoreboard failed for", d.date(), e); continue
        for ev in sb.get("events", []):
            if not ev.get("status", {}).get("type", {}).get("completed"):
                continue
            teams = [TEAM.get(c["team"]["abbreviation"], c["team"]["abbreviation"]) for c in ev["competitions"][0]["competitors"]]
            if all(f"{d.strftime('%Y-%m-%d')}|{t}" in have for t in teams):
                continue
            try:
                p, t = parse(s.get(f"{API}/summary", params={"event": ev["id"]}, headers=HEAD, timeout=20).json())
                P += p; T += t
            except Exception as e:  # noqa: BLE001
                print("  ESPN game failed", ev.get("id"), e)
    if not P:
        print("ESPN: no new finished games."); return 0
    newp, hit = map_players(pd.DataFrame(P), pl)
    newt = pd.DataFrame(T)
    newt["TEAM_ID"] = newt["TEAM_ABBREVIATION"].map(pl.dropna(subset=["TEAM_ID"]).drop_duplicates("TEAM_ABBREVIATION", keep="last").set_index("TEAM_ABBREVIATION")["TEAM_ID"])
    pl = dedupe(pd.concat([pl, newp.drop(columns=["ESPN_ID"])], ignore_index=True))
    tl = dedupe(pd.concat([tl, newt], ignore_index=True))
    pl.to_csv(DATA_DIR / "player_logs.csv.gz", index=False)
    tl.to_csv(DATA_DIR / "team_logs.csv.gz", index=False)
    print(f"ESPN: added {newt['GAME_ID'].nunique()} games, {len(newp)} player rows "
          f"({hit} matched to existing players, {len(newp) - hit} new).")
    return len(newt)


if __name__ == "__main__":
    update()
