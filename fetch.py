"""Download NBA data from stats.nba.com / cdn.nba.com and cache it in ./data.

Everything the model needs is pulled here:
  * player + team game logs (box scores for every game)
  * player index (positions, height, experience)
  * monthly "as-of" snapshots of tracking data so features never leak the future:
      - rebounding tracking (rebound chances, contested %, avg rebound distance)
      - passing tracking (potential assists, passes, assist points created)
      - player shot-zone profile (restricted area / paint / mid / corner 3 / above-break 3)
      - team opponent shot-zone defense (FG% allowed by zone)
  * the full league schedule (for upcoming games, rest and travel)
"""
from __future__ import annotations

import datetime as dt
import time

import pandas as pd
import requests

from config import DATA_DIR

BASE = "https://stats.nba.com/stats/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
    "x-nba-stats-origin": "stats", "x-nba-stats-token": "true", "Connection": "keep-alive",
}
SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"

DASH = dict(College="", Conference="", Country="", DateFrom="", DateTo="", Division="",
            DraftPick="", DraftYear="", GameScope="", GameSegment="", Height="",
            LastNGames=0, LeagueID="00", Location="", Month=0, OpponentTeamID=0,
            Outcome="", PORound=0, PaceAdjust="N", PerMode="PerGame", Period=0,
            PlayerExperience="", PlayerPosition="", PlusMinus="N", Rank="N",
            SeasonSegment="", SeasonType="Regular Season", ShotClockRange="",
            StarterBench="", TeamID=0, TwoWay=0, VsConference="", VsDivision="", Weight="")

_session = requests.Session()


def season_of(date) -> str:
    d = pd.Timestamp(date)
    y = d.year if d.month >= 9 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def _get(endpoint: str, params: dict, retries: int = 5) -> dict:
    last = None
    for i in range(retries):
        try:
            r = _session.get(BASE + endpoint, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            time.sleep(0.7)  # be polite; stats.nba.com throttles bursts
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{endpoint} failed after {retries} tries: {last}")


def _frame(js: dict, idx: int = 0) -> pd.DataFrame:
    rs = js.get("resultSets", js.get("resultSet"))
    if isinstance(rs, dict):
        rs = [rs]
    r = rs[idx]
    headers = r["headers"]
    if headers and isinstance(headers[0], dict):  # multi-level header (shot locations)
        top, bottom = headers[0], headers[-1]["columnNames"]
        skip, span = top.get("columnsToSkip", 0), top.get("columnSpan", 1)
        headers = [c if i < skip else f"{top['columnNames'][(i - skip) // span]}|{c}"
                   for i, c in enumerate(bottom)]
    return pd.DataFrame(r["rowSet"], columns=headers)


# ---------------------------------------------------------------- game logs
def game_logs(season: str, who: str = "P", season_type: str = "Regular Season") -> pd.DataFrame:
    js = _get("leaguegamelog", dict(Counter=0, Direction="ASC", LeagueID="00",
                                    PlayerOrTeam=who, Season=season,
                                    SeasonType=season_type, Sorter="DATE"))
    df = _frame(js)
    df["SEASON_TYPE"] = season_type
    return df


def player_index(season: str) -> pd.DataFrame:
    js = _get("playerindex", dict(LeagueID="00", Season=season, Historical=1))
    df = _frame(js)
    keep = [c for c in ["PERSON_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME", "POSITION",
                        "HEIGHT", "WEIGHT", "FROM_YEAR", "DRAFT_NUMBER"] if c in df.columns]
    df = df[keep].rename(columns={"PERSON_ID": "PLAYER_ID"})
    df["SEASON"] = season
    return df


# ---------------------------------------------------------------- snapshots
def _month_starts(season: str, until: dt.date) -> list[dt.date]:
    y = int(season[:4])
    out, d = [], dt.date(y, 11, 1)
    end = min(until, dt.date(y + 1, 4, 20))
    while d <= end:
        out.append(d)
        d = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    out.append(end)  # end-of-season (or "today") snapshot
    return sorted(set(out))


def _snap(endpoint: str, season: str, date_to: dt.date, **extra) -> pd.DataFrame:
    p = dict(DASH, Season=season, DateTo=date_to.strftime("%m/%d/%Y"), **extra)
    df = _frame(_get(endpoint, p))
    df["SNAP_DATE"] = pd.Timestamp(date_to)
    return df


def snapshots(season: str, until: dt.date | None = None) -> dict[str, pd.DataFrame]:
    until = until or dt.date.today()
    out = {k: [] for k in ["reb", "pass", "pzone", "tzone"]}
    for d in _month_starts(season, until):
        print(f"  snapshot {season} as of {d}")
        try:
            out["reb"].append(_snap("leaguedashptstats", season, d,
                                    PlayerOrTeam="Player", PtMeasureType="Rebounding"))
            out["pass"].append(_snap("leaguedashptstats", season, d,
                                     PlayerOrTeam="Player", PtMeasureType="Passing"))
            out["pzone"].append(_snap("leaguedashplayershotlocations", season, d,
                                      DistanceRange="By Zone", MeasureType="Base"))
            out["tzone"].append(_snap("leaguedashteamshotlocations", season, d,
                                      DistanceRange="By Zone", MeasureType="Opponent"))
        except RuntimeError as e:
            print("   skipped:", e)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items() if v}


# ---------------------------------------------------------------- schedule
def schedule() -> pd.DataFrame:
    js = _session.get(SCHEDULE_URL, headers=HEADERS, timeout=60).json()
    rows = []
    for day in js["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            if not str(g.get("gameId", "")).startswith("002"):  # regular season only
                continue
            rows.append(dict(GAME_ID=g["gameId"],
                             GAME_DATE=pd.Timestamp(g["gameDateEst"][:10]),
                             HOME=g["homeTeam"]["teamTricode"],
                             AWAY=g["awayTeam"]["teamTricode"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CDN box scores
CDN_BOX = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{}.json"
STAT_MAP = {"points": "PTS", "reboundsTotal": "REB", "reboundsOffensive": "OREB",
            "reboundsDefensive": "DREB", "assists": "AST", "steals": "STL", "blocks": "BLK",
            "turnovers": "TOV", "fieldGoalsMade": "FGM", "fieldGoalsAttempted": "FGA",
            "threePointersMade": "FG3M", "threePointersAttempted": "FG3A",
            "freeThrowsMade": "FTM", "freeThrowsAttempted": "FTA", "foulsPersonal": "PF",
            "plusMinusPoints": "PLUS_MINUS"}


def _iso_min(v) -> float:
    """'PT34M12.00S' -> 34.2"""
    if v in (None, ""):
        return 0.0
    v = str(v)
    if v.startswith("PT"):
        m = v[2:].split("M")
        sec = float(m[1].rstrip("S") or 0) if len(m) > 1 else 0.0
        return float(m[0] or 0) + sec / 60
    if ":" in v:
        a, b = v.split(":")[:2]
        return float(a) + float(b) / 60
    return float(v)


def parse_boxscore(js: dict):
    g = js["game"]
    gid = str(g["gameId"]).zfill(10)
    date = str(g.get("gameEt") or g.get("gameTimeLocal") or g["gameTimeUTC"])[:10]
    season = season_of(date)
    sides = {"homeTeam": g["homeTeam"], "awayTeam": g["awayTeam"]}
    prow, trow = [], []
    for side, t in sides.items():
        o = sides["awayTeam" if side == "homeTeam" else "homeTeam"]
        home = side == "homeTeam"
        tri, otri = t["teamTricode"], o["teamTricode"]
        matchup = f"{tri} vs. {otri}" if home else f"{tri} @ {otri}"
        wl = "W" if t.get("score", 0) > o.get("score", 0) else "L"
        ts = t.get("statistics", {})
        trow.append(dict(SEASON_ID="2" + season[:4], TEAM_ID=t["teamId"], TEAM_ABBREVIATION=tri,
                         TEAM_NAME=t.get("teamName", tri), GAME_ID=gid, GAME_DATE=date,
                         MATCHUP=matchup, WL=wl, MIN=_iso_min(ts.get("minutes", "PT240M")) or 240,
                         **{v: ts.get(k, 0) for k, v in STAT_MAP.items()}))
        for pl in t.get("players", []):
            st_ = pl.get("statistics", {})
            m = _iso_min(st_.get("minutes"))
            if m <= 0:
                continue
            prow.append(dict(SEASON_ID="2" + season[:4], PLAYER_ID=pl["personId"],
                             PLAYER_NAME=pl.get("name") or f"{pl.get('firstName','')} {pl.get('familyName','')}".strip(),
                             TEAM_ID=t["teamId"], TEAM_ABBREVIATION=tri, TEAM_NAME=t.get("teamName", tri),
                             GAME_ID=gid, GAME_DATE=date, MATCHUP=matchup, WL=wl, MIN=round(m, 2),
                             POSITION=pl.get("position", ""), JERSEY=pl.get("jerseyNum", ""),
                             **{v: st_.get(k, 0) for k, v in STAT_MAP.items()}))
    return prow, trow


def _season_game_ids(season: str, sched: pd.DataFrame | None) -> list[str]:
    """Regular-season game ids: from the live schedule for the current season,
    otherwise the standard 002YY00001..00230 numbering."""
    yy = season[2:4]
    if sched is not None and len(sched):
        s = sched[(sched["GAME_ID"].astype(str).str.zfill(10).str[3:5] == yy)
                  & (pd.to_datetime(sched["GAME_DATE"]) < pd.Timestamp.today().normalize())]
        if len(s):
            return s["GAME_ID"].astype(str).str.zfill(10).tolist()
    return [f"002{yy}{i:05d}" for i in range(1, 1231)]


def cdn_logs(seasons: list[str], have: set[str], sched: pd.DataFrame | None, workers: int = 12):
    from concurrent.futures import ThreadPoolExecutor
    ids = [g for s in seasons for g in _season_game_ids(s, sched) if g not in have]
    print(f"Downloading {len(ids)} new box scores from cdn.nba.com ...")

    def one(gid):
        try:
            r = _session.get(CDN_BOX.format(gid), headers=HEADERS, timeout=30)
            if r.status_code != 200:
                return None
            js = r.json()
            if js["game"].get("gameStatus", 3) != 3:  # not final yet
                return None
            return parse_boxscore(js)
        except Exception:  # noqa: BLE001
            return None
    prow, trow, done = [], [], 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, ids):
            done += 1
            if res:
                prow += res[0]; trow += res[1]
            if done % 250 == 0:
                print(f"  {done}/{len(ids)}")
    return pd.DataFrame(prow), pd.DataFrame(trow)


def infer_positions(pl: pd.DataFrame) -> pd.DataFrame:
    """Position from box scores (starters are labelled); bench players by stat profile."""
    lab = pl[pl.get("POSITION", pd.Series("", index=pl.index)).fillna("").astype(str).str.len() > 0]
    known = lab.groupby("PLAYER_ID")["POSITION"].agg(lambda x: x.astype(str).str[0].mode().iat[0]) if len(lab) else pd.Series(dtype=str)
    tot = pl.groupby("PLAYER_ID")[["MIN", "REB", "AST", "BLK"]].sum()
    per = tot[["REB", "AST", "BLK"]].div(tot["MIN"].clip(lower=1), axis=0) * 36
    guess = pd.Series("F", index=per.index)
    guess[per["AST"] >= 5] = "G"
    guess[(per["REB"] >= 9.5) | (per["BLK"] >= 1.6)] = "C"
    pos = guess.copy()
    pos.update(known[known.isin(["G", "F", "C"])])
    return pd.DataFrame({"PLAYER_ID": pos.index, "POSITION": pos.values})


# ---------------------------------------------------------------- driver
def _save(df: pd.DataFrame, name: str) -> None:
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(DATA_DIR / f"{name}.csv.gz", index=False)


def stats_site_ok() -> bool:
    try:
        r = _session.get(BASE + "leaguegamelog", headers=HEADERS, timeout=12,
                         params=dict(Counter=0, Direction="ASC", LeagueID="00", PlayerOrTeam="T",
                                     Season=season_of(pd.Timestamp.today()),
                                     SeasonType="Regular Season", Sorter="DATE"))
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def update(seasons: list[str], with_snapshots: bool = True) -> None:
    """Incremental update. Box scores come from cdn.nba.com (fast, works from cloud
    servers like Google Colab). Tracking / shot-zone snapshots come from stats.nba.com
    when it answers; if it blocks us they're skipped and the model runs without them."""
    try:
        sched = schedule(); _save(sched, "schedule")
    except Exception as e:  # noqa: BLE001
        print("Schedule download failed:", e); sched = load("schedule")
    old_p, old_t = load("player_logs"), load("team_logs")
    have = set(old_t["GAME_ID"].astype(str).str.zfill(10)) if old_t is not None else set()
    p, t = cdn_logs(seasons, have, sched)
    if old_p is not None:
        p = pd.concat([old_p, p], ignore_index=True)
        t = pd.concat([old_t, t], ignore_index=True)
    if p.empty:
        raise SystemExit("Could not download any box scores - check the internet connection.")
    for d in (p, t):
        d["GAME_ID"] = d["GAME_ID"].astype(str).str.zfill(10)
    p = p.drop_duplicates(["GAME_ID", "PLAYER_ID"])
    t = t.drop_duplicates(["GAME_ID", "TEAM_ID"])
    _save(p, "player_logs"); _save(t, "team_logs")
    _save(infer_positions(p), "player_index")
    print(f"Box scores: {t['GAME_ID'].nunique():,} games, {len(p):,} player rows "
          f"(latest {p['GAME_DATE'].max()})")
    try:
        import injuries
        injuries.update()
    except Exception as e:  # noqa: BLE001
        print("Injury report skipped:", e)
    if with_snapshots:
        if not stats_site_ok():
            print("stats.nba.com is blocking this server - skipping tracking/shot-zone data "
                  "(the model still works; those ~25 features are just left blank).")
            return
        cur = season_of(pd.Timestamp.today())
        snaps: dict[str, list] = {}
        for s in seasons:
            exists = load("snap_reb")
            if s != cur and exists is not None and (pd.to_datetime(exists["SNAP_DATE"]).map(season_of) == s).any():
                continue  # past seasons only need fetching once
            for k, v in snapshots(s).items():
                snaps.setdefault(k, []).append(v)
        for k, v in snaps.items():
            new = pd.concat(v, ignore_index=True)
            old = load(f"snap_{k}")
            if old is not None:
                old["SNAP_DATE"] = pd.to_datetime(old["SNAP_DATE"])
                old = old[~old["SNAP_DATE"].isin(new["SNAP_DATE"])]
                new = pd.concat([old, new], ignore_index=True)
            _save(new, f"snap_{k}")
    print("Done. Data saved to", DATA_DIR)


def load(name: str) -> pd.DataFrame | None:
    p = DATA_DIR / f"{name}.csv.gz"
    if not p.exists():
        return None
    # ids and sources mix numbers and text ("22400001", "E401910169"): read them as text, all in one pass
    cols = pd.read_csv(p, nrows=0).columns
    df = pd.read_csv(p, low_memory=False, dtype={c: str for c in ("GAME_ID", "SOURCE") if c in cols})
    if "GAME_ID" in df:
        df["GAME_ID"] = df["GAME_ID"].str.zfill(10)
    return df
