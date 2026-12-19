"""Feature engineering. Every feature is computed "as of" tip-off: only games
before the row's date feed it, so the backtest can't cheat.

Factor groups
  form        rolling / exponentially weighted averages, per-minute rates, volatility, minutes trend
  role        usage, share of team shots, games played, days since last game (injury return)
  splits      home/away split, history vs this opponent
  schedule    rest days, back-to-back, 3-in-4, 4-in-6, rest advantage vs opponent
  travel      miles travelled since last game, time-zone shift, altitude (DEN/UTA), road-trip length
  matchup     opponent defensive rating, pace, stats allowed per 100, defense vs position (DvP)
  game script estimated team total, spread, blowout risk (overridable with real Vegas lines)
  lineup      minutes / usage missing from player's team and from opponent (injuries, rest)
  on/off      how the player's minutes / per-36 output moved when tonight's missing teammates sat before
  minutes     starter history, minutes as starter vs bench, games since returning from an absence,
              the coach's rotation depth and starters' minutes
  tracking    rebound chances, contested reb %, potential assists (as-of monthly snapshots)
  shot zones  player's zone profile x opponent FG% allowed by zone
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from config import (ABSENCE_WINDOW_DAYS, ARENAS, BOX, CORE_MIN, FRESH_GAMES, HOME_COURT_PTS, SCORING)

ABSENCE_COLS = ["MISS_MIN", "MISS_USG", "MISS_CORE_N", "MISS_TOP_USG",
                "MISS_MIN_FRESH", "MISS_USG_FRESH", "MISS_CORE_N_FRESH", "MISS_MIN_STALE", "MISS_USG_STALE"]
from fetch import season_of

ROLL_STATS = ["MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV",
              "FGA", "FG3A", "FTA", "OREB", "DREB", "FPTS", "USG_POSS"]
RATE_STATS = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "FGA", "FTA", "OREB", "DREB"]
ZONES = {"RA": "Restricted Area", "PAINT": "In The Paint (Non-RA)", "MID": "Mid-Range",
         "C3": "Corner 3", "AB3": "Above the Break 3"}


# ------------------------------------------------------------------ helpers
def _key(df, cols):
    return df[cols].astype(str).agg("|".join, axis=1) if len(cols) > 1 else df[cols[0]]


def _shift(s, key):
    return s.groupby(key, sort=False).shift(1)


def _roll(s, key, w, fn="mean"):
    sh = _shift(s, key)
    r = getattr(sh.groupby(key, sort=False).rolling(w, min_periods=1), fn)()
    return r.reset_index(level=0, drop=True).sort_index()


def _ewm(s, key, span):
    sh = _shift(s, key)
    r = sh.groupby(key, sort=False).ewm(span=span, ignore_na=True).mean()
    return r.reset_index(level=0, drop=True).sort_index()


def _haversine(a, b):
    lat1, lon1 = np.radians(a[:, 0]), np.radians(a[:, 1])
    lat2, lon2 = np.radians(b[:, 0]), np.radians(b[:, 1])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def add_composites(df: pd.DataFrame, scoring: str) -> pd.DataFrame:
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    df["PR"] = df["PTS"] + df["REB"]
    df["PA"] = df["PTS"] + df["AST"]
    df["RA"] = df["REB"] + df["AST"]
    df["STOCKS"] = df["STL"] + df["BLK"]
    df["FPTS"] = sum(w * df[c] for c, w in SCORING[scoring].items())
    df["USG_POSS"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]
    return df


# ------------------------------------------------------------------ cleaning
def prep_player_logs(pl: pd.DataFrame, index: pd.DataFrame | None) -> pd.DataFrame:
    df = pl.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["TEAM"] = df["TEAM_ABBREVIATION"]
    df["HOME"] = df["MATCHUP"].str.contains("vs").astype(int)
    df["OPP"] = df["MATCHUP"].str.split().str[-1]
    if df["MIN"].dtype == object:
        mm = df["MIN"].astype(str).str.split(":", expand=True)
        df["MIN"] = pd.to_numeric(mm[0], errors="coerce") + pd.to_numeric(mm.get(1), errors="coerce").fillna(0) / 60
    for c in BOX:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["SEASON"] = df["GAME_DATE"].map(season_of)
    df["POS"] = "F"
    if index is not None and len(index):
        pos = (index.dropna(subset=["POSITION"]).drop_duplicates("PLAYER_ID", keep="last")
               .set_index("PLAYER_ID")["POSITION"].astype(str).str[0])
        df["POS"] = df["PLAYER_ID"].map(pos).fillna("F")
    df["POS"] = df["POS"].where(df["POS"].isin(["G", "F", "C"]), "F")
    return df


def team_games(tl: pd.DataFrame, schedule: pd.DataFrame | None = None,
               future: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per team per game (played + upcoming), with opponent box merged in."""
    t = tl.copy()
    t["GAME_DATE"] = pd.to_datetime(t["GAME_DATE"])
    t["GAME_ID"] = t["GAME_ID"].astype(str).str.zfill(10)
    t["TEAM"] = t["TEAM_ABBREVIATION"]
    t["HOME"] = t["MATCHUP"].str.contains("vs").astype(int)
    t["OPP"] = t["MATCHUP"].str.split().str[-1]
    cols = ["PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB",
            "REB", "AST", "STL", "BLK", "TOV", "MIN"]
    for c in cols:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["POSS"] = t["FGA"] + 0.44 * t["FTA"] - t["OREB"] + t["TOV"]
    base = t[["TEAM", "GAME_ID", "GAME_DATE", "HOME", "OPP", "POSS"] + cols]
    opp = base[["TEAM", "GAME_ID", "POSS"] + cols].rename(
        columns={c: f"O_{c}" for c in ["POSS"] + cols}).rename(columns={"TEAM": "OPP"})
    g = base.merge(opp, on=["OPP", "GAME_ID"], how="left")
    if future is not None and len(future):
        g = pd.concat([g, future], ignore_index=True)
    g = g.drop_duplicates(["TEAM", "GAME_ID"], keep="first")
    return g.sort_values(["GAME_DATE", "GAME_ID", "TEAM"]).reset_index(drop=True)


# ------------------------------------------------------------------ team-level features
def schedule_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)
    g["VENUE"] = np.where(g["HOME"] == 1, g["TEAM"], g["OPP"])
    key = g["TEAM"]
    prev_date = g.groupby("TEAM")["GAME_DATE"].shift(1)
    g["REST_DAYS"] = ((g["GAME_DATE"] - prev_date).dt.days - 1).clip(0, 7).fillna(7)
    g["B2B"] = (g["REST_DAYS"] == 0).astype(int)

    def window_count(days):
        out = np.zeros(len(g))
        for _, idx in g.groupby("TEAM").groups.items():
            d = g.loc[idx, "GAME_DATE"].values.astype("datetime64[D]").astype(int)
            lo = np.searchsorted(d, d - days + 1, side="left")
            out[np.asarray(idx)] = np.arange(len(d)) - lo + 1
        return out
    g["GAMES_LAST4"] = window_count(4)
    g["GAMES_LAST6"] = window_count(6)
    g["THREE_IN_FOUR"] = (g["GAMES_LAST4"] >= 3).astype(int)
    g["FOUR_IN_SIX"] = (g["GAMES_LAST6"] >= 4).astype(int)

    loc = {k: v for k, v in ARENAS.items()}
    def arr(col, i):
        return np.array([loc.get(v, (np.nan,) * 4)[i] for v in col])
    prev_venue = g.groupby("TEAM")["VENUE"].shift(1).fillna(g["TEAM"])
    a = np.c_[arr(prev_venue, 0), arr(prev_venue, 1)]
    b = np.c_[arr(g["VENUE"], 0), arr(g["VENUE"], 1)]
    g["TRAVEL_MILES"] = np.where(g["REST_DAYS"] >= 7, 0, _haversine(a, b))
    g["TZ_SHIFT"] = arr(g["VENUE"], 3) - arr(prev_venue, 3)
    g["TZ_SHIFT_EAST"] = g["TZ_SHIFT"].clip(lower=0)  # eastward travel is the harder direction
    g["VENUE_ALT_FT"] = arr(g["VENUE"], 2)
    g["HIGH_ALT_ROAD"] = ((g["VENUE_ALT_FT"] > 4000) & (g["HOME"] == 0)).astype(int)
    away = (g["HOME"] == 0).astype(int)
    run = away.groupby((away != away.groupby(key).shift()).cumsum()).cumsum()
    g["ROAD_TRIP_GAME"] = np.where(away == 1, run, 0)
    g["HOME_STAND_GAME"] = np.where(away == 0, (1 - away).groupby((away != away.groupby(key).shift()).cumsum()).cumsum(), 0)
    g["GAME_NUM"] = g.groupby(["TEAM", g["GAME_DATE"].map(season_of)]).cumcount() + 1
    return g


def rating_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)
    poss = (g["POSS"] + g["O_POSS"]) / 2
    minutes = g["MIN"].where(g["MIN"] > 0, 240)
    raw = pd.DataFrame({
        "ORTG": 100 * g["PTS"] / poss, "DRTG": 100 * g["O_PTS"] / poss,
        "PACE": poss * 48 / (minutes / 5),
        "ALLOW_REB100": 100 * g["O_REB"] / poss, "ALLOW_AST100": 100 * g["O_AST"] / poss,
        "ALLOW_3PM100": 100 * g["O_FG3M"] / poss, "ALLOW_3PA100": 100 * g["O_FG3A"] / poss,
        "ALLOW_TOV100": 100 * g["O_TOV"] / poss, "ALLOW_FTA100": 100 * g["O_FTA"] / poss,
        "ALLOW_FG_PCT": g["O_FGM"] / g["O_FGA"],
        "FORCE_MISS100": 100 * (g["O_FGA"] - g["O_FGM"]) / poss,  # rebound opportunities created
        "OWN_MISS100": 100 * (g["FGA"] - g["FGM"]) / poss,
        "OREB_PCT": g["OREB"] / (g["OREB"] + g["O_DREB"]),
        "DREB_PCT": g["DREB"] / (g["DREB"] + g["O_OREB"]),
        "STL100": 100 * g["STL"] / poss, "BLK100": 100 * g["BLK"] / poss,
        "FG2A100": 100 * (g["FGA"] - g["FG3A"]) / poss,   # 2-pt attempts: where blocks come from
        "TOV100": 100 * g["TOV"] / poss,                  # giveaways: where steals come from
        "RIM_ALLOWED100": 100 * (g["O_FGA"] - g["O_FG3A"]) / poss,
        "AST_RATE": g["AST"] / g["FGM"],
        "MARGIN": g["PTS"] - g["O_PTS"],
    })
    key = g["TEAM"]
    for c in raw:
        g[f"T_{c}"] = _ewm(raw[c], key, 20)
    g["T_NETRTG"] = g["T_ORTG"] - g["T_DRTG"]
    g["T_PACE_L5"] = _roll(raw["PACE"], key, 5)
    return g


def lineup_absence(players: pd.DataFrame, walk: dict | None = None) -> pd.DataFrame:
    """Minutes / usage missing from each team in each game vs. its recent rotation.
    Works for training (who actually played) and for projections (OUT list removed).

    Each missing core player is also tagged by how many team games in a row he has now missed
    (tonight included). FRESH = missed <= FRESH_GAMES: his minutes/usage are newly open and not yet
    in teammates' recent averages. STALE = longer: the rolling/EWM form features already reflect it.

    If `walk` is a dict it is filled with (GAME_ID, TEAM) -> (missing [(pid, fresh)], core players present),
    so the on/off features use exactly the same definition of "missing"."""
    p = players.sort_values(["GAME_DATE", "GAME_ID"])
    state: dict[str, dict] = {}
    gnum: dict[str, int] = {}
    owner: dict = {}
    rows = []
    for (date, gid, team), gdf in p.groupby(["GAME_DATE", "GAME_ID", "TEAM"], sort=False):
        st = state.setdefault(team, {})
        k = gnum[team] = gnum.get(team, 0) + 1          # this team's game number
        present = set(gdf["PLAYER_ID"])
        mm = mu = n = 0.0
        star = 0.0
        fm = fu = fn = sm = su = 0.0
        miss, here = [], []
        for pid, (ld, m, u, lk) in st.items():
            if (date - ld).days > ABSENCE_WINDOW_DAYS or m < CORE_MIN:
                continue
            if pid in present:
                here.append(pid)
                continue
            mm += m; mu += u; n += 1; star = max(star, u)
            if k - lk <= FRESH_GAMES:                    # games missed in a row, tonight included
                fm += m; fu += u; fn += 1
            else:
                sm += m; su += u
            miss.append((pid, k - lk <= FRESH_GAMES))
        rows.append((gid, team, mm, mu, n, star, fm, fu, fn, sm, su))
        if walk is not None:
            walk[(gid, team)] = (miss, here)
        for r in gdf.itertuples(index=False):
            if pd.notna(r.MIN) and r.MIN > 0:
                old = owner.get(r.PLAYER_ID)
                if old and old != team:
                    state.get(old, {}).pop(r.PLAYER_ID, None)
                owner[r.PLAYER_ID] = team
                pm, pu = st.get(r.PLAYER_ID, (None, r.MIN, r.USG_POSS, None))[1:3]
                a = 0.25
                st[r.PLAYER_ID] = (date, (1 - a) * pm + a * r.MIN, (1 - a) * pu + a * r.USG_POSS, k)
    return pd.DataFrame(rows, columns=["GAME_ID", "TEAM"] + ABSENCE_COLS)


def dvp_features(players: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Defense vs position: what each defense allows to G / F / C, relative to league."""
    played = players[players["MIN"] > 0]
    stats = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "FPTS"]
    agg = played.groupby(["OPP", "GAME_ID", "POS"])[stats].sum().unstack("POS")
    agg.columns = [f"ALLOW_{p}_{s}" for s, p in agg.columns]
    agg = agg.reset_index().rename(columns={"OPP": "TEAM"})
    d = g[["TEAM", "GAME_ID", "GAME_DATE"]].merge(agg, on=["TEAM", "GAME_ID"], how="left")
    d = d.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)
    cols = [c for c in d.columns if c.startswith("ALLOW_")]
    out = d[["TEAM", "GAME_ID"]].copy()
    for c in cols:
        sm = _ewm(d[c], d["TEAM"], 25)
        league = d.groupby("GAME_DATE")[c].transform("mean")
        league = league.groupby(d["GAME_DATE"]).first().sort_index().shift(1).ewm(span=200, ignore_na=True).mean()
        out[c.replace("ALLOW_", "DVP_")] = sm / d["GAME_DATE"].map(league)
    return out


ONOFF_STATS = ["MIN", "PTS", "AST", "USG_POSS"]
ONOFF_K = 5.0     # shrinkage: a teammate-out split counts half after this many games (x30 min) without him


def onoff_features(players: pd.DataFrame, walk: dict) -> pd.DataFrame:
    """With/without: how a player's per-minute production changed in prior games (this season + last)
    when a core teammate sat vs played, summed over the core teammates missing tonight and shrunk
    toward 0 when the without-sample is small. Uses `walk` from lineup_absence (same 'missing')."""
    p = players[["PLAYER_ID", "GAME_ID", "TEAM", "SEASON", "MIN"] + ONOFF_STATS[1:]].copy()
    p["_Y"] = p["SEASON"].astype(str).str[:4].astype(int)
    groups = p.groupby(["GAME_ID", "TEAM"], sort=False).indices
    acc: dict = {}                     # (player, teammate, season year) -> [on n + sums..., off n + sums...]
    ns = len(ONOFF_STATS) + 1
    vals = p[ONOFF_STATS].to_numpy(float)
    pid_arr, yr_arr = p["PLAYER_ID"].to_numpy(), p["_Y"].to_numpy()
    names = ["ONOFF_MIN_D", "ONOFF_PTS36_D", "ONOFF_AST36_D", "ONOFF_USG36_D", "ONOFF_N_OFF"]
    res = np.full((len(p), len(names)), np.nan)
    for key, (miss, here) in walk.items():
        idx = groups.get(key)
        if idx is None:
            continue
        core = [(t, False) for t, _ in miss] + [(t, True) for t in here]
        for i in idx:
            pid, yr = pid_arr[i], yr_arr[i]
            if miss:
                f = np.zeros(len(names)); any_ = False
                for t, _ in miss:
                    if t == pid:
                        continue
                    a = acc.get((pid, t, yr)); b = acc.get((pid, t, yr - 1))
                    tot = a if b is None else (b if a is None else a + b)
                    if tot is None:
                        continue
                    on, off = tot[:ns], tot[ns:]
                    if on[0] < 3 or off[0] < 1 or on[1] <= 0 or off[1] <= 0:
                        continue
                    w = off[0] / (off[0] + ONOFF_K)
                    dmin = w * (off[1] / off[0] - on[1] / on[0])
                    wm = off[1] / (off[1] + ONOFF_K * 30)         # per-minute rates: shrink by minutes
                    d36 = wm * 36 * (off[2:] / off[1] - on[2:] / on[1])   # PTS AST USG
                    f[0] += dmin; f[1:4] += d36; f[4] += off[0]; any_ = True
                res[i] = f if any_ else np.zeros(len(names))
            else:
                res[i] = 0.0
            if not np.isfinite(vals[i, 0]) or vals[i, 0] <= 0:
                continue                   # tonight's (future) row or DNP: nothing to learn from
            row = np.r_[1.0, vals[i]]
            for t, present in core:
                if t == pid:
                    continue
                k = (pid, t, yr)
                arr = acc.get(k)
                if arr is None:
                    arr = acc[k] = np.zeros(2 * ns)
                if present:
                    arr[:ns] += row
                else:
                    arr[ns:] += row
    out = pd.DataFrame(res, columns=names)
    out["PLAYER_ID"], out["GAME_ID"] = p["PLAYER_ID"].values, p["GAME_ID"].values
    return out


# ------------------------------------------------------------------ snapshots (tracking / zones)
def _asof(df, snap, by, cols, prefix):
    if snap is None or not len(snap):
        return df
    s = snap.copy()
    s["SNAP_DATE"] = pd.to_datetime(s["SNAP_DATE"])
    keep = [c for c in cols if c in s.columns]
    if not keep:
        return df
    s = s[[by[1], "SNAP_DATE"] + keep].rename(columns={c: prefix + c for c in keep})
    s = s.rename(columns={by[1]: by[0]}).sort_values("SNAP_DATE")
    s[by[0]] = s[by[0]].astype(df[by[0]].dtype)
    left = df.reset_index().sort_values("GAME_DATE")
    left["_D"] = left["GAME_DATE"] - pd.Timedelta(days=1)
    m = pd.merge_asof(left, s, left_on="_D", right_on="SNAP_DATE", by=by[0], direction="backward",
                      tolerance=pd.Timedelta(days=400))
    return m.drop(columns=["_D", "SNAP_DATE"]).set_index("index").sort_index()


def tracking_features(df, snaps):
    df = _asof(df, snaps.get("reb"), ("PLAYER_ID", "PLAYER_ID"),
               ["REB_CHANCES", "REB_CHANCE_PCT", "REB_CONTEST_PCT", "AVG_REB_DIST",
                "OREB_CHANCES", "DREB_CHANCES"], "TRK_")
    df = _asof(df, snaps.get("pass"), ("PLAYER_ID", "PLAYER_ID"),
               ["POTENTIAL_AST", "PASSES_MADE", "AST_POINTS_CREATED", "SECONDARY_AST"], "TRK_")
    pz, tz = snaps.get("pzone"), snaps.get("tzone")
    if pz is not None and tz is not None:
        pz, tz = pz.copy(), tz.copy()
        def zcol(frame, zone, stat):
            if zone == "Corner 3":
                if f"Corner 3|{stat}" in frame:
                    return pd.to_numeric(frame[f"Corner 3|{stat}"], errors="coerce")
                cs = [c for c in frame.columns if c.endswith(f"|{stat}") and c.split("|")[0] in ("Left Corner 3", "Right Corner 3")]
                return frame[cs].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1) if cs else np.nan
            c = f"{zone}|{stat}"
            return pd.to_numeric(frame[c], errors="coerce") if c in frame else np.nan
        tot = sum(zcol(pz, z, "FGA") for z in ZONES.values())
        for k, z in ZONES.items():
            pz[f"ZSHARE_{k}"] = zcol(pz, z, "FGA") / tot
            fgm, fga = zcol(tz, z, "OPP_FGM"), zcol(tz, z, "OPP_FGA")
            tz[f"ZALLOW_{k}"] = fgm / fga
        df = _asof(df, pz, ("PLAYER_ID", "PLAYER_ID"), [f"ZSHARE_{k}" for k in ZONES], "")
        codes = {}
        if "TEAM_ID" in df:
            known = df.loc[df["TEAM_ID"].notna(), ["TEAM_ID", "TEAM"]].drop_duplicates("TEAM_ID", keep="last")
            codes = {int(t): c for t, c in zip(known["TEAM_ID"], known["TEAM"])}
        if "TEAM_ABBREVIATION" in tz:
            tz["TEAM"] = tz["TEAM_ABBREVIATION"]
        elif "TEAM_ID" in tz and codes:
            tz["TEAM"] = pd.to_numeric(tz["TEAM_ID"], errors="coerce").map(lambda t: codes.get(int(t)) if pd.notna(t) else None)
        else:
            tz["TEAM"] = np.nan
        tz = tz.dropna(subset=["TEAM"])
        tz2 = tz.rename(columns={"TEAM": "OPP"})
        df = _asof(df, tz2, ("OPP", "OPP"), [f"ZALLOW_{k}" for k in ZONES], "OPP_")
        league = {k: tz[f"ZALLOW_{k}"].mean() for k in ZONES}
        if all(f"ZSHARE_{k}" in df for k in ZONES) and all(f"OPP_ZALLOW_{k}" in df for k in ZONES):
            df["ZONE_MATCHUP_FG"] = sum(df[f"ZSHARE_{k}"] * df[f"OPP_ZALLOW_{k}"] for k in ZONES)
            df["ZONE_MATCHUP_EDGE"] = sum(df[f"ZSHARE_{k}"] * (df[f"OPP_ZALLOW_{k}"] - league[k]) for k in ZONES)
    return df


# ------------------------------------------------------------------ player features
def player_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    key = df["PLAYER_ID"]
    new = {}
    for s in ROLL_STATS:
        new[f"{s}_L3"] = _roll(df[s], key, 3)
        new[f"{s}_L10"] = _roll(df[s], key, 10)
        new[f"{s}_EWM8"] = _ewm(df[s], key, 8)
        new[f"{s}_EWM30"] = _ewm(df[s], key, 30)
    for s in ["PTS", "REB", "AST", "FG3M", "MIN", "FPTS"]:
        new[f"{s}_STD10"] = _roll(df[s], key, 10, "std")
    skey = _key(df, ["PLAYER_ID", "SEASON"])
    for s in ["MIN", "PTS", "REB", "AST", "FG3M", "FPTS"]:
        sh = _shift(df[s], skey)
        new[f"{s}_SEASON"] = sh.groupby(skey, sort=False).expanding().mean().reset_index(level=0, drop=True).sort_index()
    mins = df["MIN"].where(df["MIN"] > 0)
    for s in RATE_STATS:
        new[f"{s}_PER36"] = 36 * _ewm(df[s] / mins, key, 15)
    new["USG_PER36"] = 36 * _ewm(df["USG_POSS"] / mins, key, 15)
    for s_ in ("BLK", "STL", "FG3M"):   # streaky, low-count stats: also a long memory
        new[f"{s_}_PER36_LONG"] = 36 * _ewm(df[s_] / mins, key, 60)
    new["FG3_PCT_EWM"] = _ewm(df["FG3M"], key, 40) / _ewm(df["FG3A"], key, 40)
    new["FT_RATE_EWM"] = _ewm(df["FTA"], key, 20) / _ewm(df["FGA"], key, 20)
    new["TS_PCT_EWM"] = _ewm(df["PTS"], key, 30) / (2 * _ewm(df["FGA"] + 0.44 * df["FTA"], key, 30))
    new["MIN_TREND"] = new["MIN_L3"] - new["MIN_L10"]
    new["MIN_LAST"] = _shift(df["MIN"], key)
    new["GP_SEASON"] = df.groupby(skey, sort=False).cumcount()
    last = _shift(df["GAME_DATE"], key)
    new["DAYS_SINCE_PLAYED"] = (df["GAME_DATE"] - last).dt.days.clip(upper=30)
    new["RETURNING"] = (new["DAYS_SINCE_PLAYED"] >= 8).astype(int)
    # Home/away splits and history vs this opponent
    hkey = _key(df, ["PLAYER_ID", "HOME"])
    okey = _key(df, ["PLAYER_ID", "OPP"])
    for s in ["PTS", "REB", "AST", "FG3M", "FPTS", "MIN"]:
        new[f"{s}_LOC_SPLIT"] = _ewm(df[s], hkey, 25) - new[f"{s}_EWM30"]
        new[f"{s}_VS_OPP"] = _ewm(df[s], okey, 4) - new[f"{s}_EWM30"]
    new["N_VS_OPP"] = df.groupby(okey, sort=False).cumcount()
    out = pd.concat([df, pd.DataFrame(new)], axis=1)
    # share of team volume (role)
    tfga = out.groupby(["GAME_ID", "TEAM"])["FGA"].transform("sum")
    share = (out["FGA"] / tfga).where(out["MIN"] > 0)
    out["FGA_SHARE_EWM"] = _ewm(share, key, 15)
    return out


START_POS = {"PG", "SG", "SF", "PF", "C", "G", "F"}
RETURN_MISSED = 3     # a player back from missing >= this many team games in a row is 'returning'


def started_flag(df: pd.DataFrame) -> pd.Series:
    """1 = started, 0 = came off the bench, NaN = unknown (tonight / an ESPN row without the flag).
    NBA.com box scores only fill POSITION for the five starters; ESPN rows carry STARTER instead."""
    pos = df.get("POSITION", pd.Series(np.nan, index=df.index)).astype("string").str.strip()
    nba = pos.isin(START_POS).astype(float)
    espn = df.get("SOURCE", pd.Series(np.nan, index=df.index)).astype("string").eq("espn").fillna(False)
    flag = nba.where(~espn, np.nan)
    if "STARTER" in df:
        flag = pd.to_numeric(df["STARTER"], errors="coerce").combine_first(flag)
    played = pd.to_numeric(df["MIN"], errors="coerce") > 0
    return flag.where(played, np.nan)


def minutes_features(df: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Rotation / role features aimed at the minutes projection. All use prior games only, so tonight's
    rows (MIN unknown) get exactly what a finished game's row had at tip-off.

      START_*          starter history (last known, rate over 5 / 10 games) and minutes as starter vs bench
      MISSED_BEFORE / RETURN_GAME / RETURN_ABSENCE   team games missed right before tonight, games since
                       coming back from a >= 3-game absence (1 = first game back), length of that absence
      T_ROT_DEPTH / T_STARTER_MIN   coach's rotation: team's 15+ minute players per game, starters' minutes (L10)
    """
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    key = df["PLAYER_ID"]
    mins = df["MIN"].where(df["MIN"] > 0)
    started = started_flag(df)
    new = {}
    prev = _shift(started, key)
    new["START_L1"] = prev.groupby(key, sort=False).ffill()           # last known starter flag
    new["START_RATE_L5"] = _roll(started, key, 5)
    new["START_RATE_L10"] = _roll(started, key, 10)
    new["MIN_START_EWM"] = _ewm(mins.where(started == 1), key, 8)
    new["MIN_BENCH_EWM"] = _ewm(mins.where(started == 0), key, 8)
    new["MIN_ROLE_EXP"] = np.where(new["START_L1"] == 1, new["MIN_START_EWM"], new["MIN_BENCH_EWM"])
    new["MIN_ROLE_EXP"] = pd.Series(new["MIN_ROLE_EXP"], index=df.index).fillna(df.get("MIN_EWM8"))

    # games missed right before tonight (same team and season), ramp-up after returning
    gn = df["GAME_NUM"] if "GAME_NUM" in df else pd.Series(np.nan, index=df.index)
    same = (df["TEAM"] == _shift(df["TEAM"], key)) & (df["SEASON"] == _shift(df["SEASON"], key))
    missed = (gn - _shift(gn, key) - 1).where(same).clip(lower=0)
    new["MISSED_BEFORE"] = missed.fillna(0).clip(upper=30)
    back = (missed >= RETURN_MISSED).astype(int)
    stint = back.groupby(key, sort=False).cumsum()
    k = df.groupby([key, stint], sort=False).cumcount() + 1
    seen = stint > 0
    new["RETURN_GAME"] = k.where(seen, 99).clip(upper=15).astype(float)
    new["RETURN_ABSENCE"] = missed.where(back == 1).groupby([key, stint], sort=False).ffill().where(seen, 0).fillna(0).clip(upper=82)
    out = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    # coach's rotation shape, per team game, rolled over the team's previous 10 games
    played = out[out["MIN"] > 0].assign(_ST=started[out["MIN"] > 0].values)
    tg = played.groupby(["TEAM", "GAME_ID"]).agg(_DEPTH=("MIN", lambda m: (m >= 15).sum()))
    st_min = played[played["_ST"] == 1].groupby(["TEAM", "GAME_ID"])["MIN"].mean().rename("_STMIN")
    tg = tg.join(st_min)
    seq = g[["TEAM", "GAME_ID", "GAME_DATE"]].drop_duplicates(["TEAM", "GAME_ID"]).merge(
        tg.reset_index(), on=["TEAM", "GAME_ID"], how="left").sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)
    seq["T_ROT_DEPTH"] = _roll(seq["_DEPTH"], seq["TEAM"], 10)
    seq["T_STARTER_MIN"] = _roll(seq["_STMIN"], seq["TEAM"], 10)
    out = out.merge(seq[["TEAM", "GAME_ID", "T_ROT_DEPTH", "T_STARTER_MIN"]], on=["TEAM", "GAME_ID"], how="left")
    return out


# ------------------------------------------------------------------ assemble
def build(players: pd.DataFrame, g: pd.DataFrame, snaps: dict, scoring: str,
          vegas: pd.DataFrame | None = None) -> pd.DataFrame:
    players = add_composites(players, scoring)
    g = schedule_features(g)
    g = rating_features(g)
    walk: dict = {}
    absn = lineup_absence(players, walk)
    dvp = dvp_features(players, g)
    onoff = onoff_features(players, walk)
    df = player_features(players)

    team_cols = ["REST_DAYS", "B2B", "THREE_IN_FOUR", "FOUR_IN_SIX", "GAMES_LAST6", "TRAVEL_MILES",
                 "TZ_SHIFT", "TZ_SHIFT_EAST", "VENUE_ALT_FT", "HIGH_ALT_ROAD", "ROAD_TRIP_GAME",
                 "HOME_STAND_GAME", "GAME_NUM"] + [c for c in g.columns if c.startswith("T_")]
    tg = g[["TEAM", "GAME_ID"] + team_cols]
    df = df.merge(tg, on=["TEAM", "GAME_ID"], how="left")
    og = tg.rename(columns={c: "OPP_" + c for c in team_cols}).rename(columns={"TEAM": "OPP"})
    df = df.merge(og, on=["OPP", "GAME_ID"], how="left")
    df = df.merge(absn, on=["GAME_ID", "TEAM"], how="left")
    df = df.merge(absn.rename(columns={"TEAM": "OPP", **{c: "OPP_" + c for c in ABSENCE_COLS}}),
                  on=["GAME_ID", "OPP"], how="left")
    # DvP for the player's own position vs this opponent
    dv = dvp.rename(columns={"TEAM": "OPP"})
    df = df.merge(dv, on=["OPP", "GAME_ID"], how="left")
    for s in ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "FPTS"]:
        df[f"DVP_{s}"] = np.select([df["POS"] == p for p in "GFC"],
                                   [df.get(f"DVP_{p}_{s}", np.nan) for p in "GFC"], np.nan)
    df = df.drop(columns=[c for c in df.columns if c.startswith("DVP_") and c.count("_") == 2]).copy()
    df = df.merge(onoff, on=["PLAYER_ID", "GAME_ID"], how="left")

    # Game script: estimated team points and spread from ratings (Vegas overrides if given)
    pace = (df["T_PACE"] + df["OPP_T_PACE"]) / 2
    hc = np.where(df["HOME"] == 1, HOME_COURT_PTS, -HOME_COURT_PTS)
    df["EST_TEAM_PTS"] = (df["T_ORTG"] + df["OPP_T_DRTG"]) / 2 * pace / 100 + hc
    df["EST_OPP_PTS"] = (df["OPP_T_ORTG"] + df["T_DRTG"]) / 2 * pace / 100 - hc
    df["EST_PACE"] = pace
    if vegas is not None and len(vegas):
        v = vegas.copy()
        v["GAME_DATE"] = pd.to_datetime(v["DATE"])
        v["V_TEAM_PTS"] = v["TOTAL"] / 2 - v["SPREAD"] / 2
        v["V_OPP_PTS"] = v["TOTAL"] / 2 + v["SPREAD"] / 2
        df = df.merge(v[["GAME_DATE", "TEAM", "V_TEAM_PTS", "V_OPP_PTS"]], on=["GAME_DATE", "TEAM"], how="left")
        df["EST_TEAM_PTS"] = df["V_TEAM_PTS"].fillna(df["EST_TEAM_PTS"])
        df["EST_OPP_PTS"] = df["V_OPP_PTS"].fillna(df["EST_OPP_PTS"])
        df = df.drop(columns=["V_TEAM_PTS", "V_OPP_PTS"])
    df["EST_TOTAL"] = df["EST_TEAM_PTS"] + df["EST_OPP_PTS"]
    df["EST_SPREAD"] = df["EST_OPP_PTS"] - df["EST_TEAM_PTS"]
    df["BLOWOUT_RISK"] = df["EST_SPREAD"].abs()
    df["REST_ADV"] = df["REST_DAYS"] - df["OPP_REST_DAYS"]
    df = minutes_features(df, g)
    # Interactions the trees benefit from seeing directly
    df["USG_BOOST"] = df["MISS_USG"] * df["USG_PER36"] / 36
    df["USG_BOOST_FRESH"] = df["MISS_USG_FRESH"] * df["USG_PER36"] / 36
    df["MIN_X_PACE"] = df["MIN_EWM8"] * df["EST_PACE"] / 100
    df["REB_OPPORTUNITY"] = df["REB_PER36"] * (df["OPP_T_OWN_MISS100"] + df["T_FORCE_MISS100"]) / 100
    # Expected blocks / steals = player's rate x minutes x how much the opponent feeds that stat
    for stat, opp_col in (("BLK", "OPP_T_FG2A100"), ("STL", "OPP_T_TOV100")):
        lg = df[opp_col].mean()
        rate = 0.6 * df[f"{stat}_PER36_LONG"] + 0.4 * df[f"{stat}_PER36"]
        df[f"{stat}_EXP"] = rate / 36 * df["MIN_EWM8"] * df[opp_col] / lg
        df[f"{stat}_OPP_FACTOR"] = df[opp_col] / lg
    df["STOCKS_EXP"] = df["BLK_EXP"] + df["STL_EXP"]
    df["MONTH"] = df["GAME_DATE"].dt.month
    df["IS_G"] = (df["POS"] == "G").astype(int)
    df["IS_C"] = (df["POS"] == "C").astype(int)
    df = tracking_features(df, snaps)
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"]).reset_index(drop=True)


NON_FEATURES = {"JERSEY", "SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME",
                "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "VIDEO_AVAILABLE", "SEASON", "TEAM", "OPP",
                "POS", "SEASON_TYPE", "FANTASY_PTS", "PLUS_MINUS", "FG_PCT", "FG3_PCT", "FT_PCT",
                "PF", "FUTURE", "NICKNAME", "STARTER", "SOURCE"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    from config import BOX, TARGETS
    same_game = set(BOX) | set(TARGETS) | {"USG_POSS", "FPTS"}
    cols = [c for c in df.columns if c not in NON_FEATURES and c not in same_game
            and pd.api.types.is_numeric_dtype(df[c])]
    # an all-NaN or single-value column crashes the gradient-boosting binner and carries no signal
    dead = [c for c in cols if df[c].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) < 2]
    if dead:
        print("Skipping empty/constant features:", ", ".join(dead))
    return [c for c in cols if c not in dead]
