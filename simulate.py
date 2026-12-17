"""Simulated league for testing the pipeline offline.

Generates two seasons of box scores in exactly the stats.nba.com format, with known
effects baked in (home court, back-to-backs, altitude, pace, opponent defense by
position, injuries shifting usage/minutes to teammates, blowouts cutting starter
minutes). If the model recovers these and beats a last-10 average, the code is wired
correctly. It says nothing about real-NBA accuracy - run `backtest` on real data for that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import ARENAS

RATES = {  # per 36 minutes
    "G": dict(FGA=15, P3=0.45, FTA=3.5, REB=4.5, OREBF=0.18, AST=5.5, STL=1.2, BLK=0.3, TOV=2.2, FG2=0.50, FG3=0.36, FT=0.80),
    "F": dict(FGA=13, P3=0.35, FTA=3.0, REB=7.0, OREBF=0.22, AST=3.0, STL=1.0, BLK=0.7, TOV=1.7, FG2=0.52, FG3=0.35, FT=0.76),
    "C": dict(FGA=11, P3=0.12, FTA=3.5, REB=11.0, OREBF=0.30, AST=2.5, STL=0.8, BLK=1.6, TOV=1.8, FG2=0.58, FG3=0.32, FT=0.70),
}
DEPTH_MIN = [34, 33, 32, 30, 28, 24, 20, 16, 12, 8, 5, 3, 2]
DEPTH_POS = list("GGFFCGFCGFGFC")


def simulate(seed=11, seasons=(2024, 2025), holdout_days=3):
    rng = np.random.default_rng(seed)
    teams = list(ARENAS)
    T = {t: dict(id=1610612700 + i, pace=rng.normal(99, 2.2), off=rng.normal(0, 0.035),
                 deff=rng.normal(0, 0.035), reb=rng.normal(1, 0.06),
                 dvp={p: rng.normal(1, 0.06) for p in "GFC"}) for i, t in enumerate(teams)}
    players, pid = [], 201000
    for t in teams:
        for d in range(13):
            pos = DEPTH_POS[d]
            tal = rng.lognormal(0, 0.18)
            players.append(dict(id=pid, name=f"{t} Player {d + 1}", team=t, pos=pos, depth=d,
                                base_min=DEPTH_MIN[d] * rng.uniform(0.9, 1.1),
                                usg=tal * (1.35 if d < 3 else 1.0), skill=rng.normal(0, 0.03),
                                hurt=0))
            pid += 1
    P = pd.DataFrame(players)
    prow, sched = [], []
    gid = 22400000
    for yr in seasons:
        last = {t: None for t in teams}
        day = pd.Timestamp(f"{yr}-10-22")
        end = pd.Timestamp(f"{yr + 1}-04-12")
        while day <= end:
            playing = [t for t in teams if rng.random() < 0.47 and last[t] != day]
            rng.shuffle(playing)
            for i in range(0, len(playing) - 1, 2):
                h, a = playing[i], playing[i + 1]
                gid += 1
                sched.append(dict(GAME_ID=f"00{gid}", GAME_DATE=day, HOME=h, AWAY=a))
                b2b = {t: last[t] is not None and (day - last[t]).days == 1 for t in (h, a)}
                exp_margin = 100 * ((T[h]["off"] - T[a]["deff"]) - (T[a]["off"] - T[h]["deff"])) + 3
                margin = exp_margin + rng.normal(0, 12)
                blow = abs(margin) > 17
                pace = (T[h]["pace"] + T[a]["pace"]) / 2 + rng.normal(0, 2.5)
                for team, opp, home in ((h, a, 1), (a, h, 0)):
                    roster = P[P.team == team]
                    alt = home == 0 and ARENAS[opp][2] > 4000
                    for i_ in roster.index:  # injuries & rest
                        if P.at[i_, "hurt"] > 0:
                            P.at[i_, "hurt"] -= 1
                        elif rng.random() < 0.035:
                            P.at[i_, "hurt"] = rng.geometric(0.2)
                    roster = P.loc[roster.index]
                    active = roster[(roster.hurt == 0) & ~((roster.depth < 3) & b2b[team] & (rng.random(len(roster)) < 0.15))]
                    miss = roster.drop(active.index)
                    miss_min = miss.base_min.sum()
                    miss_usg_share = (miss.base_min * miss.usg).sum() / (roster.base_min * roster.usg).sum()
                    mins = active.base_min.values.copy()
                    mins = mins + miss_min * mins / mins.sum()
                    mins *= np.where(b2b[team], 0.96, 1.0)
                    if blow:
                        mins *= np.where(active.depth.values < 5, 0.86, 1.25)
                    mins = np.clip(rng.normal(mins, 3.0), 0, 44)
                    eff = (1 + T[team]["off"] - T[opp]["deff"] + (0.015 if home else -0.015)
                           - (0.04 if b2b[team] else 0) - (0.03 if alt else 0))
                    for (i_, r), m in zip(active.iterrows(), mins):
                        if m < 1:
                            continue
                        R = RATES[r.pos]
                        f = m / 36 * pace / 99 * 0.8
                        usg = r.usg * (1 + 0.7 * miss_usg_share)
                        dv = T[opp]["dvp"][r.pos]
                        fga = rng.poisson(R["FGA"] * f * usg * np.sqrt(dv))
                        fg3a = rng.binomial(fga, R["P3"])
                        fg3m = rng.binomial(fg3a, np.clip(R["FG3"] * eff * dv ** 0.5 + r.skill, 0.05, 0.7))
                        fg2m = rng.binomial(fga - fg3a, np.clip(R["FG2"] * eff * dv ** 0.5 + r.skill, 0.1, 0.8))
                        fta = rng.poisson(R["FTA"] * f * usg)
                        ftm = rng.binomial(fta, R["FT"])
                        reb = rng.poisson(R["REB"] * f * T[team]["reb"] / T[opp]["reb"] * (1.06 if r.pos == "C" and dv > 1.05 else 1))
                        oreb = rng.binomial(reb, R["OREBF"])
                        ast = rng.poisson(R["AST"] * f * usg ** 0.5 * eff)
                        prow.append(dict(
                            SEASON_ID=f"2{yr}", PLAYER_ID=r.id, PLAYER_NAME=r["name"], TEAM_ID=T[team]["id"],
                            TEAM_ABBREVIATION=team, TEAM_NAME=team, GAME_ID=f"00{gid}",
                            GAME_DATE=day.strftime("%Y-%m-%d"),
                            MATCHUP=f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                            WL="W" if (margin > 0) == bool(home) else "L", MIN=round(m, 1),
                            FGM=fg2m + fg3m, FGA=fga, FG3M=fg3m, FG3A=fg3a, FTM=ftm, FTA=fta,
                            OREB=oreb, DREB=reb - oreb, REB=reb, AST=ast,
                            STL=rng.poisson(R["STL"] * f * (1.1 if T[opp]["off"] < -0.03 else 1)),
                            BLK=rng.poisson(R["BLK"] * f), TOV=rng.poisson(R["TOV"] * f * usg ** 0.5),
                            PF=rng.poisson(2), PTS=2 * fg2m + 3 * fg3m + ftm,
                            PLUS_MINUS=0, VIDEO_AVAILABLE=0))
                last[h] = last[a] = day
            day += pd.Timedelta(days=1)
        P["base_min"] *= rng.uniform(0.92, 1.08, len(P))  # offseason role changes
    pl = pd.DataFrame(prow)
    sched = pd.DataFrame(sched)
    # team logs = sums of player rows
    agg = pl.groupby(["GAME_ID", "TEAM_ABBREVIATION", "TEAM_ID", "GAME_DATE", "MATCHUP", "SEASON_ID"], as_index=False)[
        ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PTS"]].sum()
    agg["MIN"] = 240
    agg["TEAM_NAME"] = agg["TEAM_ABBREVIATION"]
    # hold out the final few days as "upcoming" games
    cutoff = sched["GAME_DATE"].max() - pd.Timedelta(days=holdout_days - 1)
    pl = pl[pd.to_datetime(pl.GAME_DATE) < cutoff]
    agg = agg[pd.to_datetime(agg.GAME_DATE) < cutoff]
    idx = P[["id", "pos"]].rename(columns={"id": "PLAYER_ID", "pos": "POSITION"})
    return dict(player_logs=pl.reset_index(drop=True), team_logs=agg.reset_index(drop=True),
                player_index=idx, schedule=sched, truth_teams=T, cutoff=cutoff)
