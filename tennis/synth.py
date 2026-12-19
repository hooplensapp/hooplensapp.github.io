"""Synthetic tour generator with known truth (for tests / offline backtest dry runs).

Players have true serve (S), return (R), surface deltas, ace and DF logits.
Matches are assortative (strong players mostly meet strong players at tour
level, others at challenger level), so raw SPW is biased and opponent
adjustment matters.  Matches are played with tennis.sim (one sim per match,
all matches in one vectorized call) and written in the SPEC section-1 format.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sim import simulate_matches

SURF = np.array(["Hard", "Clay", "Grass", "Carpet"])
SURF_P = np.array([0.55, 0.30, 0.10, 0.05])
MU = {"atp": np.array([0.64, 0.61, 0.66, 0.65]), "wta": np.array([0.565, 0.545, 0.575, 0.565])}
ACE_MU = {"atp": -2.6, "wta": -3.3}
DF_MU = {"atp": -3.4, "wta": -3.0}


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _sig(x):
    return 1 / (1 + np.exp(-x))


def make_players(n_per_tour=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for tour in ("atp", "wta"):
        n = n_per_tour
        S = rng.normal(0, 0.20, n)
        R = rng.normal(0, 0.18, n)
        Ss = rng.normal(0, 0.10, (n, 4))
        Rs = rng.normal(0, 0.08, (n, 4))
        ace = ACE_MU[tour] + 1.5 * S + rng.normal(0, 0.35, n)
        ace_s = rng.normal(0, 0.15, (n, 4))
        ace_r = rng.normal(0, 0.12, n)
        dfl = DF_MU[tour] + rng.normal(0, 0.35, n)
        for i in range(n):
            rows.append(dict(tour=tour, id=f"{tour[0]}{i:04d}", name=f"Player {tour.upper()} {i}",
                             S=S[i], R=R[i], Ss=Ss[i], Rs=Rs[i], ace=ace[i], ace_s=ace_s[i],
                             ace_r=ace_r[i], df=dfl[i]))
    return pd.DataFrame(rows)


def make_history(players=None, n_matches=20000, start="2021-01-01", years=3.0, seed=1,
                 results_only_frac=0.1, cross_tier=0.15, form_sd=0.2, cond_sd=0.15):
    rng = np.random.default_rng(seed)
    if players is None:
        players = make_players(seed=seed)
    t0 = pd.Timestamp(start)
    days = rng.uniform(0, 365.25 * years, n_matches)
    tours = rng.choice(["atp", "wta"], n_matches)
    surf_i = rng.choice(4, n_matches, p=SURF_P)
    A = np.empty(n_matches, np.int64)
    B = np.empty(n_matches, np.int64)
    lvl = np.empty(n_matches, object)
    for tour in ("atp", "wta"):
        idx = np.flatnonzero(players.tour.to_numpy() == tour)
        strength = players.S.to_numpy()[idx] + players.R.to_numpy()[idx]
        order = idx[np.argsort(-strength)]
        top, low = order[: int(0.4 * idx.size)], order[int(0.4 * idx.size):]
        mm = np.flatnonzero(tours == tour)
        is_top = rng.random(mm.size) < 0.5
        for sel, pool, other, levels, lp in (
                (is_top, top, low, ["G", "M", "A"], [0.15, 0.25, 0.60]),
                (~is_top, low, top, ["C"], [1.0])):
            k = mm[sel]
            a = rng.choice(pool, k.size)
            b = rng.choice(pool, k.size)
            cross = rng.random(k.size) < cross_tier
            b[cross] = rng.choice(other, cross.sum())
            same = a == b
            while same.any():
                b[same] = rng.choice(pool, same.sum())
                same = a == b
            A[k], B[k] = a, b
            lvl[k] = rng.choice(levels, k.size, p=lp)
    best_of = np.where((tours == "atp") & (lvl == "G"), 5, 3)
    final_tb = np.where(lvl == "G", 10, 7)

    S = players.S.to_numpy()
    R = players.R.to_numpy()
    Ss = np.stack(players.Ss.to_numpy())
    Rs = np.stack(players.Rs.to_numpy())
    ACE = players.ace.to_numpy()
    ACEs = np.stack(players.ace_s.to_numpy())
    ACEr = players.ace_r.to_numpy()
    DF = players.df.to_numpy()
    mu = np.array([MU[t][s] for t, s in zip(tours, surf_i)])
    eta_a = _logit(mu) + S[A] + Ss[A, surf_i] - R[B] - Rs[B, surf_i]
    eta_b = _logit(mu) + S[B] + Ss[B, surf_i] - R[A] - Rs[A, surf_i]
    ace_a = _sig(ACE[A] + ACEs[A, surf_i] - ACEr[B])
    ace_b = _sig(ACE[B] + ACEs[B, surf_i] - ACEr[A])
    df_a, df_b = _sig(DF[A]), _sig(DF[B])
    sim = simulate_matches(_sig(eta_a), _sig(eta_b), ace_a, ace_b, df_a, df_b,
                           best_of=best_of, final_tb=final_tb, seed=rng,
                           form_sd=form_sd, cond_sd=cond_sd, record_sets=True)
    a_won = sim["won_a"]

    def side(x_a, x_b, winner):
        return np.where(a_won, x_a, x_b) if winner else np.where(a_won, x_b, x_a)

    ids = players.id.to_numpy()
    names = players.name.to_numpy()
    df = pd.DataFrame({
        "date": (t0 + pd.to_timedelta(np.floor(days), unit="D")).strftime("%Y-%m-%d"),
        "tour": tours, "tourney": [f"T{int(d // 7)}" for d in days], "level": lvl,
        "surface": SURF[surf_i], "indoor": (surf_i == 3).astype(int), "best_of": best_of,
        "round": "R32",
        "w_name": side(names[A], names[B], True), "l_name": side(names[A], names[B], False),
        "w_id": side(ids[A], ids[B], True), "l_id": side(ids[A], ids[B], False),
    })
    sa, sb = sim["set_games_a"], sim["set_games_b"]
    scores = []
    for i in range(n_matches):
        sets = [(x, y) for x, y in zip(sa[i], sb[i]) if x >= 0]
        if not a_won[i]:
            sets = [(y, x) for x, y in sets]
        scores.append(" ".join(f"{x}-{y}" for x, y in sets))
    df["score"] = scores
    df["retired"] = 0
    df["walkover"] = 0
    stats = {}
    for pre, win in (("w", True), ("l", False)):
        svpt = side(sim["svpt_a"], sim["svpt_b"], win)
        won = side(sim["spw_a"], sim["spw_b"], win)
        first_in = rng.binomial(svpt, 0.62)
        first_won = np.minimum(np.minimum(first_in, won),
                               np.maximum(won - (svpt - first_in), np.round(won * first_in / np.maximum(svpt, 1) * 1.1))).astype(int)
        stats[f"{pre}_ace"] = side(sim["aces_a"], sim["aces_b"], win)
        stats[f"{pre}_df"] = side(sim["dfs_a"], sim["dfs_b"], win)
        stats[f"{pre}_svpt"] = svpt
        stats[f"{pre}_first_in"] = first_in
        stats[f"{pre}_first_won"] = first_won
        stats[f"{pre}_second_won"] = won - first_won
        stats[f"{pre}_sv_gms"] = side(sim["sv_gms_a"], sim["sv_gms_b"], win)
        opp_bpc = side(sim["bp_chances_b"], sim["bp_chances_a"], win)
        opp_brk = side(sim["bp_won_b"], sim["bp_won_a"], win)
        stats[f"{pre}_bp_faced"] = opp_bpc
        stats[f"{pre}_bp_saved"] = opp_bpc - opp_brk
        stats[f"{pre}_games"] = side(sim["games_a"], sim["games_b"], win)
        stats[f"{pre}_sets"] = side(sim["sets_a"], sim["sets_b"], win)
        stats[f"{pre}_tb_won"] = side(sim["tb_a"], sim["tb_b"], win)
    for k, v in stats.items():
        df[k] = v.astype(float)
    ro = rng.random(n_matches) < results_only_frac
    for pre in ("w", "l"):
        for c in ("ace", "df", "svpt", "first_in", "first_won", "second_won", "sv_gms", "bp_saved", "bp_faced"):
            df.loc[ro, f"{pre}_{c}"] = np.nan
    df["w_odds"] = np.nan
    df["l_odds"] = np.nan
    df["odds_src"] = ""
    df["total_games_line"] = np.nan
    df["src"] = np.where(ro, "synth_results_only", "synth")
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df, players
