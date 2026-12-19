"""Synthetic SPEC section-1 matches table for offline backtest tests/timing. Not real data."""
from __future__ import annotations

import numpy as np
import pandas as pd



def _hold(p):
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * p ** 3 * q ** 3 * p * p / (1 - 2 * p * q)


def _sim_match(rng, ha, hb, best_of):
    """Returns per-set (ga, gb) list, tb winners, service games, breaks. a serves first."""
    need = (best_of + 1) // 2
    sa = sb = 0
    sets, sv, br = [], [0, 0], [0, 0]
    serve_a = True
    while sa < need and sb < need:
        ga = gb = 0
        while True:
            if ga == 6 and gb == 6:
                a_win = rng.random() < 0.5 + (ha - hb) * 0.6
                (ga, gb) = (ga + 1, gb) if a_win else (ga, gb + 1)
                serve_a = not serve_a
                break
            if serve_a:
                a_win = rng.random() < ha
                sv[0] += 1
                br[1] += not a_win
            else:
                a_win = rng.random() >= hb
                sv[1] += 1
                br[0] += a_win
            ga, gb = (ga + 1, gb) if a_win else (ga, gb + 1)
            serve_a = not serve_a
            if (max(ga, gb) >= 6 and abs(ga - gb) >= 2) or max(ga, gb) == 7:
                break
        sets.append((ga, gb))
        sa += ga > gb
        sb += gb > ga
    return sets, sv, br


def make_matches(start="2021-01-01", end="2024-06-30", n_players=96, draws_per_week=1,
                 draw_size=32, seed=7, results_only_frac=0.1, odds_frac=0.85, tgl_frac=0.4,
                 challengers=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for tour in ("atp", "wta"):
        skill = rng.normal(0, 0.035, n_players)            # serve-point edge
        surf_adj = {s: rng.normal(0, 0.012, n_players) for s in ("Hard", "Clay", "Grass")}
        ace_rate = np.clip(rng.lognormal(np.log(0.07 if tour == "atp" else 0.035), 0.35, n_players), 0.01, 0.25)
        df_rate = np.clip(rng.lognormal(np.log(0.04), 0.25, n_players), 0.01, 0.1)
        base = 0.64 if tour == "atp" else 0.565
        weeks = pd.date_range(start, end, freq="W-MON")
        for wk in weeks:
            mo = wk.month
            surface = "Clay" if mo in (4, 5) else "Grass" if mo in (6,) and wk.day < 25 else "Hard"
            streams = [("A", draw_size)] * draws_per_week
            if mo in (1, 5, 7, 8) and wk.day <= 7:
                streams = [("G", draw_size)]
            elif mo in (3, 8, 10) and wk.day <= 14:
                streams = [("M", draw_size)]
            if wk.month == 11 and wk.day <= 7:
                streams = [("F", 8)]
            if challengers:
                streams = streams + [("C", 16)]
            for si, (lvl, ds) in enumerate(streams):
                best_of = 5 if (lvl == "G" and tour == "atp") else 3
                tid = f"{tour}-{wk:%Y%m%d}-{si}"
                players = list(rng.choice(n_players, ds, replace=False))
                rnd_names = {32: ["R32", "R16", "QF", "SF", "F"], 16: ["R16", "QF", "SF", "F"],
                             8: ["QF", "SF", "F"]}[ds]
                ri = 0
                while len(players) > 1:
                    nxt = []
                    for k in range(0, len(players), 2):
                        a, b = players[k], players[k + 1]
                        spa = base + skill[a] + surf_adj.get(surface, np.zeros(n_players))[a]
                        spb = base + skill[b] + surf_adj.get(surface, np.zeros(n_players))[b]
                        ha, hb = _hold(spa), _hold(spb)
                        sets, sv, br = _sim_match(rng, ha, hb, best_of)
                        a_won = sum(x > y for x, y in sets) > sum(y > x for x, y in sets)
                        W, L = (a, b) if a_won else (b, a)
                        if not a_won:
                            sets = [(y, x) for x, y in sets]
                            sv, br = sv[::-1], br[::-1]
                        score = " ".join(f"{x}-{y}" + (f"({rng.integers(0, 8)})" if {x, y} == {7, 6} else "")
                                         for x, y in sets)
                        wo = rng.random() < 0.01
                        ret = (not wo) and rng.random() < 0.02
                        # true pre-match prob for odds (by crude sim-free approximation)
                        d = (spa - spb) if a_won else (spb - spa)
                        p_true_w = 1 / (1 + np.exp(-d * (20.3 if best_of == 3 else 25.1)))
                        lg = np.log(p_true_w / (1 - p_true_w)) + rng.normal(0, 0.15)
                        pm = 1 / (1 + np.exp(-lg))
                        has_stats = rng.random() > results_only_frac and not (tour == "wta" and wk.year == 2021)
                        r = {"date": (wk + pd.Timedelta(days=ri)).strftime("%Y-%m-%d"), "tour": tour, "tourney": tid,
                             "level": lvl, "surface": surface, "indoor": 0, "best_of": best_of,
                             "round": rnd_names[ri],
                             "w_name": f"{tour.upper()} Player {W}", "l_name": f"{tour.upper()} Player {L}",
                             "w_id": f"{tour}_{W}", "l_id": f"{tour}_{L}", "score": score + (" RET" if ret else ""),
                             "retired": int(ret), "walkover": int(wo),
                             "w_games": sum(x for x, _ in sets), "l_games": sum(y for _, y in sets),
                             "w_sets": sum(x > y for x, y in sets), "l_sets": sum(y > x for x, y in sets),
                             "w_tb_won": sum((x, y) == (7, 6) for x, y in sets),
                             "l_tb_won": sum((x, y) == (6, 7) for x, y in sets),
                             "w_odds": np.nan, "l_odds": np.nan, "odds_src": np.nan,
                             "total_games_line": np.nan, "src": "synthetic"}
                        if rng.random() < odds_frac and lvl != "C":
                            r["w_odds"], r["l_odds"] = round(1 / (pm * 1.025), 3), round(1 / ((1 - pm) * 1.025), 3)
                            r["odds_src"] = "synthetic"
                        if rng.random() < tgl_frac and lvl != "C":
                            r["total_games_line"] = (22.5 if best_of == 3 else 38.5) + rng.choice([-1, 0, 1])
                        for s, P, k2 in (("w", W, 0), ("l", L, 1)):
                            if has_stats:
                                svpt = int(round(sv[k2] * 6.3 + rng.normal(0, 2)))
                                r[f"{s}_svpt"] = max(svpt, sv[k2] * 4)
                                r[f"{s}_ace"] = int(rng.poisson(r[f"{s}_svpt"] * ace_rate[P]))
                                r[f"{s}_df"] = int(rng.poisson(r[f"{s}_svpt"] * df_rate[P]))
                                r[f"{s}_sv_gms"] = sv[k2]
                                broken = br[1 - k2]
                                r[f"{s}_bp_faced"] = broken + int(rng.poisson(1.5 * sv[k2] / 5))
                                r[f"{s}_bp_saved"] = r[f"{s}_bp_faced"] - broken
                                r[f"{s}_first_in"] = int(r[f"{s}_svpt"] * 0.62)
                                r[f"{s}_first_won"] = int(r[f"{s}_first_in"] * 0.72)
                                r[f"{s}_second_won"] = int((r[f"{s}_svpt"] - r[f"{s}_first_in"]) * 0.5)
                            else:
                                for c in ("svpt", "ace", "df", "sv_gms", "bp_faced", "bp_saved", "first_in",
                                          "first_won", "second_won"):
                                    r[f"{s}_{c}"] = np.nan
                        rows.append(r)
                        nxt.append(W)
                    players = nxt
                    ri += 1
    df = pd.DataFrame(rows)
    return df.sort_values(["date"]).reset_index(drop=True)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/tennis/matches.csv.gz"
    kw = {}
    if len(sys.argv) > 2:
        kw["draws_per_week"] = int(sys.argv[2])
    d = make_matches(start="2020-01-01", end="2025-12-31", n_players=220, **kw)
    import os
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    d.to_csv(out, index=False)
    print(len(d), "rows ->", out)
