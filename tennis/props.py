"""Prop distributions + PrizePicks-style over probabilities."""
from __future__ import annotations

import numpy as np

STATS = ("games_won", "aces", "dfs", "bp_won", "sets_won", "tb_won", "fantasy")


def prob_over(arr, line):
    """P(over) with push-voided semantics.

    P(X > L) / (P(X > L) + P(X < L)).  On half-point lines P(X == L) = 0, so
    this is just P(X > L); on whole-number lines a push (X == L) is voided.
    Returns nan if every simulation pushes.
    """
    a = np.asarray(arr, float)
    over = np.mean(a > line)
    under = np.mean(a < line)
    tot = over + under
    return float(over / tot) if tot > 0 else float("nan")


def prob_under(arr, line):
    p = prob_over(arr, line)
    return 1.0 - p if np.isfinite(p) else p


def push_prob(arr, line):
    return float(np.mean(np.asarray(arr, float) == line))


def summarize(arr, full=True):
    a = np.asarray(arr, float)
    out = dict(mean=float(a.mean()), median=float(np.median(a)), std=float(a.std()),
               p10=float(np.quantile(a, 0.10)), p90=float(np.quantile(a, 0.90)))
    if full:
        if np.all(a == np.round(a)) and a.size:
            vals, cnt = np.unique(a.astype(np.int64), return_counts=True)
            out["dist"] = {int(v): float(c) / a.size for v, c in zip(vals, cnt)}
        else:
            vals, cnt = np.unique(np.round(a * 2) / 2, return_counts=True)   # 0.5-pt bins
            out["dist"] = {float(v): float(c) / a.size for v, c in zip(vals, cnt)}
    return out


def fair_line(arr):
    """Half-point line closest to a 50/50 split (useful for spotting edges)."""
    a = np.asarray(arr, float)
    med = np.median(a)
    cands = np.arange(np.floor(med) - 2.5, np.ceil(med) + 3.0, 1.0)
    return float(cands[np.argmin([abs(prob_over(a, c) - 0.5) for c in cands])])


def predict_props(ratings, p_a, p_b, surface, best_of=3, tour="atp", n=10000, seed=0,
                  lines=None, level=None, full=True, **kw):
    """Prop distributions for both players.

    lines: optional {(side, stat): line} with side in {"a","b","match"} and stat
    one of STATS / "total_games" / "total_sets"; P(over) is added for each.
    Returns dict(p_win_a, a={stat: summary}, b={...}, match={...}, over={...},
    pred=<raw arrays from Ratings.predict>).
    """
    pred = ratings.predict(p_a, p_b, surface, best_of, tour, n=n, seed=seed, level=level, **kw)
    res = dict(p_win_a=pred["p_win_a"], p_win_model=pred["p_win_model"],
               p_win_elo=pred["p_win_elo"], retire_risk=pred["retire_risk"],
               fantasy_placeholder=pred["fantasy_placeholder"])
    for side in ("a", "b"):
        d = {}
        for st in STATS:
            arr = pred[f"{st}_{side}"]
            d[st] = summarize(arr, full)
            d[st]["fair_line"] = fair_line(arr)
        # games in the match: same for both players, repeated for convenience
        d["total_games"] = summarize(pred["total_games"], full)
        d["n_matches"] = pred[f"n_matches_{side}"]
        d["confidence"] = pred[f"confidence_{side}"]
        d["known"] = pred[f"known_{side}"]
        res[side] = d
    res["match"] = {"total_games": summarize(pred["total_games"], full),
                    "total_sets": summarize(pred["total_sets"], full)}
    res["match"]["total_games"]["fair_line"] = fair_line(pred["total_games"])
    over = {}
    for (side, st), line in (lines or {}).items():
        arr = pred[st] if side == "match" else pred[f"{st}_{side}"]
        over[(side, st, line)] = prob_over(arr, line)
    res["over"] = over
    res["pred"] = pred
    return res
