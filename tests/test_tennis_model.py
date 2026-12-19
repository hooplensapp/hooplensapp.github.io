"""Plain-script tests for the tennis model: python3 tests/test_tennis_model.py"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tennis.sim import simulate_matches, hold_prob, match_win_prob, tiebreak_prob  # noqa: E402
from tennis.model import fit, games_from_score  # noqa: E402
from tennis.props import predict_props, prob_over, prob_under  # noqa: E402
from tennis.synth import make_history, make_players, MU  # noqa: E402

PASSED = []
TIMINGS = {}
NO_NOISE = dict(form_sd=0, cond_sd=0, ace_sd=0, df_sd=0, ace_form_beta=0)


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name}: {detail}")
    PASSED.append(name)
    print(f"ok  {name}  {detail}")


# ---------------------------------------------------------------- naive reference
def _naive_match(pa, pb, need=2, ftb=10):
    """Independent pure-python point-by-point simulator (reference)."""
    def game(p):
        s = r = 0
        while True:
            if random.random() < p:
                s += 1
            else:
                r += 1
            if s >= 4 and s - r >= 2:
                return True
            if r >= 4 and r - s >= 2:
                return False

    def tb(afirst, T):
        a = b = k = 0
        while True:
            asrv = afirst if ((k + 1) // 2) % 2 == 0 else not afirst
            w = random.random() < (pa if asrv else pb)
            if w == asrv:
                a += 1
            else:
                b += 1
            k += 1
            if (a >= T or b >= T) and abs(a - b) >= 2:
                return a > b

    asrv = random.random() < .5
    sa = sb = tot = 0
    while sa < need and sb < need:
        ga = gb = 0
        final = sa == need - 1 and sb == need - 1
        while True:
            if ga == 6 and gb == 6:
                w = tb(asrv, ftb if final else 7)
            else:
                h = game(pa if asrv else pb)
                w = h if asrv else not h
            ga += w
            gb += not w
            asrv = not asrv
            if (ga == 7 and gb == 6) or (gb == 7 and ga == 6) or (ga >= 6 and ga - gb >= 2) or (gb >= 6 and gb - ga >= 2):
                break
        tot += ga + gb
        sa += ga > gb
        sb += gb > ga
    return tot, sa > sb


# ---------------------------------------------------------------- sim tests
def test_sim():
    for p in (0.55, 0.64, 0.72):
        r = simulate_matches(p, p, n=60000, seed=1, **NO_NOISE)
        hs = 1 - r["bp_won_b"].sum() / r["sv_gms_a"].sum()
        check(f"hold closed-form v sim p={p}", abs(hs - hold_prob(p)) < 0.006,
              f"cf={hold_prob(p):.4f} sim={hs:.4f}")

    r = simulate_matches(0.64, 0.64, n=40000, seed=2, best_of=3, final_tb=7, **NO_NOISE)
    tg = r["total_games"].mean()
    random.seed(7)
    ref = [_naive_match(0.64, 0.64, 2, 7) for _ in range(15000)]
    ref_tg = np.mean([x[0] for x in ref])
    check("p=.64 both bo3: p_win symmetric", abs(r["won_a"].mean() - 0.5) < 0.012, f"{r['won_a'].mean():.4f}")
    check("p=.64 both bo3: total games = independent naive sim", abs(tg - ref_tg) < 0.35,
          f"vectorized={tg:.2f} naive={ref_tg:.2f}")
    check("p=.64 both bo3: total games in exact range 25-26.5 (no form noise)", 25.0 < tg < 26.5, f"{tg:.2f}")
    rn = simulate_matches(0.64, 0.64, n=40000, seed=3)
    check("p=.64 both bo3 with default form noise: 23.5-25.5 games", 23.5 < rn["total_games"].mean() < 25.5,
          f"{rn['total_games'].mean():.2f}")
    # realistic mismatch: total games around 22-24
    rm = simulate_matches(0.67, 0.59, n=40000, seed=3)
    check("mismatch .67 v .59 bo3: total games 22-24", 22 < rm["total_games"].mean() < 24,
          f"{rm['total_games'].mean():.2f}")

    for pa, pb, bo, ft in ((0.66, 0.62, 3, 7), (0.66, 0.62, 5, 10), (0.70, 0.60, 3, 10), (0.6, 0.62, 5, 0)):
        r = simulate_matches(pa, pb, n=100000, best_of=bo, final_tb=ft, seed=4, **NO_NOISE)
        cf = float(match_win_prob(pa, pb, bo, ft))
        check(f"match win sim v exact DP {pa}/{pb} bo{bo} ftb{ft}", abs(r["won_a"].mean() - cf) < 0.006,
              f"sim={r['won_a'].mean():.4f} dp={cf:.4f}")

    # tiebreak formats
    r = simulate_matches(0.80, 0.80, n=20000, best_of=3, final_tb=10, seed=5, record_sets=True, **NO_NOISE)
    sa, sb = r["set_games_a"], r["set_games_b"]
    played = sa >= 0
    ok_scores = np.all((np.maximum(sa, sb)[played] >= 6))
    ok_scores &= np.all(np.abs(sa - sb)[played] >= 1)
    ok_scores &= np.all(np.maximum(sa, sb)[played] <= 7)
    check("set scores valid (tb sets 7-6, max 7)", bool(ok_scores))
    check("tb_won consistent with 7-6 sets",
          int((r["tb_a"] + r["tb_b"]).sum()) == int(((np.maximum(sa, sb) == 7) & (np.minimum(sa, sb) == 6)).sum()))
    tb10 = float(tiebreak_prob(0.66, 0.62, True, 10))
    tb7 = float(tiebreak_prob(0.66, 0.62, True, 7))
    check("10-pt tiebreak favours stronger player more than 7-pt", tb10 > tb7, f"{tb10:.4f} > {tb7:.4f}")
    radv = simulate_matches(0.85, 0.85, n=4000, best_of=5, final_tb=0, seed=6, record_sets=True, **NO_NOISE)
    check("advantage final set can exceed 7 games", int(radv["set_games_a"][:, 4].max()) > 7,
          f"max final-set games {radv['set_games_a'][:, 4].max()}")

    # aces / dfs conditional draw keeps expectation
    r = simulate_matches(0.64, 0.62, 0.09, 0.05, 0.03, 0.045, n=50000, seed=8, **NO_NOISE)
    check("E[aces] = svpt * ace rate", abs(r["aces_a"].mean() / r["svpt_a"].mean() - 0.09) < 0.002,
          f"{r['aces_a'].mean() / r['svpt_a'].mean():.4f}")
    check("E[dfs] = svpt * df rate", abs(r["dfs_b"].mean() / r["svpt_b"].mean() - 0.045) < 0.002,
          f"{r['dfs_b'].mean() / r['svpt_b'].mean():.4f}")
    check("aces <= service points won", bool(np.all(r["aces_a"] <= r["spw_a"])))
    check("bp_won <= bp_chances", bool(np.all(r["bp_won_a"] <= r["bp_chances_a"])))
    check("games / sets bookkeeping", bool(np.all(r["total_games"] == r["games_a"] + r["games_b"])
                                          and np.all(np.maximum(r["sets_a"], r["sets_b"]) == 2)))
    # noise widens distributions
    r0 = simulate_matches(0.64, 0.62, 0.09, 0.05, 0.03, 0.045, n=50000, seed=9, **NO_NOISE)
    r1 = simulate_matches(0.64, 0.62, 0.09, 0.05, 0.03, 0.045, n=50000, seed=9)
    check("form noise widens ace distribution", r1["aces_a"].std() > r0["aces_a"].std() * 1.1,
          f"{r0['aces_a'].std():.2f} -> {r1['aces_a'].std():.2f}")

    # batching: different matches in one call == separate calls (in distribution)
    rb = simulate_matches(np.r_[np.full(30000, 0.70), np.full(30000, 0.58)], 0.62, n=60000, seed=10, **NO_NOISE)
    d1, d2 = float(match_win_prob(0.70, 0.62)), float(match_win_prob(0.58, 0.62))
    check("batched per-sim probabilities match per-match DP",
          abs(rb["won_a"][:30000].mean() - d1) < 0.012 and abs(rb["won_a"][30000:].mean() - d2) < 0.012,
          f"{rb['won_a'][:30000].mean():.3f}/{d1:.3f}  {rb['won_a'][30000:].mean():.3f}/{d2:.3f}")

    # speed
    for bo in (3, 5):
        simulate_matches(0.64, 0.62, 0.08, 0.06, 0.03, 0.03, n=10000, best_of=bo, seed=0)
        t = time.perf_counter()
        for s in range(5):
            simulate_matches(0.64, 0.62, 0.08, 0.06, 0.03, 0.03, n=10000, best_of=bo, seed=s)
        dt = (time.perf_counter() - t) / 5
        TIMINGS[f"sim 10k bo{bo}"] = dt
        check(f"speed: 10k sims bo{bo} < 0.5 s", dt < 0.5, f"{dt * 1000:.0f} ms")
    t = time.perf_counter()
    simulate_matches(np.random.default_rng(0).uniform(0.55, 0.72, 500 * 2000), 0.63, 0.07, 0.06, 0.03, 0.03,
                     seed=1)
    TIMINGS["sim batch 500 matches x 2000"] = time.perf_counter() - t
    check("speed: batch 500 matches x 2000 sims < 20 s", TIMINGS["sim batch 500 matches x 2000"] < 20,
          f"{TIMINGS['sim batch 500 matches x 2000']:.2f} s")


# ---------------------------------------------------------------- props helpers
def test_prob_over():
    a = np.array([1, 2, 2, 3])
    check("prob_over whole line voids push", abs(prob_over(a, 2) - 0.5) < 1e-12, f"{prob_over(a, 2)}")
    check("prob_over half line", abs(prob_over(a, 2.5) - 0.25) < 1e-12)
    check("prob_over half line low", abs(prob_over(a, 1.5) - 0.75) < 1e-12)
    b = np.array([1, 2, 2, 2, 2, 3, 3, 3])
    check("prob_over push-voided asymmetric", abs(prob_over(b, 2) - 0.75) < 1e-12, f"{prob_over(b, 2)}")
    check("prob_under complement", abs(prob_under(b, 2) - 0.25) < 1e-12)
    check("prob_over all-push is nan", np.isnan(prob_over(np.full(5, 7), 7)))
    check("score parser", games_from_score("7-6(5) 3-6 6-4") == (16, 16) and
          games_from_score("6-4 6-7(3) 1-0(10-8)") == (13, 11))


# ---------------------------------------------------------------- model tests
def _truth_logits(players, r, ii, surface=0):
    t = np.where(players.tour.to_numpy() == "atp", 0, 1)
    mu_true = np.log(np.array([MU["atp"][surface], MU["wta"][surface]]) /
                     (1 - np.array([MU["atp"][surface], MU["wta"][surface]])))[t]
    S_true = mu_true + players.S.to_numpy() + np.stack(players.Ss.to_numpy())[:, surface]
    S_fit = r.mu[t, surface] + r.serve[ii, surface]
    R_true = players.R.to_numpy() + np.stack(players.Rs.to_numpy())[:, surface]
    R_fit = r.ret[ii, surface]
    return t, S_true, S_fit, R_true, R_fit


def test_model():
    players = make_players(300, seed=0)
    hist, _ = make_history(players, n_matches=30000, start="2021-01-01", years=3.0, seed=1,
                           results_only_frac=0.1)
    asof = "2024-01-01"
    t0 = time.perf_counter()
    r = fit(hist, asof)
    TIMINGS["fit 30k rows"] = time.perf_counter() - t0
    ii = np.array([r.player_index(i, t) for i, t in zip(players.id, players.tour)])
    good = r.n_matches[ii] >= 30
    check("players with >=30 matches", good.sum() > 400, f"{good.sum()}")
    t, S_true, S_fit, R_true, R_fit = _truth_logits(players, r, ii, 0)
    cS = np.corrcoef(S_true[good], S_fit[good])[0, 1]
    cR = np.corrcoef(R_true[good], R_fit[good])[0, 1]
    check("serve strength recovery (Hard, incl. tour baseline) corr > 0.9", cS > 0.9, f"{cS:.3f}")
    check("return strength recovery corr > 0.9", cR > 0.9, f"{cR:.3f}")
    for tour, k in (("atp", 0), ("wta", 1)):
        m = good & (t == k)
        cs = np.corrcoef(players.S.to_numpy()[m], r.serve[ii[m]].mean(1))[0, 1]
        check(f"{tour} within-tour serve corr > 0.9", cs > 0.9, f"{cs:.3f}")

    # raw (unadjusted) SPW for comparison: opponent adjustment should help
    h = hist[(hist.date < asof) & hist.w_svpt.notna()]
    sv = pd.concat([pd.DataFrame({"id": h.w_id, "won": h.w_first_won + h.w_second_won, "n": h.w_svpt,
                                  "ace": h.w_ace, "df": h.w_df}),
                    pd.DataFrame({"id": h.l_id, "won": h.l_first_won + h.l_second_won, "n": h.l_svpt,
                                  "ace": h.l_ace, "df": h.l_df})]).groupby("id").sum().reindex(players.id)
    raw_spw = (sv.won / sv.n).to_numpy()
    cS_overall = np.corrcoef(players.S.to_numpy()[good & (t == 0)], r.serve[ii[good & (t == 0)]].mean(1))[0, 1]
    cS_raw = np.corrcoef(players.S.to_numpy()[good & (t == 0)], raw_spw[good & (t == 0)])[0, 1]
    check("opponent-adjusted serve beats raw SPW (atp)", cS_overall > cS_raw, f"adj={cS_overall:.3f} raw={cS_raw:.3f}")

    hh = h[h.surface == "Hard"]
    sv_h = pd.concat([pd.DataFrame({"id": hh.w_id, "n": hh.w_svpt, "ace": hh.w_ace}),
                      pd.DataFrame({"id": hh.l_id, "n": hh.l_svpt, "ace": hh.l_ace})]
                     ).groupby("id").sum().reindex(players.id)
    ace_true_h = players.ace.to_numpy() + np.stack(players.ace_s.to_numpy())[:, 0]
    raw_ace_h = np.log((sv_h.ace + 0.5) / sv_h.n).to_numpy()
    for tour, k in (("atp", 0), ("wta", 1)):
        m = good & (t == k) & (sv_h.n.to_numpy() > 0)
        ca = np.corrcoef(ace_true_h[m], r.ace[ii[m], 0])[0, 1]
        craw = np.corrcoef(ace_true_h[m], raw_ace_h[m])[0, 1]
        check(f"{tour} Hard ace-rate recovery corr > 0.9 (and >= raw - 0.01)", ca > 0.9 and ca >= craw - 0.01,
              f"fit={ca:.3f} raw={craw:.3f}")
        md = good & (t == k)
        cd = np.corrcoef(players.df.to_numpy()[md], r.df[ii[md]].mean(1))[0, 1]
        check(f"{tour} df-rate recovery corr > 0.8", cd > 0.8, f"{cd:.3f}")
    # absolute level: predicted SPW v true SPW v average opponent
    pred_spw = 1 / (1 + np.exp(-S_fit))
    true_spw = 1 / (1 + np.exp(-S_true))
    mae = np.abs(pred_spw - true_spw)[good].mean()
    check("SPW absolute error v truth < 0.015", mae < 0.015, f"MAE={mae:.4f}")

    strength = players.S.to_numpy() + players.R.to_numpy()
    elo = np.array([r._elo_rating(i, 0) for i in ii])
    ce = np.corrcoef(strength[good], elo[good])[0, 1]
    check("Elo tracks true strength corr > 0.8", ce > 0.8, f"{ce:.3f}")
    check("confidence increases with matches",
          np.corrcoef(r.n_matches[ii], r.confidence[ii])[0, 1] > 0.5)

    # ---- no leakage
    asof2 = "2022-07-01"
    r1 = fit(hist, asof2)
    h2 = hist.copy()
    fut = pd.to_datetime(h2.date) >= pd.Timestamp(asof2)
    for c in ("w_ace", "l_ace", "w_first_won", "l_first_won", "w_df", "w_svpt"):
        h2.loc[fut, c] = h2.loc[fut, c] * 0 + 1
    h2.loc[fut, ["w_id", "l_id"]] = h2.loc[fut, ["l_id", "w_id"]].to_numpy()
    r2 = fit(h2, asof2)
    same = all(np.array_equal(getattr(r1, k), getattr(r2, k)) for k in
               ("serve", "ret", "ace", "df", "elo_all", "elo_surf", "n_matches"))
    check("no future leakage (rows >= asof ignored)", same)
    n_before = int((pd.to_datetime(hist.date) < pd.Timestamp(asof2)).sum())
    check("asof is strict (date == asof excluded)", r1.n_rows_used == n_before
          and (pd.to_datetime(hist.date) == pd.Timestamp(asof2)).sum() > 0,
          f"{r1.n_rows_used} rows")

    # ---- results-only path (no serve stats at all)
    h3 = hist.copy()
    for pre in ("w", "l"):
        for c in ("ace", "df", "svpt", "first_in", "first_won", "second_won"):
            h3[f"{pre}_{c}"] = np.nan
    r3 = fit(h3, asof)
    comb_fit = (r3.serve[ii] + r3.ret[ii]).mean(1)
    cg = np.corrcoef(strength[good], comb_fit[good])[0, 1]
    check("results-only rows still rate players (games likelihood) corr > 0.8", cg > 0.8, f"{cg:.3f}")
    h4 = h3.drop(columns=["w_games", "l_games"])
    r4 = fit(h4, asof)
    cg4 = np.corrcoef(strength[good], (r4.serve[ii] + r4.ret[ii]).mean(1)[good])[0, 1]
    check("games parsed from score when games columns missing", abs(cg4 - cg) < 0.02, f"{cg4:.3f}")

    # ---- predict API
    a_id, b_id = players.id[0], players.id[1]
    pred = r.predict(a_id, b_id, "Hard", 3, "atp", n=10000, seed=0)
    keys = ["p_win_a", "games_won_a", "games_won_b", "aces_a", "aces_b", "dfs_a", "dfs_b", "bp_won_a",
            "bp_won_b", "sets_won_a", "sets_won_b", "tb_won_a", "tb_won_b", "total_games", "total_sets",
            "fantasy_a", "fantasy_b", "retire_risk", "n_matches_a", "confidence_a"]
    check("predict returns SPEC keys", all(k in pred for k in keys), str([k for k in keys if k not in pred]))
    check("predict arrays length n", all(len(pred[k]) == 10000 for k in keys
                                         if isinstance(pred[k], np.ndarray)))
    pr = r.predict(b_id, a_id, "Hard", 3, "atp", n=10000, seed=1)
    check("p_win symmetric under swap", abs(pred["p_win_a"] + pr["p_win_a"] - 1) < 0.02,
          f"{pred['p_win_a']:.3f} + {pr['p_win_a']:.3f}")
    pn = r.predict(players.name[0], players.name[1], "Hard", 3, "atp", n=2000, seed=0)
    check("lookup by name works", pn["known_a"] and pn["known_b"])
    pu = r.predict("Nobody New", b_id, "Clay", 3, "atp", n=2000, seed=0, level="C")
    check("unknown player -> prior, confidence 0", (not pu["known_a"]) and pu["confidence_a"] == 0
          and pu["n_matches_a"] == 0 and 0.0 < pu["p_win_a"] < 1.0)
    p5 = r.predict(a_id, b_id, "Hard", 5, "atp", n=10000, seed=0)
    check("bo5 has more games than bo3", p5["total_games"].mean() > pred["total_games"].mean() + 8)
    check("bo5 widens favourite's edge", abs(p5["p_win_a"] - 0.5) >= abs(pred["p_win_a"] - 0.5) - 0.01,
          f"bo3={pred['p_win_a']:.3f} bo5={p5['p_win_a']:.3f}")
    pe = r.predict(a_id, b_id, "Hard", 3, "atp", n=10000, seed=0, elo_weight=1.0)
    check("elo_weight=1 moves p_win to Elo", abs(pe["p_win_model"] - pe["p_win_elo"]) < 0.01,
          f"model={pe['p_win_model']:.3f} elo={pe['p_win_elo']:.3f}")

    # calibration on held-out synthetic matches: model p_win vs outcomes
    # fresh held-out matches between the same players after asof
    test, _ = make_history(players, n_matches=1500, start="2024-01-02", years=0.25, seed=11)
    flip = np.random.default_rng(5).random(len(test)) < 0.5     # A = loser on flipped rows
    a_ids = np.where(flip, test.l_id, test.w_id)
    b_ids = np.where(flip, test.w_id, test.l_id)
    preds = r.predict_many([(a, b, s, bo, tr) for a, b, s, bo, tr in
                            zip(a_ids, b_ids, test.surface, test.best_of, test.tour)], n=400, seed=3,
                           elo_weight=0.0)
    pw = np.array([p["p_win_a"] for p in preds])
    a_won = ~flip
    ll = -np.mean(np.log(np.clip(np.where(a_won, pw, 1 - pw), 1e-3, 1)))
    acc = np.mean((pw > 0.5) == a_won)
    check("held-out winner log-loss < 0.65 and accuracy > 0.6", ll < 0.65 and acc > 0.6,
          f"logloss={ll:.3f} acc={acc:.3f}")
    # calibration of p_win in two bins
    hi = pw > 0.6
    check("held-out p_win calibrated (favourites bin)", abs(pw[hi].mean() - a_won[hi].mean()) < 0.06,
          f"pred={pw[hi].mean():.3f} actual={a_won[hi].mean():.3f} n={hi.sum()}")

    # totals calibration: predicted mean total games v actual on held-out
    tg_pred = np.array([p["total_games"].mean() for p in preds])
    tg_act = (test.w_games + test.l_games).to_numpy()
    bias = float(np.mean(tg_act - tg_pred))
    check("held-out total-games bias |bias| < 0.6", abs(bias) < 0.6, f"bias={bias:+.2f}")
    a_aces = np.where(flip, test.l_ace, test.w_ace).astype(float)
    ace_pred = np.array([p["aces_a"].mean() for p in preds])
    m = np.isfinite(a_aces)
    ace_bias = float(np.mean(a_aces[m] - ace_pred[m]))
    check("held-out player aces bias |bias| < 0.4", abs(ace_bias) < 0.4, f"bias={ace_bias:+.2f}")
    pov = np.array([prob_over(p["aces_a"], 4.5) for p in preds])[m]
    hit = a_aces[m] > 4.5
    check("aces o4.5 calibration |mean p - hit rate| < 0.05", abs(pov.mean() - hit.mean()) < 0.05,
          f"p={pov.mean():.3f} hit={hit.mean():.3f}")
    a_games = np.where(flip, test.l_games, test.w_games).astype(float)
    pg = np.array([prob_over(p["games_won_a"], 11) for p in preds])
    hit_g = a_games > 11
    keep = a_games != 11
    check("games-won o11 (whole line, pushes voided) calibration", abs(pg[keep].mean() - hit_g[keep].mean()) < 0.05,
          f"p={pg[keep].mean():.3f} hit={hit_g[keep].mean():.3f}")

    # ---- props wrapper
    pp = predict_props(r, a_id, b_id, "Hard", 3, "atp", n=5000, seed=0,
                       lines={("a", "aces"): 6.5, ("match", "total_games"): 22, ("b", "fantasy"): 20})
    check("predict_props summaries", all(k in pp["a"] for k in ("games_won", "aces", "dfs", "bp_won", "fantasy"))
          and "dist" in pp["a"]["aces"] and len(pp["over"]) == 3 and "total_games" in pp["match"])
    check("fantasy uses placeholder until rules.py lands", isinstance(pp["fantasy_placeholder"], bool))


def test_speed_big():
    players = make_players(1500, seed=3)
    t = time.perf_counter()
    hist, _ = make_history(players, n_matches=150000, start="2020-01-01", years=5.0, seed=4)
    TIMINGS["generate 150k synthetic matches"] = time.perf_counter() - t
    t = time.perf_counter()
    r = fit(hist, "2025-01-01")
    dt = time.perf_counter() - t
    TIMINGS["fit 150k rows"] = dt
    check("speed: fit on ~150k rows < 10 s", dt < 10, f"{dt:.2f} s, rows={r.n_rows_used}")
    t = time.perf_counter()
    r.predict(players.id[0], players.id[5], "Clay", 3, "atp", n=10000, seed=0)
    TIMINGS["predict 1 match n=10k (incl. elo blend)"] = time.perf_counter() - t


if __name__ == "__main__":
    test_prob_over()
    test_sim()
    test_model()
    test_speed_big()
    print("timings:", {k: round(v, 3) for k, v in TIMINGS.items()})
    print(f"{len(PASSED)} tests passed")
