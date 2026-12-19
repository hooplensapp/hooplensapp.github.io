"""Vectorized Monte Carlo + closed forms for a tennis match.

Design
------
* Regular service games are sampled *exactly* at game level: every way a game
  can end before deuce is enumerated once (grouped by points won/lost and
  break points faced), the per-sim class probabilities are
  ``count * p**s * q**r``, and the deuce tail is a geometric number of split
  pairs.  So one loop iteration = one game for every live simulation.
* Tiebreaks are simulated point-by-point (ABBA serve order) on the subset of
  simulations that are in a tiebreak.
* Finished simulations are dropped from the working arrays every iteration,
  so long matches don't keep the whole batch alive.
* Every input may be a scalar or a per-simulation array, so many different
  matches can be simulated in ONE call (the backtest batches matches this way).
* Aces / double faults are drawn at the end from the service points each side
  won / lost: an ace is a won service point (prob ace/p of a won point), a
  double fault a lost one (prob df/(1-p) of a lost point).  E[aces] = svpt*ace.

Final-set format is ``final_tb``: 10 (match tiebreak to 10 at 6-6, current
Slam rule, the default), 7 (ordinary tiebreak at 6-6, regular tour events) or
0 (advantage set, no tiebreak).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# --------------------------------------------------------------------------
# game enumeration (pre-deuce paths)
# --------------------------------------------------------------------------
def _enumerate_game_classes():
    classes = defaultdict(int)

    def rec(s, r, bp):
        if s == 4 and r <= 2:
            classes[(s, r, bp, 0)] += 1      # 0 = hold
            return
        if r == 4 and s <= 2:
            classes[(s, r, bp, 1)] += 1      # 1 = break
            return
        if s == 3 and r == 3:
            classes[(s, r, bp, 2)] += 1      # 2 = reaches deuce
            return
        is_bp = 1 if (r == 3 and s < 3) else 0
        rec(s + 1, r, bp + is_bp)
        rec(s, r + 1, bp + is_bp)

    rec(0, 0, 0)
    keys = sorted(classes)
    arr = np.array(keys, dtype=np.int64)
    cnt = np.array([classes[k] for k in keys], dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], cnt


_GS, _GR, _GBP, _GOUT, _GCNT = _enumerate_game_classes()
_LOGCNT = np.log(_GCNT)


def _game_cdf(p):
    """Per-row CDF over the pre-deuce game classes for server point prob p."""
    p = np.clip(p, EPS, 1 - EPS)
    lp, lq = np.log(p), np.log1p(-p)
    logpr = _LOGCNT[None, :] + _GS[None, :] * lp[:, None] + _GR[None, :] * lq[:, None]
    cum = np.cumsum(np.exp(logpr), axis=1)
    cum /= cum[:, -1:]
    return cum


def _sample_from_cdf(cdf, p, rng):
    p = np.clip(p, EPS, 1 - EPS)
    u = rng.random(p.size)
    k = (cdf < u[:, None]).sum(axis=1)
    k = np.minimum(k, _GCNT.size - 1)
    s = _GS[k]
    r = _GR[k]
    bp = _GBP[k]
    out = _GOUT[k]
    hold = out == 0
    d = np.flatnonzero(out == 2)
    if d.size:
        pd = p[d]
        qd = 1.0 - pd
        split = 2.0 * pd * qd                      # prob a deuce pair is split
        u2 = rng.random(d.size)
        K = np.floor(np.log1p(-u2) / np.log(split)).astype(np.int64)
        K = np.minimum(K, 200)
        saved = rng.binomial(K, 0.5)               # R-then-S splits = BP saved
        srv_win = rng.random(d.size) < pd * pd / (pd * pd + qd * qd)
        s[d] += K + 2 * srv_win
        r[d] += K + 2 * (~srv_win)
        bp[d] += saved + (~srv_win)
        hold[d] = srv_win
    return hold, s, r, bp


def _sample_games(p, rng):
    """Sample one service game per entry of ``p`` (server point-win prob).

    Returns hold (bool), server points won, server points lost, break points
    faced by the server.
    """
    p = np.asarray(p, float)
    return _sample_from_cdf(_game_cdf(p), p, rng)


def _tiebreaks(pa, pb, a_first, target, rng):
    """Point-by-point tiebreaks for m simulations (ABBA serve order)."""
    m = pa.size
    ptsA = np.zeros(m, np.int64)
    ptsB = np.zeros(m, np.int64)
    spwA = np.zeros(m, np.int64)
    splA = np.zeros(m, np.int64)
    spwB = np.zeros(m, np.int64)
    splB = np.zeros(m, np.int64)
    awin = np.zeros(m, bool)
    live = np.arange(m)
    k = 0
    while live.size:
        first = ((k + 1) // 2) % 2 == 0
        a_srv = a_first[live] if first else ~a_first[live]
        p = np.where(a_srv, pa[live], pb[live])
        sw = rng.random(live.size) < p
        a_won = np.where(a_srv, sw, ~sw)
        ptsA[live] += a_won
        ptsB[live] += ~a_won
        spwA[live] += a_srv & sw
        splA[live] += a_srv & ~sw
        spwB[live] += ~a_srv & sw
        splB[live] += ~a_srv & ~sw
        pa_, pb_ = ptsA[live], ptsB[live]
        t = target[live]
        fin = ((pa_ >= t) | (pb_ >= t)) & (np.abs(pa_ - pb_) >= 2)
        if k > 400:  # pathological p≈1 for both: settle by coin
            fin[:] = True
        if fin.any():
            awin[live[fin]] = pa_[fin] > pb_[fin] if k <= 400 else rng.random(fin.sum()) < 0.5
            live = live[~fin]
        k += 1
    return awin, spwA, splA, spwB, splB


# --------------------------------------------------------------------------
# match simulation
# --------------------------------------------------------------------------
DEFAULT_NOISE = dict(form_sd=0.20, cond_sd=0.15, ace_sd=0.25, df_sd=0.25, ace_form_beta=1.0)


def simulate_matches(p_a, p_b, ace_a=0.0, ace_b=0.0, df_a=0.0, df_b=0.0,
                     best_of=3, final_tb=10, n=None, seed=0,
                     form_sd=DEFAULT_NOISE["form_sd"], cond_sd=DEFAULT_NOISE["cond_sd"],
                     ace_sd=DEFAULT_NOISE["ace_sd"], df_sd=DEFAULT_NOISE["df_sd"],
                     ace_form_beta=DEFAULT_NOISE["ace_form_beta"],
                     a_serves_first=None, record_sets=False):
    """Simulate matches. All probability args: scalar or per-sim arrays.

    p_a / p_b      : P(server wins point) when A / B serves.
    ace_a / df_a   : aces / double faults per service point for A (same for B).
    best_of        : 3 or 5 (scalar or array).
    final_tb       : 10, 7 or 0 (advantage final set), scalar or array.
    form_sd        : match-level per-player serve-form noise (logit sd).
    cond_sd        : match-level shared conditions noise added to BOTH servers.
    ace_sd, df_sd  : extra match-level logit noise on ace / df rates.
    ace_form_beta  : how much of a server's form noise carries to his ace rate.

    Returns dict of int arrays of length n (keys documented in README of SPEC):
    games_a, games_b, sets_a, sets_b, tb_a, tb_b, aces_a, aces_b, dfs_a, dfs_b,
    bp_won_a, bp_won_b (breaks of serve converted), bp_chances_a, bp_chances_b
    (break points earned as returner), svpt_a, svpt_b, spw_a, spw_b,
    sv_gms_a, sv_gms_b, won_a (bool), total_games, total_sets,
    and (record_sets) set_games_a / set_games_b with shape (n, 5), -1 = unplayed.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    vals = [np.asarray(x, dtype=float).reshape(-1)
            for x in (p_a, p_b, ace_a, ace_b, df_a, df_b, best_of, final_tb)]
    m = max(v.size for v in vals)
    if n is None:
        n = m
    for v in vals:
        if v.size not in (1, n):
            raise ValueError("array inputs must be scalars or have length n")
    pa0, pb0, aa0, ab0, da0, db0, bo, ftb = (np.broadcast_to(v, (n,)).astype(float) for v in vals)

    zc = rng.standard_normal(n) * cond_sd
    eA = rng.standard_normal(n) * form_sd + zc
    eB = rng.standard_normal(n) * form_sd + zc
    pa = _sigmoid(_logit(pa0) + eA)
    pb = _sigmoid(_logit(pb0) + eB)

    var_e = form_sd ** 2 + cond_sd ** 2

    def _rate(base, e, sd, beta):
        # mean-preserving multiplicative (log-normal) match-level noise: the
        # fitted rate is the average realised rate, so noise must not move it
        z = beta * e + sd * rng.standard_normal(n) - 0.5 * (beta ** 2 * var_e + sd ** 2)
        return np.clip(base, 0.0, 1.0) * np.exp(z)

    acea = np.minimum(_rate(aa0, eA, ace_sd, ace_form_beta), 0.98 * pa)
    aceb = np.minimum(_rate(ab0, eB, ace_sd, ace_form_beta), 0.98 * pb)
    dfa = np.minimum(_rate(da0, eA, df_sd, 0.0), 0.98 * (1 - pa))
    dfb = np.minimum(_rate(db0, eB, df_sd, 0.0), 0.98 * (1 - pb))

    need = (bo.astype(np.int64) + 1) // 2
    ftb = ftb.astype(np.int64)
    if a_serves_first is None:
        afirst = rng.random(n) < 0.5
    else:
        afirst = np.broadcast_to(np.asarray(a_serves_first, bool), (n,)).copy()

    # Work in "F = player serving first, S = the other" coordinates: the
    # server simply alternates every game (tiebreak counts as a game), so in
    # game number `it` (1-based) F serves when `it` is odd -- for EVERY sim.
    # No per-sim gathers needed; map back to A/B at the end.
    pF = np.where(afirst, pa, pb)
    pS = np.where(afirst, pb, pa)
    I = np.int64
    names = ["gF", "gS", "sF", "sS", "totF", "totS", "tbF", "tbS", "spwF", "splF", "spwS",
             "splS", "brkF", "brkS", "bpcF", "bpcS", "svgF", "svgS", "setno"]
    st = {k: np.zeros(n, I) for k in names}
    st.update(idx=np.arange(n), pF=pF, pS=pS, need=need, ftb=ftb,
              cdfF=_game_cdf(pF), cdfS=_game_cdf(pS), written=np.zeros(n, bool))
    outk = names[2:18]
    out = {k: np.zeros(n, I) for k in outk}
    if record_sets:
        setF = np.full((n, 5), -1, I)
        setS = np.full((n, 5), -1, I)

    it = 0
    while st["idx"].size:
        it += 1
        f_srv = (it % 2) == 1
        X, Y = ("F", "S") if f_srv else ("S", "F")      # X serves, Y returns
        gF, gS, sF, sS = st["gF"], st["gS"], st["sF"], st["sS"]
        final_set = (sF == st["need"] - 1) & (sS == st["need"] - 1)
        is_tb = (gF == 6) & (gS == 6) & ((st["ftb"] > 0) | ~final_set)
        hold, sw, sl, bp = _sample_from_cdf(st["cdf" + X], st["p" + X], rng)
        ti = np.flatnonzero(is_tb)
        if ti.size:
            reg = ~is_tb
            sw = sw * reg
            sl = sl * reg
            bp = bp * reg
            brk = reg & ~hold
            svg = reg
        else:
            brk = ~hold
            svg = 1
        st["spw" + X] += sw
        st["spl" + X] += sl
        st["svg" + X] += svg
        st["brk" + Y] += brk
        st["bpc" + Y] += bp
        f_won = hold if f_srv else ~hold
        if ti.size:
            target = np.where(final_set[ti], st["ftb"][ti], 7)
            fw, twF, tlF, twS, tlS = _tiebreaks(st["pF"][ti], st["pS"][ti],
                                                np.full(ti.size, f_srv), target, rng)
            f_won[ti] = fw
            st["spwF"][ti] += twF
            st["splF"][ti] += tlF
            st["spwS"][ti] += twS
            st["splS"][ti] += tlS
            st["tbF"][ti] += fw
            st["tbS"][ti] += ~fw
        gF += f_won
        gS += ~f_won
        st["totF"] += f_won
        st["totS"] += ~f_won
        set_over = is_tb | ((gF >= 6) & (gF - gS >= 2)) | ((gS >= 6) & (gS - gF >= 2))
        if set_over.any():
            so = np.flatnonzero(set_over)
            if record_sets:
                so_r = so[~st["written"][so]]
                rows = st["idx"][so_r]
                cols = np.minimum(st["setno"][so_r], 4)
                setF[rows, cols] = gF[so_r]
                setS[rows, cols] = gS[so_r]
            sF[so] += gF[so] > gS[so]
            sS[so] += gS[so] > gF[so]
            st["setno"][so] += 1
            gF[so] = 0
            gS[so] = 0
        done = (sF >= st["need"]) | (sS >= st["need"])
        if it > 2000:  # safety for adv final sets with p≈1
            done[:] = True
        new = done & ~st["written"]
        if new.any():
            rows = st["idx"][new]
            for k in outk:
                out[k][rows] = st[k][new]
            st["written"] |= new
        # finished sims keep running harmlessly until the next compaction
        n_w = int(st["written"].sum())
        if n_w and (n_w * 5 >= st["idx"].size or n_w == st["idx"].size):
            keep = ~st["written"]
            st = {k: v[keep] for k, v in st.items()}

    def ab(key):
        f, s_ = out[key + "F"], out[key + "S"]
        return np.where(afirst, f, s_), np.where(afirst, s_, f)

    out = dict(out)
    for key in ("s", "tot", "tb", "spw", "spl", "brk", "bpc", "svg"):
        out[key + "A"], out[key + "B"] = ab(key)
    if record_sets:
        setA = np.where(afirst[:, None], setF, setS)
        setB = np.where(afirst[:, None], setS, setF)
    res = dict(
        games_a=out["totA"], games_b=out["totB"], sets_a=out["sA"], sets_b=out["sB"],
        tb_a=out["tbA"], tb_b=out["tbB"],
        bp_won_a=out["brkA"], bp_won_b=out["brkB"],
        bp_chances_a=out["bpcA"], bp_chances_b=out["bpcB"],
        svpt_a=out["spwA"] + out["splA"], svpt_b=out["spwB"] + out["splB"],
        spw_a=out["spwA"], spw_b=out["spwB"],
        sv_gms_a=out["svgA"], sv_gms_b=out["svgB"], a_served_first=afirst,
    )
    # tiebreak "service games" are not counted in sv_gms (they're not holds/breaks)
    res["aces_a"] = rng.binomial(out["spwA"], np.clip(acea / pa, 0, 1))
    res["aces_b"] = rng.binomial(out["spwB"], np.clip(aceb / pb, 0, 1))
    res["dfs_a"] = rng.binomial(out["splA"], np.clip(dfa / (1 - pa), 0, 1))
    res["dfs_b"] = rng.binomial(out["splB"], np.clip(dfb / (1 - pb), 0, 1))
    res["won_a"] = res["sets_a"] > res["sets_b"]
    res["total_games"] = res["games_a"] + res["games_b"]
    res["total_sets"] = res["sets_a"] + res["sets_b"]
    if record_sets:
        res["set_games_a"] = setA
        res["set_games_b"] = setB
    return res


# --------------------------------------------------------------------------
# closed forms (array-friendly)
# --------------------------------------------------------------------------
def hold_prob(p):
    """P(server holds) given point-win prob p (exact)."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q ** 2) + 20 * p ** 3 * q ** 3 * p ** 2 / (1 - 2 * p * q)


def tiebreak_prob(pa, pb, a_first, target=7):
    """P(A wins a tiebreak to `target`), A serving first if a_first."""
    pa = np.asarray(pa, float)
    pb = np.asarray(pb, float)
    T = int(target)

    def a_pt(k):
        first = ((k + 1) // 2) % 2 == 0
        a_srv = a_first if first else (not a_first)
        return pa if a_srv else 1 - pb

    P = {(0, 0): np.ones(np.broadcast(pa, pb).shape)}
    win = np.zeros_like(P[(0, 0)])
    for k in range(0, 2 * T - 2):
        for i in range(0, k + 1):
            j = k - i
            if (i, j) not in P:
                continue
            m = P.pop((i, j))
            a = a_pt(k)
            if i + 1 == T and j <= T - 2:
                win = win + m * a
            else:
                P[(i + 1, j)] = P.get((i + 1, j), 0) + m * a
            if j + 1 == T and i <= T - 2:
                pass
            else:
                P[(i, j + 1)] = P.get((i, j + 1), 0) + m * (1 - a)
    tie = P.get((T - 1, T - 1), 0)
    a1, a2 = a_pt(2 * T - 2), a_pt(2 * T - 1)
    AA, BB = a1 * a2, (1 - a1) * (1 - a2)
    return win + tie * AA / (AA + BB)


def _set_outcomes(hA, hB, tbAf, tbBf, a_first, tb_target):
    """Return dict {(a_wins_set, a_serves_next_set_first): prob}."""
    P = {(0, 0): np.ones(np.broadcast(hA, hB).shape)}
    res = defaultdict(lambda: 0.0)
    for g in range(0, 12):
        for i in range(0, g + 1):
            j = g - i
            if (i, j) not in P:
                continue
            m = P.pop((i, j))
            a_srv = a_first if g % 2 == 0 else (not a_first)
            pa_game = hA if a_srv else 1 - hB
            for a_w, pr in ((True, pa_game), (False, 1 - pa_game)):
                ni, nj = (i + 1, j) if a_w else (i, j + 1)
                ng = g + 1
                nxt_a_first = a_first if ng % 2 == 0 else (not a_first)
                if (ni >= 6 and ni - nj >= 2) or (nj >= 6 and nj - ni >= 2):
                    res[(ni > nj, nxt_a_first)] = res[(ni > nj, nxt_a_first)] + m * pr
                else:
                    P[(ni, nj)] = P.get((ni, nj), 0) + m * pr
    m = P.pop((6, 6))
    if tb_target > 0:
        # game 12 server = a_first (12 is even); next set server after 13 games flips
        ptb = tbAf if a_first else tbBf
        nxt = not a_first
        res[(True, nxt)] = res[(True, nxt)] + m * ptb
        res[(False, nxt)] = res[(False, nxt)] + m * (1 - ptb)
    else:
        # advantage set from 6-6: pairs of games (one each server)
        AA, BB = hA * (1 - hB), hB * (1 - hA)
        res[(True, a_first)] = res[(True, a_first)] + m * AA / (AA + BB)
        res[(False, a_first)] = res[(False, a_first)] + m * BB / (AA + BB)
    return res


def match_win_prob(pa, pb, best_of=3, final_tb=10):
    """Exact P(A wins match) (first server 50/50) for point probs pa, pb."""
    pa = np.clip(np.asarray(pa, float), EPS, 1 - EPS)
    pb = np.clip(np.asarray(pb, float), EPS, 1 - EPS)
    hA, hB = hold_prob(pa), hold_prob(pb)
    need = (int(best_of) + 1) // 2
    cache = {}

    def set_out(a_first, final):
        key = (a_first, final)
        if key not in cache:
            tgt = final_tb if final else 7
            tbAf = tiebreak_prob(pa, pb, True, tgt) if tgt else None
            tbBf = tiebreak_prob(pa, pb, False, tgt) if tgt else None
            cache[key] = _set_outcomes(hA, hB, tbAf, tbBf, a_first, tgt)
        return cache[key]

    total = 0.0
    for a_first0 in (True, False):
        P = {(0, 0, a_first0): 0.5 * np.ones(np.broadcast(pa, pb).shape)}
        win = 0.0
        for _ in range(2 * need - 1):
            newP = {}
            for (i, j, af), m in P.items():
                final = (i == need - 1) and (j == need - 1)
                for (a_w, nxt), pr in set_out(af, final).items():
                    ni, nj = (i + 1, j) if a_w else (i, j + 1)
                    if ni == need:
                        win = win + m * pr
                    elif nj == need:
                        pass
                    else:
                        newP[(ni, nj, nxt)] = newP.get((ni, nj, nxt), 0) + m * pr
            P = newP
        total = total + win
    return total
