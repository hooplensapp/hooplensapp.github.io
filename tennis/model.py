"""Player ratings for tennis props (SPEC section 2).

fit(history, asof) -> Ratings, using only rows with date < asof.

Point model (opponent-adjusted, surface-aware, partial pooling)
---------------------------------------------------------------
  logit P(server i wins a point v returner j, tour t, surface s)
      = mu[t,s] + (mS[g_i] + S_i + S_i,s) - (mR[g_j] + R_j + R_j,s)

  g_i     : player's group = tour x tier (tour-level / challenger / other),
            from the player's recency-weighted share of matches by level.
            New / thin players shrink toward their group mean (the
            "tour/surface/level prior").
  S_i,R_i : overall serve / return strength, ridge prior N(0, sd_serve^2).
  S_i,s   : surface delta, tighter prior N(0, sd_surf^2) -> partial pooling.

Fit = penalized binomial likelihood (serve points won of svpt), every row
weighted by 0.5 ** (age_days / half_life_days) and divided by an
over-dispersion factor phi, solved jointly with L-BFGS on sparse designs.

Results-only rows (no serve stats) enter through a games likelihood:
  games won by A ~ Binomial(total games, sigmoid(c_g * (eta_A - eta_B)))
where eta_A - eta_B = (serve_A + return_A) - (serve_B + return_B) and c_g is
the local slope of game share vs point dominance at the tour-average SPW.

Ace and DF rates per serve point use the same machinery:
  logit ace(i v j, s) = amu[t,s] + mA[g_i] + A_i + A_i,s - Ar_j
(Ar_j = returner j's ace suppression).  Ridge on the logit scale with an
over-dispersion factor is the Gaussian analogue of beta-binomial empirical
Bayes shrinkage.

Elo: overall + surface Elo (Tennis-Abstract style, K = k_num/(n+k_off)^k_exp),
blended 50/50 for prediction.  ``elo_weight`` blends Elo into the match-win
probability by shifting the point probabilities (see Ratings.predict), so all
props stay consistent with the blended win probability.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict, replace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from .sim import simulate_matches, match_win_prob, hold_prob, EPS
from ._fantasy import get_fantasy_score

SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
SURF_IDX = {s.lower(): i for i, s in enumerate(SURFACES)}
TOURS = ["atp", "wta"]
TIER_OF_LEVEL = {"G": 0, "M": 0, "A": 0, "F": 0, "D": 0, "C": 1}
N_TIER = 3  # 0 tour-level, 1 challenger/125, 2 other (ITF etc.)
ROUND_RANK = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "R128": 4, "R64": 5, "R32": 6, "R16": 7,
              "RR": 8, "QF": 9, "SF": 10, "BR": 11, "F": 12}
DEFAULT_SPW = {"atp": 0.635, "wta": 0.565}


@dataclass
class Params:
    # recency
    half_life_days: float = 300.0       # ~10 months
    max_age_halflives: float = 7.0      # older rows dropped from the rating fits (Elo uses all)
    # point model priors (logit scale sds)
    sd_serve: float = 0.20
    sd_return: float = 0.20
    sd_serve_surf: float = 0.10
    sd_return_surf: float = 0.10
    sd_group: float = 1.0
    phi_points: float = 1.3             # over-dispersion of serve points
    games_weight: float = 0.5           # weight of results-only (games) rows
    # ace / df
    sd_ace: float = 0.50
    sd_ace_surf: float = 0.20
    sd_ace_ret: float = 0.15
    phi_ace: float = 2.0
    sd_df: float = 0.40
    sd_df_surf: float = 0.10
    sd_df_ret: float = 0.08
    phi_df: float = 1.5
    # optimizer
    maxiter: int = 400
    # Elo
    elo_init: float = 1500.0
    elo_k_num: float = 250.0
    elo_k_off: float = 5.0
    elo_k_exp: float = 0.4
    elo_surface_mix: float = 0.5
    elo_use_retired: bool = False
    elo_weight: float = 0.3             # 0 = pure point model, 1 = Elo sets the win prob
    # simulation noise (see sim.simulate_matches)
    form_sd: float = 0.20
    cond_sd: float = 0.15
    ace_sd: float = 0.25
    df_sd: float = 0.25
    ace_form_beta: float = 1.0
    # confidence
    conf_k: float = 15.0
    retire_k: float = 50.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def _norm_name(x):
    return re.sub(r"\s+", " ", str(x).strip().lower())


def _norm_series(s):
    """_norm_name over a Series, computed once per distinct value."""
    codes, uniq = pd.factorize(s.astype(str).to_numpy())
    nu = np.array([_norm_name(x) for x in uniq] + [""], dtype=object)
    return pd.Series(nu[codes], index=s.index)


_SET_RE = re.compile(r"(\d+)-(\d+)")
_MTB_RE = re.compile(r"\[(\d+)-(\d+)\]")


def games_from_score(score):
    """(games_w, games_l) from a raw score string; NaN if unparseable.

    Tiebreak points in parentheses are ignored ("7-6(5)" = 7 and 6); a
    bracketed match tiebreak "[10-8]" counts as one game (1-0).
    """
    if not isinstance(score, str) or not score.strip():
        return np.nan, np.nan
    s = re.sub(r"\([^)]*\)", "", score)
    gw = gl = 0
    found = False
    for a, b in _MTB_RE.findall(s):
        gw, gl, found = gw + (int(a) > int(b)), gl + (int(b) > int(a)), True
    s = _MTB_RE.sub("", s)
    for a, b in _SET_RE.findall(s):
        gw += int(a)
        gl += int(b)
        found = True
    return (gw, gl) if found else (np.nan, np.nan)


def _col(df, name, default=np.nan):
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def _num(df, name):
    return np.array(pd.to_numeric(_col(df, name), errors="coerce"), dtype=float)


def _player_keys(df, side):
    tour = _col(df, "tour", "atp").astype(str).str.lower()
    pid = _col(df, f"{side}_id")
    name = _col(df, f"{side}_name", "").astype(str)
    pid_s = pid.astype(str)
    bad = pid.isna() | pid_s.isin(["", "nan", "None"])
    pid_s = pid_s.where(~bad, _norm_series(name))
    codes, uniq = pd.factorize(pid_s.to_numpy())
    uniq = np.array([re.sub(r"\.0$", "", str(u)) for u in uniq] + [""], dtype=object)
    pid_s = pd.Series(uniq[codes], index=df.index)
    return (tour + ":" + pid_s).to_numpy(), name.to_numpy(), tour.to_numpy()


def _fit_logistic(terms, lam, beta0, maxiter):
    """Minimize sum_terms sum_k w_k [n_k log(1+e^eta) - y_k eta] + 0.5 sum lam b^2."""
    def f(b):
        val = 0.5 * np.dot(lam * b, b)
        g = lam * b
        for X, XT, y, nn, w in terms:
            eta = X @ b
            val += np.dot(w, nn * np.logaddexp(0.0, eta) - y * eta)
            g = g + XT @ (w * (nn * expit(eta) - y))
        return val, g

    if not terms:
        return beta0
    # diagonal (Jacobi) preconditioning: optimize theta = D * beta with
    # D = sqrt(diag Hessian at beta0); intercepts and thin players then live
    # on the same scale and L-BFGS converges in far fewer iterations.
    h = lam.copy()
    for X, XT, y, nn, w in terms:
        p = expit(X @ beta0)
        h += XT.multiply(XT) @ (w * nn * p * (1 - p))
    D = np.sqrt(np.maximum(h, 1e-8))

    def fs(theta):
        v, g = f(theta / D)
        return v, g / D

    res = minimize(fs, beta0 * D, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-7))
    _fit_logistic.last = res
    return res.x / D


def _csr(rows, cols, data, shape):
    X = sparse.csr_matrix((data, (rows, cols)), shape=shape)
    return X, X.T.tocsr()


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------
class Ratings:
    """Fitted ratings. Use .predict(p_a, p_b, surface, best_of, tour)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    # ----- lookup ---------------------------------------------------------
    def player_index(self, p, tour):
        """Index for an id or a name (within tour); None if unknown."""
        tour = str(tour).lower()
        key = f"{tour}:{str(p).strip()}"
        key = re.sub(r"\.0$", "", key)
        i = self.key_index.get(key)
        if i is None:
            i = self.name_index.get((tour, _norm_name(p)))
        if i is None:
            i = self.key_index.get(f"{tour}:{_norm_name(p)}")
        return i

    def _tour_i(self, tour):
        tour = str(tour).lower()
        return self.tours.index(tour) if tour in self.tours else 0

    def _group(self, i, tour, level):
        if i is not None:
            return int(self.group[i])
        tier = TIER_OF_LEVEL.get(str(level), 1) if level is not None else 1
        return self._tour_i(tour) * N_TIER + tier

    def player_summary(self, p, tour, surface="Hard"):
        i = self.player_index(p, tour)
        s = SURF_IDX.get(str(surface).lower(), 0)
        t = self._tour_i(tour)
        g = self._group(i, tour, None)
        sv = self.serve[i, s] if i is not None else self.mS[g]
        rt = self.ret[i, s] if i is not None else self.mR[g]
        out = dict(
            known=i is not None,
            n_matches=int(self.n_matches[i]) if i is not None else 0,
            n_eff=float(self.n_eff[i]) if i is not None else 0.0,
            confidence=float(self.confidence[i]) if i is not None else 0.0,
            # vs a tour-average opponent on this surface
            spw=float(expit(self.mu[t, s] + sv)),
            rpw=float(1 - expit(self.mu[t, s] - rt)),
            ace_rate=float(expit(self.amu[t, s] + (self.ace[i, s] if i is not None else self.mA[g]))),
            df_rate=float(expit(self.dmu[t, s] + (self.df[i, s] if i is not None else self.mD[g]))),
            elo=float(self._elo_rating(i, s)),
        )
        return out

    def to_frame(self, surface="Hard"):
        """One row per player: n_matches, confidence, SPW/RPW/ace/df v average opponent, Elo."""
        s = SURF_IDX.get(str(surface).lower(), 0)
        t = self.group // N_TIER
        m = self.params.elo_surface_mix
        return pd.DataFrame({
            "key": self.players, "tour": np.array(self.tours)[t], "group": self.group,
            "n_matches": self.n_matches, "n_eff": self.n_eff, "confidence": self.confidence,
            "last_date": self.last_date,
            "spw": expit(self.mu[t, s] + self.serve[:, s]),
            "rpw": 1 - expit(self.mu[t, s] - self.ret[:, s]),
            "ace_rate": expit(self.amu[t, s] + self.ace[:, s]),
            "df_rate": expit(self.dmu[t, s] + self.df[:, s]),
            "elo": m * self.elo_surf[:, s] + (1 - m) * self.elo_all,
            "retire_rate": self.retire_rate,
        })

    def _elo_rating(self, i, s):
        if i is None:
            return self.params.elo_init
        m = self.params.elo_surface_mix
        return m * self.elo_surf[i, s] + (1 - m) * self.elo_all[i]

    # ----- per-match inputs -------------------------------------------------
    def match_inputs(self, p_a, p_b, surface, tour, level=None):
        """Point/ace/df probabilities for A serving v B and B serving v A."""
        t = self._tour_i(tour)
        s = SURF_IDX.get(str(surface).lower(), 0)
        ia, ib = self.player_index(p_a, tour), self.player_index(p_b, tour)
        ga, gb = self._group(ia, tour, level), self._group(ib, tour, level)
        sv = lambda i, g: self.serve[i, s] if i is not None else self.mS[g]
        rt = lambda i, g: self.ret[i, s] if i is not None else self.mR[g]
        ac = lambda i, g: self.ace[i, s] if i is not None else self.mA[g]
        acr = lambda i: self.ace_ret[i] if i is not None else 0.0
        dfl = lambda i, g: self.df[i, s] if i is not None else self.mD[g]
        dfr = lambda i: self.df_ret[i] if i is not None else 0.0
        eta_a = self.mu[t, s] + sv(ia, ga) - rt(ib, gb)
        eta_b = self.mu[t, s] + sv(ib, gb) - rt(ia, ga)
        return dict(
            ia=ia, ib=ib, s=s, t=t, eta_a=float(eta_a), eta_b=float(eta_b),
            ace_a=float(expit(self.amu[t, s] + ac(ia, ga) - acr(ib))),
            ace_b=float(expit(self.amu[t, s] + ac(ib, gb) - acr(ia))),
            df_a=float(expit(self.dmu[t, s] + dfl(ia, ga) - dfr(ib))),
            df_b=float(expit(self.dmu[t, s] + dfl(ib, gb) - dfr(ia))),
        )

    def p_win_elo(self, p_a, p_b, surface, tour):
        s = SURF_IDX.get(str(surface).lower(), 0)
        ia, ib = self.player_index(p_a, tour), self.player_index(p_b, tour)
        ra, rb = self._elo_rating(ia, s), self._elo_rating(ib, s)
        return float(1.0 / (1.0 + 10 ** ((rb - ra) / 400.0)))

    @staticmethod
    def _delta_for_target(eta_a, eta_b, target, best_of=3, final_tb=7):
        """Logit shift d s.t. P(A wins | sigmoid(eta_a+d), sigmoid(eta_b-d)) = target."""
        grid = np.linspace(-2.5, 2.5, 201)
        pw = match_win_prob(expit(eta_a + grid), expit(eta_b - grid), best_of, final_tb)
        target = float(np.clip(target, pw[0], pw[-1]))
        return float(np.interp(target, pw, grid))

    def _retire(self, i):
        return float(self.retire_rate[i]) if i is not None else float(self.retire_base)

    # ----- main API ----------------------------------------------------------
    def predict(self, p_a, p_b, surface, best_of=3, tour="atp", n=10000, seed=0,
                level=None, final_tb=None, elo_weight=None, sim_kwargs=None):
        """Monte-Carlo prop distributions for A v B (see SPEC section 2)."""
        return self.predict_many([(p_a, p_b, surface, best_of, tour, level)], n=n, seed=seed,
                                 final_tb=final_tb, elo_weight=elo_weight,
                                 sim_kwargs=sim_kwargs)[0]

    def predict_many(self, matches, n=2000, seed=0, final_tb=None, elo_weight=None,
                     sim_kwargs=None):
        """Batch version: matches = iterable of (p_a, p_b, surface, best_of, tour[, level]).

        All matches are simulated in ONE vectorized call (n sims each).
        Returns a list of pred dicts (same keys as predict).
        """
        prm = self.params
        ew = prm.elo_weight if elo_weight is None else elo_weight
        rows = []
        for m in matches:
            p_a, p_b, surface, best_of, tour = m[:5]
            level = m[5] if len(m) > 5 else None
            best_of = int(best_of)
            mi = self.match_inputs(p_a, p_b, surface, tour, level)
            ftb = final_tb if final_tb is not None else (10 if (best_of == 5 or level == "G") else 7)
            p_points = float(match_win_prob(expit(mi["eta_a"]), expit(mi["eta_b"]), best_of, ftb))
            p_elo = self.p_win_elo(p_a, p_b, surface, tour)
            delta = 0.0
            if ew > 0 and (mi["ia"] is not None or mi["ib"] is not None):
                # Elo is read as a best-of-3 strength gap, then applied to the real format
                delta = ew * self._delta_for_target(mi["eta_a"], mi["eta_b"], p_elo, 3, 7)
            pa, pb = expit(mi["eta_a"] + delta), expit(mi["eta_b"] - delta)
            rows.append(dict(mi=mi, ftb=ftb, best_of=best_of, p_points=p_points, p_elo=p_elo,
                             pa=pa, pb=pb, delta=delta,
                             p_model=float(match_win_prob(pa, pb, best_of, ftb)) if delta else p_points))
        rep = lambda key: np.repeat(np.array([r[key] for r in rows], float), n)
        repm = lambda key: np.repeat(np.array([r["mi"][key] for r in rows], float), n)
        kw = dict(form_sd=prm.form_sd, cond_sd=prm.cond_sd, ace_sd=prm.ace_sd,
                  df_sd=prm.df_sd, ace_form_beta=prm.ace_form_beta)
        kw.update(sim_kwargs or {})
        sim = simulate_matches(rep("pa"), rep("pb"), repm("ace_a"), repm("ace_b"),
                               repm("df_a"), repm("df_b"), best_of=rep("best_of"),
                               final_tb=rep("ftb"), seed=seed, **kw)
        fantasy_fn, placeholder = get_fantasy_score()
        out = []
        for j, r in enumerate(rows):
            sl = slice(j * n, (j + 1) * n)
            g = {key: v[sl] for key, v in sim.items()}
            need = (r["best_of"] + 1) // 2
            won_a = g["won_a"]
            pred = dict(
                p_win_a=float(won_a.mean()),
                p_win_model=r["p_model"], p_win_points=r["p_points"], p_win_elo=r["p_elo"],
                elo_delta=r["delta"],
                games_won_a=g["games_a"], games_won_b=g["games_b"],
                aces_a=g["aces_a"], aces_b=g["aces_b"], dfs_a=g["dfs_a"], dfs_b=g["dfs_b"],
                bp_won_a=g["bp_won_a"], bp_won_b=g["bp_won_b"],
                bp_chances_a=g["bp_chances_a"], bp_chances_b=g["bp_chances_b"],
                sets_won_a=g["sets_a"], sets_won_b=g["sets_b"],
                tb_won_a=g["tb_a"], tb_won_b=g["tb_b"],
                svpt_a=g["svpt_a"], svpt_b=g["svpt_b"],
                total_games=g["total_games"], total_sets=g["total_sets"],
                won_a=won_a,
                p_serve_a=float(r["pa"]), p_serve_b=float(r["pb"]),
                ace_rate_a=r["mi"]["ace_a"], ace_rate_b=r["mi"]["ace_b"],
                df_rate_a=r["mi"]["df_a"], df_rate_b=r["mi"]["df_b"],
                best_of=r["best_of"], final_tb=r["ftb"],
                fantasy_placeholder=placeholder,
            )
            ia, ib = r["mi"]["ia"], r["mi"]["ib"]
            for side, i in (("a", ia), ("b", ib)):
                pred[f"n_matches_{side}"] = int(self.n_matches[i]) if i is not None else 0
                pred[f"n_eff_{side}"] = float(self.n_eff[i]) if i is not None else 0.0
                pred[f"confidence_{side}"] = float(self.confidence[i]) if i is not None else 0.0
                pred[f"known_{side}"] = i is not None
            pred["retire_risk"] = 1 - (1 - self._retire(ia)) * (1 - self._retire(ib))
            for side, oth in (("a", "b"), ("b", "a")):
                won = won_a if side == "a" else ~won_a
                sw, sl_ = pred[f"sets_won_{side}"], pred[f"sets_won_{oth}"]
                pred[f"fantasy_{side}"] = np.asarray(fantasy_fn(
                    pred[f"games_won_{side}"], pred[f"games_won_{oth}"], sw, sl_,
                    pred[f"aces_{side}"], pred[f"dfs_{side}"], won,
                    won & (sl_ == 0) & (sw == need)), float)
            out.append(pred)
        return out


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------
def _elo(order, wi, li, surf, P, prm):
    E = [prm.elo_init] * P
    Es = [prm.elo_init] * (P * 4)
    n = [0] * P
    ns = [0] * (P * 4)
    kn, ko, ke = prm.elo_k_num, prm.elo_k_off, prm.elo_k_exp
    for k in order:
        a, b, s = wi[k], li[k], surf[k]
        ea = 1.0 / (1.0 + 10 ** ((E[b] - E[a]) / 400.0))
        ka, kb = kn / (n[a] + ko) ** ke, kn / (n[b] + ko) ** ke
        E[a] += ka * (1 - ea)
        E[b] -= kb * (1 - ea)
        n[a] += 1
        n[b] += 1
        sa, sb = a * 4 + s, b * 4 + s
        es = 1.0 / (1.0 + 10 ** ((Es[sb] - Es[sa]) / 400.0))
        ka, kb = kn / (ns[sa] + ko) ** ke, kn / (ns[sb] + ko) ** ke
        Es[sa] += ka * (1 - es)
        Es[sb] -= kb * (1 - es)
        ns[sa] += 1
        ns[sb] += 1
    return np.array(E), np.array(Es).reshape(P, 4)


def fit(history: pd.DataFrame, asof, params: Params | None = None, **overrides) -> Ratings:
    """Fit ratings on rows with date < asof (strict)."""
    prm = replace(params or Params(), **overrides)
    asof_ts = pd.Timestamp(asof)
    dates = pd.to_datetime(_col(history, "date"), errors="coerce")
    keep = np.array(dates < asof_ts, dtype=bool)
    wo = pd.to_numeric(_col(history, "walkover", 0), errors="coerce").fillna(0).to_numpy() > 0
    keep &= ~wo
    df = history.loc[keep].reset_index(drop=True)
    dates = dates[keep].reset_index(drop=True)

    tour_s = _col(df, "tour", "atp").astype(str).str.lower()
    tours = list(TOURS) + sorted(set(tour_s.unique()) - set(TOURS))
    t_idx = tour_s.map({t: i for i, t in enumerate(tours)}).to_numpy(np.int64)
    n_t = len(tours)
    s_idx = _col(df, "surface", "Hard").astype(str).str.lower().map(SURF_IDX).fillna(0).to_numpy(np.int64)
    tier = _col(df, "level", "A").astype(str).map(TIER_OF_LEVEL).fillna(2).to_numpy(np.int64)

    kw, nw, _ = _player_keys(df, "w")
    kl, nl, _ = _player_keys(df, "l")
    codes, uniq = pd.factorize(np.concatenate([kw, kl]))
    m = len(df)
    wi, li = codes[:m].astype(np.int64), codes[m:].astype(np.int64)
    P = len(uniq)

    age = (asof_ts - dates).dt.days.to_numpy(float)
    rw = 0.5 ** (age / prm.half_life_days)
    in_fit = age <= prm.max_age_halflives * prm.half_life_days

    # bookkeeping
    n_matches = np.bincount(wi, minlength=P) + np.bincount(li, minlength=P)
    n_eff = np.bincount(wi, rw, P) + np.bincount(li, rw, P)
    confidence = n_eff / (n_eff + prm.conf_k)
    tier_w = np.zeros((P, N_TIER))
    np.add.at(tier_w, (wi, tier), rw)
    np.add.at(tier_w, (li, tier), rw)
    p_tour = np.zeros(P, np.int64)
    p_tour[wi] = t_idx
    p_tour[li] = t_idx
    group = p_tour * N_TIER + tier_w.argmax(1)
    G = n_t * N_TIER
    ret = pd.to_numeric(_col(df, "retired", 0), errors="coerce").fillna(0).to_numpy() > 0
    retire_base = float(ret.mean()) if m else 0.02
    retire_rate = (np.bincount(li, ret.astype(float), P) + prm.retire_k * retire_base) / (n_matches + prm.retire_k)

    key_index = {k: i for i, k in enumerate(uniq)}
    nd = pd.DataFrame({"t": np.concatenate([tour_s.to_numpy(), tour_s.to_numpy()]),
                       "n": _norm_series(pd.Series(np.concatenate([nw, nl]))).to_numpy(),
                       "c": codes, "d": np.concatenate([dates.to_numpy(), dates.to_numpy()])})
    nd = nd.sort_values("d", kind="stable").drop_duplicates(["t", "n"], keep="last")
    name_index = dict(zip(zip(nd["t"], nd["n"]), nd["c"].astype(int)))

    # ---------------- point model ----------------
    def serve_dir(side):
        svpt = _num(df, f"{side}_svpt")
        won = _num(df, f"{side}_first_won") + _num(df, f"{side}_second_won")
        ok = np.isfinite(svpt) & np.isfinite(won) & (svpt > 0) & (won >= 0) & (won <= svpt) & in_fit
        srv = wi if side == "w" else li
        rcv = li if side == "w" else wi
        return ok, srv, rcv, svpt, won

    okw, sw_, rw_, svw, wonw = serve_dir("w")
    okl, sl_, rl_, svl, wonl = serve_dir("l")
    srv = np.concatenate([sw_[okw], sl_[okl]])
    rcv = np.concatenate([rw_[okw], rl_[okl]])
    ts = np.concatenate([t_idx[okw], t_idx[okl]])
    ss = np.concatenate([s_idx[okw], s_idx[okl]])
    nn = np.concatenate([svw[okw], svl[okl]])
    yy = np.concatenate([wonw[okw], wonl[okl]])
    ww = np.concatenate([rw[okw], rw[okl]]) / prm.phi_points

    o_mu, o_mS = 0, n_t * 4
    o_mR = o_mS + G
    o_S = o_mR + G
    o_R = o_S + P
    o_Ss = o_R + P
    o_Rs = o_Ss + 4 * P
    NP = o_Rs + 4 * P
    lam = np.empty(NP)
    lam[o_mu:o_mS] = 1e-4
    lam[o_mS:o_S] = 1 / prm.sd_group ** 2
    lam[o_S:o_R] = 1 / prm.sd_serve ** 2
    lam[o_R:o_Ss] = 1 / prm.sd_return ** 2
    lam[o_Ss:o_Rs] = 1 / prm.sd_serve_surf ** 2
    lam[o_Rs:] = 1 / prm.sd_return_surf ** 2

    beta0 = np.zeros(NP)
    mu0 = np.array([[_logit(DEFAULT_SPW.get(t, 0.6)) for _ in SURFACES] for t in tours])
    if nn.size:
        num = np.bincount(ts * 4 + ss, ww * yy, n_t * 4)
        den = np.bincount(ts * 4 + ss, ww * nn, n_t * 4)
        have = den > 0
        mu0 = mu0.reshape(-1)
        mu0[have] = _logit(num[have] / den[have])
        mu0 = mu0.reshape(n_t, 4)
    beta0[o_mu:o_mS] = mu0.reshape(-1)

    terms = []
    K = srv.size
    if K:
        r_ = np.repeat(np.arange(K), 7)
        c_ = np.stack([o_mu + ts * 4 + ss, o_mS + group[srv], o_S + srv, o_Ss + srv * 4 + ss,
                       o_mR + group[rcv], o_R + rcv, o_Rs + rcv * 4 + ss], 1).reshape(-1)
        d_ = np.tile([1., 1, 1, 1, -1, -1, -1], K)
        X, XT = _csr(r_, c_, d_, (K, NP))
        terms.append((X, XT, yy, nn, ww))

    # results-only rows -> games likelihood
    gw, gl = _num(df, "w_games"), _num(df, "l_games")
    miss = ~(np.isfinite(gw) & np.isfinite(gl))
    if miss.any() and "score" in df.columns:
        parsed = np.array([games_from_score(x) for x in df["score"].to_numpy()[miss]], float).reshape(-1, 2)
        gw[miss], gl[miss] = parsed[:, 0], parsed[:, 1]
    g_ok = ~(okw | okl) & np.isfinite(gw) & np.isfinite(gl) & ((gw + gl) > 0) & in_fit
    p0 = 0.62
    if nn.size:
        p0 = float(np.sum(ww * yy) / np.sum(ww * nn))
    eps = 0.05
    share = lambda d: 0.5 * (hold_prob(expit(_logit(p0) + d / 2)) + 1 - hold_prob(expit(_logit(p0) - d / 2)))
    c_g = float(_logit(share(eps)) / eps)
    if g_ok.any() and prm.games_weight > 0:
        a, b, s_ = wi[g_ok], li[g_ok], s_idx[g_ok]
        Kg = a.size
        cols = np.stack([o_mS + group[a], o_S + a, o_Ss + a * 4 + s_, o_mR + group[a], o_R + a, o_Rs + a * 4 + s_,
                         o_mS + group[b], o_S + b, o_Ss + b * 4 + s_, o_mR + group[b], o_R + b, o_Rs + b * 4 + s_], 1)
        data = np.tile(np.r_[np.full(6, c_g), np.full(6, -c_g)], Kg)
        Xg, XgT = _csr(np.repeat(np.arange(Kg), 12), cols.reshape(-1), data, (Kg, NP))
        terms.append((Xg, XgT, gw[g_ok], gw[g_ok] + gl[g_ok], rw[g_ok] * prm.games_weight))

    beta = _fit_logistic(terms, lam, beta0, prm.maxiter)
    mu = beta[o_mu:o_mS].reshape(n_t, 4)
    mS, mR = beta[o_mS:o_mR], beta[o_mR:o_S]
    serve = mS[group][:, None] + beta[o_S:o_R][:, None] + beta[o_Ss:o_Rs].reshape(P, 4)
    retn = mR[group][:, None] + beta[o_R:o_Ss][:, None] + beta[o_Rs:].reshape(P, 4)

    # ---------------- ace / df models ----------------
    def rate_model(stat, sd_p, sd_s, sd_r, phi, default_rate):
        rows_s, rows_r, rows_t, rows_su, rows_n, rows_y, rows_w = [], [], [], [], [], [], []
        for side in ("w", "l"):
            svpt = _num(df, f"{side}_svpt")
            x = _num(df, f"{side}_{stat}")
            ok = np.isfinite(svpt) & np.isfinite(x) & (svpt > 0) & (x >= 0) & (x <= svpt) & in_fit
            rows_s.append((wi if side == "w" else li)[ok])
            rows_r.append((li if side == "w" else wi)[ok])
            rows_t.append(t_idx[ok]); rows_su.append(s_idx[ok])
            rows_n.append(svpt[ok]); rows_y.append(x[ok]); rows_w.append(rw[ok] / phi)
        s_, r_, t_, su, n_, y_, w_ = (np.concatenate(v) for v in
                                      (rows_s, rows_r, rows_t, rows_su, rows_n, rows_y, rows_w))
        a_mu, a_g = 0, n_t * 4
        a_p = a_g + G
        a_s = a_p + P
        a_r = a_s + 4 * P
        NA = a_r + P
        lam_a = np.empty(NA)
        lam_a[:a_g] = 1e-4
        lam_a[a_g:a_p] = 1 / prm.sd_group ** 2
        lam_a[a_p:a_s] = 1 / sd_p ** 2
        lam_a[a_s:a_r] = 1 / sd_s ** 2
        lam_a[a_r:] = 1 / sd_r ** 2
        b0 = np.zeros(NA)
        base = np.full(n_t * 4, _logit(default_rate))
        if s_.size:
            num = np.bincount(t_ * 4 + su, w_ * y_, n_t * 4)
            den = np.bincount(t_ * 4 + su, w_ * n_, n_t * 4)
            have = (den > 0) & (num > 0)
            base[have] = _logit(num[have] / den[have])
        b0[:a_g] = base
        tm = []
        if s_.size:
            Kk = s_.size
            cols = np.stack([a_mu + t_ * 4 + su, a_g + group[s_], a_p + s_, a_s + s_ * 4 + su, a_r + r_], 1)
            X, XT = _csr(np.repeat(np.arange(Kk), 5), cols.reshape(-1), np.tile([1., 1, 1, 1, -1], Kk), (Kk, NA))
            tm.append((X, XT, y_, n_, w_))
        bb = _fit_logistic(tm, lam_a, b0, prm.maxiter)
        gmean = bb[a_g:a_p]
        lv = gmean[group][:, None] + bb[a_p:a_s][:, None] + bb[a_s:a_r].reshape(P, 4)
        return bb[:a_g].reshape(n_t, 4), gmean, lv, bb[a_r:]

    amu, mA, ace, ace_ret = rate_model("ace", prm.sd_ace, prm.sd_ace_surf, prm.sd_ace_ret, prm.phi_ace, 0.07)
    dmu, mD, dfl, df_ret = rate_model("df", prm.sd_df, prm.sd_df_surf, prm.sd_df_ret, prm.phi_df, 0.035)

    # ---------------- Elo ----------------
    use = np.ones(m, bool) if prm.elo_use_retired else ~ret
    rr = _col(df, "round", "").astype(str).map(ROUND_RANK).fillna(6).to_numpy()
    trn = _col(df, "tourney", "").astype(str).to_numpy()
    order = np.lexsort((rr, trn, dates.to_numpy()))
    order = order[use[order]]
    elo_all, elo_surf = _elo(order.tolist(), wi.tolist(), li.tolist(), s_idx.tolist(), P, prm)

    last_date = np.full(P, np.datetime64("NaT"), "datetime64[ns]")
    if m:
        dv = dates.to_numpy()
        tmp = pd.Series(np.concatenate([dv, dv])).groupby(codes).max()
        last_date[tmp.index.to_numpy()] = tmp.to_numpy()

    return Ratings(
        params=prm, asof=str(asof_ts.date()), tours=tours, players=np.asarray(uniq),
        key_index=key_index, name_index=name_index, group=group,
        mu=mu, mS=mS, mR=mR, serve=serve, ret=retn,
        amu=amu, mA=mA, ace=ace, ace_ret=ace_ret,
        dmu=dmu, mD=mD, df=dfl, df_ret=df_ret,
        elo_all=elo_all, elo_surf=elo_surf,
        n_matches=n_matches, n_eff=n_eff, confidence=confidence, last_date=last_date,
        retire_rate=retire_rate, retire_base=retire_base, c_games=c_g,
        n_rows_used=int(m), n_serve_obs=int(K), n_games_obs=int(g_ok.sum()),
    )


def params_dict(r: Ratings):
    return asdict(r.params)
