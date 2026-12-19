"""Per-stat gradient-boosted models + calibrated outcome distributions.

Mean: HistGradientBoosting (Poisson loss for counting stats, squared error for MIN / fantasy pts).
Minutes: after the MIN model, each team's projected rotation is scaled UP (never down, at most +15%) when it
         sums to less than the minutes such a rotation really plays (~241 incl. overtime, fit on unseen games).
Spread: negative binomial for counting stats (dispersion fit on a held-out slice),
        normal with mean-dependent sigma for MIN and FPTS.
That gives P(over line), floor (10th pct) and ceiling (90th pct) for every projection.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.ensemble import HistGradientBoostingRegressor

from config import COUNT_TARGETS, MODEL_DIR, MODEL_PARAMS, TARGETS


LOW_COUNT = {"BLK", "STL", "STOCKS", "FG3M", "TOV"}


def _hgb(target):
    loss = "poisson" if target in COUNT_TARGETS else "squared_error"
    params = dict(MODEL_PARAMS)
    if target in LOW_COUNT:  # noisy 0-3 stats: simpler trees, more data per leaf, slower learning
        params.update(max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=3.0, learning_rate=0.03)
    return HistGradientBoostingRegressor(loss=loss, **params)


MIN_TIERS = [0, 18, 26, 32, 99]   # projected-minutes tiers: bench players are far more random


def _tier(minutes):
    m = np.asarray(minutes, float)
    return np.clip(np.searchsorted(MIN_TIERS, m, side="right") - 1, 0, len(MIN_TIERS) - 2)


def _nb_k(y, mu):
    best, bk = np.inf, 1e4
    for k in np.logspace(-0.5, 3.5, 80):
        nll = -st.nbinom.logpmf(np.round(y), k, k / (k + mu)).mean()
        if nll < best:
            best, bk = nll, k
    return float(bk)


def _calibrate(disp, y, mu, minutes):
    """Per-tier dispersion + a Platt (logistic) correction learned on unseen games, so a
    model '70%' actually lands ~70% of the time (checked on lines around the projection)."""
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 0.05, None)
    t = _tier(minutes)
    kt = [(_nb_k(y[t == i], mu[t == i]) if (t == i).sum() >= 300 else disp["k"]) for i in range(len(MIN_TIERS) - 1)]
    disp = dict(disp, tiers=MIN_TIERS, kt=kt)
    step = np.maximum(1, np.round(0.12 * mu))
    raw, hit = [], []
    for o in (-2, -1, 0, 1, 2):
        L = np.floor(mu) + 0.5 + o * step
        ok = L > 0
        raw.append(prob_over(disp, mu[ok], L[ok], np.asarray(minutes)[ok], calibrated=False))
        hit.append((y[ok] > L[ok]).astype(float))
    from sklearn.linear_model import LogisticRegression
    r = np.clip(np.concatenate(raw), 1e-4, 1 - 1e-4)
    lr = LogisticRegression(C=1e6).fit(np.log(r / (1 - r))[:, None], np.concatenate(hit))
    disp["pa"], disp["pb"] = float(lr.coef_[0][0]), float(lr.intercept_[0])   # Platt scaling: smooth, no jumps
    return disp


def _fit_dispersion(target, y, mu):
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 0.05, None)
    if target in COUNT_TARGETS:
        best, bk = np.inf, 1e4
        for k in np.logspace(-0.5, 3.5, 80):
            nll = -st.nbinom.logpmf(np.round(y), k, k / (k + mu)).mean()
            if nll < best:
                best, bk = nll, k
        return {"kind": "nb", "k": float(bk)}
    r = np.abs(y - mu) * np.sqrt(np.pi / 2)
    b, a = np.polyfit(mu, r, 1)
    return {"kind": "normal", "a": float(max(a, 0.5)), "b": float(max(b, 0.0))}


def _k(disp, mu, minutes):
    if minutes is not None and "kt" in disp:
        return np.asarray(disp["kt"], float)[_tier(minutes)]
    return disp["k"]


def prob_over(disp, mu, line, minutes=None, calibrated=True):
    """P(over the line). On a whole-number line (e.g. 4) landing exactly on it is a push: PrizePicks voids
    the pick and books refund it. So there it returns P(over | not a push) = P(X>L) / (P(X>L) + P(X<L)),
    which is the probability that matters for winning the pick (otherwise pushes count as Less/Under wins)."""
    line = np.asarray(line, float)
    po = _prob_over(disp, mu, line, minutes, calibrated)
    whole = np.isclose(line, np.round(line))
    if disp["kind"] == "nb" and np.any(whole):
        p_ge = _prob_over(disp, mu, line - 0.5, minutes, calibrated)  # P(X >= L)
        cond = po / np.clip(po + (1 - p_ge), 1e-9, None)
        po = np.where(whole, cond, po)
    return po


def _prob_over(disp, mu, line, minutes=None, calibrated=True):
    mu = np.clip(np.asarray(mu, float), 0.05, None)
    line = np.asarray(line, float)
    if disp["kind"] == "nb":
        k = _k(disp, mu, minutes)
        p = st.nbinom.sf(np.floor(line), k, k / (k + mu))
        if calibrated and "pa" in disp:
            r = np.clip(p, 1e-4, 1 - 1e-4)
            p = 1 / (1 + np.exp(-(disp["pa"] * np.log(r / (1 - r)) + disp["pb"])))
        return p
    sd = disp["a"] + disp["b"] * mu
    return st.norm.sf(line, mu, sd)


def implied_over(disp, ref_line, p_ref, line, minutes=None):
    """Market P(over `line`) implied by a sportsbook's fair P(over `ref_line`): find the mean that makes
    the stat's own distribution (uncalibrated: it's the market's view, not ours) match the book, then
    read it at the pick'em line. Same line -> just p_ref."""
    if ref_line is None or p_ref is None or not np.isfinite(float(ref_line)) or not np.isfinite(float(p_ref)):
        return None
    if float(ref_line) == float(line):
        return float(p_ref)
    lo, hi = 0.05, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(prob_over(disp, mid, ref_line, minutes, calibrated=False)) < p_ref:
            lo = mid
        else:
            hi = mid
    return float(prob_over(disp, (lo + hi) / 2, line, minutes, calibrated=False))


def quantile(disp, mu, q, minutes=None):
    mu = np.clip(np.asarray(mu, float), 0.05, None)
    if disp["kind"] == "nb":
        k = _k(disp, mu, minutes)
        return st.nbinom.ppf(q, k, k / (k + mu))
    return st.norm.ppf(q, mu, disp["a"] + disp["b"] * mu)


def baseline(df, target):
    """Simple benchmark: last-10-game average (what most people eyeball)."""
    parts = {"PRA": ["PTS", "REB", "AST"], "PR": ["PTS", "REB"], "PA": ["PTS", "AST"],
             "RA": ["REB", "AST"], "STOCKS": ["STL", "BLK"]}.get(target, [target])
    return sum(df[f"{p}_L10"] for p in parts)


ROT_MIN = 5.0   # projected minutes from which a player counts toward his team's rotation pool
# Only ever scale UP. A pool that projects short (teammates out) really does hand its minutes to whoever
# is left. Scaling DOWN would trust that everyone in tonight's pool plays, and the pool can hold players who
# sit without being on the injury report (DNP-coach's decision, late scratches). On a production-like
# roster that cost more than it gained.
RENORM_CLIP = (1.0, 1.15)


def _team_key(df):
    return df["GAME_ID"].astype(str) + "|" + df["TEAM"].astype(str)


def _rot_sums(df, mu, actual=None):
    rot = np.asarray(mu, float) >= ROT_MIN
    key = _team_key(df)
    s = pd.Series(np.where(rot, mu, 0.0), index=df.index).groupby(key).transform("sum").values
    if actual is None:
        return rot, s
    a = pd.Series(np.where(rot, actual, 0.0), index=df.index).groupby(key).transform("sum").values
    return rot, s, a


def _fit_renorm(df, mu, actual):
    """A team only has 240 minutes. On unseen games, regress the rotation's actual minutes on the
    model's projected rotation total (one point per team game): slope < 1 = pull totals toward
    what a rotation really gets."""
    rot, s, a = _rot_sums(df, mu, actual)
    g = pd.DataFrame({"k": _team_key(df).values, "s": s, "a": a}).drop_duplicates("k")
    g = g[g["s"] > 0]
    b, c = np.polyfit(g["s"], g["a"], 1)
    return float(c), float(b)


def renorm_minutes(df, mu, coef):
    if coef is None:
        return np.asarray(mu, float)
    mu = np.asarray(mu, float)
    rot, s = _rot_sums(df, mu)
    f = np.clip((coef[0] + coef[1] * s) / np.maximum(s, 1.0), *RENORM_CLIP)
    return np.where(rot, mu * f, mu)


class Predictor:
    def __init__(self, features, targets=TARGETS, min_renorm=True):
        self.features, self.targets = list(features), list(targets)
        self.models, self.disp = {}, {}
        self.min_renorm = min_renorm
        self.renorm = None

    def fit(self, df, calib_frac=0.12, verbose=True):
        df = df[df["MIN"] > 0].sort_values("GAME_DATE")
        dates = df["GAME_DATE"].sort_values().unique()
        cut = dates[int(len(dates) * (1 - calib_frac))]
        tr, ca = df[df["GAME_DATE"] < cut], df[df["GAME_DATE"] >= cut]
        live = lambda d: [c for c in self.features if d[c].replace([np.inf, -np.inf], np.nan).nunique() >= 2]  # noqa: E731
        dead = [c for c in self.features if c not in live(df)]
        if dead:  # blank or constant in all the data: crashes the binner, carries no signal
            print("Skipping features with no data:", ", ".join(dead))
            self.features = [c for c in self.features if c not in dead]
        # A new data source (e.g. play-by-play) may only exist in the calibration slice: the calibration
        # model goes without it, the final model (refit on everything) still uses it.
        tr_feats = live(tr)
        ca_min = None
        self.renorm = None
        for t in self.targets:  # MIN comes first, so its projection can set each player's tier
            m = _hgb(t).fit(tr[tr_feats], tr[t])
            mu = np.clip(m.predict(ca[tr_feats]), 0, None)
            if t == "MIN" and self.min_renorm and {"GAME_ID", "TEAM"} <= set(ca.columns):
                self.renorm = _fit_renorm(ca, mu, ca["MIN"].values)
                mu = renorm_minutes(ca, mu, self.renorm)
            self.disp[t] = _fit_dispersion(t, ca[t], mu)
            if t == "MIN":
                ca_min = mu
            elif self.disp[t]["kind"] == "nb" and ca_min is not None:
                self.disp[t] = _calibrate(self.disp[t], ca[t].values, mu, ca_min)
            self.models[t] = _hgb(t).fit(df[self.features], df[t])  # refit on everything
            if verbose:
                print(f"  trained {t:<6} dispersion={self.disp[t]}")
        return self

    def predict(self, df):
        out = pd.DataFrame(index=df.index)
        coef = getattr(self, "renorm", None)     # older saved models have none: no team scaling
        for t in self.targets:
            p = self.models[t].predict(df[self.features])
            if t == "MIN" and coef is not None and {"GAME_ID", "TEAM"} <= set(df.columns):
                p = renorm_minutes(df, np.clip(p, 0, None), coef)   # whole slate in: teams are grouped here
            out[t] = np.clip(p, 0, None) if t != "FPTS" else p
        return out

    def save(self, path=MODEL_DIR):
        path.mkdir(exist_ok=True, parents=True)
        joblib.dump(self, path / "predictor.joblib")
        (path / "dispersion.json").write_text(json.dumps(self.disp, indent=2))

    @staticmethod
    def load(path=MODEL_DIR):
        return joblib.load(path / "predictor.joblib")


def backtest(df, features, test_frac=0.2, targets=TARGETS):
    """Walk-forward style holdout: train on the past, score the most recent slice."""
    df = df[df["MIN"] > 0].sort_values("GAME_DATE")
    dates = df["GAME_DATE"].sort_values().unique()
    cut = dates[int(len(dates) * (1 - test_frac))]
    train, test = df[df["GAME_DATE"] < cut], df[df["GAME_DATE"] >= cut].copy()
    test = test[test["GP_SEASON"] >= 5]  # need some history to have a fair baseline
    p = Predictor(features, targets).fit(train, verbose=False)
    pred = p.predict(test)
    rows = []
    for t in targets:
        y, mu, base = test[t], pred[t], baseline(test, t)
        ok = base.notna()
        y, mu, base = y[ok], mu[ok], base[ok]
        line = np.floor(base) + 0.5  # a synthetic "book line" near the recent average
        po = prob_over(p.disp[t], mu, line, pred.loc[ok[ok].index, "MIN"] if "MIN" in pred else None)
        over = (y > line).astype(float)
        conf = np.abs(po - 0.5) >= 0.10
        hit = ((po > 0.5) == (over == 1))[conf].mean() if conf.any() else np.nan
        rows.append(dict(stat=t, n=len(y), mae_model=np.mean(np.abs(y - mu)),
                         mae_last10=np.mean(np.abs(y - base)),
                         improvement_pct=100 * (1 - np.mean(np.abs(y - mu)) / np.mean(np.abs(y - base))),
                         brier=np.mean((po - over) ** 2), brier_coinflip=0.25,
                         confident_picks=int(conf.sum()), confident_hit_rate=hit))
    return pd.DataFrame(rows), p
