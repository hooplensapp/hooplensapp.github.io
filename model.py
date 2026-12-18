"""Per-stat gradient-boosted models + calibrated outcome distributions.

Mean: HistGradientBoosting (Poisson loss for counting stats, squared error for MIN / fantasy pts).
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
from sklearn.isotonic import IsotonicRegression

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
    """Per-tier dispersion + an isotonic correction learned on unseen games, so a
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
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(np.concatenate(raw), np.concatenate(hit))
    xs, ys = iso.X_thresholds_, iso.y_thresholds_
    if len(xs) > 60:  # keep it small for the app; piecewise-linear is enough
        grid = np.linspace(0, 1, 61)
        xs, ys = grid, iso.predict(grid)
    disp["cx"], disp["cy"] = [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]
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
    mu = np.clip(np.asarray(mu, float), 0.05, None)
    line = np.asarray(line, float)
    if disp["kind"] == "nb":
        k = _k(disp, mu, minutes)
        p = st.nbinom.sf(np.floor(line), k, k / (k + mu))
        if calibrated and "cx" in disp:
            p = np.interp(p, disp["cx"], disp["cy"])
        return p
    sd = disp["a"] + disp["b"] * mu
    return st.norm.sf(line, mu, sd)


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


class Predictor:
    def __init__(self, features, targets=TARGETS):
        self.features, self.targets = list(features), list(targets)
        self.models, self.disp = {}, {}

    def fit(self, df, calib_frac=0.12, verbose=True):
        df = df[df["MIN"] > 0].sort_values("GAME_DATE")
        dates = df["GAME_DATE"].sort_values().unique()
        cut = dates[int(len(dates) * (1 - calib_frac))]
        tr, ca = df[df["GAME_DATE"] < cut], df[df["GAME_DATE"] >= cut]
        ca_min = None
        for t in self.targets:  # MIN comes first, so its projection can set each player's tier
            m = _hgb(t).fit(tr[self.features], tr[t])
            mu = np.clip(m.predict(ca[self.features]), 0, None)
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
        for t in self.targets:
            out[t] = np.clip(self.models[t].predict(df[self.features]), 0, None) \
                if t != "FPTS" else self.models[t].predict(df[self.features])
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
