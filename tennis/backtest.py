"""Walk-forward backtest for the Hoop Lens tennis prop model (SPEC section 4).

Run:
    python -m tennis.backtest --data data/tennis/matches.csv.gz \
        --start 2023-01 --end 2025-12 --out output/

For every month M in [start, end]:
  1. fit(history = all rows dated strictly before the 1st of M, asof = M-01)
     (asserted: max training date < month start, so the model never sees M or later)
  2. predict every completed, non-walkover singles match in M at tour level
     (G, M, A, F; add Challengers with --include-challengers), with n sims
  3. score it.

Scoring (all split by tour / surface / level / best_of):
  * match winner vs de-vigged closing odds: log loss, Brier, logit blends, flat-stake ROI
    at edge thresholds, bootstrap 90% CIs on ROI and log-loss difference
  * prop calibration vs synthetic, model-independent lines (player's trailing-10 average,
    rounded to .5, i.e. how DFS sites roughly set lines): reliability table, ECE,
    hit rate of >=58% picks, MAE/CRPS vs a naive trailing baseline
  * total_games vs the market total_games_line when that column exists
  * coverage: full serve stats vs results-only per year/tour

Outputs <out>/tennis_backtest.json and <out>/tennis_backtest.md (verdict at the top).

Interfaces consumed (SPEC sections 1-2): tennis.model.fit, Ratings.predict,
tennis.props.prob_over (+ optional tennis.props.predict_props), tennis.rules.fantasy_score.
Missing optional pieces are detected at runtime and reported, never crash the run.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- constants
TOUR_LEVELS = ("G", "M", "A", "F")
CHALLENGER_LEVEL = "C"
PLAYER_STATS = ("games_won", "aces", "dfs", "bp_won", "fantasy")   # per player side
MATCH_STATS = ("total_games",)                                      # per match
ALL_PROP_STATS = PLAYER_STATS + MATCH_STATS
PICK_THRESHOLD = 0.58          # PrizePicks 54.2% break-even + ~4% edge
BREAK_EVEN = 0.542             # PrizePicks 5/6-pick flex style break-even per leg
BLEND_WEIGHTS = (0.2, 0.35, 0.5)   # weight on the MODEL in the logit blend
EDGE_THRESHOLDS = (0.02, 0.04, 0.06)
SPLIT_COLS = ("tour", "surface", "level", "best_of")
SMALL_N_WINNER = 300
SMALL_N_PICKS = 100
SERVE_COLS = ("ace", "df", "svpt", "first_in", "first_won", "second_won", "sv_gms",
              "bp_saved", "bp_faced")
NUMERIC_COLS = ([f"{s}_{c}" for s in ("w", "l") for c in SERVE_COLS]
                + [f"{s}_{c}" for s in ("w", "l") for c in ("games", "sets", "tb_won")]
                + ["w_odds", "l_odds", "total_games_line", "best_of", "retired",
                   "walkover", "indoor"])
ROUND_RANK = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "ER": 4, "R128": 5, "R64": 6,
              "R32": 7, "R16": 8, "RR": 9, "QF": 10, "SF": 11, "BR": 12, "F": 13}
EPS = 1e-6


# ============================================================================= metrics
# Pure functions, unit-tested in tests/test_tennis_backtest.py.

def clip_p(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def log_loss(p, y) -> float:
    """Mean binary log loss (natural log). p = P(y=1)."""
    p = clip_p(p)
    y = np.asarray(y, dtype=float)
    if len(p) == 0:
        return float("nan")
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def log_loss_vec(p, y) -> np.ndarray:
    p = clip_p(p)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(p) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def devig_proportional(odds_a, odds_b) -> Tuple[np.ndarray, np.ndarray]:
    """Proportional (multiplicative) de-vig of a 2-way decimal-odds market.
    Returns fair probabilities (p_a, p_b) summing to 1. Invalid odds (<=1, NaN) -> NaN."""
    oa = np.asarray(odds_a, dtype=float)
    ob = np.asarray(odds_b, dtype=float)
    valid = (oa > 1) & (ob > 1) & np.isfinite(oa) & np.isfinite(ob)
    with np.errstate(divide="ignore", invalid="ignore"):
        ia = np.where(valid, 1.0 / oa, np.nan)
        ib = np.where(valid, 1.0 / ob, np.nan)
        tot = ia + ib
        return ia / tot, ib / tot


def logit(p):
    p = clip_p(p)
    return np.log(p / (1 - p))


def logit_blend(p_model, p_market, w: float) -> np.ndarray:
    """Blend in logit space: w * logit(model) + (1-w) * logit(market)."""
    z = w * logit(p_model) + (1 - w) * logit(p_market)
    return 1.0 / (1.0 + np.exp(-z))


def flat_stake_bets(p_model, p_market, odds_a, odds_b, y, threshold: float) -> Dict[str, Any]:
    """Bet 1 unit on the side the model favours relative to the de-vigged market when
    |edge| = |p_model - p_market| > threshold, at that side's closing decimal odds.
    p_* are P(side a wins); y = 1 if side a won. Returns per-bet profits and summary."""
    pm = np.asarray(p_model, dtype=float)
    pk = np.asarray(p_market, dtype=float)
    oa = np.asarray(odds_a, dtype=float)
    ob = np.asarray(odds_b, dtype=float)
    y = np.asarray(y, dtype=float)
    edge = pm - pk
    bet_a = edge > threshold
    bet_b = (-edge) > threshold
    profits = np.concatenate([
        np.where(y[bet_a] == 1, oa[bet_a] - 1.0, -1.0),
        np.where(y[bet_b] == 0, ob[bet_b] - 1.0, -1.0),
    ])
    n = int(len(profits))
    return {
        "threshold": threshold,
        "n_bets": n,
        "n_bets_on_favourite_side_a": int(bet_a.sum()),
        "profit_units": float(profits.sum()) if n else 0.0,
        "roi": float(profits.mean()) if n else float("nan"),
        "win_rate": float((profits > 0).mean()) if n else float("nan"),
        "avg_odds": float(np.concatenate([oa[bet_a], ob[bet_b]]).mean()) if n else float("nan"),
        "_profits": profits,
    }


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.10, seed: int = 0,
                 stat: Callable = np.mean) -> Tuple[float, float]:
    """Percentile bootstrap CI of stat(values). Returns (lo, hi); NaN if < 2 values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2 or n_boot <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    if stat is np.mean:
        # fast path: resample in blocks to bound memory
        out = np.empty(n_boot)
        block = max(1, int(2_000_000 // max(len(v), 1)))
        i = 0
        while i < n_boot:
            b = min(block, n_boot - i)
            idx = rng.integers(0, len(v), size=(b, len(v)))
            out[i:i + b] = v[idx].mean(axis=1)
            i += b
    else:
        out = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return (float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2)))


def wilson_ci(k: int, n: int, z: float = 1.6449) -> Tuple[float, float]:
    """Wilson score interval (default 90%)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def reliability_table(p, y, n_bins: int = 10) -> Tuple[List[Dict[str, Any]], float]:
    """Equal-width bins on [0,1]. Returns (table, ECE) where
    ECE = sum_b (n_b / N) * |mean_pred_b - mean_obs_b|."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    N = len(p)
    rows = []
    if N == 0:
        return rows, float("nan")
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    b = np.maximum(b, 0)
    ece = 0.0
    for i in range(n_bins):
        sel = b == i
        n = int(sel.sum())
        if n == 0:
            rows.append({"bin": f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}", "n": 0,
                         "mean_pred": None, "obs_rate": None})
            continue
        mp, mo = float(p[sel].mean()), float(y[sel].mean())
        ece += n / N * abs(mp - mo)
        rows.append({"bin": f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}", "n": n,
                     "mean_pred": mp, "obs_rate": mo})
    return rows, float(ece)


def expected_calibration_error(p, y, n_bins: int = 10) -> float:
    return reliability_table(p, y, n_bins)[1]


def prob_over_ref(arr, line: float) -> float:
    """Reference PrizePicks semantics: whole-number line -> push voided -> P(X>L | X!=L);
    half line -> P(X>L). NaN if every sample is a push / no samples."""
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float("nan")
    over = float((a > line).sum())
    under = float((a < line).sum())
    if over + under == 0:
        return float("nan")
    return over / (over + under)


def over_outcome(actual: float, line: float) -> float:
    """1 if over, 0 if under, NaN if push (actual == line) or unknown."""
    if actual is None or line is None or not np.isfinite(actual) or not np.isfinite(line):
        return float("nan")
    if actual > line:
        return 1.0
    if actual < line:
        return 0.0
    return float("nan")


def round_half(x):
    """Round to the nearest 0.5, halves rounded up (1.25 -> 1.5, 1.24 -> 1.0)."""
    return np.floor(np.asarray(x, dtype=float) * 2 + 0.5) / 2


def crps_samples(samples, y: float) -> float:
    """CRPS of an ensemble/sample forecast: E|X-y| - 0.5 E|X-X'| (lower is better).
    For a single point forecast it reduces to |x - y|."""
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0 or not np.isfinite(y):
        return float("nan")
    xs = np.sort(x)
    t1 = np.abs(xs - y).mean()
    i = np.arange(1, n + 1)
    e_xx = 2.0 * np.sum((2 * i - n - 1) * xs) / (n * n)   # = E|X - X'|
    return float(t1 - 0.5 * e_xx)


# ============================================================================= data
def _parse_score(score: str):
    """Fallback score parser -> (w_games, l_games, w_sets, l_sets, w_tb, l_tb) or NaNs.
    Only used when the derived SPEC columns are missing. A set counts as won only if it was
    completed (6+ games with a 2-game lead, or 7-6); a [10-8] match tiebreak counts as a set
    and as 1 game, matching common DFS grading."""
    nan6 = (np.nan,) * 6
    if not isinstance(score, str) or not score.strip():
        return nan6
    wg = lg = ws = ls = wt = lt = 0
    found = False
    for tok in score.split():
        mtb = re.match(r"^\[(\d+)-(\d+)\]$", tok)
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", tok)
        if mtb:
            a, b = int(mtb.group(1)), int(mtb.group(2))
            found = True
            if a != b:
                wg, lg = wg + (a > b), lg + (b > a)
                ws, ls = ws + (a > b), ls + (b > a)
            continue
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        found = True
        wg += a
        lg += b
        if {a, b} == {7, 6}:
            wt += a > b
            lt += b > a
        if (max(a, b) >= 6 and abs(a - b) >= 2) or {a, b} == {7, 6}:
            ws += a > b
            ls += b > a
    return (wg, lg, ws, ls, wt, lt) if found else nan6


def load_matches(path_or_df) -> Tuple[pd.DataFrame, List[str]]:
    """Load the SPEC section-1 table; add any missing columns as NaN; return (df, notes)."""
    notes: List[str] = []
    df = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df, low_memory=False)
    if "date" not in df.columns:
        raise ValueError("matches table has no 'date' column")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad = df["date"].isna().sum()
    if bad:
        notes.append(f"dropped {bad} rows with unparseable dates")
        df = df[df["date"].notna()].copy()
    for c in ("tour", "tourney", "level", "surface", "round", "w_name", "l_name", "score", "odds_src", "src"):
        if c not in df.columns:
            df[c] = np.nan
            if c in ("tour", "level", "surface"):
                notes.append(f"column '{c}' missing: filled with NaN")
    df["tour"] = df["tour"].astype(str).str.lower()
    for c in NUMERIC_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for side in ("w", "l"):
        if f"{side}_id" not in df.columns or df[f"{side}_id"].isna().all():
            df[f"{side}_id"] = df[f"{side}_name"]
        df[f"{side}_id"] = df[f"{side}_id"].astype(str)
    if df["best_of"].isna().any():
        n = int(df["best_of"].isna().sum())
        df["best_of"] = df["best_of"].fillna(np.where((df["level"] == "G") & (df["tour"] == "atp"), 5, 3))
        notes.append(f"best_of missing on {n} rows: inferred (ATP Slams=5, else 3)")
    df["best_of"] = df["best_of"].astype(int)
    df["retired"] = df["retired"].fillna(0)
    df["walkover"] = df["walkover"].fillna(0)
    # derived games/sets from score if absent
    need = df["w_games"].isna() & df["score"].notna()
    if need.any():
        parsed = np.array([_parse_score(s) for s in df.loc[need, "score"]], dtype=float)
        if len(parsed):
            for j, c in enumerate(("w_games", "l_games", "w_sets", "l_sets", "w_tb_won", "l_tb_won")):
                df.loc[need, c] = parsed[:, j]
            notes.append(f"derived games/sets from raw score on {int(need.sum())} rows")
    df["round_rank"] = df["round"].map(ROUND_RANK).fillna(9).astype(int)
    df = df.sort_values(["date", "round_rank"], kind="mergesort").reset_index(drop=True)
    df["_key"] = (df["date"].values.astype("datetime64[D]").astype(np.int64) * 16 + df["round_rank"]).astype(np.int64)
    return df, notes


def add_side_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-side actual prop stats (PrizePicks style) for winner (w) and loser (l)."""
    for s, o in (("w", "l"), ("l", "w")):
        df[f"{s}_x_games_won"] = df[f"{s}_games"]
        df[f"{s}_x_aces"] = df[f"{s}_ace"]
        df[f"{s}_x_dfs"] = df[f"{s}_df"]
        df[f"{s}_x_bp_won"] = df[f"{o}_bp_faced"] - df[f"{o}_bp_saved"]
        df[f"{s}_x_total_games"] = df["w_games"] + df["l_games"]
    return df


def add_fantasy_actuals(df: pd.DataFrame, fs: Callable, params: List[str]) -> Optional[str]:
    """Actual fantasy score per side via tennis.rules.fantasy_score on the box-score columns.
    Returns an error note, or None on success. NaN where inputs (aces/dfs) are unknown."""
    try:
        for s, o in (("w", "l"), ("l", "w")):
            vals = _fantasy_inputs(df[f"{s}_games"].values, df[f"{o}_games"].values,
                                   df[f"{s}_sets"].values, df[f"{o}_sets"].values,
                                   df[f"{s}_ace"].values, df[f"{s}_df"].values,
                                   df[f"{s}_x_bp_won"].values, df[f"{s}_tb_won"].values)
            vals["won_match"] = np.full(len(df), s == "w")
            vals["straight_sets"] = vals["won_match"] & (df[f"{o}_sets"].values == 0)
            v = np.asarray(_fantasy_from_values(fs, params, vals), dtype=float)
            if v.shape != (len(df),):
                return f"fantasy_score returned shape {v.shape}, expected ({len(df)},): fantasy skipped"
            df[f"{s}_x_fantasy"] = v
        return None
    except Exception as e:
        return f"fantasy_score failed on actual box scores ({type(e).__name__}: {e}): fantasy skipped"


def full_serve_stats_mask(df: pd.DataFrame) -> pd.Series:
    cols = [f"{s}_{c}" for s in ("w", "l") for c in ("ace", "df", "svpt", "bp_saved", "bp_faced")]
    return df[cols].notna().all(axis=1)


def coverage_table(df: pd.DataFrame, levels: Sequence[str]) -> List[Dict[str, Any]]:
    d = df[df["level"].isin(levels) & (df["walkover"] != 1)]
    if d.empty:
        return []
    full = full_serve_stats_mask(d)
    g = pd.DataFrame({
        "year": d["date"].dt.year, "tour": d["tour"], "full": full,
        "odds": d["w_odds"].notna() & d["l_odds"].notna(),
        "tgl": d["total_games_line"].notna(),
        "score": d["w_games"].notna(),
    })
    out = []
    for (yr, tour), x in g.groupby(["year", "tour"], sort=True):
        n = len(x)
        out.append({"year": int(yr), "tour": tour, "matches": n,
                    "full_serve_stats": int(x["full"].sum()),
                    "results_only": int((~x["full"]).sum()),
                    "pct_full": round(100 * x["full"].mean(), 1),
                    "with_score_games": int(x["score"].sum()),
                    "with_closing_odds": int(x["odds"].sum()),
                    "with_total_games_line": int(x["tgl"].sum())})
    return out


# ============================================================================= trailing lines
def trailing_features(df: pd.DataFrame, eval_idx: np.ndarray, window: int = 10,
                      min_n: int = 5) -> Dict[Tuple[int, str, str], np.ndarray]:
    """Model-independent synthetic lines. For each eval row and side (w/l) and stat, the
    player's previous `window` non-missing values strictly before this match (ordering key =
    date then round; equal keys excluded so nothing from the same slot leaks), any surface
    and any level. Returns {(row_index, side, stat): last_values array} for players with at
    least `min_n` prior values. Everything here comes from data dated before the match."""
    stats = tuple(st for st in ("games_won", "aces", "dfs", "bp_won", "total_games", "fantasy")
                  if f"w_x_{st}" in df.columns)
    long = []
    for s in ("w", "l"):
        part = pd.DataFrame({"row": df.index.values, "side": s, "pid": df[f"{s}_id"].values,
                             "key": df["_key"].values})
        for st in stats:
            part[st] = df[f"{s}_x_{st}"].values
        long.append(part)
    long = pd.concat(long, ignore_index=True)
    eval_set = set(int(i) for i in eval_idx)
    ev = long[long["row"].isin(eval_set)]
    out: Dict[Tuple[int, str, str], np.ndarray] = {}
    hist_by_pid = {pid: g.sort_values("key", kind="mergesort") for pid, g in
                   long[long["pid"].isin(set(ev["pid"]))].groupby("pid", sort=False)}
    offs = np.arange(window, 0, -1)
    for pid, evg in ev.groupby("pid", sort=False):
        h = hist_by_pid[pid]
        ekeys = evg["key"].values
        for st in stats:
            hv = h[st].values
            ok = np.isfinite(hv)
            if ok.sum() < min_n:
                continue
            hk, hv = h["key"].values[ok], hv[ok]
            idx = np.searchsorted(hk, ekeys, side="left")     # strictly-before
            win = idx[:, None] - offs[None, :]                 # (m, window)
            valid = win >= 0
            vals = np.where(valid, hv[np.clip(win, 0, None)], np.nan)
            cnt = valid.sum(axis=1)
            for j, (r, sd) in enumerate(zip(evg["row"].values, evg["side"].values)):
                if cnt[j] >= min_n:
                    v = vals[j]
                    out[(int(r), sd, st)] = v[np.isfinite(v)]
    return out


# ============================================================================= model adapter
class ModelAdapter:
    """Wraps the real (or stub) model per SPEC section 2. Discovers optional pieces."""

    def __init__(self):
        self.notes: List[str] = []
        from tennis.model import fit  # noqa: required
        self.fit = fit
        self.prob_over = None
        self.predict_props = None
        try:
            from tennis import props as _props
            self.prob_over = getattr(_props, "prob_over", None)
            self.predict_props = getattr(_props, "predict_props", None)
        except Exception as e:  # pragma: no cover
            self.notes.append(f"tennis.props not importable ({type(e).__name__}: {e})")
        if self.prob_over is None:
            for mod in ("tennis.sim", "tennis.model"):
                try:
                    m = __import__(mod, fromlist=["prob_over"])
                    if hasattr(m, "prob_over"):
                        self.prob_over = m.prob_over
                        self.notes.append(f"prob_over taken from {mod}")
                        break
                except Exception:
                    pass
        if self.prob_over is None:
            self.prob_over = prob_over_ref
            self.notes.append("prob_over not found in tennis.props: using backtest reference implementation")
        self.fantasy_score = None
        self.fantasy_params: List[str] = []
        try:
            from tennis.rules import fantasy_score
            self.fantasy_score = fantasy_score
            self.fantasy_params = list(inspect.signature(fantasy_score).parameters)
        except Exception as e:
            self.notes.append(f"tennis.rules.fantasy_score unavailable ({type(e).__name__}): fantasy stat skipped")
        self._predict_path: Optional[str] = None

    def predict(self, ratings, p_a, p_b, surface, best_of, tour, n, seed) -> Dict[str, Any]:
        if self.predict_props is not None and self._predict_path in (None, "props"):
            try:
                pred = self.predict_props(ratings, p_a, p_b, surface=surface, best_of=best_of,
                                          tour=tour, n=n, seed=seed)
                if isinstance(pred, dict) and "p_win_a" in pred:
                    self._predict_path = "props"
                    flat = pred.get("pred")          # real props module: flat sample arrays live here
                    if isinstance(flat, dict) and "p_win_a" in flat:
                        return flat
                    return pred
            except TypeError:
                pass
            if self._predict_path is None:
                self._predict_path = "ratings"
                self.notes.append("tennis.props.predict_props signature not compatible: "
                                  "using Ratings.predict")
        self._predict_path = self._predict_path or "ratings"
        return ratings.predict(p_a, p_b, surface, best_of, tour, n=n, seed=seed)


def get_samples(pred: Dict[str, Any], stat: str, side: Optional[str] = None):
    """Find a stat's sample array in a prediction dict, tolerant of key layouts:
    'games_won_a', pred['a']['games_won'], 'a_games_won', or match-level 'total_games'."""
    keys = [stat] if side is None else [f"{stat}_{side}", f"{side}_{stat}"]
    for k in keys:
        if k in pred and pred[k] is not None:
            v = pred[k]
            if isinstance(v, dict):
                v = v.get("dist", v.get("samples"))
                if v is None:
                    continue
            return np.asarray(v, dtype=float).ravel()
    if side is not None and isinstance(pred.get(side), dict) and stat in pred[side]:
        v = pred[side][stat]
        if isinstance(v, dict):            # predict_props layout: {"dist": samples, "mean": ...}
            v = v.get("dist", v.get("samples"))
            if v is None:
                return None
        return np.asarray(v, dtype=float).ravel()
    return None


def _fantasy_from_values(fs: Callable, params: List[str], vals: Dict[str, Any]):
    kwargs = {}
    for p in params:
        if p in vals:
            kwargs[p] = vals[p]
        else:
            sig = inspect.signature(fs).parameters[p]
            if sig.default is inspect.Parameter.empty and sig.kind not in (
                    inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                raise KeyError(p)
    return fs(**kwargs)


def _fantasy_inputs(gw, gl, sw, sl, ace, df_, bpw, tbw, bp_lost=None):
    won = np.asarray(sw) > np.asarray(sl)
    return {"games_won": gw, "games_lost": gl, "sets_won": sw, "sets_lost": sl,
            "aces": ace, "dfs": df_, "double_faults": df_, "won_match": won,
            "straight_sets": won & (np.asarray(sl) == 0), "bp_won": bpw, "breaks": bpw,
            "tb_won": tbw, "tiebreaks_won": tbw}


# ============================================================================= worker
_STATE: Dict[str, Any] = {}


def _predict_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Predict one match and reduce to scalar metrics (no sample arrays leave the worker)."""
    ad: ModelAdapter = _STATE["adapter"]
    ratings = _STATE["ratings"]
    t0 = time.perf_counter()
    try:
        pred = ad.predict(ratings, task["p_a"], task["p_b"], task["surface"], task["best_of"],
                          task["tour"], task["n"], task["seed"])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "row": task["row"]}
    p_win = float(pred.get("p_win_a", np.nan))
    res = {"row": task["row"], "p_win_a": p_win, "dt": 0.0, "props": [],
           "missing_stats": []}
    for k in ("n_matches_a", "n_matches_b", "confidence"):
        v = pred.get(k)
        if isinstance(v, (int, float, np.floating, np.integer)):
            res[k] = float(v)
    nm = pred.get("n_matches")
    if isinstance(nm, (tuple, list)) and len(nm) == 2:
        res["n_matches_a"], res["n_matches_b"] = float(nm[0]), float(nm[1])

    # fantasy samples: from pred, or computed via rules from the sample arrays
    if ad.fantasy_score is not None:
        for sd, od in (("a", "b"), ("b", "a")):
            if get_samples(pred, "fantasy", sd) is None:
                try:
                    g = {k: get_samples(pred, k, x) for k, x in (("games_won", sd), ("sets_won", sd),
                         ("aces", sd), ("dfs", sd), ("bp_won", sd), ("tb_won", sd))}
                    go, so = get_samples(pred, "games_won", od), get_samples(pred, "sets_won", od)
                    if all(v is not None for v in (g["games_won"], g["sets_won"], go, so)):
                        vals = _fantasy_inputs(g["games_won"], go, g["sets_won"], so, g["aces"],
                                               g["dfs"], g["bp_won"], g["tb_won"])
                        pred[f"fantasy_{sd}"] = np.asarray(
                            _fantasy_from_values(ad.fantasy_score, ad.fantasy_params, vals), dtype=float)
                except Exception:
                    pass

    for item in task["props"]:
        samples = get_samples(pred, item["stat"], item["side"])
        if samples is None or len(samples) == 0:
            res["missing_stats"].append(item["stat"])
            continue
        actual = item["actual"]
        rec = {"stat": item["stat"], "side": item["side"], "actual": actual,
               "line_src": item["line_src"], "line": item["line"]}
        if item["line"] is not None and np.isfinite(item["line"]):
            rec["p_over"] = float(ad.prob_over(samples, item["line"]))
            rec["outcome"] = over_outcome(actual, item["line"])
        rec["model_mean"] = float(np.nanmean(samples))
        rec["model_median"] = float(np.nanmedian(samples))
        rec["model_crps"] = crps_samples(samples, actual)
        if item.get("naive_vals") is not None:
            nv = np.asarray(item["naive_vals"], dtype=float)
            rec["naive_point"] = float(nv.mean())
            rec["naive_crps"] = crps_samples(nv, actual)
        res["props"].append(rec)
    res["dt"] = time.perf_counter() - t0
    return res


# ============================================================================= task building
def train_slice(df: pd.DataFrame, month_start: pd.Timestamp) -> pd.DataFrame:
    """History visible to the model for month M: strictly before the 1st of M. Leakage guard."""
    hist = df[df["date"] < month_start]
    if len(hist):
        assert hist["date"].max() < month_start, "LEAK: training data reaches the eval month"
    return hist


def eligible_mask(df: pd.DataFrame, levels: Sequence[str]) -> pd.Series:
    m = df["level"].isin(levels) & (df["walkover"] != 1)
    m &= df["w_id"].notna() & df["l_id"].notna() & (df["w_id"] != "nan") & (df["l_id"] != "nan")
    m &= ~df["w_name"].astype(str).str.contains("/", regex=False)   # doubles guard
    return m


def build_tasks(df: pd.DataFrame, rows: np.ndarray, trail: Dict, n_sims: int, seed: int,
                props_include_retired: bool, rng: np.random.Generator) -> List[Dict[str, Any]]:
    player_stats = [st for st in PLAYER_STATS if f"w_x_{st}" in df.columns]
    tasks = []
    for r in rows:
        row = df.loc[r]
        flip = bool(rng.integers(0, 2))                # random orientation: a is winner or loser
        a, b = ("l", "w") if flip else ("w", "l")
        task = {"row": int(r), "p_a": row[f"{a}_id"], "p_b": row[f"{b}_id"],
                "surface": row["surface"], "best_of": int(row["best_of"]), "tour": row["tour"],
                "n": n_sims, "seed": int(seed + r), "y": 0 if flip else 1, "props": []}
        prop_ok = props_include_retired or row["retired"] != 1
        if prop_ok:
            for sd, src in (("a", a), ("b", b)):
                for st in player_stats:
                    act = row[f"{src}_x_{st}"]
                    if not np.isfinite(act):
                        continue
                    nv = trail.get((int(r), src, st))
                    task["props"].append({
                        "stat": st, "side": sd, "actual": float(act), "line_src": "trailing10",
                        "line": float(round_half(nv.mean())) if nv is not None else None,
                        "naive_vals": nv})
            tg = row["w_x_total_games"]
            if np.isfinite(tg):
                nw, nl = trail.get((int(r), "w", "total_games")), trail.get((int(r), "l", "total_games"))
                if nw is not None and nl is not None:
                    line = float(round_half((nw.mean() + nl.mean()) / 2))
                    nv = np.concatenate([nw, nl])
                else:
                    line, nv = None, None
                task["props"].append({"stat": "total_games", "side": None, "actual": float(tg),
                                      "line_src": "trailing10", "line": line, "naive_vals": nv})
                mkt = row["total_games_line"]
                if np.isfinite(mkt):
                    task["props"].append({"stat": "total_games", "side": None, "actual": float(tg),
                                          "line_src": "market", "line": float(mkt), "naive_vals": None})
        tasks.append(task)
    return tasks


# ============================================================================= aggregation
def winner_metrics(w: pd.DataFrame, n_boot: int, seed: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_matches": int(len(w))}
    if len(w) == 0:
        return out
    out["model_log_loss_all"] = log_loss(w["p_model"], w["y"])
    out["model_brier_all"] = brier(w["p_model"], w["y"])
    out["model_accuracy_all"] = float(((w["p_model"] > 0.5) == (w["y"] == 1)).mean())
    wo = w[w["p_mkt"].notna()]
    out["n_with_odds"] = int(len(wo))
    out["small_sample"] = bool(len(wo) < SMALL_N_WINNER)
    if len(wo) == 0:
        return out
    y = wo["y"].values
    pm, pk = wo["p_model"].values, wo["p_mkt"].values
    out["model_log_loss"] = log_loss(pm, y)
    out["market_log_loss"] = log_loss(pk, y)
    out["model_brier"] = brier(pm, y)
    out["market_brier"] = brier(pk, y)
    out["model_accuracy"] = float(((pm > 0.5) == (y == 1)).mean())
    out["market_accuracy"] = float(((pk > 0.5) == (y == 1)).mean())
    d = log_loss_vec(pm, y) - log_loss_vec(pk, y)
    out["ll_diff_model_minus_market"] = float(d.mean())
    out["ll_diff_ci90"] = bootstrap_ci(d, n_boot, seed=seed)
    out["blends"] = []
    for wt in BLEND_WEIGHTS:
        pb = logit_blend(pm, pk, wt)
        db = log_loss_vec(pb, y) - log_loss_vec(pk, y)
        out["blends"].append({"w_model": wt, "log_loss": log_loss(pb, y), "brier": brier(pb, y),
                              "ll_diff_vs_market": float(db.mean()),
                              "ll_diff_ci90": bootstrap_ci(db, n_boot, seed=seed + 1)})
    out["roi"] = []
    for th in EDGE_THRESHOLDS:
        r = flat_stake_bets(pm, pk, wo["odds_a"].values, wo["odds_b"].values, y, th)
        prof = r.pop("_profits")
        r["roi_ci90"] = bootstrap_ci(prof, n_boot, seed=seed + 2)
        r["small_sample"] = bool(r["n_bets"] < SMALL_N_PICKS)
        out["roi"].append(r)
    out["avg_overround"] = float(wo["overround"].mean())
    return out


def prop_metrics(p: pd.DataFrame, n_boot: int, seed: int, with_table: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": int(len(p))}
    if len(p) == 0:
        return out
    lp = p[p["line"].notna() & p["p_over"].notna()] if "p_over" in p else p.iloc[:0]
    out["n_with_line"] = int(len(lp))
    if len(lp):
        out["push_rate"] = float(lp["outcome"].isna().mean())
        g = lp[lp["outcome"].notna()]
        out["n_graded"] = int(len(g))
        if len(g):
            tbl, ece = reliability_table(g["p_over"], g["outcome"])
            out["ece"] = ece
            if with_table:
                out["reliability"] = tbl
            out["over_rate"] = float(g["outcome"].mean())
            out["mean_p_over"] = float(g["p_over"].mean())
            out["brier_p_over"] = brier(g["p_over"], g["outcome"])
            out["brier_coinflip"] = 0.25
            out["log_loss_p_over"] = log_loss(g["p_over"], g["outcome"])
            ov = g[g["p_over"] >= PICK_THRESHOLD]
            un = g[g["p_over"] <= 1 - PICK_THRESHOLD]
            k_ov, k_un = int(ov["outcome"].sum()), int((un["outcome"] == 0).sum())
            n_pk = len(ov) + len(un)
            out["picks"] = {
                "threshold": PICK_THRESHOLD, "break_even": BREAK_EVEN,
                "n_over": int(len(ov)), "hit_over": (k_ov / len(ov)) if len(ov) else None,
                "n_under": int(len(un)), "hit_under": (k_un / len(un)) if len(un) else None,
                "n": n_pk, "hit_rate": ((k_ov + k_un) / n_pk) if n_pk else None,
                "hit_ci90": wilson_ci(k_ov + k_un, n_pk),
                "pick_rate": n_pk / len(g),
                "small_sample": n_pk < SMALL_N_PICKS,
            }
    if "model_crps" in p:
        q0 = p[p["model_crps"].notna()]
        if len(q0):
            out["n_model_dist"] = int(len(q0))
            out["mae_model_all"] = float((q0["model_median"] - q0["actual"]).abs().mean())
            out["crps_model_all"] = float(q0["model_crps"].mean())
    if "naive_point" in p:
        q = p[p["naive_point"].notna() & p["model_crps"].notna()]
        out["n_dist"] = int(len(q))
        if len(q):
            ae_m = (q["model_median"] - q["actual"]).abs().values
            ae_n = (q["naive_point"] - q["actual"]).abs().values
            out["mae_model"] = float(ae_m.mean())
            out["mae_naive"] = float(ae_n.mean())
            out["mae_diff_ci90"] = bootstrap_ci(ae_m - ae_n, n_boot, seed=seed)
            out["crps_model"] = float(q["model_crps"].mean())
            out["crps_naive_point"] = float(ae_n.mean())
            out["crps_naive_ens"] = float(q["naive_crps"].mean())
            dc = q["model_crps"].values - q["naive_crps"].values
            out["crps_diff_vs_naive_ens"] = float(dc.mean())
            out["crps_diff_ci90"] = bootstrap_ci(dc, n_boot, seed=seed + 1)
            out["bias_model_mean"] = float((q["model_mean"] - q["actual"]).mean())
    return out


def _split(frame: pd.DataFrame, fn: Callable, n_boot: int, seed: int, **kw) -> Dict[str, Any]:
    res: Dict[str, Any] = {"overall": fn(frame, n_boot, seed, **kw)}
    for c in SPLIT_COLS:
        if c not in frame or frame.empty:
            continue
        res[f"by_{c}"] = {str(k): fn(g, max(200, n_boot // 4), seed, **kw)
                          for k, g in frame.groupby(c, sort=True)}
    if "thin" in frame and frame["thin"].notna().any():
        res["by_history"] = {("thin(<20 prior matches)" if k else "established"): fn(g, max(200, n_boot // 4), seed, **kw)
                             for k, g in frame[frame["thin"].notna()].groupby("thin")}
    return res


# ============================================================================= verdict
def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _pct(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{100 * x:.{nd}f}%"


def build_verdict(rep: Dict[str, Any]) -> Dict[str, Any]:
    lines: List[str] = []
    stat_verdicts: Dict[str, str] = {}
    W = rep.get("winner", {}).get("overall", {})
    n_odds = W.get("n_with_odds", 0)
    # --- market
    if n_odds:
        lo, hi = W["ll_diff_ci90"]
        small = " (SMALL SAMPLE)" if W.get("small_sample") else ""
        if np.isfinite(hi) and hi < 0:
            lines.append(f"Match winner: the model's log loss is LOWER than de-vigged closing odds on "
                         f"{n_odds} matches{small}. Beating closing lines is rare: treat as suspicious and "
                         f"re-check for leakage before believing it.")
        elif np.isfinite(lo) and lo > 0:
            lines.append(f"Match winner: the model is clearly WORSE than closing odds (log loss "
                         f"{_fmt(W['model_log_loss'], 4)} vs market {_fmt(W['market_log_loss'], 4)}, "
                         f"{n_odds} matches{small}). That is normal: the closing market is very sharp.")
        else:
            lines.append(f"Match winner: model and closing odds are statistically indistinguishable on log loss "
                         f"({_fmt(W['model_log_loss'], 4)} vs {_fmt(W['market_log_loss'], 4)}, {n_odds} matches{small}).")
        best = min(W["blends"], key=lambda b: b["ll_diff_vs_market"])
        blo, bhi = best["ll_diff_ci90"]
        if np.isfinite(bhi) and bhi < 0:
            lines.append(f"Blending ADDS information: a {best['w_model']:.2f} model / "
                         f"{1 - best['w_model']:.2f} market logit blend beats the market alone "
                         f"(90% CI on log-loss change {_fmt(blo, 4)} to {_fmt(bhi, 4)}).")
        else:
            lines.append(f"Blending does NOT clearly add to the market: best blend (w={best['w_model']}) "
                         f"log-loss change {_fmt(best['ll_diff_vs_market'], 4)} (90% CI {_fmt(blo, 4)} to {_fmt(bhi, 4)}).")
        roi_bits = []
        any_pos = False
        for r in W["roi"]:
            lo_r, hi_r = r["roi_ci90"]
            tag = "small sample" if r["small_sample"] else ""
            if np.isfinite(lo_r) and lo_r > 0:
                any_pos = True
            roi_bits.append(f">{int(r['threshold'] * 100)}% edge: {r['n_bets']} bets, ROI {_pct(r['roi'])} "
                            f"(90% CI {_pct(lo_r)} to {_pct(hi_r)}){' [' + tag + ']' if tag else ''}")
        lines.append("Betting the model's edges at closing odds: " + "; ".join(roi_bits) + ". " +
                     ("At least one threshold has a CI above zero: promising but verify out of sample."
                      if any_pos else "No threshold shows reliable profit; the model does not beat the closing market."))
    else:
        lines.append("Match winner vs market: no closing odds in the evaluated rows, so the most important "
                     "honesty check could not be run.")
    # --- props
    P = rep.get("props", {})
    for st in ALL_PROP_STATS:
        key = st if st != "total_games" else "total_games"
        o = P.get(key, {}).get("overall")
        if not o or o.get("n", 0) == 0:
            stat_verdicts[st] = "not evaluated (no data or the model does not output it)"
            continue
        bits = []
        beats = None
        if "crps_diff_ci90" in o:
            lo, hi = o["crps_diff_ci90"]
            if np.isfinite(hi) and hi < 0:
                beats = True
                bits.append(f"beats naive trailing-10 baseline (CRPS {_fmt(o['crps_model'])} vs {_fmt(o['crps_naive_ens'])})")
            elif np.isfinite(lo) and lo > 0:
                beats = False
                bits.append(f"WORSE than naive baseline (CRPS {_fmt(o['crps_model'])} vs {_fmt(o['crps_naive_ens'])})")
            else:
                beats = False
                bits.append("no clear gain over naive baseline")
        ece = o.get("ece")
        cal_ok = False
        if ece is not None and np.isfinite(ece):
            cal_ok = ece <= 0.05
            bits.append(("well calibrated" if ece <= 0.03 else "roughly calibrated" if ece <= 0.05
                         else "POORLY calibrated") + f" (ECE {_fmt(ece)}, n={o.get('n_graded', 0)})")
        pk = o.get("picks")
        picks_ok = False
        if pk and pk["n"]:
            lo_h, _ = pk["hit_ci90"]
            if pk["small_sample"]:
                bits.append(f"only {pk['n']} picks at >=58%: too few to judge")
            else:
                picks_ok = pk["hit_rate"] > BREAK_EVEN
                sig = np.isfinite(lo_h) and lo_h > BREAK_EVEN
                bits.append(f">=58% picks hit {_pct(pk['hit_rate'])} of {pk['n']} "
                            f"({'significantly above' if sig else 'above, not significantly,' if picks_ok else 'below'} "
                            f"the 54.2% break-even)")
        elif pk is not None:
            bits.append("no picks reached 58%")
        usable = beats and cal_ok and picks_ok
        verdict = ("CANDIDATE: " if usable else "NOT USABLE YET: ") + "; ".join(bits)
        stat_verdicts[st] = verdict
    mk = P.get("total_games_market", {}).get("overall")
    if mk and mk.get("n_graded"):
        pk = mk.get("picks", {})
        stat_verdicts["total_games_vs_market_line"] = (
            f"vs real market totals: ECE {_fmt(mk.get('ece'))}, over rate {_pct(mk.get('over_rate'))}, "
            f">=58% picks {pk.get('n', 0)} hitting {_pct(pk.get('hit_rate'))}"
            + (" (small sample)" if pk.get("small_sample") else ""))
    caveats = [
        "Prop lines here are SYNTHETIC (trailing-10 averages rounded to .5), not real PrizePicks lines. "
        "Real lines are sharper, so hit rates here are an upper bound on what to expect live.",
        "The model is refit monthly in this backtest; trailing lines use matches up to the day before, "
        "so the lines have slightly fresher information than the model (conservative for the model).",
        "Retired matches are excluded from prop grading (PrizePicks generally voids them); included for match winner.",
    ]
    if rep.get("sampling", {}).get("subsampled"):
        caveats.append(f"Matches were SUBSAMPLED to fit the time budget "
                       f"({rep['sampling']['evaluated']} of {rep['sampling']['eligible']} eligible).")
    return {"summary": lines, "stats": stat_verdicts, "caveats": caveats}


# ============================================================================= markdown
def _md_table(headers: List[str], rows: List[List[Any]]) -> str:
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def _winner_row(name, m):
    if not m.get("n_with_odds"):
        return [name, m.get("n_matches", 0), 0, _fmt(m.get("model_log_loss_all"), 4), "n/a", "n/a", "n/a", "n/a"]
    lo, hi = m["ll_diff_ci90"]
    r4 = next((r for r in m["roi"] if abs(r["threshold"] - 0.04) < 1e-9), m["roi"][0])
    return [name + (" ⚠️" if m.get("small_sample") else ""), m["n_matches"], m["n_with_odds"],
            _fmt(m["model_log_loss"], 4), _fmt(m["market_log_loss"], 4),
            f"{_fmt(m['ll_diff_model_minus_market'], 4)} [{_fmt(lo, 4)}, {_fmt(hi, 4)}]",
            _fmt(min(b["log_loss"] for b in m["blends"]), 4),
            f"{r4['n_bets']} / {_pct(r4['roi'])}"]


def render_markdown(rep: Dict[str, Any]) -> str:
    V = rep["verdict"]
    md = ["# Hoop Lens Tennis: walk-forward backtest\n",
          f"Window **{rep['config']['start']} to {rep['config']['end']}**, levels {','.join(rep['config']['levels'])}, "
          f"{rep['config']['n_sims']} sims/match, generated {rep['generated_at']}.\n",
          "## Verdict (plain English)\n"]
    md += [f"- {l}" for l in V["summary"]]
    md.append("\n**Per prop stat:**\n")
    md += [f"- **{k}**: {v}" for k, v in V["stats"].items()]
    md.append("\n**Caveats:**\n")
    md += [f"- {c}" for c in V["caveats"]]

    S = rep["sampling"]
    md.append("\n## Run & sampling\n")
    md.append(f"- Eligible matches: {S['eligible']}, evaluated: {S['evaluated']} "
              f"({'SUBSAMPLED' if S['subsampled'] else 'all'}), prediction errors: {S['errors']}.")
    md.append(f"- Runtime {rep['runtime']['total_sec']:.0f}s (fit {rep['runtime']['fit_sec']:.0f}s, "
              f"predict {rep['runtime']['predict_sec']:.0f}s, {rep['runtime']['ms_per_match']:.1f} ms/match wall, "
              f"{rep['config']['workers']} worker(s)); budget {rep['config']['time_budget_min']} min.")
    for n in rep.get("notes", []):
        md.append(f"- Note: {n}")

    W = rep.get("winner", {})
    md.append("\n## 1. Match winner vs closing odds\n")
    md.append("Log loss lower is better. Diff = model − market with bootstrap 90% CI (negative = model better). "
              "ROI column = flat-stake bets where model edge > 4% over de-vigged close. ⚠️ = small sample.\n")
    hdr = ["slice", "matches", "w/ odds", "model LL", "market LL", "LL diff [90% CI]", "best blend LL", "bets / ROI @4%"]
    rows = [_winner_row("overall", W.get("overall", {}))]
    for c in SPLIT_COLS + ("history",):
        for k, m in W.get(f"by_{c}", {}).items():
            rows.append(_winner_row(f"{c}={k}", m))
    md.append(_md_table(hdr, rows))
    o = W.get("overall", {})
    if o.get("n_with_odds"):
        md.append("\nBlends (logit average, w = model weight):\n")
        md.append(_md_table(["w", "log loss", "Brier", "LL change vs market [90% CI]"],
                            [[b["w_model"], _fmt(b["log_loss"], 4), _fmt(b["brier"], 4),
                              f"{_fmt(b['ll_diff_vs_market'], 4)} [{_fmt(b['ll_diff_ci90'][0], 4)}, {_fmt(b['ll_diff_ci90'][1], 4)}]"]
                             for b in o["blends"]]))
        md.append(f"\nBrier: model {_fmt(o['model_brier'], 4)}, market {_fmt(o['market_brier'], 4)}. "
                  f"Accuracy: model {_pct(o['model_accuracy'])}, market {_pct(o['market_accuracy'])}. "
                  f"Avg overround {_pct(o['avg_overround'])}.\n")
        md.append(_md_table(["edge >", "bets", "ROI", "90% CI", "win rate", "avg odds"],
                            [[_pct(r["threshold"], 0), r["n_bets"], _pct(r["roi"]),
                              f"{_pct(r['roi_ci90'][0])} to {_pct(r['roi_ci90'][1])}", _pct(r["win_rate"]),
                              _fmt(r["avg_odds"], 2)] for r in o["roi"]]))

    P = rep.get("props", {})
    md.append("\n## 2. Prop calibration vs synthetic trailing-10 lines\n")
    md.append("CRPS/MAE lower is better; naive = trailing-10 values (ensemble) / their mean (point). "
              "Picks = model P(over) ≥ 58% (over) or ≤ 42% (under); break-even 54.2%.\n")
    hdr = ["stat", "slice", "graded", "push", "ECE", "over rate", "picks", "hit rate [90% CI]",
           "MAE model/naive", "CRPS model/naive"]
    rows = []
    for st, d in P.items():
        slices = [("overall", d.get("overall", {}))]
        for c in ("tour",):
            slices += [(f"{c}={k}", m) for k, m in d.get(f"by_{c}", {}).items()]
        for name, m in slices:
            pk = m.get("picks") or {}
            hr = (f"{_pct(pk.get('hit_rate'))} [{_pct(pk['hit_ci90'][0])}, {_pct(pk['hit_ci90'][1])}]"
                  + (" ⚠️" if pk.get("small_sample") else "")) if pk.get("n") else "n/a"
            rows.append([st, name, m.get("n_graded", 0), _pct(m.get("push_rate")), _fmt(m.get("ece")),
                         _pct(m.get("over_rate")), pk.get("n", 0), hr,
                         f"{_fmt(m.get('mae_model'), 2)} / {_fmt(m.get('mae_naive'), 2)}",
                         f"{_fmt(m.get('crps_model'), 2)} / {_fmt(m.get('crps_naive_ens'), 2)}"])
    md.append(_md_table(hdr, rows))
    md.append("\nOther splits (surface / level / best_of / history) are in the JSON under props.<stat>.by_*.\n")
    for st, d in P.items():
        tbl = d.get("overall", {}).get("reliability")
        if tbl:
            md.append(f"\n<details><summary>Reliability: {st}</summary>\n\n" +
                      _md_table(["bin", "n", "mean P(over)", "observed over"],
                                [[t["bin"], t["n"], _fmt(t["mean_pred"]), _fmt(t["obs_rate"])] for t in tbl]) +
                      "\n</details>\n")

    md.append("\n## 3. Data coverage (tour level, no walkovers)\n")
    cov = rep.get("coverage", [])
    md.append(_md_table(["year", "tour", "matches", "full serve stats", "results only", "% full", "closing odds",
                         "total-games line"],
                        [[c["year"], c["tour"], c["matches"], c["full_serve_stats"], c["results_only"], c["pct_full"],
                          c["with_closing_odds"], c["with_total_games_line"]] for c in cov]) if cov else "No rows.\n")
    md.append("\naces / dfs / bp_won can only be backtested where full serve stats exist; games_won / total_games "
              "need only the score.\n")
    md.append("\n<details><summary>Per-month sampling</summary>\n\n" +
              _md_table(["month", "eligible", "evaluated", "fit s", "predict s"],
                        [[m["month"], m["eligible"], m["evaluated"], _fmt(m["fit_sec"], 1), _fmt(m["predict_sec"], 1)]
                         for m in S["months"]]) + "\n</details>\n")
    return "\n".join(md) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


# ============================================================================= main loop
def run_backtest(data, start: str, end: Optional[str], out_dir: Optional[str], n_sims: int = 4000,
                 include_challengers: bool = False, time_budget_min: float = 45.0, workers: int = 1,
                 refit_every: int = 1, auto_refit: bool = True, seed: int = 0, max_per_month: Optional[int] = None,
                 n_boot: int = 2000, trail_window: int = 10, trail_min: int = 5,
                 props_include_retired: bool = False, verbose: bool = True) -> Dict[str, Any]:
    t_start = time.perf_counter()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    df, notes = load_matches(data)
    df = add_side_stats(df)
    adapter = ModelAdapter()
    if adapter.fantasy_score is not None:
        err = add_fantasy_actuals(df, adapter.fantasy_score, adapter.fantasy_params)
        if err:
            notes.append(err)
    levels = list(TOUR_LEVELS) + ([CHALLENGER_LEVEL] if include_challengers else [])
    if end is None:
        end = df["date"].max().strftime("%Y-%m")
    months = pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")
    elig = eligible_mask(df, levels)
    month_of = df["date"].dt.to_period("M")
    in_window = elig & (month_of >= months[0]) & (month_of <= months[-1])
    eval_idx_all = np.flatnonzero(in_window.values)
    log(f"[backtest] {len(df)} rows; {len(eval_idx_all)} eligible matches in {len(months)} months "
        f"({months[0]}..{months[-1]}), levels {levels}")
    t0 = time.perf_counter()
    trail = trailing_features(df, eval_idx_all, trail_window, trail_min)
    log(f"[backtest] trailing lines built in {time.perf_counter() - t0:.1f}s")

    _STATE["adapter"] = adapter
    budget = time_budget_min * 60.0
    rng = np.random.default_rng(seed)
    month_counts = {m: int(((month_of == m) & in_window).sum()) for m in months}

    win_recs, prop_recs, month_log = [], [], []
    errors, error_samples = 0, []
    fit_times, pred_times, n_pred = [], [], 0
    ratings, last_fit_i = None, None
    pool = None
    use_pool = workers > 1
    ctx = None
    if use_pool:
        import multiprocessing as mp
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            use_pool = False
            notes.append("fork start method unavailable: ran with 1 worker")
    missing_stat_counts: Dict[str, int] = {}

    for mi, m in enumerate(months):
        mstart = m.to_timestamp(how="start")
        mrows = np.flatnonzero(((month_of == m) & in_window).values)
        entry = {"month": str(m), "eligible": int(len(mrows)), "evaluated": 0, "fit_sec": 0.0, "predict_sec": 0.0}
        if len(mrows) == 0:
            month_log.append(entry)
            continue
        if ratings is None or last_fit_i is None or (mi - last_fit_i) >= refit_every:
            hist = train_slice(df, mstart)
            assert len(hist) == 0 or hist["date"].max() < mstart
            tf = time.perf_counter()
            ratings = adapter.fit(hist.drop(columns=[c for c in hist.columns if c.startswith(("w_x_", "l_x_"))] + ["_key", "round_rank"]).copy(),
                                  mstart.strftime("%Y-%m-%d"))
            entry["fit_sec"] = time.perf_counter() - tf
            fit_times.append(entry["fit_sec"])
            last_fit_i = mi
            # slow fit: refit less often (still leak-free: an older fit only knows less)
            if (auto_refit and len(fit_times) == 1 and budget > 0
                    and entry["fit_sec"] * len(months) > 0.5 * budget):
                new_k = min(len(months), math.ceil(entry["fit_sec"] * len(months) / (0.4 * budget)))
                if new_k > refit_every:
                    notes.append(f"fit took {entry['fit_sec']:.0f}s: auto-raised refit interval from "
                                 f"{refit_every} to {new_k} months to stay within the time budget")
                    refit_every = new_k
            _STATE["ratings"] = ratings
            _STATE["fit_asof"] = mstart
        # prediction budget for this month (uniform random order -> early stop = random subsample)
        order = mrows[rng.permutation(len(mrows))]
        if max_per_month:
            order = order[:max_per_month]
        months_left = len(months) - mi
        refits_left = math.ceil((months_left - 1) / max(refit_every, 1))
        fit_est = float(np.mean(fit_times)) if fit_times else 0.0
        reserve = max(10.0, 0.05 * budget)      # aggregation/bootstrap/report time
        remaining = budget - reserve - (time.perf_counter() - t_start) - fit_est * refits_left
        future_elig = sum(month_counts[x] for x in months[mi:])
        allot = max(remaining, 0) * (len(mrows) / max(future_elig, 1))
        if use_pool:
            pool = ctx.Pool(workers)
        tp = time.perf_counter()
        chunk = 16 * max(workers, 1)
        done = 0
        min_eval = min(len(order), 20)
        while done < len(order):
            elapsed_m = time.perf_counter() - tp
            over = elapsed_m > allot
            if done >= min_eval:
                if over:
                    break
                per = elapsed_m / done
                can = int(max(allot - elapsed_m, 0) / max(per, 1e-9))
                take = min(chunk, can, len(order) - done)
                if take <= 0:
                    break
            else:      # always evaluate at least min_eval matches per month
                take = min(chunk, len(order) - done)
                if over:
                    take = min(take, min_eval - done)
            sel = order[done:done + take]
            tasks = build_tasks(df, sel, trail, n_sims, seed, props_include_retired, rng)
            p_use = pool if adapter._predict_path is not None else None   # 1st call in parent decides path
            results = p_use.map(_predict_task, tasks) if p_use is not None else [_predict_task(t) for t in tasks]
            for t, r in zip(tasks, results):
                row = df.loc[t["row"]]
                if "error" in r:
                    errors += 1
                    if len(error_samples) < 5:
                        error_samples.append(r["error"])
                    continue
                for s in r.get("missing_stats", []):
                    missing_stat_counts[s] = missing_stat_counts.get(s, 0) + 1
                y = t["y"]
                oa, ob = (row["w_odds"], row["l_odds"]) if y == 1 else (row["l_odds"], row["w_odds"])
                pa, _ = devig_proportional([oa], [ob])
                thin = None
                if "n_matches_a" in r and "n_matches_b" in r:
                    thin = bool(min(r["n_matches_a"], r["n_matches_b"]) < 20)
                base = {"tour": row["tour"], "surface": row["surface"], "level": row["level"],
                        "best_of": int(row["best_of"]), "month": str(m), "thin": thin}
                win_recs.append({**base, "y": y, "p_model": r["p_win_a"], "p_mkt": float(pa[0]),
                                 "odds_a": oa, "odds_b": ob,
                                 "overround": (1 / oa + 1 / ob - 1) if np.isfinite(pa[0]) else np.nan,
                                 "retired": row["retired"]})
                for pr in r["props"]:
                    prop_recs.append({**base, **pr})
            done += len(sel)
            n_pred += len(sel)
        if pool is not None:
            pool.close()
            pool.join()
            pool = None
        entry["predict_sec"] = time.perf_counter() - tp
        entry["evaluated"] = int(done)
        pred_times.append(entry["predict_sec"])
        month_log.append(entry)
        log(f"[backtest] {m}: fit {entry['fit_sec']:.1f}s, predicted {done}/{len(mrows)} in "
            f"{entry['predict_sec']:.1f}s (elapsed {time.perf_counter() - t_start:.0f}s)")

    # ---------------- aggregate
    W = pd.DataFrame(win_recs)
    Pdf = pd.DataFrame(prop_recs)
    rep: Dict[str, Any] = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "config": {"start": str(months[0]), "end": str(months[-1]), "levels": levels, "n_sims": n_sims,
                   "workers": workers, "refit_every": refit_every, "time_budget_min": time_budget_min,
                   "seed": seed, "trail_window": trail_window, "trail_min": trail_min,
                   "pick_threshold": PICK_THRESHOLD, "break_even": BREAK_EVEN,
                   "blend_weights": list(BLEND_WEIGHTS), "edge_thresholds": list(EDGE_THRESHOLDS),
                   "props_include_retired": props_include_retired,
                   "predict_path": adapter._predict_path},
        "notes": notes + adapter.notes + ([f"stats missing from model output (match count): {missing_stat_counts}"]
                          if missing_stat_counts else [])
                       + ([f"{errors} prediction errors, e.g. {error_samples}"] if errors else []),
        "sampling": {"eligible": int(len(eval_idx_all)), "evaluated": int(n_pred),
                     "subsampled": bool(n_pred < len(eval_idx_all)), "errors": errors, "months": month_log},
        "coverage": coverage_table(df, levels),
    }
    if not W.empty:
        rep["winner"] = _split(W, winner_metrics, n_boot, seed)
    else:
        rep["winner"] = {"overall": {"n_matches": 0}}
    props: Dict[str, Any] = {}
    if not Pdf.empty:
        for st in ALL_PROP_STATS:
            sub = Pdf[(Pdf["stat"] == st) & (Pdf["line_src"] == "trailing10")]
            if len(sub):
                props[st] = _split(sub, prop_metrics, n_boot, seed)
        mk = Pdf[(Pdf["stat"] == "total_games") & (Pdf["line_src"] == "market")]
        if len(mk):
            props["total_games_market"] = _split(mk, prop_metrics, n_boot, seed)
    rep["props"] = props
    total = time.perf_counter() - t_start
    rep["runtime"] = {"total_sec": total, "fit_sec": float(sum(fit_times)), "predict_sec": float(sum(pred_times)),
                      "n_fits": len(fit_times), "ms_per_match": 1000 * sum(pred_times) / max(n_pred, 1)}
    rep["verdict"] = build_verdict(rep)
    rep = _jsonable(rep)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "tennis_backtest.json"), "w") as f:
            json.dump(rep, f, indent=1)
        with open(os.path.join(out_dir, "tennis_backtest.md"), "w") as f:
            f.write(render_markdown(rep))
        log(f"[backtest] wrote {out_dir}/tennis_backtest.json and .md in {total:.0f}s")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/tennis/matches.csv.gz")
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default=None, help="YYYY-MM (default: latest month in data)")
    ap.add_argument("--out", default="output/")
    ap.add_argument("--n-sims", type=int, default=4000)
    ap.add_argument("--include-challengers", action="store_true")
    ap.add_argument("--time-budget-min", type=float, default=45.0,
                    help="auto-subsample matches per month to finish within this many minutes")
    ap.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    ap.add_argument("--refit-every", type=int, default=1, help="refit every k months (still leak-free)")
    ap.add_argument("--no-auto-refit", action="store_true",
                    help="never raise the refit interval automatically when fit is slow")
    ap.add_argument("--max-per-month", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--props-include-retired", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.exists(a.data):
        print(f"[backtest] data file not found: {a.data}", file=sys.stderr)
        return 2
    run_backtest(a.data, a.start, a.end, a.out, n_sims=a.n_sims, include_challengers=a.include_challengers,
                 time_budget_min=a.time_budget_min, workers=a.workers, refit_every=a.refit_every,
                 auto_refit=not a.no_auto_refit,
                 seed=a.seed, max_per_month=a.max_per_month, n_boot=a.n_boot,
                 props_include_retired=a.props_include_retired, verbose=not a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
