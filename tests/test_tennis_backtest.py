"""Tests for tennis/backtest.py. Plain script: python3 tests/test_tennis_backtest.py
No network. Uses synthetic matches + the STUB model/props/rules (or the real ones once merged:
only the end-to-end tests touch the model, and they check structure, not model quality)."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import tennis.backtest as bt  # noqa: E402
from synth_matches import make_matches  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


_SYN = {}


def synth():
    if "df" not in _SYN:
        _SYN["df"] = make_matches(start="2021-09-01", end="2023-03-31", n_players=48, draw_size=16,
                                  challengers=True, seed=3)
    return _SYN["df"].copy()


# ------------------------------------------------------------------ metric correctness
@test
def t_log_loss_brier():
    p, y = [0.8, 0.3], [1, 0]
    assert close(bt.log_loss(p, y), (-math.log(0.8) - math.log(0.7)) / 2)
    assert close(bt.brier(p, y), (0.04 + 0.09) / 2)
    assert np.isfinite(bt.log_loss([1.0, 0.0], [0, 1]))           # clipped, no inf
    assert close(bt.log_loss([0.5] * 4, [1, 0, 1, 0]), math.log(2))


@test
def t_devig():
    pa, pb = bt.devig_proportional([1.80], [2.10])
    assert close(pa[0], 2.10 / 3.90) and close(pa[0] + pb[0], 1.0)
    pa, pb = bt.devig_proportional([2.0, np.nan, 0.9], [2.0, 1.5, 1.5])
    assert close(pa[0], 0.5) and np.isnan(pa[1]) and np.isnan(pa[2])


@test
def t_blend():
    assert close(bt.logit_blend([0.8], [0.2], 0.5)[0], 0.5)
    assert close(bt.logit_blend([0.7], [0.4], 1.0)[0], 0.7, 1e-9)
    assert close(bt.logit_blend([0.7], [0.4], 0.0)[0], 0.4, 1e-9)


@test
def t_roi():
    pm, pk = [0.6, 0.3, 0.5], [0.5, 0.5, 0.49]
    oa, ob, y = [2.0, 1.9, 2.0], [2.0, 2.0, 2.0], [1, 1, 0]
    r = bt.flat_stake_bets(pm, pk, oa, ob, y, 0.04)
    # match1: back a @2.0, wins +1 ; match2: back b @2.0, loses -1 ; match3: edge 1% no bet
    assert r["n_bets"] == 2 and close(r["profit_units"], 0.0) and close(r["roi"], 0.0)
    r = bt.flat_stake_bets(pm, pk, oa, ob, y, 0.15)
    assert r["n_bets"] == 1 and close(r["roi"], -1.0)
    r = bt.flat_stake_bets(pm, pk, oa, ob, [1, 0, 0], 0.04)       # both bets win
    assert close(r["profit_units"], 2.0) and close(r["roi"], 1.0)
    r = bt.flat_stake_bets(pm, pk, oa, ob, y, 0.5)
    assert r["n_bets"] == 0 and np.isnan(r["roi"])


@test
def t_ece_reliability():
    p = [0.15] * 10 + [0.85] * 10
    y = [1] + [0] * 9 + [1] * 9 + [0]
    tbl, ece = bt.reliability_table(p, y)
    assert close(ece, 0.05), ece
    assert len(tbl) == 10 and tbl[1]["n"] == 10 and close(tbl[8]["obs_rate"], 0.9)
    assert close(bt.expected_calibration_error([0.5] * 4, [1, 0, 1, 0]), 0.0)
    assert close(bt.expected_calibration_error([1.0, 1.0], [1, 1]), 0.0)   # p=1 lands in last bin


@test
def t_push_voided_over():
    s = [1, 2, 2, 3, 3, 3]
    assert close(bt.prob_over_ref(s, 2), 3 / 4)        # pushes at 2 voided
    assert close(bt.prob_over_ref(s, 2.5), 3 / 6)
    assert np.isnan(bt.prob_over_ref([2, 2, 2], 2))
    assert bt.over_outcome(3, 2.5) == 1 and bt.over_outcome(2, 2.5) == 0
    assert np.isnan(bt.over_outcome(2, 2)) and np.isnan(bt.over_outcome(np.nan, 2))
    # the props-module prob_over (stub or real) must agree with push semantics
    from tennis.props import prob_over
    assert close(prob_over(np.array(s), 2), 0.75) and close(prob_over(np.array(s), 2.5), 0.5)


@test
def t_round_half_and_crps():
    assert list(bt.round_half([1.25, 1.24, 10.74, 10.75, 3.0])) == [1.5, 1.0, 10.5, 11.0, 3.0]
    assert close(bt.crps_samples([3.0], 5.0), 2.0)
    assert close(bt.crps_samples([0.0, 1.0], 0.0), 0.25)
    rng = np.random.default_rng(0)
    x, yv = rng.normal(size=300), 0.3
    brute = np.abs(x - yv).mean() - 0.5 * np.abs(x[:, None] - x[None, :]).mean()
    assert close(bt.crps_samples(x, yv), brute, 1e-9)


@test
def t_wilson_bootstrap():
    lo, hi = bt.wilson_ci(60, 100)
    assert lo < 0.6 < hi and 0.5 < lo and hi < 0.7
    v = np.random.default_rng(1).normal(0.1, 1, 4000)
    lo, hi = bt.bootstrap_ci(v, 1000)
    assert lo < v.mean() < hi and (hi - lo) < 0.1
    assert all(np.isnan(bt.bootstrap_ci([1.0], 100)))


@test
def t_score_parser():
    assert bt._parse_score("6-4 3-6 7-6(5)") == (16, 16, 2, 1, 1, 0)
    assert bt._parse_score("6-3 2-1 RET") == (8, 4, 1, 0, 0, 0)
    assert bt._parse_score("6-4 4-6 [10-8]") == (11, 10, 2, 1, 0, 0)
    assert all(np.isnan(bt._parse_score("W/O")))


# ------------------------------------------------------------------ leakage
@test
def t_train_slice_guard():
    df, _ = bt.load_matches(synth())
    ms = pd.Timestamp("2022-06-01")
    h = bt.train_slice(df, ms)
    assert len(h) and h["date"].max() < ms and (df["date"] >= ms).any()


@test
def t_trailing_lines_no_leak():
    df = synth()
    df, _ = bt.load_matches(df)
    df = bt.add_side_stats(df)
    pid = df["w_id"].value_counts().index[0]
    rows = np.flatnonzero(((df["w_id"] == pid)).values)
    target = rows[-1]
    df.loc[target, "w_ace"] = 999                       # poison the current match
    df = bt.add_side_stats(df)
    tr = bt.trailing_features(df, np.array([target]), 10, 5)
    vals = tr[(int(target), "w", "aces")]
    assert 999 not in vals and len(vals) <= 10
    # values must come from strictly earlier matches of this player
    k = df.loc[target, "_key"]
    hist = pd.concat([df.loc[(df.w_id == pid) & (df._key < k), ["_key", "w_ace"]].rename(columns={"w_ace": "v"}),
                      df.loc[(df.l_id == pid) & (df._key < k), ["_key", "l_ace"]].rename(columns={"l_ace": "v"})])
    hist = hist.dropna().sort_values("_key")
    assert np.allclose(np.sort(vals), np.sort(hist["v"].values[-10:]))


@test
def t_walkforward_fit_never_sees_future():
    import tennis.model as tm
    calls = []
    real_fit = tm.fit

    def spy(history, asof):
        calls.append((pd.to_datetime(history["date"]).max(), pd.Timestamp(asof), len(history)))
        return real_fit(history, asof)

    tm.fit = spy
    try:
        rep = bt.run_backtest(synth(), "2022-09", "2023-02", None, n_sims=300, workers=1, n_boot=50,
                              verbose=False)
    finally:
        tm.fit = real_fit
    assert len(calls) == 6, calls
    for mx, asof, n in calls:
        assert asof.day == 1 and mx < asof and n > 0
    assert calls[-1][2] > calls[0][2]                   # history grows month to month
    assert rep["sampling"]["evaluated"] == rep["sampling"]["eligible"] > 0


# ------------------------------------------------------------------ end to end / report
@test
def t_report_generation():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "matches.csv.gz")
    synth().to_csv(p, index=False)
    out = os.path.join(d, "out")
    rc = bt.main(["--data", p, "--start", "2022-10", "--end", "2023-03", "--out", out, "--n-sims", "400",
                  "--workers", "2", "--n-boot", "100", "--quiet"])
    assert rc == 0
    rep = json.load(open(os.path.join(out, "tennis_backtest.json")))
    md = open(os.path.join(out, "tennis_backtest.md")).read()
    for k in ("config", "sampling", "coverage", "winner", "props", "verdict", "runtime"):
        assert k in rep, k
    assert md.startswith("# Hoop Lens Tennis") and "## Verdict" in md and md.index("Verdict") < md.index("## 1.")
    assert "## 3. Data coverage" in md
    W = rep["winner"]["overall"]
    assert W["n_with_odds"] > 0 and len(W["roi"]) == 3 and len(W["blends"]) == 3
    for c in ("tour", "surface", "level", "best_of"):
        assert f"by_{c}" in rep["winner"], c
    for st in ("games_won", "aces", "dfs", "bp_won", "total_games", "fantasy", "total_games_market"):
        assert st in rep["props"], st
        o = rep["props"][st]["overall"]
        assert o["n_graded"] > 0 and o["ece"] is not None and len(o["reliability"]) == 10
    assert rep["props"]["games_won"]["overall"]["crps_naive_ens"] is not None
    assert rep["verdict"]["summary"] and set(rep["verdict"]["stats"]) >= {"games_won", "aces"}
    cov = rep["coverage"]
    assert any(c["tour"] == "wta" and c["year"] == 2021 and c["full_serve_stats"] == 0 for c in cov)
    assert all(c["matches"] == c["full_serve_stats"] + c["results_only"] for c in cov)
    assert rep["sampling"]["errors"] == 0
    json.dumps(rep, allow_nan=False)                     # strict JSON (no NaN)


@test
def t_missing_columns_graceful():
    df = synth().drop(columns=["w_odds", "l_odds", "total_games_line", "odds_src", "w_ace", "l_ace",
                               "w_bp_faced", "l_bp_faced", "w_games", "l_games", "w_sets", "l_sets"])
    rep = bt.run_backtest(df, "2023-01", "2023-02", None, n_sims=300, workers=1, n_boot=50, verbose=False)
    assert rep["winner"]["overall"].get("n_with_odds", 0) == 0
    assert "no closing odds" in " ".join(rep["verdict"]["summary"])
    assert "aces" not in rep["props"] and "bp_won" not in rep["props"]
    assert "games_won" in rep["props"]                   # games re-derived from the raw score
    assert any("derived games/sets" in n for n in rep["notes"])


@test
def t_subsampling_reported():
    rep = bt.run_backtest(synth(), "2022-09", "2023-03", None, n_sims=300, workers=1, n_boot=50,
                          time_budget_min=0.0, verbose=False)
    s = rep["sampling"]
    assert s["subsampled"] and s["evaluated"] < s["eligible"]
    assert all(m["evaluated"] == min(m["eligible"], 20) for m in s["months"] if m["eligible"])
    assert any("SUBSAMPLED" in c for c in rep["verdict"]["caveats"])


@test
def t_challengers_flag_and_retired_props():
    a = bt.run_backtest(synth(), "2023-01", "2023-01", None, n_sims=200, workers=1, n_boot=20, verbose=False)
    b = bt.run_backtest(synth(), "2023-01", "2023-01", None, n_sims=200, workers=1, n_boot=20, verbose=False,
                        include_challengers=True)
    assert b["sampling"]["eligible"] > a["sampling"]["eligible"] and "C" in b["config"]["levels"]
    assert "C" not in a["config"]["levels"]
    # retired matches: in match-winner scoring, excluded from prop grading unless asked
    c = bt.run_backtest(synth(), "2023-01", "2023-01", None, n_sims=200, workers=1, n_boot=20, verbose=False,
                        props_include_retired=True)
    df = synth()
    d = pd.to_datetime(df["date"])
    n_ret = int(((d.dt.strftime("%Y-%m") == "2023-01") & df["level"].isin(["G", "M", "A", "F"])
                 & (df["retired"] == 1) & (df["walkover"] == 0)).sum())
    assert n_ret > 0
    assert a["winner"]["overall"]["n_matches"] == c["winner"]["overall"]["n_matches"]
    assert c["props"]["games_won"]["overall"]["n"] == a["props"]["games_won"]["overall"]["n"] + 2 * n_ret


@test
def t_workers_deterministic():
    kw = dict(n_sims=300, n_boot=50, verbose=False)
    a = bt.run_backtest(synth(), "2023-01", "2023-02", None, workers=1, **kw)
    b = bt.run_backtest(synth(), "2023-01", "2023-02", None, workers=2, **kw)
    assert close(a["winner"]["overall"]["model_log_loss_all"], b["winner"]["overall"]["model_log_loss_all"], 1e-12)
    assert close(a["props"]["aces"]["overall"]["crps_model"], b["props"]["aces"]["overall"]["crps_model"], 1e-12)


@test
def t_get_samples_layouts():
    x = np.arange(3)
    assert bt.get_samples({"aces_a": x}, "aces", "a").tolist() == [0, 1, 2]
    assert bt.get_samples({"a": {"aces": x}}, "aces", "a").tolist() == [0, 1, 2]
    assert bt.get_samples({"a_aces": x}, "aces", "a").tolist() == [0, 1, 2]
    assert bt.get_samples({"total_games": x}, "total_games").tolist() == [0, 1, 2]
    assert bt.get_samples({}, "aces", "b") is None


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception as e:  # noqa
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"{failed} of {len(TESTS)} tests FAILED")
        sys.exit(1)
    print(f"{len(TESTS)} tests passed")
