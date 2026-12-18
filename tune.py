"""Overnight tuning: try several model settings on real data and score each one on the
most recent games it never saw. Writes output/tuning_report.md + tuning_results.csv.

Score = log loss of over/under calls on lines around the projection (what props need),
plus mean absolute error of the projection. Lower is better for both.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import main  # noqa: E402
import model as M  # noqa: E402
from features import feature_columns  # noqa: E402

TARGETS = ["MIN", "PTS", "REB", "AST", "PRA", "FG3M"]
CONFIGS = {
    "current":        {},
    "slower+more":    dict(learning_rate=0.025, max_iter=1200),
    "bigger trees":   dict(max_leaf_nodes=63, min_samples_leaf=80),
    "smaller trees":  dict(max_leaf_nodes=15, min_samples_leaf=120),
    "more reg":       dict(l2_regularization=5.0, min_samples_leaf=150),
    "deep+reg":       dict(max_leaf_nodes=63, l2_regularization=5.0, min_samples_leaf=120, learning_rate=0.03, max_iter=900),
}


def score(model_cls, df, feats, overrides):
    base = dict(M.MODEL_PARAMS)
    M.MODEL_PARAMS.update(overrides)
    try:
        d = df[df["MIN"] > 0].sort_values("GAME_DATE")
        dates = d["GAME_DATE"].sort_values().unique()
        cut = dates[int(len(dates) * 0.85)]
        tr, te = d[d["GAME_DATE"] < cut], d[(d["GAME_DATE"] >= cut) & (d["GP_SEASON"] >= 5)]
        p = model_cls(feats, TARGETS).fit(tr, verbose=False)
        pred = p.predict(te)
        out = {}
        for t in TARGETS[1:]:
            y, mu, mins = te[t].values, pred[t].values, pred["MIN"].values
            step = np.maximum(1, np.round(0.12 * mu))
            ll, n = 0.0, 0
            for o in (-1, 0, 1):
                L = np.floor(mu) + 0.5 + o * step
                ok = (L > 0) & (mins >= 18)
                q = np.clip(M.prob_over(p.disp[t], mu[ok], L[ok], mins[ok]), 1e-4, 1 - 1e-4)
                h = (y[ok] > L[ok]).astype(float)
                ll += -(h * np.log(q) + (1 - h) * np.log(1 - q)).sum()
                n += ok.sum()
            out[t] = dict(logloss=ll / n, mae=float(np.mean(np.abs(y - mu))))
        return out
    finally:
        M.MODEL_PARAMS.clear()
        M.MODEL_PARAMS.update(base)


def run():
    df = main.assemble()
    feats = feature_columns(df)
    rows = []
    for name, ov in CONFIGS.items():
        t0 = time.time()
        res = score(M.Predictor, df, feats, ov)
        for t, r in res.items():
            rows.append(dict(config=name, stat=t, **r))
        print(f"{name:<14} done in {time.time() - t0:.0f}s  "
              + "  ".join(f"{t}:{r['logloss']:.4f}" for t, r in res.items()), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("output/tuning_results.csv", index=False)
    avg = R.groupby("config")[["logloss", "mae"]].mean().sort_values("logloss")
    base = avg.loc["current"]
    avg["logloss_vs_current_%"] = 100 * (base["logloss"] - avg["logloss"]) / base["logloss"]
    avg["mae_vs_current_%"] = 100 * (base["mae"] - avg["mae"]) / base["mae"]
    best = avg.index[0]
    lines = [f"# Overnight tuning report ({pd.Timestamp.now():%b %d %Y, %I:%M %p})", "",
             f"Best settings: **{best}** {json.dumps(CONFIGS[best])}", "",
             "Averaged over PTS, REB, AST, PRA, 3PM on the most recent 15% of games (players projected 18+ min).",
             "Positive % = better than the current settings.", "",
             avg.round(4).to_markdown(), "", "## By stat", "",
             R.pivot(index="config", columns="stat", values="logloss").round(4).to_markdown()]
    open("output/tuning_report.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    run()
