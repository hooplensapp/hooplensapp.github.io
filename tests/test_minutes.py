"""Offline tests for the minutes projection: starter flag, return-from-absence counter, team pool scaling.

    python3 tests/test_minutes.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import model  # noqa: E402
from features import started_flag  # noqa: E402


def test_started_flag():
    df = pd.DataFrame({"POSITION": ["PG", np.nan, "G", "C", np.nan],
                       "SOURCE": [np.nan, np.nan, "espn", "espn", np.nan],
                       "STARTER": [np.nan, np.nan, np.nan, 0, np.nan],
                       "MIN": [30, 12, 25, 20, np.nan]})
    f = started_flag(df)
    # NBA.com: POSITION only for starters. ESPN: roster position for everyone, so only STARTER counts.
    # Tonight's row (MIN unknown): NaN.
    assert f.iloc[0] == 1 and f.iloc[1] == 0
    assert np.isnan(f.iloc[2]) and f.iloc[3] == 0 and np.isnan(f.iloc[4])


def test_renorm_only_scales_up():
    df = pd.DataFrame({"GAME_ID": ["g1"] * 4 + ["g2"] * 4, "TEAM": ["A"] * 4 + ["B"] * 4})
    mu = np.array([30, 30, 30, 2.0,  90, 90, 90, 2.0])      # team A projects short, team B long
    out = model.renorm_minutes(df, mu, (240.0, 0.0))
    assert np.all(out[:3] > 30) and out[3] == 2.0            # rotation scaled up, fringe untouched
    assert np.allclose(out[:3], 30 * model.RENORM_CLIP[1])  # capped
    assert np.allclose(out[4:], mu[4:])                      # never scaled down
    mid = np.array([75, 75, 75, 1.0, 80, 80, 80, 1.0])
    out = model.renorm_minutes(df, mid, (240.0, 0.0))
    assert np.isclose(out[:3].sum(), 240.0)
    assert np.allclose(model.renorm_minutes(df, mid, None), mid)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
