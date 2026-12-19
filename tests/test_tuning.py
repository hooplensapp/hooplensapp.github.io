"""Offline tests for the books-gap fields and self-tuning (tracker.book_gap / add_gap / tune, dashboard proof split).

    python3 tests/test_tuning.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker writes here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import tracker  # noqa: E402
import dashboard  # noqa: E402


def plays(stat, wins, losses, dfs=True, edge=0.04, ref_gap=None, start=0):
    """Synthetic graded plays. ref_gap: books' line offset toward the pick side (None = no book line)."""
    rows = []
    for i in range(wins + losses):
        side = "OVER" if i % 2 == 0 else "UNDER"
        line = 20.5
        rl = None if ref_gap is None else (line + ref_gap if side == "OVER" else line - ref_gap)
        rows.append(dict(game_date=f"2026-12-{1 + (start + i) % 28:02d}", player=f"P{start + i}", stat=stat, line=line,
                         pick=side, pick_prob=0.56, pick_odds=tracker.DFS_ODDS if dfs else -110, edge=edge,
                         dfs=dfs, pp_type="standard" if dfs else "", ref_line=rl,
                         result="win" if i < wins else "loss", actual=25 if i < wins else 15,
                         units=0.85 if i < wins else -1.0))
    return pd.DataFrame(rows)


def test_gap_sign_conventions():
    # More 22.5, books at 24.5 -> +2 (books' line on our side)
    assert tracker.book_gap(22.5, 24.5, "OVER") == 2.0
    assert tracker.book_gap(22.5, 24.5, "MORE") == 2.0
    # Less 22.5, books at 20.5 -> +2; books at 24.5 -> -2 (they lean More)
    assert tracker.book_gap(22.5, 20.5, "UNDER") == 2.0
    assert tracker.book_gap(22.5, 20.5, "LESS") == 2.0
    assert tracker.book_gap(22.5, 24.5, "UNDER") == -2.0
    assert tracker.book_gap(22.5, 21.5, "OVER") == -1.0
    assert tracker.book_gap(22.5, 22.5, "OVER") == 0.0
    # no book line / garbage -> None
    assert tracker.book_gap(22.5, None, "OVER") is None
    assert tracker.book_gap(22.5, float("nan"), "OVER") is None
    assert tracker.book_gap(22.5, 23.5, None) is None
    # buckets
    b = tracker.gap_bucket
    assert b(0.0) == "agree" and b(0.5) == "1 pt" and b(1.0) == "1 pt" and b(1.5) == "1.5–2" and b(2.0) == "1.5–2"
    assert b(2.5) == "2.5+" and b(6) == "2.5+" and b(-1) == "against" and b(None) is None and b(float("nan")) is None


def test_add_gap_only_prizepicks():
    g = pd.DataFrame([
        dict(line=22.5, ref_line=24.5, pick="OVER", dfs=True),
        dict(line=22.5, ref_line=22.5, pick="UNDER", dfs=True),
        dict(line=22.5, ref_line=None, pick="OVER", dfs=True),
        dict(line=22.5, ref_line=24.5, pick="UNDER", dfs=False),   # sportsbook row: no gap even if a ref sneaks in
        dict(line=8.5, ref_line=7.0, pick="UNDER", dfs=True),
    ])
    out = tracker.add_gap(g)
    assert list(out["book_gap"].fillna(-99)) == [2.0, 0.0, -99, -99, 1.5]
    assert list(out["books_disagree"].fillna(-1)) == [1.0, 0.0, -1, -1, 1.0]
    assert list(out["gap_bucket"].fillna("-")) == ["1.5–2", "agree", "-", "-", "1.5–2"]
    # old logs without ref_line still work
    old = tracker.add_gap(pd.DataFrame([dict(line=1.5, pick="OVER", dfs=False)]))
    assert old["book_gap"].isna().all()


def test_shrinkage_pulls_toward_overall():
    mean, lo, hi = tracker.shrink(10, 10, 0.54)          # 10-0 on 10 plays: nowhere near 100%
    assert 0.6 < mean < 0.7 and lo < 0.54 < hi
    mean, lo, hi = tracker.shrink(0, 10, 0.54)
    assert 0.35 < mean < 0.48 and hi > 0.542


def test_never_mutes_small_samples():
    # 0-79 is awful, but under TUNE_MIN_N plays nothing is ever muted
    g = pd.concat([plays("PTS", 0, tracker.TUNE_MIN_N - 1), plays("REB", 60, 40, start=500)], ignore_index=True)
    t = tracker.tune(g)
    assert t["stats"]["PTS"]["status"] == "new", t["stats"]["PTS"]
    for w, l in [(0, 5), (3, 20), (30, 49)]:
        t = tracker.tune(plays("AST", w, l))
        assert t["stats"]["AST"]["status"] == "new"
    # today's tiny real sample: nothing muted
    t = tracker.tune(pd.concat([plays("PTS", 3, 5), plays("REB", 2, 1, start=50)], ignore_index=True))
    assert not [s for s, v in t["stats"].items() if v["status"] in ("muted", "winning")]
    assert t["min_edge"] == tracker.PLAY_EDGE and t["gap_boost"] == 0.0


def test_mute_triggers_at_the_right_n():
    good = plays("REB", 120, 80, start=1000)       # overall prior: a solid 60% stat
    # PTS losing at 36%: muted once it has TUNE_MIN_N plays, not one play before
    n = tracker.TUNE_MIN_N
    w = int(round(0.36 * n))
    t_at = tracker.tune(pd.concat([good, plays("PTS", w, n - w)], ignore_index=True))
    assert t_at["stats"]["PTS"]["status"] == "muted", t_at["stats"]["PTS"]
    assert t_at["stats"]["PTS"]["hi"] < t_at["stats"]["PTS"]["be"]
    t_before = tracker.tune(pd.concat([good, plays("PTS", w, n - w - 1)], ignore_index=True))
    assert t_before["stats"]["PTS"]["status"] == "new"
    # a stat a bit under break-even but within luck stays "ok"
    t = tracker.tune(pd.concat([good, plays("AST", 42, 42, start=3000)], ignore_index=True))
    assert t["stats"]["AST"]["status"] == "ok", t["stats"]["AST"]
    # clearly winning
    assert tracker.tune(good)["stats"]["REB"]["status"] == "winning"


def test_goblins_and_non_plays_ignored():
    g = plays("PTS", 0, 120)
    g["pp_type"] = "goblin"                      # goblin rungs: own break-even, kept out
    lo = plays("REB", 0, 120, edge=0.01, start=400)   # under PLAY_EDGE: not a play
    hi = plays("AST", 0, 120, edge=0.30, start=800)   # > 15%: suspicious, not a play
    t = tracker.tune(pd.concat([g, lo, hi], ignore_index=True))
    assert t["n"] == 0 and t["stats"] == {}


def test_min_edge_and_gap_boost():
    base = plays("REB", 70, 50, edge=0.08, start=0)                     # 6%+ band: fine
    weak = plays("PTS", 30, 60, edge=0.04, start=2000)                  # 3-6% band: losing beyond luck
    t = tracker.tune(pd.concat([base, weak], ignore_index=True))
    assert t["edge"]["3–6%"]["status"] == "muted" and t["min_edge"] == 0.06
    # books on our side, winning big over enough plays -> boost on; small sample -> off
    gp = plays("PTS", 140, 60, ref_gap=2.0, start=5000)
    t = tracker.tune(tracker.add_gap(pd.concat([base, gp], ignore_index=True)))
    assert t["gap"]["status"] == "winning" and t["gap_boost"] == tracker.TUNE_GAP_BOOST
    t = tracker.tune(tracker.add_gap(pd.concat([base, plays("PTS", 8, 2, ref_gap=2.0, start=5000)], ignore_index=True)))
    assert t["gap"]["status"] == "new" and t["gap_boost"] == 0.0


def test_write_tuning_and_dashboard_split():
    g = tracker.add_gap(pd.concat([plays("PTS", 6, 4, ref_gap=0.0), plays("PTS", 7, 3, ref_gap=2.0, start=100),
                                   plays("REB", 3, 3, ref_gap=3.0, start=200), plays("AST", 2, 2, ref_gap=-1.0, start=300),
                                   plays("PRA", 5, 5, dfs=False, start=400)], ignore_index=True))
    t = tracker.write_tuning(g)
    assert json.loads(tracker.TUNE_FILE.read_text())["n"] == t["n"] == 40
    assert dashboard.load_tuning()["n"] == 40
    split = {r["k"]: r for r in dashboard._gap_split(g)}
    assert split["agree"]["n"] == 10 and split["disagree"]["n"] == 16 and split["against"]["n"] == 4
    assert split["1.5–2"]["n"] == 10 and split["2.5+"]["n"] == 6 and "1 pt" not in split
    assert abs(split["agree"]["be"] - 0.542) < 1e-3
    # the record's proof carries the split; goblins don't get one
    g["units"] = 0.0
    g.to_csv(tracker.OUT_DIR / "tracker_graded.csv", index=False)
    rec = dashboard.load_record()
    assert "gap" in rec["proof"]["all"] and "gap" in rec["proof"]["pp"]
    assert any("gap" in p for p in rec["picks"])


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
            n += 1
    print(f"{n} tests passed")
