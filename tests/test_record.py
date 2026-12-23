"""Offline tests for the public record (dashboard.load_record): what counts as a play, what is shown but not counted,
and the numbers the Record tab prints.

    python3 tests/test_record.py
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ.setdefault("NBA_HOME", tempfile.mkdtemp())
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
import dashboard  # noqa: E402

ODDS = -118.34


def row(date, player, stat="PTS", line=20.5, pick="OVER", prob=0.58, edge=0.038, actual=25.0, dfs=True, pp_type=None,
        odds=ODDS, pm=0.57, pov=0.60, ref=None, nb=None, clv=None, clv_beat=None):
    """One graded row, built the way tracker.grade_picks writes it. actual None = still pending."""
    if actual is None:
        res = "pending"
    elif actual == line:
        res = "push"
    else:
        res = "win" if (actual > line) == (pick == "OVER") else "loss"
    pay = 100 / -odds if odds < 0 else odds / 100
    r = dict(game_date=date, player=player, stat=stat, line=line, pick=pick, pick_prob=prob, pick_odds=odds, edge=edge,
             dfs=dfs, pp_type=pp_type or ("standard" if dfs else None), p_market=pm, p_over=pov,
             p_blend=prob if pick == "OVER" else 1 - prob, ref_line=ref, actual=np.nan if actual is None else actual,
             result=res, units=pay if res == "win" else -1.0 if res == "loss" else 0.0, clv=clv, clv_beat=clv_beat)
    if nb is not None:
        r["nb"] = nb
    return r


def load(rows):
    """Write rows as the graded file in a private folder and load the record from it."""
    keep = config.OUT_DIR
    config.OUT_DIR = Path(tempfile.mkdtemp())
    try:
        if rows is not None:
            pd.DataFrame(rows).to_csv(config.OUT_DIR / "tracker_graded.csv", index=False)
        return dashboard.load_record()
    finally:
        config.OUT_DIR = keep


def wlp(picks):
    c = [p["result"] for p in picks]
    return c.count("win"), c.count("loss"), c.count("push")


def test_no_file():
    assert load(None) == {"picks": []}


def test_plays_count_exactly_as_before():
    """The rule the record has used since Dec 20: standard lines, decided, edge 3% to 15%. Nothing else moves the W-L."""
    rows = [
        row("2026-12-20", "A", edge=0.043, actual=2.0, line=4.0),            # loss
        row("2026-12-20", "B", edge=0.032, actual=30.0, line=16.5, pick="UNDER"),  # loss
        row("2026-12-22", "C", edge=0.043, actual=15.0, line=9.5, pick="UNDER"),   # loss
        row("2026-12-22", "D", edge=0.051, actual=6.0, line=8.5, pick="UNDER"),    # win
        row("2026-12-22", "E", edge=0.032, actual=None, line=14.5),          # still pending: not in the W-L
        row("2026-12-20", "F", edge=0.030, actual=20.0, line=20.0),          # tie, exactly 3%: counts as a play
        row("2026-12-20", "G", edge=0.029, actual=25.0),                     # lean
        row("2026-12-20", "H", edge=0.151, actual=25.0),                     # too good to be true: not a play
        row("2026-12-20", "I", edge=-0.02, actual=25.0),                     # pass
        row("2026-12-20", "J", edge=0.10, actual=25.0, pp_type="goblin"),    # graded separately
        row("2026-12-21", "K", edge=0.05, actual=25.0, dfs=False, odds=-110),  # sportsbook play counts too
    ]
    R = load(rows)
    assert [p["player"] for p in R["picks"]] == ["A", "B", "F", "K", "C", "D"]      # oldest first
    assert wlp(R["picks"]) == (2, 3, 1)
    t = R["tot"]
    assert (t["n"], t["w"], t["l"], t["p"]) == (6, 2, 3, 1)
    assert math.isclose(t["units"], sum(p["units"] for p in R["picks"]), abs_tol=0.01)
    assert math.isclose(t["units"], 100 / 118.34 + 100 / 110 - 3, abs_tol=0.01)
    assert R["proof"]["all"]["hit"]["n"] == 5 and R["proof"]["pp"]["hit"]["n"] == 4
    assert R["proof"]["alt"]["hit"]["n"] == 1
    # the fields other pages read (recap card, share card, landing page) are still there
    assert {"date", "player", "stat", "line", "pick", "prob", "actual", "result", "units", "pp"} <= set(R["picks"][0])


def test_play_column_decides_when_it_is_there():
    """From Dec 23 the tracker stamps each row with `play` when it logs it: that is final, whatever the edge says."""
    P = lambda play, *a, **k: dict(row(*a, **k), play=play)  # noqa: E731
    R = load([P(None, "2026-12-22", "Old"),                                   # logged before the column: the edge rule
              P(True, "2026-12-23", "A", nb=5), P(True, "2026-12-23", "B", edge=0.029, nb=2),
              P(False, "2026-12-23", "OneBook", edge=0.05, nb=1),            # backed by one sportsbook: a lean
              P(False, "2026-12-23", "Capped", edge=0.029, nb=1),
              P(False, "2026-12-23", "Pass", edge=-0.01, nb=5),
              P(False, "2026-12-23", "News", edge=0.07, nb=5, pm=0.62),       # sportsbooks at 60%+: check the news
              P(False, "2026-12-23", "NewsLess", edge=0.07, nb=5, pick="UNDER", pm=0.38, actual=10.0)])
    assert [p["player"] for p in R["picks"]] == ["Old", "A", "B"]
    assert {r[0] for d in R["leans"]["rows"].values() for r in d} == {"OneBook", "Capped"}
    assert (R["far"]["n"], R["far"]["w"]) == (2, 2)
    assert next(p for p in R["picks"] if p["player"] == "A")["nb"] == 5


def test_play_column_missing_keeps_the_edge_rule():
    R = load([row("2026-12-22", "A", nb=1), row("2026-12-23", "B", nb=5), row("2026-12-23", "C", edge=0.02)])
    assert [p["player"] for p in R["picks"]] == ["A", "B"] and R["leans"]["n"] == 1


def test_leans_are_separate_and_one_per_prop():
    rows = [row("2026-12-20", "A", edge=0.01, actual=25.0),                               # win (PrizePicks)
            row("2026-12-20", "A", edge=0.02, actual=25.0, dfs=False, odds=-110),         # the same prop at a sportsbook
            row("2026-12-20", "B", edge=0.0, actual=10.0),                                # loss, exactly break-even
            row("2026-12-21", "C", edge=0.029, actual=20.0, line=20.0),                   # tie
            row("2026-12-21", "D", edge=0.05, actual=25.0),                               # a play ...
            row("2026-12-21", "D", edge=0.01, actual=25.0, dfs=False, odds=-110),         # ... so its other price is no lean
            row("2026-12-21", "E", edge=-0.001, actual=25.0)]                             # pass
    R = load(rows)
    L = R["leans"]
    assert (L["n"], L["w"], L["l"], L["p"]) == (3, 1, 1, 1)
    assert L["rows"]["2026-12-20"][0] == ["A", "PTS", 20.5, "O", 0.58, 25, "w", 1]
    assert wlp(R["picks"]) == (1, 0, 0)
    # everything graded, passes included, both prices
    assert (R["lines"]["w"], R["lines"]["l"], R["lines"]["p"], R["lines"]["n"]) == (5, 1, 1, 7)


def test_pending_plays_are_listed_not_counted():
    rows = [row("2026-12-20", "Sat Out", actual=None), row("2026-12-20", "A"), row("2026-12-22", "B"),
            row("2026-12-22", "Late Game", actual=None), row("2026-12-22", "Late Lean", edge=0.01, actual=None)]
    R = load(rows)
    assert {(p["player"], p["st"]) for p in R["pend"]} == {("Sat Out", "none"), ("Late Game", "wait")}
    assert len(R["picks"]) == 2 and R["tot"]["n"] == 2
    assert R["since"] == "2026-12-20" and R["upto"] == "2026-12-22"


def test_only_pending_rows():
    R = load([row("2026-12-20", "A", actual=None)])
    assert R["picks"] == [] and R["tot"]["n"] == 0 and R["pend"][0]["st"] == "wait"
    json.dumps(R)


def test_days_include_nights_without_a_play():
    rows = [row("2026-12-20", "A"), row("2026-12-20", "A", dfs=False, odds=-110, edge=-0.01),
            row("2026-12-21", "B", edge=-0.02), row("2026-12-21", "C", edge=0.01, actual=3.0)]
    D = {d["d"]: d for d in load(rows)["days"]}
    assert (D["2026-12-20"]["w"], D["2026-12-20"]["l"], D["2026-12-20"]["props"]) == (1, 0, 1)
    assert (D["2026-12-21"]["w"], D["2026-12-21"]["l"], D["2026-12-21"]["props"]) == (0, 0, 2)
    assert (D["2026-12-21"]["lw"], D["2026-12-21"]["ll"]) == (0, 1)


def test_row_cap_never_changes_the_totals():
    rows = [row(f"2026-12-{20 + i % 10}", f"P{i}", actual=25.0 if i % 3 else 10.0) for i in range(420)]
    rows += [row("2026-12-29", f"L{i}", edge=0.01) for i in range(50)]
    R = load(rows)
    n_rows = len(R["picks"]) + sum(len(d) for d in R["leans"]["rows"].values())
    assert n_rows <= dashboard.RECORD_ROWS == 300
    assert R["tot"]["n"] == 420 and R["tot"]["w"] == 280 and R["tot"]["l"] == 140
    assert R["leans"]["n"] == 50
    assert R["picks"][-1]["date"] == "2026-12-29"      # the newest are kept, still oldest first
    assert R["picks"][0]["date"] > "2026-12-20"
    # room left over goes to the newest leans
    R = load([row("2026-12-20", "A")] + [row(f"2026-12-{20 + i % 5}", f"L{i}", edge=0.01) for i in range(400)])
    assert sum(len(d) for d in R["leans"]["rows"].values()) == 299 and "2026-12-20" not in R["leans"]["rows"]


def test_win_rate_range_stays_between_0_and_100():
    h = dashboard._hit(pd.DataFrame([row("2026-12-20", "A", actual=2.0)] * 3 + [row("2026-12-20", "B")]))
    assert h["n"] == 4 and h["wp"] == 0.25 and h["be"] == 0.542
    assert 0 < h["lo"] < 0.25 < h["hi"] < 1
    assert math.isclose(h["lo"], 0.0456, abs_tol=1e-3) and math.isclose(h["hi"], 0.6994, abs_tol=1e-3)  # Wilson
    assert dashboard._hit(pd.DataFrame(columns=["result"])) is None


def test_plays_needed_uses_the_chance_we_claim():
    """'How many picks until this means something' comes from the chance we print vs the break-even, not from the
    record so far: 1-3 must never read as 'about 5 more picks to know'."""
    g = pd.DataFrame([row("2026-12-20", "A", actual=2.0, prob=0.584)] * 3 + [row("2026-12-20", "B", prob=0.584)])
    h = dashboard._hit(g)
    assert h["said"] == 0.584
    assert 500 < h["need"] + h["n"] < 560          # 1.96^2 * .584 * .416 / .042^2 = 529
    h = dashboard._hit(pd.DataFrame([row("2026-12-20", "A", prob=0.54)] * 4))
    assert h["need"] is None                       # we don't even claim to beat the break-even


def test_calibration_counts_each_line_once():
    rows = []
    for i in range(40):   # said 57%: hits 24 of 40. Logged twice (sportsbook + PrizePicks at the same line)
        a = 25.0 if i < 24 else 10.0
        rows += [row("2026-12-20", f"P{i}", prob=0.57, edge=0.028, actual=a),
                 row("2026-12-20", f"P{i}", prob=0.57, edge=0.01, actual=a, dfs=False, odds=-110)]
    rows += [row("2026-12-20", f"U{i}", prob=0.48, pick="OVER", edge=-0.02, actual=10.0) for i in range(10)]  # we said Under 52%
    C = {c["b"]: c for c in load(rows)["cal"]}
    assert C["55-60%"]["n"] == 40 and C["55-60%"]["hit"] == 0.6 and C["55-60%"]["said"] == 0.57
    assert C["55-60%"]["lo"] < 0.57 < C["55-60%"]["hi"]
    assert C["50-55%"]["n"] == 10 and C["50-55%"]["hit"] == 1.0 and math.isclose(C["50-55%"]["said"], 0.52)


def test_scoreboard_says_who_was_closer():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        p = rng.uniform(0.35, 0.65)                                       # the books know the true chance
        a = 25.0 if rng.random() < p else 10.0
        m = float(np.clip(p + rng.normal(0, 0.25), 0.02, 0.98))           # our projection is a noisy copy
        rows.append(row("2026-12-20", f"P{i}", prob=0.85 * p + 0.15 * m, pm=p, pov=m, actual=a, edge=-0.01))
    S = load(rows)["src"]
    assert S["n"] == 400 and S["market"]["ll"] < S["model"]["ll"]
    assert S["model"]["said"] - S["model"]["hit"] > S["market"]["said"] - S["market"]["hit"]   # too sure of itself
    assert math.isclose(S["coin"], 0.6931, abs_tol=1e-4)


def test_flat_50_50_rows_say_nothing():
    # a PrizePicks line no sportsbook has: its market price is a flat 50%, so it can't be scored
    R = load([row("2026-12-20", "A", pm=0.5, pov=0.7, edge=-0.01), row("2026-12-20", "B", pm=0.56, pov=0.5, edge=-0.01)])
    assert R["src"]["n"] == 1


def test_books_side_when_lines_differ():
    rows = [row("2026-12-20", "A", line=20.5, ref=22.5, actual=25.0, pick="OVER", pm=0.55, edge=-0.01),    # books higher, went over
            row("2026-12-20", "B", line=20.5, ref=18.5, actual=25.0, pick="UNDER", pm=0.45, edge=-0.01),   # books lower, went over
            row("2026-12-20", "C", line=20.5, ref=22.5, actual=25.0, pick="UNDER", pm=0.55, edge=-0.01),   # the books' side, not ours
            row("2026-12-20", "D", line=20.5, ref=20.5, actual=25.0, edge=-0.01),                          # same line
            row("2026-12-20", "E", line=20.5, actual=25.0, edge=-0.01),                                    # no book line
            row("2026-12-20", "F", line=20.5, ref=22.5, actual=25.0, edge=-0.01, dfs=False, odds=-110)]    # not PrizePicks
    d = load(rows)["diff"]
    assert d["n"] == 3 and math.isclose(d["hit"], 2 / 3, abs_tol=1e-3) and math.isclose(d["said"], 0.55, abs_tol=1e-3)
    assert d["be"] == 0.542 and d["lo"] < d["hit"] < d["hi"]


def test_checks_since_the_dec_23_changes():
    rows = [row("2026-12-22", f"A{i}", edge=-0.01) for i in range(5)] + [row("2026-12-23", f"B{i}", edge=-0.01, nb=4) for i in range(3)]
    R = load(rows)
    assert R["src"]["n"] == 8 and R["after"]["src"]["n"] == 3 and R["after"]["from"] == "2026-12-23"
    assert load(rows[:5])["after"] is None


def test_one_book_picks_logged_with_a_capped_edge_are_leans():
    # tracker.log_edge can store a one-book (or no-book) pick just under 3%, with its real number in edge_raw
    R = load([dict(row("2026-12-23", "A", edge=0.029, nb=1), edge_raw=0.06, play=False), dict(row("2026-12-23", "B", nb=2), play=True)])
    assert [p["player"] for p in R["picks"]] == ["B"] and R["leans"]["n"] == 1


def test_ranges_widen_when_lines_come_from_the_same_games():
    # 60 lines from 60 player-games vs 60 lines from 6 player-games (all of a player's lines land together)
    solo = [row("2026-12-20", f"P{i}", stat="PTS", actual=25.0 if i % 2 else 10.0, edge=-0.01) for i in range(60)]
    packed = [row("2026-12-20", f"P{i // 10}", stat=f"S{i % 10}", actual=25.0 if (i // 10) % 2 else 10.0, edge=-0.01) for i in range(60)]
    a, b = load(solo)["cal"][0], load(packed)["cal"][0]
    assert a["n"] == b["n"] == 60 and a["g"] == 60 and b["g"] == 6
    assert (b["hi"] - b["lo"]) > 2 * (a["hi"] - a["lo"])


def test_closing_price_only_from_dec_23():
    # before Dec 23 the evening price check never worked: those rows carry clv 0 and must not count as measured
    R = load([row("2026-12-20", "A", clv=0.0), row("2026-12-22", "B", clv=0.02, clv_beat=1.0)])
    assert R["clv"] is None and "clv" not in R["proof"]["all"]
    rows = [row("2026-12-23", "A", nb=4, clv=0.02, clv_beat=1.0), row("2026-12-23", "B", nb=4, clv=-0.01, clv_beat=0.0),
            row("2026-12-24", "C", nb=4, clv=0.0), row("2026-12-24", "D", nb=4, edge=0.01, clv=0.03, clv_beat=1.0),
            row("2026-12-24", "E", nb=4)]
    c = load(rows)["clv"]
    assert (c["n"], c["up"], c["down"], c["same"]) == (4, 2, 1, 1) and math.isclose(c["avg"], 0.01)


def test_results_map_for_saved_slips():
    rows = [row("2026-12-20", "Sat Out", actual=None), row("2026-12-20", "A", stat="PTS", actual=22.0),
            row("2026-12-20", "A", stat="REB", actual=5.0, line=4.5, edge=-0.01),
            row("2026-12-20", "A", stat="PR", actual=27.0, line=24.5, edge=-0.01),                # PTS and REB are there: not needed
            row("2026-12-20", "B", stat="PRA", actual=31.0, line=24.5, edge=-0.01),               # parts missing: keep the total
            row("2026-12-22", "C", stat="AST", actual=4.0, line=4.5), row("2026-12-22", "Late", actual=None)]
    r = load(rows)["res"]
    assert r["2026-12-20"]["A"] == {"PTS": 22, "REB": 5}
    assert r["2026-12-20"]["B"] == {"PRA": 31}
    assert r["2026-12-20"]["Sat Out"] is None          # that night is done and there is no box score
    assert "Late" not in r["2026-12-22"]               # his game may still be going: say nothing
    big = [row(f"2026-12-{10 + i // 100}", f"P{i}", edge=-0.01) for i in range(900)]
    r = load(big)["res"]
    assert sum(len(v) for v in r.values()) <= dashboard.RECORD_ROWS and max(r) == "2026-12-18"


def test_far_off_lines_are_disclosed():
    R = load([row("2026-12-20", "A", edge=0.2), row("2026-12-20", "B", edge=0.3, actual=3.0), row("2026-12-20", "C")])
    assert (R["far"]["n"], R["far"]["w"], R["far"]["l"]) == (2, 1, 1) and R["tot"]["n"] == 1


def test_old_files_without_new_columns():
    keep = ["game_date", "player", "stat", "line", "pick", "pick_prob", "pick_odds", "actual", "result", "units"]
    R = load(pd.DataFrame([row("2026-12-20", "A"), row("2026-12-21", "B", actual=1.0)])[keep].to_dict("records"))
    assert wlp(R["picks"]) == (1, 1, 0) and R["tot"]["n"] == 2       # no edge column: every line counts, as before
    json.dumps(R)


def test_record_is_valid_json_with_no_nan():
    rows = [row("2026-12-20", "A"), row("2026-12-20", "B", ref=21.5), row("2026-12-23", "C", nb=1, actual=None),
            row("2026-12-23", "D", nb=5, clv=0.01, clv_beat=1.0)]
    json.loads(json.dumps(load(rows), allow_nan=False))


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
            n += 1
    print(f"{n} tests passed")
