"""Plain-script tests for tennis/rules.py. Run: python3 tests/test_tennis_rules.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tennis.rules import (FANTASY_WEIGHTS_2019, ODDS_API, STATS, fantasy_score,  # noqa: E402
                          grade_status, is_push, odds_call_cost)

passed = 0


def check(cond, msg):
    global passed
    assert cond, msg
    passed += 1


# 1. PrizePicks' own worked example: Fils d. Tiafoe 7-6(11) 5-7 6-2, 21 aces, 4 DF -> 24.5
#    games 7+5+6=18 vs 6+7+2=15; sets 2-1; 10 + 3 + 3 + 10.5 - 2 = 24.5
check(float(fantasy_score(18, 15, 2, 1, 21, 4, True, False)) == 24.5, "Fils example")

# 2. Loser side of the same match with 10 aces, 3 DF: 10 - 3 - 3 + 5 - 1.5 = 7.5
check(float(fantasy_score(15, 18, 1, 2, 10, 3, False, False)) == 7.5, "loser side")

# 3. Best-of-5 straight sets 6-3 6-4 6-2, 12 aces 2 DF: 10 + 9 + 9 + 6 - 1 = 33 (no bonus)
check(float(fantasy_score(18, 9, 3, 0, 12, 2, True, True)) == 33.0, "bo5 straight sets")

# 4. Double bagel loss 0-6 0-6, 0 aces, 5 DF: 10 - 12 - 6 - 2.5 = -10.5
check(float(fantasy_score(0, 12, 0, 2, 0, 5, False, False)) == -10.5, "double bagel loss")

# 5. Vectorized over sims
gw = np.array([18, 15, 0]); gl = np.array([15, 18, 12])
sw = np.array([2, 1, 0]); sl = np.array([1, 2, 2])
ac = np.array([21, 10, 0]); df = np.array([4, 3, 5])
out = fantasy_score(gw, gl, sw, sl, ac, df, sw > sl, (sw > sl) & (sl == 0))
check(out.shape == (3,) and np.allclose(out, [24.5, 7.5, -10.5]), "vectorized")

# 6. Legacy 2019 weights (ace +1 / DF -1) give 33 for the Fils match
check(float(fantasy_score(18, 15, 2, 1, 21, 4, weights=FANTASY_WEIGHTS_2019)) == 33.0, "2019 weights")

# 7. Grading
check(grade_status(0, 0, 1) == "action", "completed -> action")
check(grade_status(0, 1, 0) == "void", "walkover -> void")
check(grade_status(1, 0, 0) == "void", "retirement -> void (default policy)")
check(grade_status(1, 0, 0, decided=True, policy="void_unless_decided") == "action", "decided stands")
check(grade_status(1, 0, 0, policy="action") == "action", "action policy")
arr = grade_status(np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([1, 0, 0]))
check(list(arr) == ["action", "void", "void"], "vectorized grading")

# 8. Push + odds cost + stat table
check(bool(is_push(36, 36.0)) and not bool(is_push(36, 35.5)), "push")
check(odds_call_cost(3, 1) == 3 and odds_call_cost(1, 2, historical=True) == 20, "odds cost")
check(ODDS_API["sport_key_pattern"] == "tennis_{tour}_{tournament}", "sport key pattern")
check(STATS["Fantasy Score"]["key"] == "fantasy" and len(STATS) == 8, "stats table")

print(f"{passed} tests passed")
