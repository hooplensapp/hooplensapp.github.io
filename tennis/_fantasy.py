"""Resolve the Fantasy Score formula.

The real formula lives in ``tennis/rules.py`` (written by the rules agent).
Until it exists we fall back to a clearly-marked PLACEHOLDER with the SPEC
signature so the rest of the pipeline runs.
"""
from __future__ import annotations

import numpy as np


def placeholder_fantasy_score(games_won, games_lost, sets_won, sets_lost, aces, dfs,
                              won_match, straight_sets):
    """PLACEHOLDER - NOT the verified PrizePicks formula. Replace via tennis/rules.py."""
    g_w = np.asarray(games_won, float)
    return (10.0
            + 1.0 * g_w - 1.0 * np.asarray(games_lost, float)
            + 3.0 * np.asarray(sets_won, float) - 3.0 * np.asarray(sets_lost, float)
            + 0.5 * np.asarray(aces, float) - 0.5 * np.asarray(dfs, float)
            + 6.0 * np.asarray(won_match, float)
            + 6.0 * np.asarray(straight_sets, float))


def get_fantasy_score():
    """Return (fn, is_placeholder)."""
    try:
        from tennis.rules import fantasy_score  # type: ignore
        return fantasy_score, False
    except Exception:  # module missing or broken: keep running on the placeholder
        return placeholder_fantasy_score, True
