"""PrizePicks tennis rules + The Odds API tennis coverage, for Hoop Lens Tennis.

Every constant here is backed by a public source listed in tennis/RULES.md.
Anything marked UNVERIFIED there is a conservative assumption, not a quoted rule.

Pure python + numpy; no network access, no API keys.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# 1. PrizePicks tennis Player Pick stat types
# ---------------------------------------------------------------------------
# Stat list: PrizePicks Playbook, "Stack Tennis Winners & Player Picks" (2026-08-26).
# Definitions: PrizePicks does not publish them on the public web (they live in
# the in-app scoring chart). The definitions below are the industry-standard
# meaning, cross-checked with PrizePicks Playbook usage (e.g. "Total Games" lines
# of 33.5-40.5 for Slam matches = both players combined) and Underdog/Sleeper
# public rules. `verified` says whether PrizePicks itself states the definition.
STATS: dict[str, dict] = {
    "Fantasy Score": {
        "key": "fantasy",
        "definition": "PrizePicks tennis fantasy points for the player in this match; see fantasy_score().",
        "scope": "player",
        "verified": True,
    },
    "Total Games": {
        "key": "total_games",
        "definition": "Games played in the match by BOTH players combined (a tiebreak counts as one game).",
        "scope": "match",
        "verified": False,  # combined scope inferred from PrizePicks Playbook line sizes
    },
    "Total Games Won": {
        "key": "games_won",
        "definition": "Games won by the player across the match; a won tiebreak counts as one game (7-6 = 7 games).",
        "scope": "player",
        "verified": False,
    },
    "Total Sets": {
        "key": "total_sets",
        "definition": "Sets played in the match by both players combined (2-3 in best-of-3, 3-5 in best-of-5).",
        "scope": "match",
        "verified": False,
    },
    "Aces": {
        "key": "aces",
        "definition": "Aces served by the player in the match (official stats provider).",
        "scope": "player",
        "verified": False,
    },
    "Double Faults": {
        "key": "dfs",
        "definition": "Double faults committed by the player in the match.",
        "scope": "player",
        "verified": False,
    },
    "Break Points Won": {
        "key": "bp_won",
        "definition": ("Break points converted by the player = games won on the opponent's serve "
                       "(breaks of serve). Tiebreak mini-breaks do not count."),
        "scope": "player",
        "verified": False,
    },
    "Total Tie Breaks": {
        "key": "total_tb",
        "definition": "Number of tiebreaks played in the match (both players; a set reaching 6-6).",
        "scope": "match",
        "verified": False,  # could be 'tiebreaks won by player'; check in-app chart
    },
}

# Stats the PrizePicks Playbook marks as available for live (in-match) picks.
LIVE_STATS = ("Total Games", "Total Games Won", "Total Sets")

# ---------------------------------------------------------------------------
# 2. Fantasy Score
# ---------------------------------------------------------------------------
# Verified current weights (PrizePicks Playbook notes, Jul/Aug 2026, and checked
# against PrizePicks' own worked example: Fils d. Tiafoe 7-6 5-7 6-2, 21 aces,
# 4 DF -> 24.5). No match-win bonus, no straight-sets bonus, no best-of-5 change.
FANTASY_WEIGHTS = {
    "match_played": 10.0,
    "game_won": 1.0,
    "game_lost": -1.0,
    "set_won": 3.0,
    "set_lost": -3.0,
    "ace": 0.5,
    "double_fault": -0.5,
    "match_won": 0.0,
    "straight_sets": 0.0,
    "break_won": 0.0,
}

# Historical weights (RotoWire, 2019): aces +1 / DF -1. Kept only for backtests
# on very old lines; do not use for current boards.
FANTASY_WEIGHTS_2019 = dict(FANTASY_WEIGHTS, ace=1.0, double_fault=-1.0)


def fantasy_score(games_won, games_lost, sets_won, sets_lost, aces, dfs,
                  won_match=None, straight_sets=None, *, breaks_won=0,
                  weights: dict | None = None, **kw):
    """Vectorized PrizePicks tennis Fantasy Score.

    score = 10 + games_won - games_lost + 3*sets_won - 3*sets_lost
               + 0.5*aces - 0.5*dfs

    All inputs broadcast with numpy (scalars or arrays, e.g. (n_sims,) arrays).
    `won_match`, `straight_sets`, `breaks_won` are accepted so the signature is
    stable, but carry weight 0 under the verified formula (pass `weights=` to
    experiment, e.g. FANTASY_WEIGHTS_2019). Extra **kw is ignored.
    Returns a float ndarray (0-d for scalar inputs).
    """
    w = FANTASY_WEIGHTS if weights is None else {**FANTASY_WEIGHTS, **weights}
    gw = np.asarray(games_won, dtype=float)
    gl = np.asarray(games_lost, dtype=float)
    sw = np.asarray(sets_won, dtype=float)
    sl = np.asarray(sets_lost, dtype=float)
    ac = np.asarray(aces, dtype=float)
    df = np.asarray(dfs, dtype=float)
    out = (w["match_played"]
           + w["game_won"] * gw + w["game_lost"] * gl
           + w["set_won"] * sw + w["set_lost"] * sl
           + w["ace"] * ac + w["double_fault"] * df)
    if w["match_won"]:
        mw = sw > sl if won_match is None else np.asarray(won_match, dtype=bool)
        out = out + w["match_won"] * mw
    if w["straight_sets"]:
        if straight_sets is None:
            straight_sets = (sw > sl) & (sl == 0)
        out = out + w["straight_sets"] * np.asarray(straight_sets, dtype=bool)
    if w["break_won"]:
        out = out + w["break_won"] * np.asarray(breaks_won, dtype=float)
    return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------
# 3. Grading: retirements / walkovers / unfinished matches
# ---------------------------------------------------------------------------
# UNVERIFIED for PrizePicks (rule lives in the in-app tennis scoring chart).
# Default = the conservative industry rule (Sleeper: any retirement/DQ/withdrawal
# voids picks on that player; Underdog: void unless already decided). Walkover =
# the player never took the court, which is a DNP under PrizePicks' general DNP
# policy (verified). PrizePicks treats a void like a DNP: removed, lineup drops a tier.
RETIREMENT_POLICY = "void"  # "void" | "void_unless_decided" | "action"


def grade_status(retired, walkover, completed, decided=False, policy: str | None = None):
    """Return "void" or "action" for a pick on a match (scalar or arrays).

    retired:   1 if the match ended by retirement/default (RET/DEF) after starting
    walkover:  1 if W/O (never started)                      -> always "void" (DNP)
    completed: 1 if the match was played to its natural end (incl. resumed after suspension)
    decided:   1 if the pick's outcome was already mathematically settled when the
               match stopped (only used by policy "void_unless_decided")
    policy:    override RETIREMENT_POLICY.
    """
    policy = policy or RETIREMENT_POLICY
    r = np.asarray(retired, dtype=bool)
    wo = np.asarray(walkover, dtype=bool)
    c = np.asarray(completed, dtype=bool)
    d = np.asarray(decided, dtype=bool)
    unfinished = r | ~c
    if policy == "void":
        void = wo | unfinished
    elif policy == "void_unless_decided":
        void = wo | (unfinished & ~d)
    elif policy == "action":
        void = wo | (~c & ~r)  # retirements stand; abandoned/never-finished still void
    else:
        raise ValueError(f"unknown policy {policy!r}")
    res = np.where(void, "void", "action")
    return str(res) if res.ndim == 0 else res


def is_push(value, line):
    """PrizePicks 'Tied Projection': exact match to the decimal -> neither win nor loss."""
    return np.isclose(np.asarray(value, dtype=float), np.asarray(line, dtype=float))


# ---------------------------------------------------------------------------
# 4. The Odds API (public docs only; never called from here)
# ---------------------------------------------------------------------------
ODDS_API = {
    "base_url": "https://api.the-odds-api.com/v4",
    "sport_key_pattern": "tennis_{tour}_{tournament}",  # tour in {atp, wta}
    "sport_key_examples": ["tennis_atp_aus_open_singles", "tennis_wta_aus_open_singles",
                           "tennis_atp_french_open", "tennis_wta_miami_open"],
    "coverage": "Grand Slams, ATP 1000, ATP 500, WTA 1000, WTA 500 (one key per tournament; "
                "only returns data while that tournament is in season). No 250s/Challengers/ITF.",
    "list_in_season": "GET /v4/sports?apiKey=... (free, 0 credits); filter key.startswith('tennis_'). "
                      "all=true also returns out-of-season keys.",
    "events": "GET /v4/sports/{sport}/events (free) -> event ids / players / commence_time.",
    "markets": {
        "h2h": "match winner (main coverage)",
        "spreads": "game handicap (games spread), limited bookmakers",
        "totals": "total games over/under (match), limited bookmakers",
    },
    "event_only_markets": ["h2h_s1", "h2h_s2", "spreads_s1", "totals_s1",
                           "alternate_set_spreads", "alternate_set_totals",
                           "alternate_totals_s1", "alternate_totals_s2"],
    "player_props": None,  # no tennis player-prop markets listed in the docs
    "regions": ["us", "us2", "uk", "eu", "au", "us_dfs", "us_ex", "ca", "de", "fi", "fr", "se"],
    "sharp_book": "pinnacle (region eu)",
    "cost": {
        "/sports": 0, "/events": 0,
        "/odds": "markets x regions (e.g. h2h,spreads,totals x uk = 3)",
        "/events/{id}/odds": "unique markets returned x regions (empty response = 0)",
        "/scores": "1, or 2 with daysFrom",
        "historical": "10 x markets x regions (paid plans only)",
        "bookmakers_param": "every 10 bookmakers = 1 region",
    },
    "quota_headers": ["x-requests-remaining", "x-requests-used", "x-requests-last"],
}


def odds_call_cost(n_markets: int, n_regions: int = 1, historical: bool = False) -> int:
    """Credits for one /odds call per the public docs."""
    c = int(n_markets) * int(n_regions)
    return 10 * c if historical else c
