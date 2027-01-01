"""Results tracker.

  * Prop picks: the day's first `props` run is the official card, locked at its price (merge_day);
    later runs only drop scratched players, add lines posted later, and record closing prices.
    `grade` checks them against real box scores: record, win %, units won (ROI),
    and calibration (does a 60% pick actually win ~60%?).
  * Projections: every `project` / `startsit` / `props` run logs all projections.
    `grade` reports the model's real error per stat, game by game.
"""
from __future__ import annotations

import html
import json
import os
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd

from config import OUT_DIR, TARGETS

PICKS = OUT_DIR / "tracker_picks.csv"
PROJ = OUT_DIR / "tracker_projections.csv"
COMPOSITE = {"PRA": ["PTS", "REB", "AST"], "PR": ["PTS", "REB"], "PA": ["PTS", "AST"],
             "RA": ["REB", "AST"], "STOCKS": ["STL", "BLK"]}


def american_to_prob(o):
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def payout(o):
    """Profit per 1 unit risked at American odds."""
    o = float(o)
    return o / 100 if o > 0 else 100 / -o


def _num(v):
    """A finite float, else None (blank CSV cells, None, text)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _getter(r):
    """Read a field off a dict, a Series or an itertuples row, None when it isn't there."""
    return r.get if isinstance(r, (dict, pd.Series)) else lambda c, d=None: getattr(r, c, d)


def stamp_et() -> str:
    """Now in New York, "YYYY-MM-DD HH:MM": every time in the pick log and the lines files is Eastern, wherever this runs."""
    return pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M")


def _append(path, new, keys):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(keys, keep="last")
    new.to_csv(path, index=False)
    return new


# ------------------------------------------------------------------ player names
@lru_cache(maxsize=None)
def name_key(name) -> str:
    """Loose player-name key (accents, punctuation, Jr./III dropped): the books, the injury report, NBA.com and ESPN
    all spell some players differently."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def same_player(a, b) -> bool:
    """Two spellings of one player: the same loose key, the same letters (Finney-Smith / Finney Smith), or the same
    last name with one first name starting the other (Herb / Herbert). Jalen and Jaylin Williams stay two people."""
    a, b = name_key(a), name_key(b)
    if a == b or a.replace(" ", "") == b.replace(" ", ""):
        return bool(a)
    (fa, _, la), (fb, _, lb) = a.partition(" "), b.partition(" ")
    return bool(la) and la == lb and min(len(fa), len(fb)) >= 2 and (fa.startswith(fb) or fb.startswith(fa))


# ------------------------------------------------------------------ sportsbook quotes
# (The Odds API key, our short code, the name it shows) - the codes are what books_json and the app use
BOOKS = [("draftkings", "DK", "DraftKings"), ("fanduel", "FD", "FanDuel"), ("betmgm", "MGM", "BetMGM"),
         ("williamhill_us", "CZR", "Caesars"), ("espnbet", "TSB", "theScore Bet"), ("fanatics", "FAN", "Fanatics"),
         ("hardrockbet", "HR", "Hard Rock Bet"), ("betrivers", "BR", "BetRivers"), ("bovada", "BOV", "Bovada"),
         ("betonlineag", "BOL", "BetOnline.ag"), ("pinnacle", "PIN", "Pinnacle"), ("novig", "NOV", "Novig")]
FAIR_ONLY = {"BOL", "PIN", "NOV"}   # count toward the fair price, never shown as the price to take
_CODES = {x.lower(): c for k, c, t in BOOKS for x in (k, t)}
_TITLES = {c: t for _, c, t in BOOKS}


def book_code(book) -> str:
    """'espnbet' or 'theScore Bet' -> 'TSB'; a book we have no code for keeps its own key, upper-cased."""
    return _CODES.get(str(book).lower(), str(book).upper())


def book_title(code) -> str:
    return _TITLES.get(code, str(code))


def real_quote(over, under) -> bool:
    """A main line sits near 50/50. A quote whose fair chance is past 80/20 is a leftover offer at some far-off number
    (Novig, Dec 23-24: 107 of them, like 29.5 at -19900 for a 15.5-point scorer), not an opinion on the line."""
    return over is None or under is None or 0.20 <= market_over(over, under) <= 0.80


def quotes_of(r) -> list:
    """The sportsbook quotes behind a lines-file row: [(code, line, over, under), ...].
    Files pulled before every book was kept (Dec 23) have one: ref_* on a PrizePicks row, the row itself on a
    sportsbook row. No book at all -> []."""
    g = _getter(r)
    j = g("books_json", None)
    if isinstance(j, str):
        try:
            return [q for q in ((str(c), float(ln), _num(o), _num(u)) for c, ln, o, u in json.loads(j)) if real_quote(q[2], q[3])]
        except (TypeError, ValueError):
            pass
    d = g("dfs", False)
    if d is not None and d == d and bool(d):   # d == d: not NaN
        ln, o, u, b = _num(g("ref_line", None)), _num(g("ref_over", None)), _num(g("ref_under", None)), g("ref_book", None)
        return [] if ln is None else [(book_code(b), ln, o, u)]
    ln, o, u, b = _num(g("line", None)), _num(g("over_odds", None)), _num(g("under_odds", None)), g("book", None)
    return [] if ln is None or (o is None and u is None) else [(book_code(b), ln, o, u)]


def main_line(quotes):
    """The books' main line: the one most of them hang. A tie goes to the line closest to their fair line, i.e. the
    one priced closest to even, then to the first book's."""
    by = {}
    for _, ln, o, u in quotes:
        by.setdefault(float(ln), []).append(market_over(o, u))
    if not by:
        return None
    order = list(by)
    return min(order, key=lambda ln: (-len(by[ln]), round(abs(sum(by[ln]) / len(by[ln]) - 0.5), 6), order.index(ln)))


# ------------------------------------------------------------------ logging
DFS_BREAKEVEN = 0.542   # per-pick win rate a 5/6-pick PrizePicks Flex needs (2-pick Power: 0.577)
DFS_ODDS = -118.34       # American odds with exactly that break-even (54.2%), used for edges and grading units

# Goblins & demons. PrizePicks doesn't publish a fixed per-leg payout for them: its help center says demon
# boosts vary (higher line -> bigger boost) and goblins pay less (https://www.prizepicks.com/help-center/demons-and-goblins),
# and The Odds API only carries placeholder prices (goblins: the default, demons: +100), which say nothing
# about the real payout. So the break-even comes from a configurable payout multiplier per leg, relative to
# a standard leg:
#     break-even(type) = DFS_BREAKEVEN / multiplier(type)
# This is exact for an all-must-hit (Power) entry, where a leg's payout factor is multiplied into the entry
# payout (a 1.25x leg needs 1/1.25 the win rate of a standard leg); for Flex entries it's an approximation.
# Defaults are deliberately conservative (a smaller demon boost / a bigger goblin cut than PrizePicks often
# shows) so a goblin/demon only counts as a play with real room. Override with HL_GOBLIN_MULT / HL_DEMON_MULT
# after checking the multiplier your entry screen shows.
PP_PAYOUT_MULT = {"standard": 1.0,
                  "goblin": float(os.environ.get("HL_GOBLIN_MULT", "0.80")),
                  "demon": float(os.environ.get("HL_DEMON_MULT", "1.25"))}
ALT_TYPES = ("goblin", "demon")


def pp_breakeven(pp_type=None):
    """Per-pick win rate a PrizePicks leg of this type needs (standard 54.2%)."""
    m = PP_PAYOUT_MULT.get(str(pp_type or "standard").lower(), 1.0) or 1.0
    return float(min(0.95, max(0.05, DFS_BREAKEVEN / m)))


def be_to_american(be):
    """American odds whose break-even is `be` (0.542 -> -118.34)."""
    be = float(be)
    return round(-100 * be / (1 - be), 2) if be >= 0.5 else round(100 * (1 - be) / be, 2)


BLEND_FILE = OUT_DIR / "blend.json"
# Weight on the model; the rest goes to the sportsbooks' own fair price. On 1,455 graded props (429 player-games, Dec 17-22)
# the best fit is 0.065 with a standard error of 0.24: nothing yet says the model adds to the price. So it starts at 5%.
BLEND_PRIOR = 0.05
BLEND_PRIOR_SD = 0.05    # one player-game says ~0.04 about the weight (1/variance), so the prior is worth ~10,000 of them
BLEND_W_DEFAULT = BLEND_PRIOR
PLAY_EDGE = 0.03         # a blended edge this big is a "play" ...
MAX_EDGE = 0.15          # ... unless it's bigger than this: the line looks wrong, usually news we don't have
TOO_GOOD = 0.60          # same when the books alone give our side this much ("Check news"): on 3 seasons of points lines, sides
#                          said to be 58%+ won about half the time (research history.md)


def blend_w():
    try:
        j = json.loads(BLEND_FILE.read_text())
        return float(j["w"]) if j.get("v", 1) >= 2 else BLEND_W_DEFAULT   # v1 fits couldn't go below 0.15
    except Exception:  # noqa: BLE001
        return BLEND_W_DEFAULT


def blend_cap(clusters):
    """The most weight the model may get after this many graded player-games: 10% up to 1,000, 15% at 2,000, 30% at
    5,000, 50% from 9,000 (about half a season) on."""
    return round(float(np.clip(0.05 + clusters / 20000, 0.10, 0.50)), 4)


def market_over(over_odds=None, under_odds=None, dfs=False):
    """The book's fair P(over) with the vig removed. Pick'em lines are set near 50/50."""
    if dfs:
        return 0.5
    ok = lambda o: o is not None and not (isinstance(o, float) and np.isnan(o))  # noqa: E731
    io = american_to_prob(over_odds) if ok(over_odds) else None
    iu = american_to_prob(under_odds) if ok(under_odds) else None
    if io is not None and iu is not None:
        return io / (io + iu)
    if io is not None:
        return io - 0.024
    if iu is not None:
        return 1 - (iu - 0.024)
    return 0.5


# ------------------------------------------------------------------ consensus price (every sportsbook)
# Each book's vig is removed proportionally (market_over), its line + price become the mean that explains them under the
# stat's own distribution (what model.implied_over does for one book), and that is read at the line we care about, so a
# book hanging 25.5 also says something about 24.5. The books are then averaged in logit space, equal weights.
#   Vig: on the 1,455 graded sportsbook props (Dec 17-22) proportional had the best log loss (0.69212; additive 0.69230,
#   power 0.69241), so it stays.
#   All books count, equally. Checked on 34,067 real points props with 3+ books (Oct 2023 - Apr 2026, about 12 h before tip):
#   leaving out a book that sits far from the others made the log loss WORSE at every cut-off tried (0.15-0.5 logit), and so
#   did the median: the odd one out is more often early than stale. Against DraftKings alone (31,259 props) the average of
#   all books was better in each of three seasons; two books already bring most of that.
#   Shrink: the average is a little too sure of itself and overs land a little less often than priced, so its logit is
#   pulled in before anything else uses it: SHRINK = (slope, intercept), fitted on those same points props (research
#   history.md). That was points only. Rebounds, assists and threes were checked on their own on Jan 1 (about 10,000 props
#   Oct 20 - Dec 22, 2026, at three times of day): the best slope is 1.04-1.11, above 0.925 on both halves, so the books'
#   average is used as it is, and for reb+ast too. Combos with points and the rest keep the cautious slope: not tested.
#   The fit saw main lines, priced between about 40% and 60%. Past that the correction stays at its 40/60 size: the bare
#   slope would lift a 14% long shot to 16% and call it value.
SHRINK = {"PTS": (0.925, -0.037), **dict.fromkeys(("REB", "AST", "FG3M", "RA"), (1.0, 0.0)), None: (0.925, 0.0)}
SHRINK_RANGE = float(np.log(0.6 / 0.4))
MIN_BOOKS = 2          # a play needs at least this many sportsbooks behind its price: one book is one opinion


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def shrink_pc(stats, p):
    """The books' average, pulled in by SHRINK (one stat per probability)."""
    ab = np.array([SHRINK.get(s, SHRINK[None]) for s in stats], float).reshape(-1, 2)
    p = np.asarray(p, float)
    x = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(x / (1 - x))
    x = x - (1 - ab[:, 0]) * np.clip(x, -SHRINK_RANGE, SHRINK_RANGE) + ab[:, 1]
    return np.where(np.isfinite(p), 1 / (1 + np.exp(-x)), np.nan)


def _mean_for(d, line, p, minutes):
    """The mean at which this stat's distribution gives P(over line) = p: model.implied_over's search, for many
    prices at once (uncalibrated: it's the market's view, not ours)."""
    from model import prob_over
    lo, hi = np.full(len(line), 0.05), np.full(len(line), 400.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        low = prob_over(d, mid, line, minutes, calibrated=False) < p
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def _fair_line(d, mu, minutes):
    """The line where P(over) crosses 50%, read between the two half-point lines around it."""
    from model import prob_over
    over = lambda x: prob_over(d, mu, x, minutes, calibrated=False)  # noqa: E731
    lo = np.floor(mu) + 0.5
    for step, wrong in ((-1, lambda x: (over(x) < 0.5) & (x > -0.5)), (1, lambda x: over(x + 1) >= 0.5)):
        for _ in range(100):
            w = wrong(lo)
            if not w.any():
                break
            lo = np.where(w, lo + step, lo)
    a, b = over(lo), over(lo + 1)
    return lo + (a - 0.5) / np.maximum(a - b, 1e-9)


def price(disp, stats, lines, minutes, quotes) -> pd.DataFrame:
    """The books' fair price for many rows at once. stats / lines / minutes / quotes (see quotes_of) are one per row.
      pc  consensus P(over the row's line) after SHRINK, whole-number lines without the push; NaN when no book quotes it
      raw the same before SHRINK
      nb  how many sportsbooks are in it
      fl  the books' fair line: where that probability is 50%"""
    n = len(lines)
    pc, fl, nb = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    lines, minutes = np.asarray(lines, float), np.asarray(minutes, float)
    by_stat = {}
    for i, (s, q) in enumerate(zip(stats, quotes)):
        if q and s in disp and np.isfinite(lines[i]):
            by_stat.setdefault(s, []).append(i)
    from model import prob_over
    for s, rows in by_stat.items():
        d, size = disp[s], np.array([len(quotes[i]) for i in rows])
        ql = np.array([x[1] for i in rows for x in quotes[i]], float)
        qp = np.array([market_over(x[2], x[3]) for i in rows for x in quotes[i]], float)
        at = np.repeat(np.array(rows), size)
        ref, m = np.repeat([main_line(quotes[i]) for i in rows], size), minutes[at]
        u, back = np.unique(np.column_stack([ql, qp, m]), axis=0, return_inverse=True)
        mu = _mean_for(d, u[:, 0], u[:, 1], u[:, 2])[np.ravel(back)]
        read = lambda x: np.where(ql == x, qp, prob_over(d, mu, x, m, calibrated=False))  # noqa: E731
        here, main = read(lines[at]), read(ref)     # every book at the row's line, and at the books' main line
        lh, lm = _logit(here), _logit(main)
        mid = np.empty(len(rows))                   # the consensus at the main line: gives the fair line
        for j, (i, a, b) in enumerate(zip(rows, np.cumsum(size) - size, np.cumsum(size))):
            nb[i] = b - a
            if b - a == 1:                          # one book: its own number, untouched
                pc[i], mid[j] = here[a], main[a]
            else:
                pc[i], mid[j] = (1 / (1 + np.exp(-x[a:b].mean())) for x in (lh, lm))
        first = np.cumsum(size) - size
        fl[rows] = _fair_line(d, _mean_for(d, ref[first], mid, m[first]), m[first])
    return pd.DataFrame(dict(pc=shrink_pc(stats, pc), nb=nb, fl=fl, raw=pc))


def price_lines(df, disp, minutes) -> pd.DataFrame:
    """price() for lines-file rows, rounded the way the board and the tracker use it (4 decimals, so both make the
    same pick from the same number). Adds bk, the quotes themselves. None, not a number, where no book has a price."""
    q = [quotes_of(r) for r in df.itertuples()]
    r = price(disp, [str(s).upper() for s in df["stat"]], df["line"], minutes, q)
    none = lambda x, d: None if not np.isfinite(x) else round(float(x), d)  # noqa: E731
    whole = lambda x: None if x is None else int(x) if x == int(x) else x  # noqa: E731
    out = pd.DataFrame(index=df.index)
    out["pc"] = pd.Series([none(x, 4) for x in r["pc"]], index=df.index, dtype=object)
    out["nb"] = r["nb"].to_numpy()
    out["fl"] = pd.Series([none(x, 1) for x in r["fl"]], index=df.index, dtype=object)
    out["bk"] = pd.Series([[[c, ln, whole(o), whole(u)] for c, ln, o, u in x] for x in q], index=df.index, dtype=object)
    return out


# What counts as a play is decided once, when the pick is logged, and stored in the `play` column; every count reads that.
# Rows from before Dec 23 have no `play` and keep the rule they were made under (edge 3-15%). Nothing logged is rewritten.
# Anything that still selects by `edge` alone must reach the same answer, so a pick that clears the bar but isn't a play
# (one book, no book, too good) is logged with an edge just under it and its real number in edge_raw.
def is_play(edge, nb, pc=None, side="OVER", kind="") -> bool:
    """A standard line with a 3-15% edge, MIN_BOOKS sportsbooks behind the price, and not too good to be true."""
    return kind not in ALT_TYPES and PLAY_EDGE <= edge <= MAX_EDGE and nb >= MIN_BOOKS and not too_good(pc, side, kind)


def too_good(pc, side, kind="") -> bool:
    """The books' price gives our side TOO_GOOD or more. Goblins are meant to be likely: exempt, like demons."""
    pc = _num(pc)
    return kind not in ALT_TYPES and pc is not None and (pc if side == "OVER" else 1 - pc) >= TOO_GOOD


def log_edge(edge, nb, pc=None, side="OVER", kind=""):
    """The edge a pick is logged with: 4 decimals, never rounded or allowed up over the bar. (Goblins and demons are
    judged in their own block, by edge, so there it's only the number of books that holds them under it.)"""
    e = round(float(edge), 4)
    if edge < PLAY_EDGE:
        return min(e, PLAY_EDGE - 0.0001)
    return PLAY_EDGE - 0.001 if nb < MIN_BOOKS or too_good(pc, side, kind) else e


def play_mask(d) -> pd.Series:
    """Which logged rows are plays: the stored `play`; for rows from before it was stored, edge 3-15%."""
    e = pd.to_numeric(d["edge"], errors="coerce") if "edge" in d else pd.Series(np.nan, index=d.index)
    old = (e >= PLAY_EDGE) & (e <= MAX_EDGE)
    if "play" not in d:
        return old
    said = d["play"].map(lambda x: {"true": 1.0, "1.0": 1.0, "1": 1.0, "false": 0.0, "0.0": 0.0, "0": 0.0}.get(str(x).lower()))
    said = pd.to_numeric(said, errors="coerce")
    return said.eq(1.0).where(said.notna(), old).astype(bool)


def make_pick(po, over_odds=None, under_odds=None, dfs=False, w=None, pm=None, pp_type=None):
    """Blend the model's P(over) with the market's fair price, then take the side whose
    blended probability beats the price you'd actually pay by the most.
    pm = the consensus P(over) at this line (price_lines); without it, this row's own odds are the market.
    Goblin/demon lines are More-only and measured against their own break-even (pp_breakeven).
    Returns (side, blended prob of that side, edge vs the price, odds used, market P(over), blended P(over))."""
    w = blend_w() if w is None else w
    pm = market_over(over_odds, under_odds, dfs) if pm is None else pm
    pf = w * po + (1 - w) * pm
    if dfs and str(pp_type or "").lower() in ALT_TYPES:
        be = pp_breakeven(pp_type)
        return "OVER", pf, pf - be, be_to_american(be), pm, pf
    if dfs:   # both sides cost the same 54.2% (the app compares with that number too)
        over = pf >= 0.5
        return ("OVER", pf, pf - DFS_BREAKEVEN, DFS_ODDS, pm, pf) if over else ("UNDER", 1 - pf, 1 - pf - DFS_BREAKEVEN, DFS_ODDS, pm, pf)
    oo = -110 if over_odds is None or pd.isna(over_odds) else float(over_odds)
    uo = -110 if under_odds is None or pd.isna(under_odds) else float(under_odds)
    e_over, e_under = pf - american_to_prob(oo), (1 - pf) - american_to_prob(uo)
    if e_over >= e_under:
        return "OVER", pf, e_over, oo, pm, pf
    return "UNDER", 1 - pf, e_under, uo, pm, pf


def blend_rows(graded) -> pd.DataFrame:
    """What the blend weight is learned from: decided lines a sportsbook priced, one row per player+stat+date (the
    PrizePicks copy of a sportsbook line says nothing new), with po = model, pm = market, y = went over, and
    cluster = the player-game."""
    need = {"p_over", "actual", "line", "result", "player", "stat", "game_date"}
    if graded is None or not need <= set(graded.columns):
        return pd.DataFrame()
    g = graded[graded["result"].isin(["win", "loss"])].copy()
    dfs = g["dfs"].fillna(False).astype(bool) if "dfs" in g else pd.Series(False, index=g.index)
    col = lambda c: pd.to_numeric(g[c], errors="coerce") if c in g else pd.Series(np.nan, index=g.index)  # noqa: E731
    odds = pd.Series([market_over(_num(o), _num(u)) for o, u in zip(col("over_odds"), col("under_odds"))], index=g.index)
    priced = (dfs & col("ref_line").notna()) | (~dfs & (col("over_odds").notna() | col("under_odds").notna()))
    g["po"], g["pm"], g["dfs"] = col("p_over"), col("p_market").fillna(odds.where(~dfs)), dfs
    alt = g["pp_type"].fillna("").isin(ALT_TYPES) if "pp_type" in g else False
    g = g[priced & ~(col("nb") < 1) & ~alt].dropna(subset=["po", "pm", "actual"])
    g["y"] = (g["actual"].astype(float) > g["line"].astype(float)).astype(float)
    g["cluster"] = g["game_date"].astype(str) + "|" + g["player"].map(name_key)
    return g.sort_values("dfs", kind="stable").drop_duplicates(["cluster", "stat"])


def fit_blend(graded):
    """Learn the model's weight from graded lines: the w in [0, cap] with the best log loss, pulled toward BLEND_PRIOR.
      * Props of one player-game rise and fall together (points, PRA, P+R ...), so a player-game counts as ONE
        observation however many of his lines were graded.
      * The prior is a normal around 5%: a few hundred player-games barely move it, a season does.
      * blend_cap keeps it small until there is a lot of data. No floor: 0 is allowed.
    Returns w (also written to blend.json), None when nothing usable is graded yet."""
    g = blend_rows(graded)
    if not len(g):
        return None
    y, po, pm = (g[c].to_numpy(float) for c in ("y", "po", "pm"))
    weight = 1 / g.groupby("cluster")["y"].transform("size").to_numpy(float)
    n = int(g["cluster"].nunique())
    ws = np.arange(0, blend_cap(n) + 1e-9, 0.005)

    def ll(w):   # total log likelihood, one vote per player-game
        p = np.clip(w * po + (1 - w) * pm, 1e-4, 1 - 1e-4)
        return float((weight * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum())
    w = round(float(max(ws, key=lambda w: ll(w) - (w - BLEND_PRIOR) ** 2 / (2 * BLEND_PRIOR_SD ** 2))), 3)
    free = np.arange(0, 1.0001, 0.005)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BLEND_FILE.write_text(json.dumps(dict(v=2, w=w, prior=BLEND_PRIOR, cap=blend_cap(n), clusters=n, n=int(len(g)),
                                          w_data=round(float(max(free, key=ll)), 3),   # what the data alone would pick
                                          logloss=round(-ll(w) / n, 5), logloss_market=round(-ll(0) / n, 5),
                                          fitted=pd.Timestamp.now().strftime("%Y-%m-%d"))))
    return w


def clear_day(date):
    """Drop every pick logged for this date. No longer used by `props` (see merge_day: the first run of
    the day is the official card); kept for manual clean-ups."""
    if not PICKS.exists():
        return 0
    old = pd.read_csv(PICKS)
    d = str(pd.to_datetime(date).date())
    keep = old[pd.to_datetime(old["game_date"]).dt.strftime("%Y-%m-%d") != d]
    keep.to_csv(PICKS, index=False)
    return len(old) - len(keep)


PICK_KEY = ["game_date", "player", "stat", "dfs", "pp_type"]   # one pick per key: sportsbook, PP, goblin, demon


def _prep_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Normalize a run's pick rows: logged_at stamp, dfs/pp_type columns, one goblin and one demon per player+stat."""
    rows = rows.copy()
    rows["logged_at"] = stamp_et()
    if "dfs" not in rows:
        rows["dfs"] = False
    rows["dfs"] = rows["dfs"].fillna(False).astype(bool)
    if "pp_type" not in rows:
        rows["pp_type"] = None
    rows["pp_type"] = _pp_types(rows)
    alt = rows["pp_type"].isin(ALT_TYPES)
    if alt.any() and "edge" in rows:  # one goblin and one demon per player+stat: the rung with the best edge
        best = rows[alt].sort_values("edge", ascending=False).drop_duplicates(["game_date", "player", "stat", "pp_type"])
        rows = pd.concat([rows[~alt], best], ignore_index=True)
    if "game_date" in rows:
        rows["game_date"] = pd.to_datetime(rows["game_date"]).dt.strftime("%Y-%m-%d")
    return rows


def _read_picks() -> pd.DataFrame:
    if not PICKS.exists():
        return pd.DataFrame(columns=PICK_KEY)
    old = pd.read_csv(PICKS)   # older logs have no pp_type column: their PrizePicks rows are standard lines
    old["dfs"] = old["dfs"].fillna(False).astype(bool) if "dfs" in old else False
    old["pp_type"] = _pp_types(old)
    old["game_date"] = pd.to_datetime(old["game_date"]).dt.strftime("%Y-%m-%d")
    return old


def log_picks(rows: pd.DataFrame):
    """Upsert picks (latest wins per key). The nightly `props` run uses merge_day instead, which never
    re-prices a pick that's already logged; this stays for tools/tests that want a plain upsert."""
    rows = _prep_rows(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PICKS.exists():
        rows = pd.concat([_read_picks(), rows], ignore_index=True)
    rows = rows.drop_duplicates(PICK_KEY, keep="last")  # sportsbook, PP, goblin, demon can coexist
    rows.to_csv(PICKS, index=False)
    return rows


def day_picks(date) -> pd.DataFrame:
    """Picks already logged for this game date."""
    old = _read_picks()
    return old[old["game_date"] == str(pd.to_datetime(date).date())].reset_index(drop=True)


def official_card(date, most=12) -> list:
    """The slate's locked picks for the app, straight from the pick log: plays first (every one of them counts in the
    record, so both copies of a play show), then the best leans (edge from 0, at least one book, once per player+stat).
    Plays are NOT ordered by edge: past the bar a bigger edge hasn't won more. PrizePicks first, then the most books.
    Goblins and demons have their own record and are left out, and so is anything too good to be true."""
    d = day_picks(date)
    if not len(d):
        return []
    d = d[~d["pp_type"].isin(ALT_TYPES)].copy()
    e = pd.to_numeric(d["edge"], errors="coerce")
    d["isplay"], d["nb"] = play_mask(d), pd.to_numeric(d["nb"], errors="coerce") if "nb" in d else np.nan
    d["k"], d["two"] = d["player"].map(name_key), d["nb"].fillna(MIN_BOOKS) >= MIN_BOOKS
    odd = [too_good(p, s) for p, s in zip(d["pc"], d["pick"])] if "pc" in d else False
    plays = d[d["isplay"]].sort_values(["dfs", "nb"], ascending=False, kind="stable")
    leans = d[~d["isplay"] & (e >= 0) & (e < PLAY_EDGE) & ~(d["nb"] < 1) & ~pd.Series(odd, index=d.index)]
    leans = leans.sort_values(["two", "edge", "dfs"], ascending=False, kind="stable")   # one book's opinion last
    leans = leans[~(leans["k"] + leans["stat"]).isin(plays["k"] + plays["stat"])].drop_duplicates(["k", "stat"])
    return [dict(player=str(r.player), stat=str(r.stat), line=float(r.line), pick=str(r.pick), prob=float(r.pick_prob), edge=float(r.edge),
                 pp=bool(r.dfs), nb=None if pd.isna(r.nb) else int(r.nb), at=str(r.logged_at)[11:16])
            for r in pd.concat([plays, leans]).head(most).itertuples()]


def key_of(r) -> tuple:
    """The dedupe key of a pick row (dict / Series / namedtuple). Loose on the name: NBA.com's Jokić and ESPN's Jokic
    are one pick."""
    g = _getter(r)
    t = g("pp_type")
    t = "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
    return (str(pd.to_datetime(g("game_date")).date()), name_key(g("player")), str(g("stat")), bool(g("dfs")), t)


def is_later(at, r) -> bool:
    """Is a price pulled at `at` really a later one than pick r's own (and than the close it already has)? Rows from
    before the pull time was stored go by the minute they were logged. Reading the same saved lines again is not."""
    if not isinstance(at, str):
        return False
    g = _getter(r)
    seen = [x for x in (g("pulled_at") if isinstance(g("pulled_at"), str) else g("logged_at"), g("close_at")) if isinstance(x, str)]
    return all(at > x for x in seen)


FIRST = {"first_line": "line", "first_pick": "pick", "first_prob": "pick_prob", "first_at": "logged_at"}


def late_plays(logged, new) -> dict:
    """{key: first_* values} of the logged standard PrizePicks lines that weren't plays and are now, at a price pulled
    after the one they were logged with. Why it counts: on 2,000+ props per test (Oct 20 - Dec 22, 2026) the side the books'
    price near tip-off gave 57%+ at the line of hours before won about 62%. Sportsbook lines stood in for PrizePicks there."""
    if not len(logged) or not len(new) or "play" not in new:
        return {}
    was = {key_of(r): r for r, play in zip(logged.to_dict("records"), play_mask(logged)) if r["dfs"] and not play}
    out = {}
    for r, play in zip(new.to_dict("records"), play_mask(new)):
        k = key_of(r)
        if play and r["dfs"] and r["pp_type"] == "standard" and k in was:
            o = was[k]
            at = o.get("pulled_at") if isinstance(o.get("pulled_at"), str) else o.get("logged_at")
            if isinstance(r.get("pulled_at"), str) and isinstance(at, str) and r["pulled_at"] > at:
                out[k] = {c: o.get(src) for c, src in FIRST.items()}
    return out


def merge_day(date, rows: pd.DataFrame | None, remove: dict | None = None, close: dict | None = None) -> dict:
    """The day's FIRST run is the official card: its picks are locked at the price we logged them at, so the
    edge is on the record before the books move the line. Every later run that day may only
      * remove picks for players now ruled out / projected under the minutes floor
        (remove = {player name: reason}; matched loosely with name_key),
      * add picks for keys (game_date, player, stat, dfs, pp_type) not logged yet - lines posted later -
        at their current price,
      * turn a standard PrizePicks line that was NOT a play into one, when a later pull says it is (late_plays): the books
        moved and PrizePicks didn't. It is logged at the later line and price; first_* keep what we logged first.
        One way only: a play stays a play, at its first price, however the books move,
      * record the latest market price for a locked pick: close = {key_of(pick): dict(p = consensus P(over) at the LOCKED
        line, nb = books in it, line = the line now, at = when that price was pulled)}. It is what CLV is measured
        against, so it must come from a later pull than the pick's own price (is_later). Nothing else about a logged
        pick ever changes.
    main.log_day decides which games may still be touched (nothing after tip-off).
    A newly logged pick's p_market_open / pick_open are its own logged price and side, so CLV is measured
    from the price we locked in (see add_clv).
    Returns dict(added, removed, kept, closed, late) - added/removed are DataFrames, late = how many of the added are
    lines that became plays."""
    d = str(pd.to_datetime(date).date())
    old = _read_picks()
    for c in ("p_market_close", "close_line", "close_at", "close_nb"):
        if c not in old:
            old[c] = np.nan
    old["close_at"] = old["close_at"].astype(object)
    today = old["game_date"] == d
    # (a) removals: today's picks for players who are out now
    rm_keys = {name_key(p): why for p, why in (remove or {}).items()}
    gone = today & old["player"].map(name_key).isin(rm_keys)
    removed = old[gone].copy()
    removed["reason"] = removed["player"].map(lambda p: rm_keys[name_key(p)])
    old = old[~gone].reset_index(drop=True)
    have = {key_of(r) for r in old.to_dict("records")}
    # (b) additions: only keys we haven't logged, and logged lines that have become plays
    added, late = pd.DataFrame(), {}
    if rows is not None and len(rows):
        new = _prep_rows(rows)
        new = new[~new["player"].map(name_key).isin(rm_keys)]
        late = late_plays(old, new)
        if late:
            old = old[[key_of(r) not in late for r in old.to_dict("records")]].reset_index(drop=True)
            have -= set(late)
        keys = [key_of(r) for r in new.to_dict("records")]
        last = {k: i for i, k in enumerate(keys)}
        new = new[[k not in have and last[k] == i for i, k in enumerate(keys)]]
        if len(new):
            new = new.copy()
            if "p_market" in new:
                new["p_market_open"] = new["p_market"]      # CLV starts from the price we logged at
            if "pick" in new:
                new["pick_open"] = new["pick"]
            for c in FIRST:
                new[c] = pd.Series([late.get(key_of(r), {}).get(c) for r in new.to_dict("records")], index=new.index, dtype=object)
            added = new
    # (c) closing prices for locked picks (never their line / odds / probabilities / side)
    closed = 0
    for i, r in enumerate(old.to_dict("records")) if close else ():
        c = close.get(key_of(r))
        if c and _num(c["p"]) is not None and is_later(c["at"], r):
            old.at[i, "p_market_close"], old.at[i, "close_line"] = round(float(c["p"]), 3), float(c["line"])
            old.at[i, "close_at"], old.at[i, "close_nb"] = c["at"], int(c["nb"])
            closed += 1
    out = pd.concat([old, added], ignore_index=True) if len(added) else old
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PICKS, index=False)
    return dict(added=added, removed=removed, kept=int((out["game_date"] == d).sum() - len(added)), closed=closed, late=len(late))


def _pp_types(df):
    """'standard' for PrizePicks rows with no type (older logs), '' for sportsbook rows."""
    t = df["pp_type"] if "pp_type" in df else pd.Series(None, index=df.index, dtype=object)
    d = df["dfs"].fillna(False).astype(bool) if "dfs" in df else pd.Series(False, index=df.index)
    return [("standard" if dd else "") if (v is None or (isinstance(v, float) and np.isnan(v)) or v == "") else str(v)
            for v, dd in zip(t, d)]


def log_projections(proj: pd.DataFrame):
    p = proj.rename(columns={"GAME_DATE": "game_date", "PLAYER_NAME": "player"}).copy()
    p["game_date"] = pd.to_datetime(p["game_date"]).dt.strftime("%Y-%m-%d")
    keep = ["game_date", "player", "TEAM", "OPP"] + [t for t in TARGETS if t in p]
    return _append(PROJ, p[keep], ["game_date", "player"])


# ------------------------------------------------------------------ grading
def actuals(players: pd.DataFrame) -> pd.DataFrame:
    a = players.copy()
    a["game_date"] = pd.to_datetime(a["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    for c, parts in COMPOSITE.items():
        a[c] = sum(a[p] for p in parts)
    return a.rename(columns={"PLAYER_NAME": "player"})


def grade_picks(players: pd.DataFrame, scoring_fpts=None):
    if not PICKS.exists():
        return None, None
    picks = pd.read_csv(PICKS)
    act = actuals(players)
    if scoring_fpts is not None:
        act["FPTS"] = scoring_fpts.values
    # by loose name: NBA.com writes Jokić, ESPN's fill Jokic, and a pick that misses its box score stays pending for good.
    # One box score per player and night (the one with minutes), so a pick can't be graded twice.
    act["k"], picks["k"] = act["player"].map(name_key), picks["player"].map(name_key)
    act = (act.sort_values("MIN", kind="stable") if "MIN" in act else act).drop_duplicates(["game_date", "k"], keep="last")
    long = act.melt(id_vars=["game_date", "k"], value_vars=[c for c in TARGETS if c in act],
                    var_name="stat", value_name="actual")
    g = picks.merge(long, on=["game_date", "k", "stat"], how="left").drop(columns="k")
    done = g["actual"].notna()
    g["result"] = np.where(~done, "pending",
                  np.where(g["actual"] == g["line"], "push",
                  np.where((g["actual"] > g["line"]) == (g["pick"] == "OVER"), "win", "loss")))
    g["units"] = np.select([g["result"] == "win", g["result"] == "loss"],
                           [g["pick_odds"].map(payout), -1.0], 0.0)
    g = add_clv(g)
    g = add_gap(g)
    g.to_csv(OUT_DIR / "tracker_graded.csv", index=False)
    try:
        write_tuning(g)
    except Exception as e:  # noqa: BLE001 - self-tuning is an extra: never let it stop grading
        print("Self-tuning skipped:", e)
    return g, summarize(g[g["result"].isin(["win", "loss", "push"])])


# ------------------------------------------------------------------ books vs PrizePicks gap
def book_gap(line, ref_line, pick):
    """How far the sportsbooks' line sits from the PrizePicks line, signed toward OUR side.
    Positive = the books' line is on our side: we take More at 22.5 and the books are at 24.5 -> +2.0;
    we take Less at 22.5 and the books are at 20.5 -> +2.0. Negative = the books lean the other way.
    0 = books agree (same line). None when there's no book line (sportsbook rows, PP lines without a match)."""
    try:
        ln, rl = float(line), float(ref_line)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(ln) and np.isfinite(rl)):
        return None
    side = str(pick or "").upper()
    if side in ("OVER", "MORE"):
        return round(rl - ln, 2)
    if side in ("UNDER", "LESS"):
        return round(ln - rl, 2)
    return None


GAP_BUCKETS = [(0, 1.0, "1 pt"), (1.0, 2.0, "1.5–2"), (2.0, np.inf, "2.5+")]   # (lo, hi] on the signed gap, our side


def gap_bucket(gap):
    """'agree' (0), '1 pt' (0.5-1), '1.5–2', '2.5+' (books' line on our side), 'against' (books lean the other
    way), or None (no book line)."""
    if gap is None or (isinstance(gap, float) and not np.isfinite(gap)):
        return None
    if abs(gap) < 1e-9:
        return "agree"
    if gap < 0:
        return "against"
    for lo, hi, lab in GAP_BUCKETS:
        if lo < gap <= hi:
            return lab
    return None


def add_gap(g):
    """Graded-file fields for the books-vs-PrizePicks split (derived from the logged line, ref_line and side):
      book_gap       signed gap, see book_gap()
      books_disagree 1 if the books' line differs from PrizePicks', 0 if the same, empty without a book line
      gap_bucket     agree / 1 pt / 1.5–2 / 2.5+ / against"""
    g = g.copy()
    if "ref_line" not in g or "pick" not in g:
        g["book_gap"], g["books_disagree"], g["gap_bucket"] = np.nan, np.nan, None
        return g
    dfs = g["dfs"].fillna(False).astype(bool) if "dfs" in g else pd.Series(False, index=g.index)
    gaps = [book_gap(ln, rl, pk) if d else None for ln, rl, pk, d in zip(g["line"], g["ref_line"], g["pick"], dfs)]
    g["book_gap"] = pd.to_numeric(pd.Series(gaps, index=g.index, dtype=object), errors="coerce")
    g["books_disagree"] = np.where(g["book_gap"].isna(), np.nan, (g["book_gap"].abs() > 1e-9).astype(float))
    g["gap_bucket"] = [gap_bucket(x) for x in g["book_gap"]]
    return g


# ------------------------------------------------------------------ self-tuning (by stat, by edge, by books gap)
# Every grade run scores the graded PLAYS (edge PLAY_EDGE..15%, standard lines; goblins/demons excluded) and
# writes output/tuning.json, which the board reads as D.tuning. Nothing here changes a logged pick or the record.
# A group's win rate is shrunk toward the overall play win rate with a Beta prior, so a hot or cold streak on a
# few plays can't move anything:
TUNE_PRIOR_N = 40     # the prior is worth ~40 plays at the overall win rate
TUNE_MIN_N = 80       # a group needs this many graded plays (wins + losses) before it can be muted or called winning
TUNE_CRED = 0.90      # central credible interval of the shrunk win rate: mute when its TOP (95th pct) < break-even,
#                       call it winning when its BOTTOM (5th pct) > break-even. Anything in between: keep tracking.
TUNE_EDGE_BANDS = [(PLAY_EDGE, 0.06, "3–6%"), (0.06, 0.1501, "6%+")]
TUNE_GAP_BOOST = 0.01  # rank bump per point of books gap (max 3 pts) - only switched on once books-disagree plays win
TUNE_FILE = OUT_DIR / "tuning.json"


def _be_of(o):
    try:
        return american_to_prob(o)
    except (TypeError, ValueError):
        return 0.5238


def tune_plays(graded):
    """The graded plays self-tuning is scored on: decided (win/loss), standard lines, edge in [PLAY_EDGE, 15%]."""
    if graded is None or not len(graded) or "result" not in graded:
        return pd.DataFrame()
    g = graded[graded["result"].isin(["win", "loss"])].copy()
    if "pp_type" in g:
        g = g[~g["pp_type"].fillna("").astype(str).isin(ALT_TYPES)]
    if "edge" in g:
        g = g[play_mask(g)].copy()
    g["be"] = g["pick_odds"].map(_be_of) if "pick_odds" in g else 0.5238
    g["won"] = (g["result"] == "win").astype(float)
    return g


def shrink(wins, n, p0, prior_n=TUNE_PRIOR_N, cred=TUNE_CRED):
    """Beta-binomial: prior Beta(prior_n*p0, prior_n*(1-p0)) updated with wins of n. Returns (mean, lo, hi) of the
    posterior win rate, lo/hi = central `cred` credible interval."""
    from scipy.stats import beta
    p0 = float(min(0.95, max(0.05, p0)))
    a, b = prior_n * p0 + wins, prior_n * (1 - p0) + (n - wins)
    lo, hi = beta.ppf([(1 - cred) / 2, (1 + cred) / 2], a, b)
    return float(a / (a + b)), float(lo), float(hi)


def judge(wins, n, be, p0, min_n=TUNE_MIN_N):
    """Status of one group: 'new' (under min_n plays), 'muted' (credible top < break-even),
    'winning' (credible bottom > break-even), else 'ok'."""
    wins, n = float(wins), int(n)
    mean, lo, hi = shrink(wins, n, p0)
    st = "new" if n < min_n else "muted" if hi < be else "winning" if lo > be else "ok"
    return dict(n=int(n), wins=int(wins), wp=round(wins / n, 4) if n else None, shrunk=round(mean, 4),
                lo=round(lo, 4), hi=round(hi, 4), be=round(float(be), 4), status=st)


def tune(graded):
    """Per-stat, per-edge-band and books-gap status from graded plays (see the TUNE_* constants)."""
    g = tune_plays(graded)
    out = dict(updated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), n=int(len(g)), stats={}, edge={},
               gap=None, gap_boost=0.0, min_edge=PLAY_EDGE,
               rules=dict(prior_n=TUNE_PRIOR_N, min_n=TUNE_MIN_N, cred=TUNE_CRED, play_edge=PLAY_EDGE))
    if not len(g):
        return out
    n_all, be_all = len(g), float(g["be"].mean())
    # center of the prior: the overall play win rate once it means something, else the break-even (neutral)
    p0 = float(g["won"].mean()) if n_all >= TUNE_MIN_N else be_all
    out["overall"] = judge(g["won"].sum(), n_all, be_all, p0)
    for s, x in g.groupby("stat"):
        out["stats"][str(s)] = judge(x["won"].sum(), len(x), x["be"].mean(), p0)
    e = pd.to_numeric(g["edge"], errors="coerce")
    for lo, hi, lab in TUNE_EDGE_BANDS:
        x = g[(e >= lo) & (e < hi)]
        if len(x):
            out["edge"][lab] = judge(x["won"].sum(), len(x), x["be"].mean(), p0)
    # minimum play edge: stays PLAY_EDGE unless the 3-6% band is losing beyond doubt while 6%+ isn't
    low, high = out["edge"].get("3–6%"), out["edge"].get("6%+")
    if low and low["status"] == "muted" and (not high or high["status"] != "muted"):
        out["min_edge"] = 0.06
    # books disagree (PrizePicks plays whose sportsbook line sits on our side): rank them up only once they win
    if "book_gap" in g:
        bg = pd.to_numeric(g["book_gap"], errors="coerce")
        x = g[bg > 1e-9]
        if len(x):
            out["gap"] = judge(x["won"].sum(), len(x), x["be"].mean(), p0)
            out["gap_boost"] = TUNE_GAP_BOOST if out["gap"]["status"] == "winning" else 0.0
    return out


def write_tuning(graded):
    t = tune(graded)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TUNE_FILE.write_text(json.dumps(t, indent=1))
    muted = [s for s, v in t["stats"].items() if v["status"] == "muted"]
    win = [s for s, v in t["stats"].items() if v["status"] == "winning"]
    print(f"Self-tuning: {t['n']} graded plays · muted: {', '.join(muted) or 'none'} · winning: {', '.join(win) or 'none'}"
          f" · min play edge {t['min_edge']:.0%} · books-gap boost {'on' if t['gap_boost'] else 'off'}")
    return t


def load_tuning():
    try:
        return json.loads(TUNE_FILE.read_text())
    except Exception:  # noqa: BLE001
        return {}


CLV_EPS = 0.005  # a market move under half a percentage point counts as "no move"


def add_clv(g):
    """Closing-line value: did the sportsbooks' price move toward our pick after we logged it?
    Both prices are the market's fair P(over) at the pick's own (locked) line: consensus against consensus.
      open  = p_market_open: the market price when the pick was logged (the locked noon card);
              picks logged before that column existed use their logged p_market once they have a close
      close = p_market_close: the price at that line from the latest later pull (merge_day). No later pull = no CLV,
              not a CLV of 0. Rows from before Dec 23 (no nb) keep the numbers they were graded with
      clv      = move toward the pick's side, in implied probability (+0.03 = books moved 3 points our way)
      clv_beat = 1 moved our way, 0 moved against, empty = no move / no later price
    The side is the one we logged (pick_open) when known, so a pick that would flip after the move
    doesn't get credit for it."""
    g = g.copy()
    if not {"p_market_open", "p_market"} <= set(g.columns):
        g["clv"], g["clv_beat"] = np.nan, np.nan
        return g
    side = g["pick_open"].fillna(g["pick"]) if "pick_open" in g else g["pick"]
    pm = pd.to_numeric(g["p_market"], errors="coerce")
    opn, close = pd.to_numeric(g["p_market_open"], errors="coerce"), pm
    if "p_market_close" in g:
        pc = pd.to_numeric(g["p_market_close"], errors="coerce")
        old = pd.to_numeric(g["nb"], errors="coerce").isna() if "nb" in g else pd.Series(True, index=g.index)
        close = pc.fillna(pm.where(old))
        opn = opn.where(opn.notna() | pc.isna(), pm)   # locked before p_market_open was stored: its logged price
    mv = close - opn
    g["clv"] = np.where(side == "OVER", mv, -mv).round(4)
    g["clv_beat"] = np.where(g["clv"].isna() | (g["clv"].abs() < CLV_EPS), np.nan, (g["clv"] > 0).astype(float))
    return g


def summarize(g):
    if g is None or g.empty:
        return pd.DataFrame()
    if "p_blend" in g and g["p_blend"].notna().any():
        g = g[g["p_blend"].notna()]   # only picks made with the market blend (older rows used raw-model numbers)
    def block(x, label):
        dec = x[x["result"] != "push"]
        n = len(dec)
        return dict(group=label, picks=len(x), wins=int((x["result"] == "win").sum()),
                    losses=int((x["result"] == "loss").sum()), pushes=int((x["result"] == "push").sum()),
                    win_pct=round(100 * (dec["result"] == "win").mean(), 1) if n else np.nan,
                    model_expected_pct=round(100 * dec["pick_prob"].mean(), 1) if n else np.nan,
                    units=round(x["units"].sum(), 2),
                    roi_pct=round(100 * x["units"].sum() / max(n, 1), 1))
    alt = g["pp_type"].fillna("").isin(ALT_TYPES) if "pp_type" in g else pd.Series(False, index=g.index)
    rows = [block(g[play_mask(g) & ~alt], "PLAYS"), block(g, "ALL LINES")]   # the record = plays, as in the app
    rows += [block(x, f"stat: {s}") for s, x in g.groupby("stat")]
    bins = pd.cut(g["pick_prob"], [0, .55, .60, .65, 1.0], labels=["50-55%", "55-60%", "60-65%", "65%+"])
    rows += [block(x, f"confidence: {b}") for b, x in g.groupby(bins, observed=True)]
    if "edge" in g:
        eb = pd.cut(g["edge"], [-1, 0.03, 0.06, 1], labels=["edge <3%", "edge 3-6%", "edge 6%+"])
        rows += [block(x, b) for b, x in g.groupby(eb, observed=True)]
    return pd.DataFrame(rows)


def grade_projections(players: pd.DataFrame, fpts=None):
    if not PROJ.exists():
        return pd.DataFrame()
    pr = pd.read_csv(PROJ)
    act = actuals(players)
    if fpts is not None:
        act["FPTS"] = fpts.values
    m = pr.merge(act, on=["game_date", "player"], suffixes=("_proj", ""))
    rows = []
    for t in TARGETS:
        if f"{t}_proj" in m and t in m:
            e = (m[t] - m[f"{t}_proj"]).abs()
            rows.append(dict(stat=t, games=len(m), avg_miss=round(e.mean(), 2),
                             within_20pct=round(100 * (e <= 0.2 * m[t].clip(lower=1)).mean(), 1)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report page
def report_html(summary: pd.DataFrame, graded: pd.DataFrame | None, proj: pd.DataFrame, path):
    def table(df):
        if df is None or df.empty:
            return "<p class='m'>Nothing graded yet. Log picks with <code>props</code>, then run <code>grade</code> after the games.</p>"
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                       for r in df.itertuples(index=False))
        return f"<div class='s'><table><tr>{head}</tr>{body}</table></div>"
    top = summary.iloc[0] if summary is not None and len(summary) and summary.iloc[0]["picks"] else None   # PLAYS
    hero = ("<p class='m'>No graded plays yet.</p>" if top is None else
            f"<div class='h'><div><b>{top.wins}-{top.losses}-{top.pushes}</b><span>record</span></div>"
            f"<div><b>{top.win_pct}%</b><span>win rate (a PrizePicks pick needs 54.2%)</span></div>"
            f"<div><b class='{'g' if top.units >= 0 else 'r'}'>{top.units:+.2f}u</b><span>units ({top.roi_pct}% ROI)</span></div></div>")
    recent = None
    if graded is not None and len(graded):
        cols = ["game_date", "player", "stat", "line", "pick", "pick_prob", "actual", "result", "units"]
        recent = graded.sort_values("game_date", ascending=False)[cols].head(40)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hoop Lens tracker</title><style>
body{{margin:0;background:#070b16;color:#e8edf7;font:14px/1.4 -apple-system,Segoe UI,Roboto,sans-serif;padding:16px;max-width:900px;margin:auto}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:26px}}.m{{color:#8592ad}}
.h{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}.h div{{background:#0f1628;border:1px solid #1f2a44;border-radius:14px;padding:14px}}
.h b{{display:block;font-size:24px}}.h span{{color:#8592ad;font-size:12px}}.g{{color:#3ddc97}}.r{{color:#ff5d6c}}
.s{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:7px 9px;border-bottom:1px solid #1f2a44;text-align:left;white-space:nowrap}}
th{{color:#8592ad;font-weight:600}}code{{background:#141d33;padding:1px 5px;border-radius:5px}}</style></head><body>
<h1>Hoop Lens tracker</h1><p class="m">Updated {pd.Timestamp.now():%b %d, %I:%M %p}</p>{hero}
<h2>Breakdown</h2>{table(summary)}<h2>Recent picks</h2>{table(recent)}
<h2>Projection accuracy (all logged players)</h2>{table(proj)}</body></html>"""
    path.write_text(page, encoding="utf-8")
    return path
