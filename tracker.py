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
import os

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


def _append(path, new, keys):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(keys, keep="last")
    new.to_csv(path, index=False)
    return new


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
BLEND_W_DEFAULT = 0.35   # weight on the model; the rest goes to the market's own (de-vigged) price
PLAY_EDGE = 0.03         # a blended edge this big is a "play"


def blend_w():
    try:
        import json
        return float(json.loads(BLEND_FILE.read_text())["w"])
    except Exception:  # noqa: BLE001
        return BLEND_W_DEFAULT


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


def make_pick(po, over_odds=None, under_odds=None, dfs=False, w=None, pm=None, pp_type=None):
    """Blend the model's P(over) with the market's fair price, then take the side whose
    blended probability beats the price you'd actually pay by the most.
    Goblin/demon lines are More-only and measured against their own break-even (pp_breakeven).
    Returns (side, blended prob of that side, edge vs the price, odds used, market P(over), blended P(over))."""
    w = blend_w() if w is None else w
    pm = market_over(over_odds, under_odds, dfs) if pm is None else pm  # pick'em: pass the sportsbook-implied P(over)
    pf = w * po + (1 - w) * pm
    if dfs and str(pp_type or "").lower() in ALT_TYPES:
        be = pp_breakeven(pp_type)
        return "OVER", pf, pf - be, be_to_american(be), pm, pf
    if dfs:
        over_odds = under_odds = DFS_ODDS
    oo = -110 if over_odds is None or pd.isna(over_odds) else float(over_odds)
    uo = -110 if under_odds is None or pd.isna(under_odds) else float(under_odds)
    e_over, e_under = pf - american_to_prob(oo), (1 - pf) - american_to_prob(uo)
    if e_over >= e_under:
        return "OVER", pf, e_over, oo, pm, pf
    return "UNDER", 1 - pf, e_under, uo, pm, pf


def fit_blend(graded, min_picks=300):
    """Learn the model weight from real graded sportsbook picks (log loss on whether the over hit).
    Pick'em rows are left out (their market price is a flat 50/50, which says nothing).
    Only kicks in once there are enough picks to trust it; w is kept between 0.15 and 0.85."""
    import json
    need = {"p_over", "actual", "line", "result"}
    if graded is None or not need <= set(graded.columns):
        return None
    g = graded[graded["result"].isin(["win", "loss"])].dropna(subset=["p_over", "actual"])
    if "dfs" in g:
        g = g[~g["dfs"].fillna(False).astype(bool)]
    oo = g["over_odds"] if "over_odds" in g else pd.Series(np.nan, index=g.index)
    uo = g["under_odds"] if "under_odds" in g else pd.Series(np.nan, index=g.index)
    g = g[oo.notna() | uo.notna()]
    if len(g) < min_picks:
        return None
    pm = np.array([market_over(a, b) for a, b in zip(oo[g.index], uo[g.index])])
    y = (g["actual"].values > g["line"].values).astype(float)
    best = None
    for w in np.linspace(0.15, 0.85, 15):
        p = np.clip(w * g["p_over"].values + (1 - w) * pm, 1e-4, 1 - 1e-4)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if best is None or ll < best[1]:
            best = (float(w), float(ll))
    BLEND_FILE.write_text(json.dumps({"w": best[0], "logloss": best[1], "n": int(len(g)),
                                      "fitted": pd.Timestamp.now().strftime("%Y-%m-%d")}))
    return best[0]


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
    rows["logged_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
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


def name_key(name) -> str:
    """Loose player-name key for matching injury reports to logged picks (accents, punctuation, Jr./III)."""
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def day_picks(date) -> pd.DataFrame:
    """Picks already logged for this game date."""
    old = _read_picks()
    return old[old["game_date"] == str(pd.to_datetime(date).date())].reset_index(drop=True)


def key_of(r) -> tuple:
    """The dedupe key of a pick row (dict / Series / namedtuple)."""
    g = (lambda c: r[c]) if isinstance(r, (dict, pd.Series)) else (lambda c: getattr(r, c))
    t = g("pp_type")
    t = "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
    return (str(pd.to_datetime(g("game_date")).date()), str(g("player")), str(g("stat")), bool(g("dfs")), t)


def merge_day(date, rows: pd.DataFrame | None, remove: dict | None = None, close: dict | None = None) -> dict:
    """The day's FIRST run is the official card: its picks are locked at the price we logged them at, so the
    edge is on the record before the books move the line. Every later run that day may only
      * remove picks for players now ruled out / projected under the minutes floor
        (remove = {player name: reason}; matched loosely with name_key),
      * add picks for keys (game_date, player, stat, dfs, pp_type) not logged yet - lines posted later -
        at their current price,
      * record the latest market price for a locked pick (close = {key: (p_market_close, close_line)}),
        which is what CLV is measured against. Nothing else about a logged pick ever changes.
    A newly logged pick's p_market_open / pick_open are its own logged price and side, so CLV is measured
    from the price we locked in (see add_clv).
    Returns dict(added, removed, kept, closed) - added/removed are DataFrames."""
    d = str(pd.to_datetime(date).date())
    old = _read_picks()
    for c in ("p_market_close", "close_line", "close_at"):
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
    # (b) additions: only keys we haven't logged
    added = pd.DataFrame()
    if rows is not None and len(rows):
        new = _prep_rows(rows)
        new = new[~new["player"].map(name_key).isin(rm_keys)]
        new = new[[key_of(r) not in have for r in new.to_dict("records")]]
        new = new.drop_duplicates(PICK_KEY, keep="last")
        if len(new):
            new = new.copy()
            if "p_market" in new:
                new["p_market_open"] = new["p_market"]      # CLV starts from the price we logged at
            if "pick" in new:
                new["pick_open"] = new["pick"]
            added = new
    # (c) closing prices for locked picks (never their line / odds / probabilities / side)
    closed = 0
    if close:
        stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
        for i, r in enumerate(old.to_dict("records")):
            k = key_of(r)
            if k in close and close[k] is not None and close[k][0] is not None:
                p, ln = close[k]
                old.at[i, "p_market_close"], old.at[i, "close_line"], old.at[i, "close_at"] = round(float(p), 3), ln, stamp
                closed += 1
    out = pd.concat([old, added], ignore_index=True) if len(added) else old
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PICKS, index=False)
    return dict(added=added, removed=removed, kept=int((out["game_date"] == d).sum() - len(added)), closed=closed)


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
    long = act.melt(id_vars=["game_date", "player"], value_vars=[c for c in TARGETS if c in act],
                    var_name="stat", value_name="actual")
    g = picks.merge(long, on=["game_date", "player", "stat"], how="left")
    done = g["actual"].notna()
    g["result"] = np.where(~done, "pending",
                  np.where(g["actual"] == g["line"], "push",
                  np.where((g["actual"] > g["line"]) == (g["pick"] == "OVER"), "win", "loss")))
    g["units"] = np.select([g["result"] == "win", g["result"] == "loss"],
                           [g["pick_odds"].map(payout), -1.0], 0.0)
    g = add_clv(g)
    g.to_csv(OUT_DIR / "tracker_graded.csv", index=False)
    return g, summarize(g[g["result"].isin(["win", "loss", "push"])])


CLV_EPS = 0.005  # a market move under half a percentage point counts as "no move"


def add_clv(g):
    """Closing-line value: did the sportsbooks' price move toward our pick after we logged it?
    Both prices are the market's fair P(over) at the pick's own (locked) line.
      open  = p_market_open: the market price when the pick was logged (the locked noon card);
              picks logged before that column existed use their logged p_market once they have a close
      close = p_market_close: the latest price a later run saw for that line (6 pm scratch check, reruns);
              older logs have no close column - their p_market was the 6 pm price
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
        close = pc.fillna(pm)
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
    rows = [block(g, "ALL")]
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
    top = summary.iloc[0] if summary is not None and len(summary) else None
    hero = ("<p class='m'>No graded picks yet.</p>" if top is None else
            f"<div class='h'><div><b>{top.wins}-{top.losses}-{top.pushes}</b><span>record</span></div>"
            f"<div><b>{top.win_pct}%</b><span>win rate (need 52.4% at -110)</span></div>"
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
