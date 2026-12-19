"""Results tracker.

  * Prop picks: every `props` run is logged (line, odds, model probability, pick, edge).
    `grade` checks them against real box scores: record, win %, units won (ROI),
    and calibration (does a 60% pick actually win ~60%?).
  * Projections: every `project` / `startsit` / `props` run logs all projections.
    `grade` reports the model's real error per stat, game by game.
"""
from __future__ import annotations

import html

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


def make_pick(po, over_odds=None, under_odds=None, dfs=False, w=None, pm=None):
    """Blend the model's P(over) with the market's fair price, then take the side whose
    blended probability beats the price you'd actually pay by the most.
    Returns (side, blended prob of that side, edge vs the price, odds used, market P(over), blended P(over))."""
    w = blend_w() if w is None else w
    pm = market_over(over_odds, under_odds, dfs) if pm is None else pm  # pick'em: pass the sportsbook-implied P(over)
    pf = w * po + (1 - w) * pm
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
    """Drop picks already logged for this date, so the latest run (e.g. the 6 pm scratch check)
    is the night's official card: scratched or downgraded players fall off the record."""
    if not PICKS.exists():
        return 0
    old = pd.read_csv(PICKS)
    d = str(pd.to_datetime(date).date())
    keep = old[pd.to_datetime(old["game_date"]).dt.strftime("%Y-%m-%d") != d]
    keep.to_csv(PICKS, index=False)
    return len(old) - len(keep)


def log_picks(rows: pd.DataFrame):
    """Latest pull wins: if a line moved since the earlier pull, the newer pick replaces the
    older one, so each player+stat counts once per night in the record."""
    rows = rows.copy()
    rows["logged_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    if "dfs" not in rows:
        rows["dfs"] = False
    rows["dfs"] = rows["dfs"].fillna(False).astype(bool)
    return _append(PICKS, rows, ["game_date", "player", "stat", "dfs"])  # a sportsbook + a PrizePicks pick can coexist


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
    g.to_csv(OUT_DIR / "tracker_graded.csv", index=False)
    return g, summarize(g[g["result"].isin(["win", "loss", "push"])])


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
