"""NBA player-stat predictor for fantasy start/sit and player props.

  python main.py update                       # download all data (current + 2 prior seasons)
  python main.py backtest                     # honest accuracy check on the most recent games
  python main.py train                        # fit models on everything
  python main.py project --date 2026-12-16 --out "Joel Embiid, Ja Morant"
  python main.py startsit --roster roster.txt --date 2026-12-16 --days 7
  python main.py props --file props.csv --date 2026-12-16   # also logs picks to the tracker
  python main.py fetchprops                   # pull tonight's real lines (The Odds API), pick + log them
  python main.py grade                        # next day, after `update`: record, win %, units, ROI
  python main.py demo                         # offline test on a simulated league

Optional: --lines vegas.csv (DATE,TEAM,SPREAD,TOTAL) to override estimated game scripts.
          --scoring espn|yahoo|sleeper|draftkings
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

import fetch
import odds
import tracker
from config import BOX, DATA_DIR, OUT_DIR, TARGETS, DEFAULT_SCORING
from features import build, feature_columns, prep_player_logs, team_games
from model import Predictor, backtest, implied_over, prob_over, quantile

MIN_PLAY_MINUTES = 18   # bench players' stats are mostly noise: no picks below this
LOCK_AT = (18, 50)      # 6:50 pm ET: a game's picks lock here when its tip-off time isn't known (normally: at tip-off)
MAX_QUOTE_AGE = 90      # minutes: a later run doesn't log a new pick at a price pulled longer ago than this
MOVE_AFTER = 45         # minutes: the evening re-pull skips prices younger than this (GitHub can start the first pull hours late)
DEFAULT_STATS = ",".join(odds.DEFAULT_MARKETS)
PICK_COLS = ["game_date", "player", "stat", "line", "over_odds", "under_odds", "projection", "p_over", "p_market", "p_blend",
             "pick", "pick_prob", "pick_odds", "edge", "book", "dfs", "pp_type", "ref_line", "book_gap", "open_line",
             "play", "nb", "pc", "fl", "edge_raw", "pulled_at", "commence", "event_id", "note"]


def now_et():
    return pd.Timestamp.now(tz="America/New_York")


def _overridden():   # for tests / offline end-to-end runs only, never the nightly job
    return os.environ.get("HL_LOCK_OVERRIDE", "").strip() == "1"


def _utc(t):
    """A tip-off time as a UTC Timestamp, None when there isn't one."""
    try:
        t = pd.Timestamp(t)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(t) else t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def picks_locked(date, now=None, tip=None):
    """True once nothing about a game's picks may change any more: it has tipped off. tip = its start (ISO UTC, `commence`
    in the lines file); without one, 6:50 pm ET on the day. HL_LOCK_OVERRIDE=1 bypasses the clock."""
    if _overridden():
        return False
    now = now if now is not None else now_et()
    if _utc(tip) is not None:
        return now >= _utc(tip)
    today = now.strftime("%Y-%m-%d")
    return str(date) < today or (str(date) == today and (now.hour, now.minute) >= LOCK_AT)


def tips_of(L, date):
    """{TEAM: tip-off, ISO UTC} for the day: from the odds feed (`commence` on the priced lines), else from
    data/tips.csv (ESPN's schedule, written by the pipeline)."""
    iso, tips = lambda t: _utc(t).strftime("%Y-%m-%dT%H:%M:%SZ"), {}  # noqa: E731
    try:
        t = pd.read_csv(DATA_DIR / "tips.csv", dtype=str)
        for r in t[t["GAME_DATE"].str[:10] == str(date)[:10]].itertuples():
            if _utc(r.TIP_UTC) is not None:
                tips[r.HOME] = tips[r.AWAY] = iso(r.TIP_UTC)
    except (OSError, KeyError, ValueError, AttributeError):   # no file, or not one we can read
        pass
    if L is not None and L["commence"].notna().any():
        x = L[L["who"].notna() & L["commence"].notna()].drop_duplicates(["who", "commence"])
        x = pd.concat([x[["team", "commence"]], x[["opp", "commence"]].rename(columns={"opp": "team"})])
        for team, c in x.groupby("team")["commence"]:   # most players agree: one mismatched name can't move a game
            if _utc(c.mode().iloc[0]) is not None:
                tips[team] = iso(c.mode().iloc[0])
    return tips


def lock_updates(date, logged, pred, outs, market, disp):
    """What a later run may change about the day's locked card (see tracker.merge_day):
      remove = {player: reason} for logged players now Out/Doubtful (injury report or --out) or projected
               under MIN_PLAY_MINUTES,
      close  = {pick key: the books' consensus at the LOCKED line now} for closing-line value, from a later pull only.
    market = {pick key: dict(stat, mins, quotes, lines posted now, at = when the quotes were pulled)}."""
    out_keys = {}
    for n, why in outs:
        out_keys.setdefault(tracker.name_key(n), why)
    mins = {}
    if pred is not None and len(pred):
        mins = {tracker.name_key(n): float(m) for n, m in zip(pred["PLAYER_NAME"], pred["MIN"])}
    remove, todo = {}, []
    for pl in logged["player"].unique() if len(logged) else []:
        k = tracker.name_key(pl)
        if k in out_keys:
            remove[pl] = out_keys[k]
        elif k in mins and mins[k] < MIN_PLAY_MINUTES:
            remove[pl] = f"projected {mins[k]:.0f} min"
    for r in logged.to_dict("records") if len(logged) else []:
        k = tracker.key_of(r)
        if r["player"] not in remove and k in market and tracker.is_later(market[k]["at"], r):
            todo.append((k, market[k], float(r["line"]), _num(r.get("nb"))))
    close = {}
    if todo:
        ms = [m for _, m, _, _ in todo]
        p = tracker.price(disp, [m["stat"] for m in ms], [ln for _, _, ln, _ in todo], [m["mins"] for m in ms], [m["quotes"] for m in ms])
        for (k, m, ln, was), pc, raw, nb in zip(todo, p["pc"], p["raw"], p["nb"]):
            pc = raw if was is None else pc   # a pick from before Dec 23 was logged at the plain price
            if nb >= min(tracker.MIN_BOOKS, 1 if was is None else was):   # one book left is no match for a consensus
                close[k] = dict(p=pc, nb=nb, line=min(m["lines"], key=lambda x: abs(x - ln)), at=m["at"])
    return remove, close


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def current_seasons(n=3):
    s = fetch.season_of(pd.Timestamp.today())
    y = int(s[:4])
    return [f"{y - i}-{(y - i + 1) % 100:02d}" for i in reversed(range(n))]


# ------------------------------------------------------------------ data assembly
def future_rows(players, sched, dates, out_names):
    games = sched[sched["GAME_DATE"].isin(dates)]
    played = set(players["GAME_ID"])
    done = set(pd.to_datetime(players["GAME_DATE"]).dt.strftime("%Y-%m-%d") + "|" + players["TEAM"].astype(str))
    games = games[~games["GAME_ID"].astype(str).str.zfill(10).isin(played)]
    games = games[~(pd.to_datetime(games["GAME_DATE"]).dt.strftime("%Y-%m-%d") + "|" + games["HOME"].astype(str)).isin(done)]
    last = players.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(1)
    first = min(dates)
    last = last[(first - last["GAME_DATE"]).dt.days <= 21]
    outs = {norm(n) for n in out_names}
    last = last[~last["PLAYER_NAME"].map(norm).isin(outs)]
    prow, trow = [], []
    for g in games.itertuples():
        gid = str(g.GAME_ID).zfill(10)
        for team, opp, home in ((g.HOME, g.AWAY, 1), (g.AWAY, g.HOME, 0)):
            trow.append(dict(TEAM=team, GAME_ID=gid, GAME_DATE=g.GAME_DATE, HOME=home, OPP=opp))
            for r in last[last["TEAM"] == team].itertuples():
                prow.append(dict(PLAYER_ID=r.PLAYER_ID, PLAYER_NAME=r.PLAYER_NAME, TEAM=team,
                                 TEAM_ABBREVIATION=team, OPP=opp, HOME=home, GAME_ID=gid,
                                 GAME_DATE=g.GAME_DATE, SEASON=fetch.season_of(g.GAME_DATE),
                                 POS=r.POS, FUTURE=1))
    fp = pd.DataFrame(prow)
    for c in BOX:
        fp[c] = np.nan
    return fp, pd.DataFrame(trow)


def assemble(raw=None, scoring=DEFAULT_SCORING, dates=None, out_names=(), vegas=None):
    raw = raw or {k: fetch.load(k) for k in ["player_logs", "team_logs", "player_index", "schedule"]}
    if raw.get("player_logs") is None:
        raise SystemExit("No data yet. Run:  python main.py update")
    snaps = raw.get("snaps") or {k: fetch.load(f"snap_{k}") for k in ["reb", "pass", "pzone", "tzone"]}
    snaps = {k: v for k, v in snaps.items() if v is not None}
    players = prep_player_logs(raw["player_logs"], raw.get("player_index"))
    players["FUTURE"] = 0
    fut_t = None
    if dates:
        sched = raw["schedule"].copy()
        sched["GAME_DATE"] = pd.to_datetime(sched["GAME_DATE"])
        try:
            import injuries
            auto_out, _ = injuries.out_and_flags()
        except Exception:  # noqa: BLE001
            auto_out = []
        if auto_out:
            print("Injury report applied: Out/Doubtful players removed from tonight")
        else:
            print("WARNING: no fresh injury report (missing or >20 h old) - teammates-out boosts are OFF tonight")
        fp, fut_t = future_rows(players, sched, dates, list(out_names) + auto_out)
        if fp.empty:
            raise SystemExit(f"No unplayed games found on {', '.join(str(d.date()) for d in dates)}")
        players = pd.concat([players, fp], ignore_index=True)
    g = team_games(raw["team_logs"], future=fut_t)
    return build(players, g, snaps, scoring, vegas)


# ------------------------------------------------------------------ outputs
def notes(r):
    n = []
    if r.B2B: n.append("back-to-back")
    if r.THREE_IN_FOUR: n.append("3rd game in 4 nights")
    if r.HIGH_ALT_ROAD: n.append("altitude road game")
    if r.TRAVEL_MILES > 1500: n.append(f"{r.TRAVEL_MILES:.0f} mi travel")
    if r.MISS_USG >= 8: n.append(f"teammates out ({r.MISS_MIN:.0f} min / {r.MISS_USG:.0f} usg open)")
    if r.OPP_MISS_MIN >= 25: n.append("opponent short-handed")
    if pd.notna(r.DVP_FPTS) and r.DVP_FPTS >= 1.07: n.append("soft matchup vs position")
    if pd.notna(r.DVP_FPTS) and r.DVP_FPTS <= 0.93: n.append("tough matchup vs position")
    if r.BLOWOUT_RISK >= 11: n.append("blowout risk")
    if r.EST_TOTAL >= 236: n.append("high-total game")
    if r.RETURNING: n.append("returning from absence")
    return "; ".join(n)


def project(df, model: Predictor):
    fut = df[df["FUTURE"] == 1].copy()
    pred = model.predict(fut)
    out = fut[["GAME_DATE", "PLAYER_NAME", "TEAM", "OPP", "HOME", "POS"]].copy()
    for t in TARGETS:
        out[t] = pred[t].round(1)
    out["FPTS_FLOOR"] = quantile(model.disp["FPTS"], pred["FPTS"], 0.1).round(1)
    out["FPTS_CEIL"] = quantile(model.disp["FPTS"], pred["FPTS"], 0.9).round(1)
    out["NOTES"] = [notes(r) for r in fut.itertuples()]
    return out.sort_values("FPTS", ascending=False)


def taken_down(r) -> bool:
    """A standard PrizePicks line that was gone when its market was pulled again: the books on the row are newer than it."""
    return bool(r.dfs) and r.kind == "standard" and isinstance(r.pulled_at, str) and isinstance(r.books_at, str) and r.books_at > r.pulled_at


def still_posted(rows, L):
    """Pick rows without the standard PrizePicks lines that have been taken down: nobody can play those, so they're never logged."""
    gone = {(r.who, r.stat) for r in L[L["who"].notna()].itertuples() if taken_down(r)}
    yes = [not (d and k == "standard" and (p, s) in gone) for p, s, d, k in zip(rows["player"], rows["stat"], rows["dfs"], rows["pp_type"])]
    return rows[pd.Series(yes, index=rows.index, dtype=bool)]


def make_dashboard(df, model, L=None, roster=(), path=None, scoring=DEFAULT_SCORING, pred=None):
    """L = slate_lines (None = projections only)."""
    from dashboard import build_payload, render
    fut = df[df["FUTURE"] == 1]
    pred = model.predict(fut) if pred is None else pred
    pmap = {}
    for r in L[L["who"].notna()].itertuples() if L is not None else ():
        if taken_down(r):
            continue
        ent = dict(line=float(r.line), over=r.over_odds, under=r.under_odds, book=r.book, dfs=r.dfs, pc=r.pc, nb=int(r.nb), fl=r.fl, bk=r.bk)
        if r.dfs and _num(r.ref_line) is not None:
            ent.update(rl=float(r.ref_line), ro=r.ref_over, ru=r.ref_under, rb=r.ref_book)
        if isinstance(r.over_book, str) and not r.dfs:
            ent.update(obk=r.over_book, ubk=r.under_book)
        mv = line_move(r)
        if mv:
            ent["mv"] = mv
        if r.kind in tracker.ALT_TYPES:  # goblins & demons: a list per player+stat (a ladder can have several)
            ent["type"] = r.kind
            pmap.setdefault((norm(r.who), r.stat, "alt"), []).append(ent)
        else:
            pmap[(norm(r.who), r.stat) + (("pp",) if r.dfs else ())] = ent
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = path or OUT_DIR / "dashboard.html"
    payload = build_payload(df, model, pred, pmap, roster)
    if L is not None:
        if L["pulled_at"].notna().any():   # shown on the board: when most of the lines were pulled (a re-pull of a few isn't "as of")
            payload["lines_at"] = str(L["pulled_at"].dropna().astype(str).mode().max())
        date = str(pd.to_datetime(fut["GAME_DATE"]).min().date())
        payload["tips"] = {**(payload.get("tips") or {}), **tips_of(L, date)}
        payload.setdefault("card", tracker.official_card(date))
    return render(payload, path, scoring)


def line_move(r):
    """Sportsbook movement since the first pull, read at this row's own line: dl = change in the books' main line,
    dp = change in the consensus P(over this line). None until a later pull refreshed the row."""
    ol, now = _num(r.open_line), _num(r.ref_line if r.dfs else r.line)
    if ol is None or now is None or _num(r.pc) is None or _num(r.pc_open) is None:
        return None
    return dict(dl=round(now - ol, 1), dp=round(r.pc - r.pc_open, 3), ol=ol)


def match_names(wanted, available):
    m, avail = {}, {norm(a): a for a in available}
    for w in wanted:
        hit = difflib.get_close_matches(norm(w), list(avail), n=1, cutoff=0.75)
        m[w] = avail[hit[0]] if hit else None
    return m


def match_players(wanted, known, tonight):
    """{the books' spelling: tonight's name for that player}, None when we can't tell or he isn't playing.
    known = (PLAYER_ID, name) for everyone in the logs (NBA.com and ESPN spell some players differently), tonight = the
    same for tonight's pool. A name is looked up among ALL known players first: close matching against tonight's pool
    alone would hand a scratched Jalen Williams' lines to Jaylin Williams."""
    here, ids = dict(tonight), {}
    for pid, n in [*known, *here.items()]:
        ids.setdefault(tracker.name_key(n), set()).add(pid)
    tight = {k.replace(" ", ""): v for k, v in ids.items()}

    def find(name):
        k = tracker.name_key(name)
        if not k:
            return None
        hit = ids.get(k) or tight.get(k.replace(" ", ""))
        if not hit:   # Herb / Herbert Jones, Ron / Ronald Holland
            hit = {p for c, v in ids.items() if tracker.same_player(k, c) for p in v}
        if hit:
            if len(hit) > 1:   # two people fit: only the one who plays tonight can be meant
                hit = {p for p in hit if p in here}
            return next(iter(hit)) if len(hit) == 1 else None
        first, _, last = k.partition(" ")
        near = lambda c, r: difflib.SequenceMatcher(None, k, c).ratio() >= r  # noqa: E731
        who = lambda cs: {p for c in cs for p in ids[c]}  # noqa: E731
        kin = [c for c in ids if last and c.partition(" ")[2] == last and c[0] == first[0]]
        if kin:   # Moe / Moritz Wagner: only when he's the one known player with that last name and initial
            return who(kin).pop() if len(who(kin)) == 1 and any(near(c, 0.75) for c in kin) else None
        typo = who(c for c in ids if near(c, 0.92))
        return typo.pop() if len(typo) == 1 else None
    return {w: here.get(find(w)) for w in dict.fromkeys(wanted)}


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def book_p_over(disp, line, rl, ro, ru, minutes):
    """The sportsbooks' fair P(over `line`) from their line `rl` and prices (None if no book line)."""
    rl = _num(rl)
    if rl is None:
        return None
    pr = tracker.market_over(_num(ro), _num(ru))
    return implied_over(disp, rl, pr, float(line), minutes)


def pp_kind(r):
    """standard / goblin / demon for a PrizePicks row ('standard' when an older lines file has no pp_type)."""
    t = getattr(r, "pp_type", None)
    return "standard" if t is None or (isinstance(t, float) and np.isnan(t)) or t == "" else str(t)


# ------------------------------------------------------------------ tonight's lines, priced once
def slate_lines(lines, known, fut, pred, disp):
    """The lines file joined to tonight's players and priced, once, for both the board and the tracker. Adds
      who      tonight's spelling of the player (missing = not playing tonight, or nobody we know)
      team, opp, mins, mu, po   his team, projected minutes and stat, and the model's P(over), from the same two-decimal
               projections the app gets, so the app and the log reach the same pick
      pc, nb, fl, bk            the consensus price at this row's line (tracker.price_lines)
      pc_open  that consensus at the first pull, once a later pull refreshed the row
    One row per player+stat+kind (goblins and demons: per line): the newest pull wins, then the most books."""
    L = lines.reset_index(drop=True).copy()
    for c in odds.LINE_COLS:
        if c not in L:
            L[c] = None
    L["stat"] = L["stat"].astype(str).str.upper()
    L["line"] = pd.to_numeric(L["line"], errors="coerce")
    L["dfs"] = [d is not None and d == d and bool(d) for d in L["dfs"]]
    L["kind"] = [pp_kind(r) if r.dfs else "" for r in L.itertuples()]
    at = {}   # a player's first row tonight (weekly projections can have several)
    for i, n in enumerate(fut["PLAYER_NAME"]):
        at.setdefault(n, i)
    mp = match_players(L["player"], known, zip(fut["PLAYER_ID"], fut["PLAYER_NAME"]))
    L["who"] = pd.Series([mp.get(p) for p in L["player"]], index=L.index, dtype=object)
    ok = L["who"].notna() & L["stat"].isin([s for s in disp if s in pred]) & L["line"].notna()
    L.loc[~ok, "who"] = None
    for c in ("team", "opp", "pc", "fl", "bk"):
        L[c] = pd.Series([None] * len(L), index=L.index, dtype=object)
    for c in ("mins", "mu", "po", "pc_open"):
        L[c] = np.nan
    L["nb"] = 0
    if not ok.any():
        return L
    row = L.loc[ok, "who"].map(at).astype(int)
    L.loc[ok, "team"], L.loc[ok, "opp"] = fut["TEAM"].to_numpy()[row], fut["OPP"].to_numpy()[row]
    L.loc[ok, "mins"] = np.round(pred["MIN"].to_numpy(float)[row], 2)
    for s, x in L[ok].groupby("stat"):
        mu = np.round(pred[s].to_numpy(float)[row[x.index]], 2)
        L.loc[x.index, "mu"], L.loc[x.index, "po"] = mu, prob_over(disp[s], mu, x["line"].to_numpy(float), x["mins"].to_numpy(float))
    pr = tracker.price_lines(L[ok], disp, L.loc[ok, "mins"])
    for c in pr:
        L.loc[ok, c] = pr[c]
    was = ok & pd.to_numeric(L["open_line"], errors="coerce").notna()
    if was.any():
        q = [tracker.quotes_of(dict(books_json=r.open_books, line=r.open_line, over_odds=r.open_over, under_odds=r.open_under))
             for r in L[was].itertuples()]
        L.loc[was, "pc_open"] = tracker.price(disp, L.loc[was, "stat"], L.loc[was, "line"], L.loc[was, "mins"], q)["pc"].to_numpy()
    k = L[ok].assign(rung=L["line"].where(L["kind"].isin(tracker.ALT_TYPES)), t=L["pulled_at"].fillna("").astype(str))
    dup = k.sort_values(["t", "nb"], kind="stable").duplicated(["who", "stat", "dfs", "kind", "rung"], keep="last")
    return L.drop(index=dup[dup].index).reset_index(drop=True)


def pick_rows(L, fut, disp, w=None):
    """slate_lines -> one row per line: the pick, its price and everything the record needs (or a note why not)."""
    w = tracker.blend_w() if w is None else w
    day = {}
    for n, d in zip(fut["PLAYER_NAME"], pd.to_datetime(fut["GAME_DATE"]).dt.strftime("%Y-%m-%d")):
        day.setdefault(n, d)
    rows = []
    for r in L.itertuples():
        base = dict(player=r.who or r.player, stat=r.stat, line=r.line)
        if r.who is None:
            rows.append(dict(base, note="not found")); continue
        if r.mins < MIN_PLAY_MINUTES:
            rows.append(dict(base, note=f"skipped: projected {r.mins:.0f} min")); continue
        if r.kind in tracker.ALT_TYPES and not r.nb:
            rows.append(dict(base, pp_type=r.kind, note="skipped: no sportsbook line to price this goblin/demon")); continue
        oo, uo = _num(r.over_odds), _num(r.under_odds)
        side, prob, edge, price, pmkt, pblend = tracker.make_pick(r.po, oo, uo, r.dfs, w=w, pm=r.pc, pp_type=r.kind)
        best = None if r.dfs else r.over_book if side == "OVER" else r.under_book   # who offers the price we log
        rows.append(dict(game_date=day[r.who], player=r.who, stat=r.stat, line=float(r.line), over_odds=oo, under_odds=uo,
                         projection=round(r.mu, 1), p_over=round(r.po, 3), p_market=round(pmkt, 3), p_blend=round(pblend, 3),
                         pick=side, pick_prob=round(prob, 3), pick_odds=price, edge=tracker.log_edge(edge, r.nb, r.pc, side, r.kind),
                         book=tracker.book_title(best) if isinstance(best, str) else r.book, dfs=r.dfs, pp_type=r.kind,
                         ref_line=_num(r.ref_line) if r.dfs else None,
                         book_gap=tracker.book_gap(r.line, r.ref_line, side) if r.dfs else None, open_line=_num(r.open_line),
                         play=tracker.is_play(edge, r.nb, r.pc, side, r.kind), nb=int(r.nb), pc=r.pc, fl=r.fl, edge_raw=round(edge, 4),
                         pulled_at=r.pulled_at, commence=r.commence, event_id=r.event_id, note=None))
    return pd.DataFrame(rows, columns=PICK_COLS)


def american_to_prob(o):
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["update", "train", "backtest", "project", "startsit", "props", "fetchprops", "movepull", "grade", "demo"])
    ap.add_argument("--date", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--days", type=int, default=1, help="project this many days (weekly start/sit)")
    ap.add_argument("--out", default="", help="comma-separated players ruled OUT")
    ap.add_argument("--roster", help="text file, one player per line")
    ap.add_argument("--file", help="props CSV: player,stat,line[,over_odds,under_odds]")
    ap.add_argument("--lines", help="Vegas CSV: DATE,TEAM,SPREAD,TOTAL")
    ap.add_argument("--scoring", default=DEFAULT_SCORING)
    ap.add_argument("--seasons", nargs="*")
    ap.add_argument("--no-snapshots", action="store_true")
    ap.add_argument("--stats", default=DEFAULT_STATS, help="fetchprops: stats in priority order; trimmed to the credit budget")
    ap.add_argument("--books", default="", help="fetchprops: e.g. draftkings,fanduel or prizepicks")
    ap.add_argument("--alt", default=os.environ.get("HL_ALT_STATS", "PTS,PRA,REB,AST"),
                    help="fetchprops: stats whose PrizePicks goblins/demons to pull (alternate markets, +1 credit "
                         "per game each). They go last in the budget order, so they're only pulled when tonight's "
                         "budget covers every standard market first. '' = none")
    a = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    outs = [s for s in a.out.split(",") if s.strip()]
    vegas = pd.read_csv(a.lines) if a.lines else None
    dates = list(pd.date_range(a.date, periods=a.days))

    if a.cmd == "fetchprops":
        books = [b.strip() for b in a.books.split(",") if b.strip()] or odds.DEFAULT_BOOKS
        stats = [x.strip().upper() for x in a.stats.split(",") if x.strip()]
        stats += [x.strip().upper() + odds.ALT_SUFFIX for x in a.alt.split(",")
                  if x.strip() and x.strip().upper() in stats and "prizepicks" in books]
        lines = odds.fetch_props(pd.Timestamp(a.date), stats, books)
        if lines.empty:
            raise SystemExit("No prop lines posted yet - books usually post them by the afternoon.")
        a.file = str(OUT_DIR / f"props_{a.date}_lines.csv")
        if os.path.exists(a.file):  # an earlier pull today: keep its other stats, the games that have started and the first prices
            lines, _ = odds.merge_moves(pd.read_csv(a.file), lines, odds.plan_of(lines))
        lines.to_csv(a.file, index=False)
        lines.to_csv(OUT_DIR.parent / "props_today.csv", index=False)
        a.cmd = "props"

    if a.cmd == "movepull":
        a.file = a.file or str(OUT_DIR / f"props_{a.date}_lines.csv")
        try:
            move_pull(a.date, a.file, [b.strip() for b in a.books.split(",") if b.strip()])
        except (SystemExit, Exception) as e:  # noqa: BLE001 - never lose tonight's board over the optional re-pull
            print(f"Line-movement pull skipped: {e}")
        a.cmd = "props"

    if a.cmd == "update":
        fetch.update(a.seasons or current_seasons(), with_snapshots=not a.no_snapshots)
    elif a.cmd == "backtest":
        df = assemble(scoring=a.scoring)
        res, _ = backtest(df, feature_columns(df))
        print(res.round(3).to_string(index=False))
        res.to_csv(OUT_DIR / "backtest.csv", index=False)
    elif a.cmd == "train":
        df = assemble(scoring=a.scoring)
        Predictor(feature_columns(df)).fit(df).save()
        print("Models saved.")
    elif a.cmd in ("project", "startsit", "props"):
        model = Predictor.load()
        df = assemble(scoring=a.scoring, dates=dates, out_names=outs, vegas=vegas)
        proj = project(df, model)
        proj.to_csv(OUT_DIR / f"projections_{a.date}.csv", index=False)
        tracker.log_projections(proj)
        roster = [l.strip() for l in open(a.roster) if l.strip()] if a.roster else []
        fut = df[df["FUTURE"] == 1]
        pred = model.predict(fut)
        L = None
        if a.file:
            known = df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates().itertuples(index=False, name=None)
            L = slate_lines(pd.read_csv(a.file), known, fut, pred, model.disp)
        if a.cmd == "props":   # the card is logged first, so the board that follows shows it
            log_props(a.date, L, fut, pred, model.disp, outs)
        dash = make_dashboard(df, model, L, roster, scoring=a.scoring, pred=pred)
        print("Dashboard:", dash)
        if a.cmd == "project":
            print(proj.head(40).to_string(index=False))
        elif a.cmd == "startsit":
            names = [l.strip() for l in open(a.roster) if l.strip()]
            mp = match_names(names, proj["PLAYER_NAME"].unique())
            tot = proj.groupby("PLAYER_NAME").agg(GAMES=("FPTS", "size"), FPTS_TOTAL=("FPTS", "sum"),
                                                 FPTS_PER_GAME=("FPTS", "mean"), FLOOR=("FPTS_FLOOR", "sum"),
                                                 CEIL=("FPTS_CEIL", "sum"), NOTES=("NOTES", "first"))
            rows = []
            for n in names:
                p = mp[n]
                if p is None or p not in tot.index:
                    rows.append(dict(PLAYER=n, GAMES=0, FPTS_TOTAL=0.0, NOTES="no game / out / not found"))
                else:
                    rows.append(dict(PLAYER=p, **tot.loc[p].round(1).to_dict()))
            res = pd.DataFrame(rows).sort_values("FPTS_TOTAL", ascending=False)
            print(res.to_string(index=False))
            res.to_csv(OUT_DIR / f"startsit_{a.date}.csv", index=False)
    elif a.cmd == "grade":
        from features import add_composites
        players = add_composites(prep_player_logs(fetch.load("player_logs"), fetch.load("player_index")), a.scoring)
        graded, summary = tracker.grade_picks(players)
        if graded is not None:
            try:
                w = tracker.fit_blend(graded)
            except Exception as e:  # noqa: BLE001 - never let this stop the nightly run
                print("Market blend fit skipped:", e); w = None
            print(f"Market blend: model weight {tracker.blend_w():.3f} " + ("(nothing graded to learn from yet)" if w is None else
                  "(fit: {n} lines from {clusters} player-games, cap {cap}, data alone says {w_data})".format(**json.loads(tracker.BLEND_FILE.read_text()))))
        proj = tracker.grade_projections(players)
        if summary is not None and len(summary):
            print(summary.to_string(index=False))
            pend = int((graded["result"] == "pending").sum())
            if pend:
                print(f"({pend} picks still waiting on games - run `update` first if they've been played)")
        else:
            print("No graded picks yet.")
        if len(proj):
            print("\nProjection accuracy:\n" + proj.to_string(index=False))
        path = tracker.report_html(summary, graded, proj, OUT_DIR / "tracker.html")
        print("Tracker page:", path)
    elif a.cmd == "demo":
        run_demo(a.scoring)


def log_props(date, L, fut, pred, disp, outs):
    """Tonight's picks: print them, keep them in props_<date>.csv, and merge them into the day's card."""
    res = pick_rows(L, fut, disp)
    print(res.drop(columns=["over_odds", "under_odds", "event_id", "commence", "open_line"]).dropna(axis=1, how="all").to_string(index=False))
    res.to_csv(OUT_DIR / f"props_{date}.csv", index=False)
    log_day(date, L, res, fut, pred, disp, outs)


def log_day(date, L, res, fut, pred, disp, manual_outs=()):
    """The day's first run is the official card (locked at its price); later runs merge into it. Per game: nothing is
    logged or removed once it has tipped off."""
    now = now_et()
    if str(date) < now.strftime("%Y-%m-%d") and not _overridden():
        print(f"{date} is over - record not changed.")
        return dict(added=pd.DataFrame(), removed=pd.DataFrame(), kept=0, closed=0)
    try:
        import injuries
        auto_out, _ = injuries.out_and_flags()
    except Exception:  # noqa: BLE001
        auto_out = []
    outs = [(n, "marked out (--out)") for n in manual_outs] + [(n, "ruled Out/Doubtful (injury report)") for n in auto_out]
    logged, nk = tracker.day_picks(date), tracker.name_key
    # when does each player tip off? his team's game, better the line's own time, best what the pick was logged with
    # (a player ruled out is gone from tonight's pool)
    tips = tips_of(L, date)
    tip = {nk(n): tips.get(t) for n, t in zip(fut["PLAYER_NAME"], fut["TEAM"])}
    for name, c in [(r.who or r.player, r.commence) for r in L.itertuples()] + [(r["player"], r.get("commence")) for r in logged.to_dict("records")]:
        if isinstance(c, str):
            tip[nk(name)] = c
    started = lambda player, at=now: picks_locked(date, at, tip.get(nk(player)))  # noqa: E731
    et = lambda s: pd.Timestamp(s).tz_localize("America/New_York")  # noqa: E731

    day, market = dict(zip(fut["PLAYER_NAME"], pd.to_datetime(fut["GAME_DATE"]).dt.strftime("%Y-%m-%d"))), {}
    for r in L[L["who"].notna()].itertuples():
        k = tracker.key_of(dict(game_date=day[r.who], player=r.who, stat=r.stat, dfs=r.dfs, pp_type=r.kind))
        at = r.books_at if isinstance(r.books_at, str) else r.pulled_at if isinstance(r.pulled_at, str) else None
        m = market.setdefault(k, dict(stat=r.stat, mins=r.mins, quotes=tracker.quotes_of(r), lines=[], at=at))
        m["lines"].append(float(r.line))
    who = pd.DataFrame(dict(PLAYER_NAME=fut["PLAYER_NAME"].values, MIN=pred["MIN"].values))
    remove, close = lock_updates(date, logged, who, outs, market, disp)
    remove = {p: why for p, why in remove.items() if not started(p)}
    name_of = {tracker.key_of(r): r["player"] for r in logged.to_dict("records")}
    close = {k: c for k, c in close.items() if not started(name_of[k], et(c["at"]))}   # a price from after tip-off isn't a close

    ok = res[res["pick"].notna()]
    keep = lambda d, yes: d[pd.Series(yes, index=d.index, dtype=bool)]  # noqa: E731  (an empty list would pick columns)
    live = keep(ok, [not started(p) for p in ok["player"]])
    if len(ok) and not len(live):
        print("Every game with a line has tipped off - no picks logged or removed.")
    elif len(live) < len(ok):
        print(f"{len(ok) - len(live)} lines are for games that have already tipped off - not logged.")
    if len(logged) and not _overridden():   # later runs add lines posted since, at a price you can still get
        live = keep(live, [not isinstance(t, str) or now - et(t) <= pd.Timedelta(minutes=MAX_QUOTE_AGE) for t in live["pulled_at"]])
    m = tracker.merge_day(date, still_posted(live, L), remove, close)
    if len(m["removed"]):
        by = m["removed"].groupby(["player", "reason"])["stat"].apply(lambda x: ", ".join(map(str, x)))
        print(f"Removed {len(m['removed'])} logged picks for {date}: " +
              "; ".join(f"{pl} ({st}) - {why}" for (pl, why), st in by.items()))
    if len(logged):
        moved = sum(k in market and float(r["line"]) not in market[k]["lines"]
                    for r in logged.to_dict("records") if r["player"] not in remove for k in [tracker.key_of(r)])
        print(f"Card for {date} was logged earlier: {m['kept']} picks stay locked at their logged price"
              + (f" ({moved} lines have moved since - the record keeps the logged line)" if moved else "")
              + f", closing prices updated for {m['closed']}.")
    if len(m["added"]):
        plays = int(tracker.play_mask(m["added"]).sum())
        print(f"Logged {len(m['added'])} {'new ' if len(logged) else ''}picks to the tracker"
              + (" (lines posted since the first run)" if len(logged) else "")
              + (f", {m['late']} of them a line PrizePicks left behind when the books moved" if m.get("late") else "")
              + f", {plays} of them plays. Run `python main.py grade` after the games.")
    return m


def repull_wants(lines, logged):
    """What an evening re-pull should look at first: {(event_id, market key): (plays, leans, best lean, lines where
    PrizePicks and the books differ)}, bigger = first. From the lines file and the day's logged picks, the two
    things a fresh GitHub runner has. Always the main market: it carries every book's line and PrizePicks' standard one,
    and a goblin or demon is priced from the same books."""
    L = lines[lines["event_id"].notna() & lines["stat"].isin(list(odds.SHORT))]
    where, names, want = {}, {}, {}
    for r in L.itertuples():
        k = tracker.name_key(r.player)
        where.setdefault((k, r.stat), str(r.event_id))
        names.setdefault(k, k)

    def spelled(player):   # the file has the books' spelling, the log the box score's
        k = tracker.name_key(player)
        if k not in names:
            names[k] = next((n for n in list(names) if tracker.same_player(k, n)), k)
        return names[k]

    def add(k, stat, i, edge=None):
        if (k, stat) in where:
            w = want.setdefault((where[(k, stat)], odds.SHORT[stat]), [0, 0, 0.0, 0])
            w[i] += 1
            if edge is not None:
                w[2] = max(w[2], float(edge))
    if len(logged):
        for r, play in zip(logged.to_dict("records"), tracker.play_mask(logged)):
            if play or (_num(r.get("edge")) or -1) >= 0:
                add(spelled(r["player"]), r["stat"], 0 if play else 1, None if play else r["edge"])
    for r in L.itertuples():
        rl = _num(getattr(r, "ref_line", None))
        if r.dfs is not None and r.dfs == r.dfs and bool(r.dfs) and pp_kind(r) == "standard" and rl is not None and rl != float(r.line):
            add(tracker.name_key(r.player), r.stat, 3)
    return {k: tuple(v) for k, v in want.items()}


def move_pull(date, lines_file, books=None):
    """Evening re-pull: fresh prices for the games + markets that matter (repull_wants), within the budget slice kept for
    it. Gives the board line movement and the logged picks a real closing price. The first pull's prices stay in open_*.
    HL_MOVE_PULL=0 turns it off."""
    from pathlib import Path
    if os.environ.get("HL_MOVE_PULL", "1").strip() == "0":
        print("Line-movement pull off (HL_MOVE_PULL=0) - using the first-pull lines.")
        return
    f = Path(lines_file)
    if not f.exists():
        raise SystemExit(f"no lines file {f}")
    lines = pd.read_csv(f)
    if "event_id" not in lines or lines["event_id"].isna().all():
        raise SystemExit("this lines file predates game ids (pulled before this update) - nothing to re-pull")
    want = repull_wants(lines, tracker.day_picks(date))
    if not want:
        print("Line-movement pull: no plays, leans or off-market PrizePicks lines to re-check.")
        return
    key = odds.api_key()
    events, hdr = odds._events_with_headers(key)  # free
    live = {str(e["id"]) for e in odds.live_events(events)}
    now, seen = now_et(), {}
    if "pulled_at" in lines:
        seen = lines.dropna(subset=["pulled_at"]).groupby([lines["event_id"].astype(str), "stat"])["pulled_at"].max().to_dict()
    old = lambda t: t is None or now - pd.Timestamp(t).tz_localize("America/New_York") >= pd.Timedelta(minutes=MOVE_AFTER)  # noqa: E731
    todo = {(e, mk): v for (e, mk), v in want.items() if e in live and old(seen.get((e, odds.MARKETS[mk])))}
    if not todo:
        print("Line-movement pull skipped: the lines that matter are for games that have started, or were pulled minutes ago.")
        return
    remaining = hdr.get("x-requests-remaining")
    budget = odds.move_budget(remaining, date, lines["event_id"].nunique())
    plan = odds.move_plan(todo, budget)
    if not plan:
        print(f"Line-movement pull skipped: {remaining} credits left with {odds.games_later(date)} games to go after tonight "
              f"({len(todo)} game-markets wanted) - saving credits for the first pulls.")
        return
    cost = sum(len(v) for v in plan.values())
    print(f"Line-movement pull: {cost} of {len(todo)} game-markets wanted ({len(plan)} games), budget {budget} "
          f"of {remaining} credits left.")
    new, left = odds.fetch_moves(plan, books or odds.DEFAULT_BOOKS, key)
    tip = {str(e["id"]): e["commence_time"] for e in events}   # files from before tip-off times were kept
    filled = lines["event_id"].astype(str).map(tip)
    lines["commence"] = lines["commence"].astype(object).fillna(filled) if "commence" in lines else filled
    merged, info = odds.merge_moves(lines, new, plan)
    merged.to_csv(f, index=False)
    merged.to_csv(OUT_DIR.parent / "props_today.csv", index=False)
    print(f"  {info['rows']} fresh lines, {info['moved']} sportsbook prices moved since the first pull, "
          f"{info['gone']} no longer posted (kept). Credits left: {left}")


def run_demo(scoring):
    from simulate import simulate
    print("Simulating a league ...")
    raw = simulate()
    df = assemble(raw, scoring)
    feats = feature_columns(df)
    print(f"{len(df):,} player-games, {len(feats)} features")
    res, model = backtest(df, feats)
    print(res.round(3).to_string(index=False))
    res.to_csv(OUT_DIR / "demo_backtest.csv", index=False)
    dates = sorted(pd.to_datetime(raw["schedule"]["GAME_DATE"])[lambda s: s >= raw["cutoff"]].unique())[:1]
    full = Predictor(feats).fit(df, verbose=False)
    dfp = assemble(raw, scoring, dates=list(dates), out_names=["DEN Player 1"])
    proj = project(dfp, full)
    print(proj.head(15).to_string(index=False))
    proj.to_csv(OUT_DIR / "demo_projections.csv", index=False)


if __name__ == "__main__":
    main()
