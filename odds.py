"""Pull tonight's NBA player prop lines from The Odds API (the-odds-api.com).

Your key stays on your computer: put it in a file named odds_key.txt in this folder
(or set the ODDS_API_KEY environment variable). Never share it.

Credit cost (free plan = 500/month): listing games is free; each game costs
[number of markets] credits when using up to 10 bookmakers. Default = PRA + points = 2/game.
"""
from __future__ import annotations

import os

import pandas as pd
import requests

from config import ROOT

API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
           "player_threes": "FG3M", "player_steals": "STL", "player_blocks": "BLK",
           "player_turnovers": "TOV", "player_points_rebounds_assists": "PRA",
           "player_points_rebounds": "PR", "player_points_assists": "PA",
           "player_rebounds_assists": "RA", "player_blocks_steals": "STOCKS"}
SHORT = {v: k for k, v in MARKETS.items()}
# Alternate markets. For PrizePicks, The Odds API puts goblins and demons here (bookmaker notes,
# https://the-odds-api.com/sports-odds-data/bookmaker-apis.html): "Demons and goblins are included under
# _alternate markets, for example player_points_alternate. Goblins have been assigned the default odds,
# demons have been assigned even odds (+100)." There is no alternate key for blocks+steals.
# Request them with stat tokens like "PTS_ALT". Each one costs 1 more credit per game.
ALT_MARKETS = {f"{k}_alternate": v for k, v in MARKETS.items() if v != "STOCKS"}
ALT_SUFFIX = "_ALT"
DEMON_PRICE = 100  # the API's placeholder price for a demon (see note above)
DEFAULT_MARKETS = ["PRA", "PTS", "REB", "AST", "PA", "RA", "PR", "FG3M", "STOCKS", "STL", "BLK"]  # priority order: strongest first
DFS_BOOKS = {"prizepicks", "underdog", "pick6", "parlayplay", "dabble_us_dfs", "betr_us_dfs"}
DEFAULT_BOOKS = ["prizepicks", "draftkings", "fanduel", "betmgm", "williamhill_us",
                 "espnbet", "fanatics", "hardrockbet", "betrivers", "bovada"]  # 10 = same credit cost as 1 book


def market_key(token: str) -> str | None:
    """'PTS' -> player_points, 'PTS_ALT' -> player_points_alternate (None if unknown)."""
    t = str(token).upper()
    if t.endswith(ALT_SUFFIX):
        base = SHORT.get(t[:-len(ALT_SUFFIX)])
        return f"{base}_alternate" if base and f"{base}_alternate" in ALT_MARKETS else None
    return SHORT.get(t)


def api_key() -> str:
    k = os.environ.get("ODDS_API_KEY")
    if not k:
        for p in (ROOT / "odds_key.txt", ROOT.parent / "odds_key.txt"):
            if p.exists():
                k = p.read_text().strip()
                break
    if not k:
        raise SystemExit("No Odds API key found. Create odds_key.txt in the nba_predictor folder "
                         "containing just your key (see README).")
    return k


def _get(url, params):
    r = requests.get(url, params=params, timeout=30)
    if r.status_code in (401, 429):
        txt = r.text.lower()
        if "quota" in txt or "credits" in txt or "usage" in txt or r.status_code == 429:
            raise SystemExit("The Odds API says this month's credits are used up - skipping the pull "
                             "(projections only until the 1st).")
        raise SystemExit("The Odds API rejected the key (401). Check odds_key.txt.")
    if r.status_code == 422:
        return None, r.headers
    r.raise_for_status()
    return r.json(), r.headers


def affordable(stats, n_games, remaining, date, reserve=10, pulls_per_day=None):
    """How many markets we can pull tonight and still last the month (stats are in priority order)."""
    if remaining is None or n_games == 0:
        return stats[:2]
    if int(float(remaining)) < n_games:  # can't afford even one market tonight
        return []
    d = pd.Timestamp(date)
    days_left = (d + pd.offsets.MonthEnd(0)).day - d.day + 1
    import os
    pulls = pulls_per_day or int(os.environ.get("HL_PULLS_PER_DAY", "1"))
    per_night = max(0, (int(remaining) - reserve)) / days_left / max(1, pulls)
    k = int(per_night // n_games)
    return stats[:max(1, min(len(stats), k))]


def tonight_events(date: pd.Timestamp, key: str) -> list[dict]:
    evs, _ = _get(f"{API}/events", {"apiKey": key})  # free: costs no credits
    out = []
    for e in evs or []:
        et = pd.Timestamp(e["commence_time"]).tz_convert("America/New_York")
        if et.date() == date.date():
            out.append(e)
    return out


def _events_with_headers(key):
    js, hdr = _get(f"{API}/events", {"apiKey": key})
    return js or [], hdr


def _classify_alt(pt, std, ref, price):
    """Goblin (easier line, pays less) or demon (harder line, pays more) for a PrizePicks alternate line.
    1) vs PrizePicks' own standard line for that player+stat (most reliable),
    2) else by the API's placeholder price (demons are listed at +100),
    3) else vs the sportsbook line. Returns None when it can't be told (the line is dropped, not guessed)."""
    if std is not None:
        return None if pt == std else ("goblin" if pt < std else "demon")
    if price is not None:
        try:
            return "demon" if int(round(float(price))) == DEMON_PRICE else "goblin"
        except (TypeError, ValueError):
            pass
    if ref is not None and pt != ref:
        return "goblin" if pt < ref else "demon"
    return None


def parse_event(js: dict, books: list[str]) -> list[dict]:
    """Per player+stat: the best sportsbook line (first book in `books` order; if a book lists several
    lines, the one priced closest to even) and, separately, the PrizePicks/pick'em line. The pick'em row
    carries the sportsbook line + odds as ref_* so we can tell when the pick'em line is off-market.

    Pick'em rows get pp_type:
      standard - a both-ways (More and Less) line in the main market. A one-sided line in the main
                 market is never treated as standard.
      goblin / demon - PrizePicks lines from the _alternate markets (and any one-sided main-market
                 PrizePicks line), classified by _classify_alt. Every rung of the ladder is its own row.
    Sportsbook lines from _alternate markets (milestone "X+" ladders) are ignored: the book line we
    compare against is always the main-market one."""
    rank = {b: i for i, b in enumerate(books)}
    cand, dcand, alts = {}, {}, {}
    eid = js.get("id")
    for bk in js.get("bookmakers", []):
        dfs = bk["key"] in DFS_BOOKS
        for m in bk.get("markets", []):
            is_alt = m["key"] in ALT_MARKETS
            stat = ALT_MARKETS.get(m["key"]) if is_alt else MARKETS.get(m["key"])
            if not stat or (is_alt and not dfs):
                continue
            pairs = {}
            for o in m.get("outcomes", []):
                who, side = o.get("description"), str(o.get("name", "")).lower()
                if who is None or o.get("point") is None or side not in ("over", "under"):
                    continue
                pairs.setdefault((who, float(o["point"])), {})[side] = o.get("price")
            for (who, pt), pr in pairs.items():
                k = (who, stat)
                both = "over" in pr and "under" in pr
                if dfs:  # pick'em: no real per-pick odds
                    if is_alt or not both:
                        if bk["key"] == "prizepicks":  # other DFS apps' alternates are multipliers we can't read
                            alts.setdefault(k, {})[pt] = dict(price=pr.get("over"), title=bk.get("title", bk["key"]))
                        continue
                    score = rank.get(bk["key"], 99)
                    if k not in dcand or score < dcand[k][0]:
                        dcand[k] = (score, dict(player=who, stat=stat, line=pt, over_odds=None, under_odds=None,
                                                book=bk.get("title", bk["key"]), dfs=True, pp_type="standard",
                                                event_id=eid))
                    continue
                if not both:
                    continue
                score = (rank.get(bk["key"], 99), abs(abs(pr["over"]) - 110) + abs(abs(pr["under"]) - 110))
                if k not in cand or score < cand[k][0]:
                    cand[k] = (score, dict(player=who, stat=stat, line=pt, over_odds=pr["over"],
                                           under_odds=pr["under"], book=bk.get("title", bk["key"]), dfs=False,
                                           pp_type=None, event_id=eid))
    out = [v[1] for v in cand.values()]

    def with_ref(d, k):
        ref = cand.get(k, (None, None))[1]
        d.update(ref_line=ref["line"] if ref else None, ref_over=ref["over_odds"] if ref else None,
                 ref_under=ref["under_odds"] if ref else None, ref_book=ref["book"] if ref else None)
        return d
    for k, (_, d) in dcand.items():
        out.append(with_ref(d, k))
    for k, ladder in alts.items():
        std = dcand[k][1]["line"] if k in dcand else None
        ref = cand[k][1]["line"] if k in cand else None
        for pt, a in sorted(ladder.items()):
            t = _classify_alt(pt, std, ref, a["price"])
            if t is None:
                continue
            out.append(with_ref(dict(player=k[0], stat=k[1], line=pt, over_odds=None, under_odds=None,
                                     book=a["title"], dfs=True, pp_type=t, event_id=eid), k))
    return out


LINE_COLS = ["player", "stat", "line", "over_odds", "under_odds", "book", "dfs",
             "ref_line", "ref_over", "ref_under", "ref_book", "pp_type", "event_id",
             "open_line", "open_over", "open_under"]


def fetch_props(date: pd.Timestamp, stats=DEFAULT_MARKETS, books=DEFAULT_BOOKS) -> pd.DataFrame:
    key = api_key()
    events, hdr = _events_with_headers(key)
    events = [e for e in events if pd.Timestamp(e["commence_time"]).tz_convert("America/New_York").date() == date.date()]
    if not events:
        raise SystemExit(f"No NBA games found on {date.date()} at The Odds API.")
    stats = [s for s in stats if market_key(s)]
    remaining = hdr.get("x-requests-remaining")
    picked = affordable(stats, len(events), remaining, date)
    if os.environ.get("HL_SPLURGE") == "1" and remaining is not None:
        # one-off: spend credits past the nightly allowance (still keeps 20 in reserve)
        can = (int(float(remaining)) - 20) // max(1, len(events))
        picked = stats[:max(0, min(len(stats), can))]
    if not picked:
        raise SystemExit(f"Credit budget: {remaining} credits left this month - not enough for one market on "
                         f"{len(events)} games. Skipping the pull (projections only).")
    if len(picked) < len(stats):
        print(f"Credit budget: {remaining} left this month -> pulling {', '.join(picked)} tonight "
              f"(skipping {', '.join(stats[len(picked):])} to last the month)")
    stats = picked
    markets = ",".join(market_key(s) for s in stats)
    rows, left = [], None
    print(f"{len(events)} games tonight; fetching {markets} "
          f"(about {len(events) * len(stats)} credits) ...")
    for e in events:
        js, hdr = _get(f"{API}/events/{e['id']}/odds",
                       {"apiKey": key, "markets": markets, "oddsFormat": "american",
                        "bookmakers": ",".join(books[:10])})
        left = hdr.get("x-requests-remaining", left)
        if js:
            rows += parse_event(js, books)
    df = pd.DataFrame(rows, columns=LINE_COLS)
    print(f"Got {len(df)} player props. Credits left this month: {left}")
    return df


# ------------------------------------------------------------------ 6 pm line-movement pull
def _days_left(date):
    d = pd.Timestamp(date)
    return (d + pd.offsets.MonthEnd(0)).day - d.day + 1


def move_budget(remaining, date, reserve=10, share=None, cap=None):
    """Credits the 6 pm re-pull may spend tonight. It takes a slice of the same per-night allowance the
    ~11:47 am pull uses (remaining / days left, which already reflects today's noon spend), so tomorrow's pulls
    are recomputed from what's left and the month still lasts. HL_MOVE_SHARE (default 0.5) sets the
    slice; HL_MOVE_MAX (default 30) is a hard cap."""
    if remaining is None:
        return 0
    share = float(os.environ.get("HL_MOVE_SHARE", "0.5")) if share is None else share
    cap = int(os.environ.get("HL_MOVE_MAX", "30")) if cap is None else cap
    per_night = max(0.0, int(float(remaining)) - reserve) / _days_left(date)
    return int(max(0, min(cap, share * per_night)))


def move_plan(wanted, budget):
    """wanted: {(event_id, market_key): (n_flagged, best_edge)}. Greedy by importance until the budget
    (1 credit per market per game) runs out. Returns {event_id: [market_key, ...]}."""
    plan, spent = {}, 0
    for (eid, mk), _ in sorted(wanted.items(), key=lambda kv: (-kv[1][0], -kv[1][1], str(kv[0]))):
        if spent + 1 > budget:
            break
        plan.setdefault(eid, []).append(mk)
        spent += 1
    return plan


def fetch_moves(plan, books=DEFAULT_BOOKS, key=None):
    """Re-pull only the planned (game, market) pairs. Cost = number of pairs."""
    key = key or api_key()
    rows, left = [], None
    for eid, mks in plan.items():
        js, hdr = _get(f"{API}/events/{eid}/odds",
                       {"apiKey": key, "markets": ",".join(mks), "oddsFormat": "american",
                        "bookmakers": ",".join(books[:10])})
        left = hdr.get("x-requests-remaining", left)
        if js:
            rows += parse_event(js, books)
    return pd.DataFrame(rows, columns=LINE_COLS), left


def _nan(v):
    return v is None or (isinstance(v, float) and v != v)


def merge_moves(old: pd.DataFrame, new: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, dict]:
    """Fold the 6 pm re-pull into the noon lines file.
      * Rows in re-pulled (game, stat) pairs take the latest line/prices (and PrizePicks rows the latest
        sportsbook ref_*). Lines no longer posted are kept as they were.
      * open_line/open_over/open_under keep the FIRST sportsbook price we saw for each player+stat
        (the ~11:47 am pull), so movement = latest vs open. A second re-pull never overwrites the opening price.
    Older lines files without the new columns are fine (missing columns are added empty)."""
    old = old.copy()
    for c in LINE_COLS:
        if c not in old:
            old[c] = None
    old["dfs"] = old["dfs"].fillna(False).astype(bool)
    old["pp_type"] = [("standard" if d else None) if _nan(t) else t for t, d in zip(old["pp_type"], old["dfs"])]
    stat_of = {mk: s for mk, s in {**MARKETS, **ALT_MARKETS}.items()}
    pulled = {(str(e), stat_of[mk], mk in ALT_MARKETS) for e, mks in plan.items() for mk in mks}
    pulled_main = {(e, s) for e, s, a in pulled if not a}
    pulled_alt = {(e, s) for e, s, a in pulled if a}

    # opening sportsbook price per player+stat (an earlier re-pull's open_* wins)
    opening = {}
    for r in old[~old["dfs"]].itertuples():
        if not _nan(r.open_line):
            opening[(r.player, r.stat)] = (r.open_line, r.open_over, r.open_under)
        else:
            opening[(r.player, r.stat)] = (r.line, r.over_odds, r.under_odds)

    eid = old["event_id"].astype(str)
    is_main = (~old["dfs"]) | (old["pp_type"] == "standard")
    in_main = [(e, s) in pulled_main for e, s in zip(eid, old["stat"])]
    in_alt = [(e, s) in pulled_alt for e, s in zip(eid, old["stat"])]
    replace = pd.Series([(m and im) or (not m and ia) for m, im, ia in zip(is_main, in_main, in_alt)], index=old.index)

    def slot(player, stat, dfs, t, line):  # what a newer row replaces: one book line, one standard PP line, each alt rung
        return (player, stat, bool(dfs), t or "", float(line) if dfs and t not in (None, "standard") else None)
    new = new.copy()
    if len(new):  # only rows that belong to what we planned (a response can carry extra markets)
        new["dfs"] = new["dfs"].fillna(False).astype(bool)
        ne = new["event_id"].astype(str)
        is_m = (~new["dfs"]) | (new["pp_type"] == "standard")
        new = new[[((e, s) in pulled_main) if m else ((e, s) in pulled_alt) for e, s, m in zip(ne, new["stat"], is_m)]]
    nk = {slot(*x) for x in zip(new["player"], new["stat"], new["dfs"], new["pp_type"], new["line"])} if len(new) else set()
    keep_old, gone = [], 0
    for i, r in old.iterrows():
        if not replace[i]:
            keep_old.append(i)
        elif slot(r.player, r.stat, r.dfs, r.pp_type, r.line) not in nk:
            keep_old.append(i); gone += 1   # no longer posted: keep the noon row as it was
    out = pd.concat([old.loc[keep_old], new], ignore_index=True)

    # latest sportsbook line per player+stat -> PrizePicks refs (old alt rows too, when only the main market was re-pulled)
    latest = {(r.player, r.stat): r for r in new[~new["dfs"]].itertuples()} if len(new) else {}
    for i, r in out.iterrows():
        k = (r.player, r.stat)
        if k not in latest:
            continue
        if r.dfs:
            b = latest[k]
            out.at[i, "ref_line"], out.at[i, "ref_over"], out.at[i, "ref_under"], out.at[i, "ref_book"] = b.line, b.over_odds, b.under_odds, b.book
        if k in opening and _nan(r.open_line):
            out.at[i, "open_line"], out.at[i, "open_over"], out.at[i, "open_under"] = opening[k]
    moved = 0
    for k, b in latest.items():
        if k in opening:
            o = opening[k]
            if float(o[0]) != float(b.line) or o[1] != b.over_odds or o[2] != b.under_odds:
                moved += 1
    return out[LINE_COLS], dict(pairs=sum(len(v) for v in plan.values()), rows=len(new), moved=moved, gone=gone)
