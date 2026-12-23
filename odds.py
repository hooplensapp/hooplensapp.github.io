"""Pull tonight's NBA player prop lines from The Odds API (the-odds-api.com).

Your key stays on your computer: put it in a file named odds_key.txt in this folder
(or set the ODDS_API_KEY environment variable). Never share it.

Credit cost (free plan = 500/month): listing games is free; each game costs
[number of markets] credits when using up to 10 bookmakers. Default = PRA + points = 2/game.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import requests

from config import ROOT
from tracker import book_code, main_line, market_over, name_key, payout, quotes_of, same_player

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


def _am(v):
    """American odds as an int, or None when it isn't a price (missing, or between -100 and +100)."""
    try:
        v = int(round(float(v)))
    except (TypeError, ValueError, OverflowError):
        return None
    return v if abs(v) >= 100 else None


def parse_event(js: dict, books: list[str]) -> list[dict]:
    """Rows for one game's response (every sportsbook we asked for costs the same one credit, so all are kept).

    Per player+stat, books_json lists every sportsbook's main two-sided line, [[code, line, over, under], ...] in
    `books` order (a book listing several lines: the one priced closest to even). Then:
      * one sportsbook row at the books' main line (tracker.main_line) with the BEST price on each side and who
        offers it (over_book / under_book); `book` is the first book at that line, for display
      * one PrizePicks/pick'em row per line, with the books' main line and ONE real book's quote at it as ref_*
    Books spell some players differently: spellings that are the same person become one player here.

    Pick'em rows get pp_type:
      standard - a both-ways (More and Less) line in the main market. A one-sided line in the main
                 market is never treated as standard.
      goblin / demon - PrizePicks lines from the _alternate markets (and any one-sided main-market
                 PrizePicks line), classified by _classify_alt. Every rung of the ladder is its own row.
    Sportsbook lines from _alternate markets (milestone "X+" ladders) are ignored: the book lines we
    compare against are always the main-market ones."""
    rank = {b: i for i, b in enumerate(books)}
    base = dict(event_id=js.get("id"), commence=js.get("commence_time"))
    key_for, spell = {}, {}

    def who_is(name, r):  # one key per player; the board shows the spelling of the first app in `books`
        k = name_key(name)
        if k not in key_for:
            key_for[k] = next((c for c in key_for.values() if same_player(k, c)), k)
        k = key_for[k]
        if k not in spell or r < spell[k][0]:
            spell[k] = (r, name)
        return k

    quotes, dfs_lines, alts, title = {}, {}, {}, {}
    for bk in js.get("bookmakers", []):
        dfs, r = bk["key"] in DFS_BOOKS, rank.get(bk["key"], 99)
        title[book_code(bk["key"])] = bk.get("title", bk["key"])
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
                k, both = (who_is(who, r), stat), "over" in pr and "under" in pr
                if dfs:  # pick'em: no real per-pick odds
                    if both and not is_alt:
                        dfs_lines.setdefault(k, {}).setdefault((r, bk["key"]), []).append(pt)
                    elif bk["key"] == "prizepicks":  # other DFS apps' alternates are multipliers we can't read
                        alts.setdefault(k, {})[pt] = pr.get("over")
                    continue
                ov, un = _am(pr.get("over")), _am(pr.get("under"))
                if ov is None or un is None:
                    continue
                off, mine = abs(market_over(ov, un) - 0.5), quotes.setdefault(k, {})
                if bk["key"] not in mine or off < mine[bk["key"]][0]:
                    mine[bk["key"]] = (off, (book_code(bk["key"]), pt, ov, un))
    out, ref = [], {}
    for k, by in quotes.items():
        q = [by[b][1] for b in sorted(by, key=lambda b: (rank.get(b, 99), b))]
        ln = main_line(q)
        at = [x for x in q if x[1] == ln]
        over, under = max(at, key=lambda x: payout(x[2])), max(at, key=lambda x: payout(x[3]))   # ties: first book
        js_ = json.dumps(q, separators=(",", ":"))
        ref[k] = dict(ref_line=ln, ref_over=at[0][2], ref_under=at[0][3], ref_book=title[at[0][0]], books_json=js_)
        out.append(dict(base, player=spell[k[0]][1], stat=k[1], line=ln, over_odds=over[2], under_odds=under[3],
                        book=title[at[0][0]], over_book=over[0], under_book=under[0], dfs=False, pp_type=None,
                        books_json=js_))
    none = dict(ref_line=None, ref_over=None, ref_under=None, ref_book=None, books_json="[]")

    def dfs_row(k, pt, book, t):
        return dict(base, player=spell[k[0]][1], stat=k[1], line=pt, over_odds=None, under_odds=None, book=book, dfs=True,
                    pp_type=t, **ref.get(k, none))
    std = {}
    for k, by in dfs_lines.items():
        (_, app), pts = min(by.items())
        near = ref.get(k, none)["ref_line"]     # two both-ways lines: the standard one is the one next to the books
        std[k] = pts[0] if near is None else min(pts, key=lambda p: abs(p - near))
        out.append(dfs_row(k, std[k], title[book_code(app)], "standard"))
    for k, ladder in alts.items():
        for pt, price in sorted(ladder.items()):
            t = _classify_alt(pt, std.get(k), ref.get(k, none)["ref_line"], price)
            if t is not None:
                out.append(dfs_row(k, pt, title[book_code("prizepicks")], t))
    return out


LINE_COLS = ["player", "stat", "line", "over_odds", "under_odds", "book", "dfs",
             "ref_line", "ref_over", "ref_under", "ref_book", "pp_type", "event_id",
             "open_line", "open_over", "open_under",
             "over_book", "under_book", "books_json", "commence",
             "open_books",    # books_json as first pulled (set once a later pull refreshes the player+stat)
             "pulled_at",     # Eastern time this line was pulled ...
             "books_at"]      # ... and the sportsbook quotes on the row (a goblin's books can be newer than its line)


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


def plan_of(df: pd.DataFrame) -> dict:
    """The (game, market) pairs a pull brought back, as {event_id: [market_key, ...]} (what merge_moves replaces)."""
    plan = {}
    for r in df.itertuples():
        alt = bool(r.dfs) and r.pp_type not in (None, "standard")
        mk = SHORT.get(r.stat, "") + ("_alternate" if alt else "")
        if not _nan(r.event_id) and mk in {**MARKETS, **ALT_MARKETS} and mk not in plan.setdefault(str(r.event_id), []):
            plan[str(r.event_id)].append(mk)
    return {e: sorted(mks) for e, mks in plan.items()}


def _records(df: pd.DataFrame) -> list[dict]:
    """Lines-file rows as plain dicts with every LINE_COLS field, blanks as None (an all-blank CSV column comes back
    as floats, and pandas refuses to write text into it)."""
    out = []
    for r in df.to_dict("records"):
        r = {c: None if _nan(r.get(c)) else r[c] for c in LINE_COLS}
        r["dfs"] = bool(r["dfs"])
        r["pp_type"] = (r["pp_type"] or "standard") if r["dfs"] else None
        out.append(r)
    return out


def merge_moves(old: pd.DataFrame, new: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, dict]:
    """Fold a later pull into the day's lines file.
      * Rows in re-pulled (game, stat) pairs take the latest line, prices and pulled_at. Every PrizePicks row of that
        player+stat takes the latest sportsbook quotes (ref_*, books_json, books_at), also a goblin/demon rung that
        wasn't re-pulled itself. Lines no longer posted are kept as they were.
      * open_line/open_over/open_under/open_books keep the FIRST sportsbook price we saw for each player+stat, so
        movement = latest vs open. A second re-pull never overwrites the opening price.
    Older lines files without the new columns are fine (missing columns are added empty)."""
    stat_of = {**MARKETS, **ALT_MARKETS}
    pulled = {(str(e), stat_of[mk], mk in ALT_MARKETS) for e, mks in plan.items() for mk in mks}
    key = lambda r: (name_key(r["player"]), r["stat"])  # noqa: E731
    alt = lambda r: r["dfs"] and r["pp_type"] != "standard"  # noqa: E731
    planned = lambda r: (str(r["event_id"]), r["stat"], alt(r)) in pulled  # noqa: E731
    # what a newer row replaces: one book line, one standard PrizePicks line, each goblin/demon rung
    slot = lambda r: (*key(r), r["dfs"], r["pp_type"] or "", float(r["line"]) if alt(r) else None)  # noqa: E731
    was, fresh = _records(old), [r for r in _records(new) if planned(r)]  # a response can carry extra markets

    opening = {}
    for r in was:
        if not r["dfs"]:
            opening[key(r)] = ((r["open_line"], r["open_over"], r["open_under"], r["open_books"]) if r["open_line"] is not None
                               else (r["line"], r["over_odds"], r["under_odds"], json.dumps(quotes_of(r), separators=(",", ":"))))
    slots = {slot(r) for r in fresh}
    kept = [r for r in was if not planned(r) or slot(r) not in slots]
    gone = sum(map(planned, kept))      # re-pulled but no longer posted: the earlier row stays as it was
    latest = {key(r): r for r in fresh if not r["dfs"]}
    for r in kept:
        b = latest.get(key(r)) if r["dfs"] else None
        if b:
            _, ln, ov, un = next((q for q in quotes_of(b) if q[1] == b["line"]), (None, b["line"], b["over_odds"], b["under_odds"]))
            r.update(ref_line=ln, ref_over=ov, ref_under=un, ref_book=b["book"], books_json=b["books_json"], books_at=b["books_at"])
    for r in kept + fresh:
        if key(r) in latest and key(r) in opening and r["open_line"] is None:
            r["open_line"], r["open_over"], r["open_under"], r["open_books"] = opening[key(r)]
    moved = sum(k in opening and (float(opening[k][0]), opening[k][1], opening[k][2]) != (float(b["line"]), b["over_odds"], b["under_odds"])
                for k, b in latest.items())
    return (pd.DataFrame(kept + fresh, columns=LINE_COLS),
            dict(pairs=sum(len(v) for v in plan.values()), rows=len(fresh), moved=int(moved), gone=int(gone)))
