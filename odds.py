"""Pull tonight's NBA player prop lines from The Odds API (the-odds-api.com).

Your key stays on your computer: put it in a file named odds_key.txt in this folder
(or set the ODDS_API_KEY environment variable). Never share it.

Credit cost (free plan = 500/month): listing games is free; each game costs
[number of markets] credits when using up to 10 bookmakers. How many markets a night gets: affordable().
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd
import requests

from config import DATA_DIR, ROOT
from tracker import FAIR_ONLY, american_to_prob, book_code, main_line, market_over, name_key, payout, quotes_of, real_quote, same_player, stamp_et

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
# Priority order = how many usable PrizePicks edges a credit has bought so far (PrizePicks lines whose sportsbook-implied
# chance clears the 54.2% break-even, per market per game), measured on the four nights Dec 19-22. Four nights is little:
# PTS leads clearly, the middle of the list could still swap places.
DEFAULT_MARKETS = ["PTS", "RA", "REB", "PR", "PRA", "AST", "FG3M", "PA", "STOCKS", "STL", "BLK"]
DFS_BOOKS = {"prizepicks", "underdog", "pick6", "parlayplay", "dabble_us_dfs", "betr_us_dfs"}
# 10 names = the credit cost of 1 book. Caesars and Fanatics are paid-plan only and never answered us; BetOnline, Pinnacle
# and Novig are here for the fair price (tracker.FAIR_ONLY). Bovada is first in line if one of them turns out empty.
DEFAULT_BOOKS = ["prizepicks", "draftkings", "fanduel", "betmgm", "espnbet",
                 "hardrockbet", "betrivers", "betonlineag", "pinnacle", "novig"]
OLD_BOOKS = ["prizepicks", "draftkings", "fanduel", "betmgm", "williamhill_us",
             "espnbet", "fanatics", "hardrockbet", "betrivers", "bovada"]   # known to work: used if the API refuses the list
MAX_VIG = 0.10   # a two-sided quote adding up to more than 110% is a placeholder, not an opinion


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
    for wait in (2, 5, 0):
        try:
            r = requests.get(url, params=params, timeout=30)
        except requests.RequestException as e:   # its own message holds the URL, and the URL holds the key
            raise requests.ConnectionError(f"The Odds API can't be reached ({type(e).__name__})") from None
        if r.status_code != 429 or not wait:
            break
        time.sleep(wait)    # asked too fast (free): not the same as out of credits, which would end the day's pulls
    txt = r.text.lower() if r.status_code >= 400 else ""
    if r.status_code in (400, 401, 403) and "bookmaker" in txt:   # it doesn't know, or won't sell us, a book on the list
        return None, r.headers
    if r.status_code == 401 or "out_of_usage" in txt:
        if "quota" in txt or "credits" in txt or "usage" in txt:
            raise SystemExit("The Odds API says this month's credits are used up - skipping the pull "
                             "(projections only until the 1st).")
        raise SystemExit("The Odds API rejected the key (401). Check odds_key.txt.")
    if r.status_code == 422:
        return None, r.headers
    if r.status_code >= 400:
        raise requests.HTTPError(f"The Odds API answered {r.status_code}")
    return r.json(), r.headers


# ------------------------------------------------------------------ the month's credits
# Every game left this month is worth the same: tonight gets its share by its number of games (a 15-game night 15 shares, a
# 3-game night 3), REPULL_SHARE of it is kept for the evening re-pull, and RESERVE credits are never planned for.
RESERVE = 10
REPULL_SHARE = 0.25          # HL_REPULL_SHARE overrides it
SEASON_AVG_GAMES = 7.5       # per calendar day, when there is no schedule file to count


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def games_later(date) -> int:
    """NBA games after this date and before the credits reset on the 1st."""
    d = pd.Timestamp(date).normalize()
    end = d + pd.offsets.MonthEnd(0)
    try:
        g = pd.to_datetime(pd.read_csv(DATA_DIR / "schedule.csv.gz", usecols=["GAME_DATE"])["GAME_DATE"]).dt.normalize()
        return int(((g > d) & (g <= end)).sum())
    except (OSError, ValueError, KeyError):
        return int(round(SEASON_AVG_GAMES * (end - d).days))


def _repull_share():
    return min(0.9, max(0.0, float(os.environ.get("HL_REPULL_SHARE") or REPULL_SHARE)))


def pick_markets(stats, k, date):
    """Tonight's k markets: the best k-1 every night, and a last slot that takes turns (by date, so a re-run asks for the
    same) through the next four, so a tight month still shows more than the same few stats. With only two markets it's
    points plus RA or REB: PrizePicks lines there were at 54%+ two to four times as often as points (Dec 23-31)."""
    if k < 2 or k >= len(stats):
        return stats[:k]
    turn = [s for s in stats[k - 1:] if not s.endswith(ALT_SUFFIX)][:2 if k == 2 else 4] or stats[k - 1:k]
    return stats[:k - 1] + [turn[pd.Timestamp(date).dayofyear % len(turn)]]


def affordable(stats, n_games, remaining, date, reserve=RESERVE, pulls_per_day=None, later=None):
    """The markets we can pull tonight and still last the month (stats are in priority order)."""
    if remaining is None or n_games == 0:
        return stats[:2]
    later = games_later(date) if later is None else later
    left = int(float(remaining))
    spend = left - reserve
    if spend < n_games:   # not even one market; on the month's last slate the reserve may still buy it
        return stats[:1] if not later and left >= n_games else []
    pulls = pulls_per_day or int(os.environ.get("HL_PULLS_PER_DAY", "1"))
    per_game = spend * (1 - _repull_share()) / (n_games + later) / max(1, pulls)
    k = min(int(per_game + 0.5), (spend - later) // n_games)   # to the nearest market, leaving every later game one
    return pick_markets(stats, max(1, min(len(stats), k)), date)


# ------------------------------------------------------------------ pulls
TIP_BUFFER = pd.Timedelta(minutes=5)


def live_events(events):
    """Games that can still be priced: not started, and not starting within five minutes."""
    return [e for e in events if pd.Timestamp(e["commence_time"]) > now_utc() + TIP_BUFFER]


def _odds_for(events, markets_of, books, key):
    """The paid calls: one per game. A game that errors is skipped, and if the credits run out half way, what was already
    paid for is kept. Returns (rows, credits left)."""
    rows, left = [], None
    for e, markets in ((e, markets_of(e)) for e in events):
        ask = lambda b: _get(f"{API}/events/{e}/odds", {"apiKey": key, "markets": ",".join(markets), "oddsFormat": "american",  # noqa: B023,E731
                                                        "bookmakers": ",".join(b[:10])})
        try:
            js, hdr = ask(books)
            if js is None and books != OLD_BOOKS:   # refused (free): the list we know works, for this game and the rest
                js, hdr = ask(OLD_BOOKS)
                if js is not None:
                    print("  The Odds API refused the book list - using the old one for this pull")
                    books = OLD_BOOKS
        except SystemExit as err:
            if not rows:
                raise
            print(f"  stopped early: {err}")
            break
        except requests.RequestException as err:
            print(f"  one game skipped: {err}")
            continue
        left = hdr.get("x-requests-remaining", left)
        try:
            rows += parse_event(js, books) if js else []
        except Exception as err:  # noqa: BLE001 - one odd answer must not lose the games already paid for
            print(f"  one game's answer couldn't be read: {type(err).__name__} {err}")
    df = pd.DataFrame(rows, columns=LINE_COLS)
    df["pulled_at"] = df["books_at"] = stamp_et()
    if len(df):
        got = {}
        for q in df.drop_duplicates(["player", "stat", "event_id"])["books_json"]:
            for x in json.loads(q):
                got[x[0]] = got.get(x[0], 0) + 1
        got = {"PRIZEPICKS": int(df["dfs"].sum()), **got}
        asked = [book_code(b) for b in books[:10]]
        print("Usable lines by book: " + ", ".join(f"{c} {got[c]}" for c in asked if got.get(c))
              + "".join(f" | nothing from {', '.join(x)}" for x in [[c for c in asked if not got.get(c)]] if x))
    return df, left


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
        offers it (over_book / under_book); `book` is the first book at that line, for display. Books that are only here
        for the fair price (FAIR_ONLY) set neither the line nor the price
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
                if ov is None or un is None or american_to_prob(ov) + american_to_prob(un) - 1 > MAX_VIG or not real_quote(ov, un):
                    continue
                off, mine = abs(market_over(ov, un) - 0.5), quotes.setdefault(k, {})
                if bk["key"] not in mine or off < mine[bk["key"]][0]:
                    mine[bk["key"]] = (off, (book_code(bk["key"]), pt, ov, un))
    out, ref = [], {}
    for k, by in quotes.items():
        q = [by[b][1] for b in sorted(by, key=lambda b: (rank.get(b, 99), b))]
        ours = [x for x in q if x[0] not in FAIR_ONLY]   # books you can bet at
        ln = main_line(ours or q)
        at = [x for x in ours or q if x[1] == ln]
        over, under = max(at, key=lambda x: payout(x[2])), max(at, key=lambda x: payout(x[3]))   # ties: first book
        js_ = json.dumps(q, separators=(",", ":"))
        ref[k] = dict(ref_line=ln, ref_over=at[0][2], ref_under=at[0][3], ref_book=title[at[0][0]], books_json=js_)
        if ours:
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
    only = [w.strip().lower() for w in os.environ.get("HL_GAMES", "").split(",") if w.strip()]   # by hand: just these teams' games
    if only:
        events = [e for e in events if any(w in f"{e.get('home_team')} {e.get('away_team')}".lower() for w in only)]
        if not events:
            raise SystemExit(f"No game on {date.date()} matches {', '.join(only)}.")
    live = live_events(events)
    if not live:
        raise SystemExit(f"Every game on {date.date()} has started - no lines left to pull.")
    stats = [s for s in stats if market_key(s)]
    remaining = hdr.get("x-requests-remaining")
    later = games_later(date)
    picked = affordable(stats, len(live), remaining, date, later=later)
    if os.environ.get("HL_SPLURGE") == "1" and remaining is not None:
        # one-off: spend credits past the nightly allowance (keeps 20 in reserve, except on the month's last slate:
        # what is left then is gone at midnight anyway)
        can = (int(float(remaining)) - (20 if later else 0)) // max(1, len(live))
        picked = stats[:max(0, min(len(stats), can))]
    if not picked:
        raise SystemExit(f"Credit budget: {remaining} credits left this month - not enough for one market on "
                         f"{len(live)} games. Skipping the pull (projections only).")
    if len(picked) < len(stats):
        print(f"Credit budget: {remaining} left for {len(live)} games tonight and {later} later this month -> pulling "
              f"{', '.join(picked)} (skipping {', '.join(s for s in stats if s not in picked)})")
    markets = [market_key(s) for s in picked]
    print(f"{len(live)} games tonight{f' ({len(events) - len(live)} already started)' if len(live) < len(events) else ''}; "
          f"fetching {','.join(markets)} (about {len(live) * len(markets)} credits) ...")
    df, left = _odds_for([e["id"] for e in live], lambda e: markets, books, key)
    print(f"Got {len(df)} player props. Credits left this month: {left}")
    return df


# ------------------------------------------------------------------ evening line-movement pull
def move_budget(remaining, date, n_games, later=None, reserve=RESERVE, share=None, cap=None):
    """Credits the evening re-pull may spend: REPULL_SHARE of what tonight's games were worth (their first pull is already
    paid, so what's left covers this slice plus every later game in full). On the month's last slate that is whatever is
    left over. HL_MOVE_MAX (default 30) is a hard cap."""
    if remaining is None or not n_games:
        return 0
    share = _repull_share() if share is None else share
    cap = int(os.environ.get("HL_MOVE_MAX", "30")) if cap is None else cap
    later = games_later(date) if later is None else later
    spend = max(0, int(float(remaining)) - reserve)
    if not share or not spend or (later and spend <= later):     # every later game's one market comes first
        return 0
    n = int(spend * share * n_games / (later + share * n_games) + 0.5)
    return min(cap, max(n, 1 if spend > later else 0))   # a small night still gets one, unless a later game needs it


def move_plan(wanted, budget):
    """wanted: {(event_id, market_key): importance}, importance = any tuple, bigger first (main.repull_wants). Takes them in
    that order until the budget (1 credit per market per game) runs out. Returns {event_id: [market_key, ...]}."""
    plan = {}
    for eid, mk in sorted(wanted, key=lambda k: ([-x for x in wanted[k]], str(k)))[:max(0, budget)]:
        plan.setdefault(eid, []).append(mk)
    return plan


def fetch_moves(plan, books=DEFAULT_BOOKS, key=None):
    """Re-pull only the planned (game, market) pairs. Cost = number of pairs."""
    return _odds_for(list(plan), lambda e: plan[e], books, key or api_key())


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
