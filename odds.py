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
DEFAULT_MARKETS = ["PRA", "PTS", "REB", "AST", "PA", "RA", "PR", "FG3M"]  # priority order: strongest first
DFS_BOOKS = {"prizepicks", "underdog", "pick6", "parlayplay", "dabble_us_dfs", "betr_us_dfs"}
DEFAULT_BOOKS = ["prizepicks", "draftkings", "fanduel", "betmgm", "williamhill_us",
                 "espnbet", "fanatics", "hardrockbet", "betrivers", "bovada"]  # 10 = same credit cost as 1 book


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
    if r.status_code == 401:
        raise SystemExit("The Odds API rejected the key (401). Check odds_key.txt.")
    if r.status_code == 422:
        return None, r.headers
    r.raise_for_status()
    return r.json(), r.headers


def affordable(stats, n_games, remaining, date, reserve=10, pulls_per_day=None):
    """How many markets we can pull tonight and still last the month (stats are in priority order)."""
    if remaining is None or n_games == 0:
        return stats[:2]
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


def parse_event(js: dict, books: list[str]) -> list[dict]:
    """Per player+stat: the best sportsbook line (first book in `books` order; if a book lists several
    lines, the one priced closest to even) and, separately, the PrizePicks/pick'em line. The pick'em row
    carries the sportsbook line + odds as ref_* so we can tell when the pick'em line is off-market."""
    rank = {b: i for i, b in enumerate(books)}
    cand, dcand = {}, {}
    for bk in js.get("bookmakers", []):
        for m in bk.get("markets", []):
            stat = MARKETS.get(m["key"])
            if not stat:
                continue
            pairs = {}
            for o in m.get("outcomes", []):
                who, side = o.get("description"), str(o.get("name", "")).lower()
                if who is None or o.get("point") is None or side not in ("over", "under"):
                    continue
                pairs.setdefault((who, o["point"]), {})[side] = o.get("price")
            dfs = bk["key"] in DFS_BOOKS
            for (who, pt), pr in pairs.items():
                k = (who, stat)
                if dfs:  # pick'em: no per-pick odds; a both-ways line is the standard one (not goblin/demon)
                    score = (rank.get(bk["key"], 99), 0 if ("over" in pr and "under" in pr) else 1)
                    if k not in dcand or score < dcand[k][0]:
                        dcand[k] = (score, dict(player=who, stat=stat, line=float(pt), over_odds=None, under_odds=None,
                                                book=bk.get("title", bk["key"]), dfs=True))
                    continue
                if "over" not in pr or "under" not in pr:
                    continue
                score = (rank.get(bk["key"], 99), abs(abs(pr["over"]) - 110) + abs(abs(pr["under"]) - 110))
                if k not in cand or score < cand[k][0]:
                    cand[k] = (score, dict(player=who, stat=stat, line=float(pt), over_odds=pr["over"],
                                           under_odds=pr["under"], book=bk.get("title", bk["key"]), dfs=False))
    out = [v[1] for v in cand.values()]
    for k, (_, d) in dcand.items():
        ref = cand.get(k, (None, None))[1]
        d.update(ref_line=ref["line"] if ref else None, ref_over=ref["over_odds"] if ref else None,
                 ref_under=ref["under_odds"] if ref else None, ref_book=ref["book"] if ref else None)
        out.append(d)
    return out


def fetch_props(date: pd.Timestamp, stats=DEFAULT_MARKETS, books=DEFAULT_BOOKS) -> pd.DataFrame:
    key = api_key()
    events, hdr = _events_with_headers(key)
    events = [e for e in events if pd.Timestamp(e["commence_time"]).tz_convert("America/New_York").date() == date.date()]
    if not events:
        raise SystemExit(f"No NBA games found on {date.date()} at The Odds API.")
    stats = [s for s in stats if s in SHORT]
    remaining = hdr.get("x-requests-remaining")
    picked = affordable(stats, len(events), remaining, date)
    if len(picked) < len(stats):
        print(f"Credit budget: {remaining} left this month -> pulling {', '.join(picked)} tonight "
              f"(skipping {', '.join(stats[len(picked):])} to last the month)")
    stats = picked
    markets = ",".join(SHORT[s] for s in stats)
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
    df = pd.DataFrame(rows, columns=["player", "stat", "line", "over_odds", "under_odds", "book", "dfs",
                                     "ref_line", "ref_over", "ref_under", "ref_book"])
    print(f"Got {len(df)} player props. Credits left this month: {left}")
    return df
