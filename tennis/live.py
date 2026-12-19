"""Today's tennis schedule and recent results from ESPN's public scoreboard.

    upcoming_matches("2027-01-20")  -> DataFrame of scheduled singles matches
    recent_results(days=7)          -> DataFrame of completed matches in SPEC table shape

Endpoints (public, no key):
    https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard[?dates=YYYYMMDD]
    https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard[?dates=YYYYMMDD]

UNCERTAINTY: this module was written offline against a hand-made fixture
(tests/fixtures/espn_scoreboard.json) that mirrors the scoreboard shape as we understand
it:  events[] (one per tournament) -> groupings[] (grouping.slug "mens-singles",
"womens-doubles", ...) -> competitions[] -> competitors[] with athlete.displayName,
winner (bool), linescores[{value, tiebreak?}], plus status.type.{state,completed,
description,detail} and round.displayName.  Every lookup is defensive (.get chains,
several fallback paths, events with competitions directly under them, doubles skipped).
Things that may differ on the first real call and only degrade output, never crash:
  * field names for round / court / start time (we try several),
  * how retirements/walkovers are flagged (we scan status text and notes),
  * whether ?dates= returns one day or the whole tournament window (we filter by date),
  * whether the ATP feed also carries women's Slam draws (we classify by grouping name
    and de-duplicate across both feeds).
Surface is not in the feed: we look it up from the tournament name (small built-in table,
then the most recent surface for that event in the historical table if you pass one).
"""
from __future__ import annotations

import datetime as dt
import re
import time

import numpy as np
import pandas as pd

from .names import normalize_name, squash

ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard"
UPCOMING_COLUMNS = ["date", "tour", "tourney", "surface", "round", "p_a", "p_b", "best_of",
                    "start_time"]

# Built-in surfaces for events whose names are stable.  Anything else falls back to the
# history table (most recent surface recorded for that tourney name) or NaN.
KNOWN_SURFACES = {
    "australian open": "Hard", "roland garros": "Clay", "french open": "Clay",
    "wimbledon": "Grass", "us open": "Hard", "indian wells": "Hard", "bnp paribas open": "Hard",
    "miami": "Hard", "monte carlo": "Clay", "monte-carlo": "Clay", "madrid": "Clay",
    "mutua madrid": "Clay", "rome": "Clay", "internazionali": "Clay", "italian open": "Clay",
    "canada": "Hard", "canadian open": "Hard", "national bank open": "Hard",
    "cincinnati": "Hard", "western & southern": "Hard", "shanghai": "Hard", "paris": "Hard",
    "rolex paris masters": "Hard", "atp finals": "Hard", "nitto atp finals": "Hard",
    "wta finals": "Hard", "queen's": "Grass", "queens": "Grass", "halle": "Grass",
    "eastbourne": "Grass", "s-hertogenbosch": "Grass", "stuttgart": "Clay", "barcelona": "Clay",
    "hamburg": "Clay", "doha": "Hard", "dubai": "Hard", "beijing": "Hard", "china open": "Hard",
    "wuhan": "Hard", "tokyo": "Hard", "brisbane": "Hard", "adelaide": "Hard", "auckland": "Hard",
    "united cup": "Hard", "acapulco": "Hard", "rotterdam": "Hard", "vienna": "Hard",
    "basel": "Hard", "washington": "Hard", "charleston": "Clay", "rio": "Clay",
    "buenos aires": "Clay", "gstaad": "Clay", "umag": "Clay", "kitzbuhel": "Clay",
    "bastad": "Clay", "newport": "Grass", "mallorca": "Grass", "berlin": "Grass",
    "bad homburg": "Grass", "nottingham": "Grass", "birmingham": "Grass",
}
SLAMS = ("australian open", "roland garros", "french open", "wimbledon", "us open")


# ---------------------------------------------------------------------- helpers
def _g(d, *path, default=None):
    """Nested get that tolerates lists/None: _g(x, 'status', 'type', 'state')."""
    cur = d
    for p in path:
        if isinstance(cur, dict):
            cur = cur.get(p)
        elif isinstance(cur, list) and isinstance(p, int) and -len(cur) <= p < len(cur):
            cur = cur[p]
        else:
            return default
        if cur is None:
            return default
    return cur


def _as_date(x) -> dt.date:
    if x is None:
        return dt.date.today()
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    s = str(x).strip()
    if re.fullmatch(r"\d{8}", s):
        return dt.datetime.strptime(s, "%Y%m%d").date()
    return dt.date.fromisoformat(s[:10])


def surface_for(tourney, history: pd.DataFrame | None = None):
    t = str(tourney or "").lower()
    for k, v in KNOWN_SURFACES.items():
        if k in t:
            return v
    if history is not None and not history.empty and "tourney" in history:
        h = history[history["tourney"].astype(str).str.lower() == t]
        if len(h) and "surface" in h:
            s = h.sort_values("date")["surface"].dropna()
            if len(s):
                return s.iloc[-1]
    return np.nan


def _is_slam(tourney) -> bool:
    t = str(tourney or "").lower()
    return any(k in t for k in SLAMS)


def _grouping_label(grp) -> str:
    """Text that says men's/women's, singles/doubles for a grouping or competition."""
    bits = [_g(grp, "grouping", "slug"), _g(grp, "grouping", "displayName"),
            _g(grp, "slug"), _g(grp, "displayName"), _g(grp, "name"),
            _g(grp, "type", "slug"), _g(grp, "type", "text"), _g(grp, "type", "abbreviation")]
    return " ".join(str(b) for b in bits if b).lower()


def _tour_from_label(label: str, default: str) -> str:
    if "women" in label or "ladies" in label or "wta" in label:
        return "wta"
    if "men" in label or "atp" in label or "gentlemen" in label:
        return "atp"
    return default


def _is_doubles(label: str, comp) -> bool:
    if "double" in label or "mixed" in label:
        return True
    cs = comp.get("competitors") or []
    # doubles competitors carry a roster/team of two athletes instead of one athlete
    return any(("athlete" not in c and ("roster" in c or "team" in c)) for c in cs)


# Draw placeholders ESPN may put in a slot before it is decided ("TBD", "Qualifier",
# "Q3", "Lucky Loser", "Winner of ...").  Matched on the squashed name (letters only).
_PLACEHOLDER_RE = re.compile(r"^(tbd|tba|bye|q|qualifier|qualifiers|luckyloser|ll|alternate|"
                             r"winnerof.*|loserof.*|winner|tobedetermined|tobeannounced|unknown)$")


def is_placeholder(name) -> bool:
    return not name or bool(_PLACEHOLDER_RE.match(squash(name)))


def _player_name(c) -> str | None:
    n = (_g(c, "athlete", "displayName") or _g(c, "athlete", "fullName")
         or _g(c, "athlete", "shortName") or _g(c, "displayName") or _g(c, "name"))
    if not isinstance(n, str) or is_placeholder(n):
        return None
    return normalize_name(n)


_ROUND_FIXED = [(r"qualif\w*\D*(\d)", "Q{0}"), (r"round of (\d+)", "R{0}"),
                (r"quarter", "QF"), (r"semi", "SF"), (r"round robin|group", "RR"),
                (r"\bfinal", "F")]


def _std_round(text, slam: bool):
    """ESPN round text -> SPEC style (R128..F, Q1..). 'Round 1' only maps to a draw size
    for Slams (128-draw); elsewhere we keep 'R1'..'R4' because draw size is unknown."""
    if not text:
        return np.nan
    t = str(text).lower()
    for pat, fmt in _ROUND_FIXED:
        m = re.search(pat, t)
        if m:
            return fmt.format(*m.groups())
    m = re.search(r"(\d)(?:st|nd|rd|th)? round|round (\d)", t)
    if m:
        n = int(m.group(1) or m.group(2))
        return f"R{2 ** (8 - n)}" if slam and 1 <= n <= 4 else f"R{n}"
    return str(text)


# ---------------------------------------------------------------- shape logging
# live.py was written against a guessed fixture.  Anything that does not look like the
# guess is printed ONCE per kind (with a short sample of keys) so the first real run's
# log shows what ESPN actually returns.  Parsing then carries on with what it can use.
_NOTED: set = set()


def _keys(obj, k=18):
    if isinstance(obj, dict):
        return sorted(map(str, obj.keys()))[:k]
    if isinstance(obj, list):
        return f"list[{len(obj)}]"
    return type(obj).__name__


def note_shape(kind, obj=None, extra=""):
    if kind in _NOTED:
        return
    _NOTED.add(kind)
    msg = f"  ? ESPN shape [{kind}]"
    if extra:
        msg += f" {extra}"
    if obj is not None:
        msg += f" keys={_keys(obj)}"
    print(msg[:400])


def describe_payload(payload) -> str:
    """One line describing the nesting of a scoreboard payload (first item at each level)."""
    try:
        ev = (payload.get("events") or [None])[0]
        grp = ((ev or {}).get("groupings") or [None])[0]
        comp = ((grp or {}).get("competitions") or (ev or {}).get("competitions") or [None])[0]
        cpt = ((comp or {}).get("competitors") or [None])[0]
        return (f"top={_keys(payload)} | event={_keys(ev)} | grouping={_keys(grp)} "
                f"| grouping.grouping={_keys((grp or {}).get('grouping'))} | competition={_keys(comp)} "
                f"| status.type={_keys(_g(comp, 'status', 'type'))} | competitor={_keys(cpt)} "
                f"| athlete={_keys((cpt or {}).get('athlete'))} "
                f"| linescore={_keys(((cpt or {}).get('linescores') or [None])[0])}")[:1500]
    except Exception as e:  # never let a diagnostic crash the run
        return f"(could not describe payload: {type(e).__name__})"


def _iter_competitions(payload, default_tour):
    """Yield (event, grouping_label, tour, competition) for every competition we can find."""
    if not isinstance(payload, dict):
        note_shape("payload-not-dict", payload)
        return
    events = payload.get("events")
    if events is None:
        note_shape("payload-without-events", payload)
    for ev in events or []:
        if not isinstance(ev, dict):
            note_shape("event-not-dict", ev)
            continue
        groupings = ev.get("groupings")
        comps = ev.get("competitions")
        if not groupings and not comps:
            note_shape("event-without-groupings-or-competitions", ev)
        for grp in groupings or []:
            if not isinstance(grp, dict):
                continue
            label = _grouping_label(grp)
            gc = grp.get("competitions")
            if gc is None:
                note_shape("grouping-without-competitions", grp)
            for comp in gc or []:
                if isinstance(comp, dict):
                    lab = label + " " + _grouping_label(comp)
                    yield ev, lab, _tour_from_label(lab, default_tour), comp
        for comp in comps or []:
            if isinstance(comp, dict):
                lab = _grouping_label(comp)
                yield ev, lab, _tour_from_label(lab, default_tour), comp


def _status(comp, ev):
    st = _g(comp, "status", "type") or _g(ev, "status", "type") or {}
    state = str(st.get("state") or "").lower()
    completed = bool(st.get("completed")) or state == "post"
    text = " ".join(str(st.get(k) or "") for k in ("name", "description", "detail", "shortDetail"))
    notes = " ".join(str(n.get("text") or n.get("headline") or "") for n in (comp.get("notes") or [])
                     if isinstance(n, dict))
    return state, completed, (text + " " + notes).lower()


def _start_time(comp, ev):
    return comp.get("startDate") or comp.get("date") or ev.get("date")


def _comp_date(comp, ev) -> dt.date | None:
    s = _start_time(comp, ev)
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return None


def _best_of(tour, tourney, nsets=0):
    if nsets > 3:
        return 5
    return 5 if (tour == "atp" and _is_slam(tourney)) else 3


# ---------------------------------------------------------------------- parsers
def parse_upcoming(payload, default_tour, day=None, history=None, include_live=False) -> pd.DataFrame:
    """Scoreboard JSON -> scheduled singles matches (state 'pre'; 'in' too if include_live)."""
    rows = []
    day = _as_date(day) if day is not None else None
    for ev, label, tour, comp in _iter_competitions(payload, default_tour):
        if _is_doubles(label, comp):
            continue
        state, completed, _ = _status(comp, ev)
        if completed or (state not in ("pre", "") and not (include_live and state == "in")):
            continue
        cd = _comp_date(comp, ev)
        if day is not None and cd is not None and cd != day:
            continue
        cs = sorted(comp.get("competitors") or [], key=lambda c: c.get("order", 99))
        names = [_player_name(c) for c in cs]
        if len(names) != 2 or not all(names):
            continue               # TBD / qualifier slots
        tourney = ev.get("name") or ev.get("shortName") or _g(comp, "tournament", "displayName")
        slam = _is_slam(tourney)
        rows.append({
            "date": (cd or day or dt.date.today()).isoformat(),
            "tour": tour, "tourney": normalize_name(tourney) if tourney else np.nan,
            "surface": surface_for(tourney, history),
            "round": _std_round(_g(comp, "round", "displayName") or _g(comp, "round", "name")
                                or _g(comp, "type", "round"), slam),
            "p_a": names[0], "p_b": names[1],
            "best_of": _best_of(tour, tourney), "start_time": _start_time(comp, ev),
        })
    return pd.DataFrame(rows, columns=UPCOMING_COLUMNS)


def _linescore_sets(c):
    out = []
    for ls in c.get("linescores") or []:
        v = ls.get("value", ls.get("displayValue")) if isinstance(ls, dict) else ls
        try:
            g = int(float(v))
        except (TypeError, ValueError):
            continue
        tb = None
        if isinstance(ls, dict):
            tb = ls.get("tiebreak", ls.get("tieBreak", ls.get("tiebreakPoints")))
        out.append((g, tb))
    return out


# competitor statistics, if ESPN ever ships them on the scoreboard
_STAT_KEYS = {"aces": ("aces", "ace"), "dfs": ("doublefaults", "doublefault", "dfs", "df"),
              "bp_won": ("breakpointsconverted", "breakpointswon", "breakpointconverted", "breaksofserve")}


def _competitor_stats(c) -> dict:
    out = {}
    st = c.get("statistics") or c.get("stats")
    if not isinstance(st, list):
        return out
    for item in st:
        if not isinstance(item, dict):
            continue
        key = squash(item.get("name") or item.get("abbreviation") or item.get("label") or "")
        for k, names in _STAT_KEYS.items():
            if key in names and k not in out:
                v = item.get("value", item.get("displayValue"))
                try:
                    out[k] = int(float(str(v).split("/")[0]))
                except (TypeError, ValueError):
                    pass
    return out


def match_records(payload, default_tour) -> list[dict]:
    """Every competition in a scoreboard payload as a flat dict, competitors kept in
    ESPN order (by `order`).  Nothing is filtered here except non-dict junk:
    doubles/placeholders/state are flagged so callers decide.  Never raises."""
    recs = []
    for ev, label, tour, comp in _iter_competitions(payload, default_tour):
        try:
            cs_raw = [c for c in (comp.get("competitors") or []) if isinstance(c, dict)]
            if len(cs_raw) != 2:
                note_shape("competition-without-2-competitors", comp, f"n={len(cs_raw)}")
                continue
            cs = sorted(cs_raw, key=lambda c: (c.get("order") if isinstance(c.get("order"), (int, float)) else 99))
            doubles = _is_doubles(label, comp)
            if not doubles and not all("athlete" in c for c in cs):
                note_shape("singles-competitor-without-athlete", cs[0])
            state, completed, text = _status(comp, ev)
            if not state and not completed:
                note_shape("competition-without-status", comp)
            tourney = ev.get("name") or ev.get("shortName") or _g(comp, "tournament", "displayName")
            slam = _is_slam(tourney)
            cd = _comp_date(comp, ev)
            players = []
            for c in cs:
                raw = (_g(c, "athlete", "displayName") or _g(c, "athlete", "fullName")
                       or _g(c, "displayName") or _g(c, "name") or _g(c, "roster", "displayName"))
                w = c.get("winner")
                players.append(dict(name=_player_name(c), raw=raw if isinstance(raw, str) else None,
                                    winner=w if isinstance(w, bool) else None,
                                    sets=_linescore_sets(c), stats=_competitor_stats(c),
                                    espn_id=str(_g(c, "athlete", "id") or c.get("id") or "") or None))
            cid = comp.get("id")
            recs.append(dict(
                espn_id=str(cid) if cid is not None else None,
                event_id=str(ev.get("id")) if ev.get("id") is not None else None,
                tour=tour, tourney=normalize_name(tourney) if tourney else None, slam=slam,
                label=label, doubles=doubles, state=state, completed=completed, text=text,
                start=_start_time(comp, ev), date=cd.isoformat() if cd else None,
                round=_std_round(_g(comp, "round", "displayName") or _g(comp, "round", "name")
                                 or _g(comp, "type", "round"), slam),
                players=players))
        except Exception as e:  # one odd competition never sinks the payload
            note_shape(f"competition-parse-error-{type(e).__name__}", comp, str(e)[:80])
    return recs


def parse_results(payload, default_tour, history=None, index=None) -> pd.DataFrame:
    """Scoreboard JSON -> completed singles matches in the SPEC table shape (src='espn').
    `index` maps per tour to a names.PlayerIndex so ids match the historical table."""
    from .fetch_data import SPEC_COLUMNS, finalize, parse_score

    rows = []
    for ev, label, tour, comp in _iter_competitions(payload, default_tour):
        if _is_doubles(label, comp):
            continue
        state, completed, text = _status(comp, ev)
        if not completed:
            continue
        cs = comp.get("competitors") or []
        if len(cs) != 2:
            continue
        win = [c for c in cs if c.get("winner") is True]
        if len(win) != 1:
            continue
        w = win[0]
        l = cs[1] if cs[0] is w else cs[0]
        wn, ln = _player_name(w), _player_name(l)
        if not wn or not ln:
            continue
        ws, lsets = _linescore_sets(w), _linescore_sets(l)
        parts = []
        for (a, ta), (b, tb) in zip(ws, lsets):
            s = f"{a}-{b}"
            loser_tb = tb if a > b else ta
            if loser_tb is not None and sorted((a, b)) in ([6, 7], [4, 5]):
                try:
                    s += f"({int(float(loser_tb))})"
                except (TypeError, ValueError):
                    pass
            parts.append(s)
        walk = "walkover" in text or "w/o" in text
        ret = any(k in text for k in ("retire", "ret.", "default", "abandon", "disqual"))
        score = "W/O" if walk else (" ".join(parts) + (" RET" if ret else "")).strip()
        tourney = ev.get("name") or ev.get("shortName")
        slam = _is_slam(tourney)
        cd = _comp_date(comp, ev)
        p = parse_score(score)
        ids = {}
        for side, nm in (("w", wn), ("l", ln)):
            r = index.get(tour).resolve_full(nm, cd.isoformat() if cd else None) if index and index.get(tour) else None
            ids[side] = r if r else (nm, nm)
        rows.append({
            "date": cd.isoformat() if cd else np.nan, "tour": tour,
            "tourney": normalize_name(tourney) if tourney else np.nan,
            "level": "G" if slam else np.nan, "surface": surface_for(tourney, history),
            "indoor": np.nan, "best_of": _best_of(tour, tourney, len(parts)),
            "round": _std_round(_g(comp, "round", "displayName") or _g(comp, "round", "name"), slam),
            "w_name": ids["w"][1], "l_name": ids["l"][1], "w_id": ids["w"][0], "l_id": ids["l"][0],
            "score": score, "retired": p["retired"], "walkover": p["walkover"],
            "w_games": p["w_games"], "l_games": p["l_games"], "w_sets": p["w_sets"],
            "l_sets": p["l_sets"], "w_tb_won": p["w_tb_won"], "l_tb_won": p["l_tb_won"],
            "odds_src": np.nan, "src": "espn",
        })
    if not rows:
        return pd.DataFrame(columns=SPEC_COLUMNS)
    df = pd.DataFrame(rows).reindex(columns=SPEC_COLUMNS)
    return finalize(df)


# ---------------------------------------------------------------------- network
def fetch_scoreboard(tour: str, day=None, timeout=30, retries=3, session=None):
    """GET one scoreboard (dict) or None.  Never raises."""
    import requests
    url = ESPN_URL.format(tour=tour)
    params = {"dates": _as_date(day).strftime("%Y%m%d")} if day is not None else None
    sess = session or requests
    for attempt in range(1, retries + 1):
        try:
            r = sess.get(url, params=params, timeout=timeout,
                         headers={"User-Agent": "hooplens-tennis/1.0"})
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                print(f"  - ESPN {tour} {params}: {r.status_code}")
                return None
        except Exception as e:
            print(f"  ! ESPN {tour} attempt {attempt}: {type(e).__name__}: {e}"[:200])
        if attempt < retries:
            time.sleep(2 ** attempt)
    return None


def _dedupe(df, cols):
    if df.empty:
        return df
    a = df[cols[0]].map(squash)
    b = df[cols[1]].map(squash)
    key = df["date"].astype(str) + "|" + np.where(a < b, a + "|" + b, b + "|" + a)
    return df.loc[~key.duplicated()].reset_index(drop=True)


def upcoming_matches(date=None, history=None, include_live=False, fetch=fetch_scoreboard) -> pd.DataFrame:
    """Scheduled ATP + WTA singles for `date` (default today):
    [date, tour, tourney, surface, round, p_a, p_b, best_of, start_time]."""
    day = _as_date(date)
    parts = []
    for tour in ("atp", "wta"):
        payload = fetch(tour, day)
        if payload:
            parts.append(parse_upcoming(payload, tour, day, history, include_live))
    if not parts:
        return pd.DataFrame(columns=UPCOMING_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    return _dedupe(df, ["p_a", "p_b"]).sort_values(["start_time", "tour"], na_position="last").reset_index(drop=True)


def recent_results(days=7, history=None, index=None, today=None, fetch=fetch_scoreboard) -> pd.DataFrame:
    """Completed singles from the last `days` days (one scoreboard call per tour per day),
    in the SPEC table shape, to bridge the gap after the last historical file."""
    from .fetch_data import SPEC_COLUMNS
    end = _as_date(today)
    parts = []
    for k in range(days, -1, -1):
        day = end - dt.timedelta(days=k)
        for tour in ("atp", "wta"):
            payload = fetch(tour, day)
            if payload:
                parts.append(parse_results(payload, tour, history, index))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=SPEC_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    lo = (end - dt.timedelta(days=days)).isoformat()
    df = df[(df["date"] >= lo) & (df["date"] <= end.isoformat())]
    return _dedupe(df, ["w_name", "l_name"])
