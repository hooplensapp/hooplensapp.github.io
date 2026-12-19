"""Daily tennis board for the Hoop Lens app ("Check a line").

    python -m tennis.board --history data/tennis/matches.csv.gz --out output/tennis_board.json \
        [--days 2] [--n 10000] [--fixture-dir DIR] [--cache-dir DIR] [--today YYYY-MM-DD]

Steps
  1. Load the historical table (Sackmann mirror, ends ~mid-2026).
  2. Fill the gap since its last date with ESPN scoreboard results (one call per tour per
     day, capped at --gap-cap days).  Day payloads are cached gzipped in --cache-dir
     (`atp-YYYYMMDD.json.gz`); a day is only cached once it is >= 2 days old, so later
     runs only fetch the last couple of days plus the upcoming ones.
  3. Fit ratings with asof = today (UTC) and simulate every upcoming ATP/WTA tour-level
     singles match (today .. today+days) n times.
  4. Write output/tennis_board.json in the format of BOARD.md: compact distributions
     `[lo, counts]` (fantasy in half-point units) + recent `results` for grading picks.

Id scheme (shared by `matches` and `results`):  "{tour}-{YYYYMMDD}-{slug(a)}-{slug(b)}"
where the date is the scheduled UTC date of the ESPN competition and a/b are the two
players ordered alphabetically by slug, so the id does not depend on ESPN's competitor
order.  `espn_id` (ESPN competition id) is added to both for a second way to match.

Never crashes without writing output: on any failure a valid board with empty arrays
(whatever could be built) and an "error" field is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import live
from .names import PlayerIndex, ascii_fold

FANTASY_FORMULA = ("10 + games won - games lost + 3*sets won - 3*sets lost "
                   "+ 0.5*aces - 0.5*double faults")
TOURS = ("atp", "wta")
SIDE_KEYS = ("games_won", "aces", "dfs", "bp_won", "sets_won", "tb_won")
THIN_CONF = 0.5
_LOWER_TIER_RE = re.compile(r"challenger|\bch\b|\bitf\b|\b125\b|\bwta 125\b|\b[mw]\d{2,3}\b|\butr\b")


# ============================================================ small helpers
def slug(name) -> str:
    return re.sub(r"[^a-z0-9]+", "-", ascii_fold(name).lower()).strip("-")


def match_id(tour, date, name_a, name_b):
    """(id, swapped): swapped=True when name_b sorts first and becomes side a."""
    sa, sb = slug(name_a), slug(name_b)
    swapped = sb < sa
    if swapped:
        sa, sb = sb, sa
    return f"{tour}-{str(date).replace('-', '')}-{sa}-{sb}", swapped


def compact(arr, half=False):
    """Sample array -> [lo, counts]: P(value = lo + i) = counts[i] / n.
    half=True encodes value*2 (fantasy half-point units)."""
    a = np.asarray(arr, dtype=float)
    v = np.rint(a * 2 if half else a).astype(np.int64)
    if v.size == 0:
        return [0, []]
    lo = int(v.min())
    return [lo, np.bincount(v - lo).astype(int).tolist()]


def decode(dist, half=False):
    """[lo, counts] -> (values, probabilities)  (for tests / the app's math)."""
    lo, counts = dist
    c = np.asarray(counts, float)
    vals = lo + np.arange(len(c))
    return (vals / 2.0 if half else vals.astype(float)), c / c.sum()


def iso_start(s):
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if t.tzinfo is not None:
            t = t.astimezone(dt.timezone.utc)
        return t.strftime("%Y-%m-%dT%H:%MZ")
    except (TypeError, ValueError):
        return None


def is_lower_tier(tourney) -> bool:
    return bool(_LOWER_TIER_RE.search(str(tourney or "").lower()))


def _r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


# ============================================================ ESPN fetch + cache
class EspnSource:
    """One scoreboard payload per (tour, day): memo -> fixture dir | cache -> network.

    Days at least `stable_days` old are cached (gzipped JSON); completed days do not
    change.  Network calls run in a small thread pool with timeouts, skip on failure and
    stop being made once `budget_s` seconds have passed."""

    def __init__(self, today, cache_dir=None, fixture_dir=None, timeout=15, retries=2,
                 workers=8, budget_s=420, stable_days=2, fetch=None):
        self.today = today
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.fixture_dir = Path(fixture_dir) if fixture_dir else None
        self.timeout, self.retries, self.workers = timeout, retries, workers
        self.deadline = time.time() + budget_s
        self.stable_days = stable_days
        self._fetch = fetch
        self.memo: dict = {}
        self.calls = self.cache_hits = self.failures = self.skipped = self.cached_new = 0
        self._lock = threading.Lock()
        self._described = False

    # -- paths
    def _cache_path(self, tour, day):
        return self.cache_dir / f"{tour}-{day:%Y%m%d}.json.gz"

    def _cacheable(self, day):
        return self.cache_dir is not None and self.fixture_dir is None and \
            day <= self.today - dt.timedelta(days=self.stable_days)

    def _from_fixture(self, tour, day):
        for name in (f"{tour}-{day:%Y%m%d}.json", f"{tour}.json"):
            p = self.fixture_dir / name
            if p.exists():
                try:
                    return json.loads(p.read_text())
                except Exception as e:
                    print(f"  ! fixture {p}: {e}")
        return None

    def _from_cache(self, tour, day):
        if self.cache_dir is None:
            return None
        p = self._cache_path(tour, day)
        if not p.exists():
            return None
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"  ! bad cache file {p.name}: {e}; refetching")
            return None

    def _network(self, tour, day):
        if time.time() > self.deadline:
            with self._lock:
                self.skipped += 1
            return None
        with self._lock:
            self.calls += 1
        if self._fetch is not None:
            payload = self._fetch(tour, day)
        else:
            payload = live.fetch_scoreboard(tour, day, timeout=self.timeout, retries=self.retries)
        if payload is None:
            with self._lock:
                self.failures += 1
            return None
        if not isinstance(payload, dict) or "events" not in payload:
            live.note_shape("scoreboard-without-events", payload, f"({tour} {day})")
        elif self._cacheable(day):
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = self._cache_path(tour, day).with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as f:
                    json.dump(payload, f, separators=(",", ":"))
                os.replace(tmp, self._cache_path(tour, day))
                with self._lock:
                    self.cached_new += 1
            except Exception as e:
                print(f"  ! could not cache {tour} {day}: {e}")
        return payload

    def _load_one(self, key):
        tour, day = key
        if self.fixture_dir is not None:
            return self._from_fixture(tour, day)
        p = self._from_cache(tour, day) if self._cacheable(day) else None
        if p is not None:
            with self._lock:
                self.cache_hits += 1
            return p
        return self._network(tour, day)

    def prefetch(self, keys):
        todo = [k for k in dict.fromkeys(keys) if k not in self.memo]
        if not todo:
            return
        if self.fixture_dir is not None or len(todo) == 1 or self.workers <= 1:
            for k in todo:
                self.memo[k] = self._load_one(k)
        else:
            with ThreadPoolExecutor(self.workers) as ex:
                for k, p in zip(todo, ex.map(self._load_one, todo)):
                    self.memo[k] = p
        if not self._described:
            for k in todo:
                p = self.memo.get(k)
                if isinstance(p, dict) and p.get("events"):
                    print(f"  ESPN payload shape ({k[0]} {k[1]}): {live.describe_payload(p)}")
                    self._described = True
                    break
            else:
                p = next((self.memo[k] for k in todo if self.memo.get(k) is not None), None)
                if p is not None:
                    print(f"  ESPN payloads had no events; first one: {live.describe_payload(p)}")

    def get(self, tour, day):
        if (tour, day) not in self.memo:
            self.prefetch([(tour, day)])
        return self.memo.get((tour, day))

    def prune(self, keep_from):
        """Delete cache files older than keep_from (outside the gap cap)."""
        if self.cache_dir is None or not self.cache_dir.exists() or self.fixture_dir is not None:
            return 0
        n = 0
        for p in self.cache_dir.glob("*-*.json.gz"):
            m = re.search(r"-(\d{8})\.json\.gz$", p.name)
            if m and dt.datetime.strptime(m.group(1), "%Y%m%d").date() < keep_from:
                p.unlink()
                n += 1
        return n


# ============================================================ records -> rows
def _rank(rec):
    return (2 if rec["completed"] else 1 if rec["state"] == "in" else 0,
            sum(len(p["sets"]) for p in rec["players"]))


def collect_records(payloads):
    """payloads: iterable of (tour, payload).  Singles with two real players, keyed by id,
    keeping the most advanced copy (completed > live > scheduled).  Returns (dict, stats)."""
    best = {}
    stats = dict(competitions=0, doubles=0, placeholder=0, no_date=0, singles=0)
    for tour, payload in payloads:
        if not payload:
            continue
        for rec in live.match_records(payload, tour):
            stats["competitions"] += 1
            if rec["doubles"]:
                stats["doubles"] += 1
                continue
            a, b = rec["players"]
            if not a["name"] or not b["name"]:
                stats["placeholder"] += 1
                continue
            if not rec["date"]:
                stats["no_date"] += 1
                continue
            mid, swapped = match_id(rec["tour"], rec["date"], a["name"], b["name"])
            rec = dict(rec, id=mid, swapped=swapped)
            if mid not in best or _rank(rec) > _rank(best[mid]):
                best[mid] = rec
    stats["singles"] = len(best)
    return best, stats


def _winner_side(rec):
    """0/1 index (ESPN order) of the winner, or None."""
    w = [i for i, p in enumerate(rec["players"]) if p["winner"] is True]
    if len(w) == 1:
        return w[0]
    sa = sum(1 for (x, _), (y, _) in zip(rec["players"][0]["sets"], rec["players"][1]["sets"]) if x > y and x >= 6)
    sb = sum(1 for (x, _), (y, _) in zip(rec["players"][0]["sets"], rec["players"][1]["sets"]) if y > x and y >= 6)
    if sa != sb and max(sa, sb) >= 2:
        return 0 if sa > sb else 1
    return None


def _flags(rec):
    t = rec["text"]
    walk = "walkover" in t or "w/o" in t or "walk over" in t
    ret = any(k in t for k in ("retire", "ret.", "default", "abandon", "disqual"))
    return int(walk), int(ret or walk)


def _score_string(rec, wi):
    """Winner-perspective score, e.g. '7-6(4) 3-6 6-3'."""
    w, l = rec["players"][wi]["sets"], rec["players"][1 - wi]["sets"]
    parts = []
    for (a, ta), (b, tb) in zip(w, l):
        s = f"{a}-{b}"
        loser_tb = tb if a > b else ta
        if loser_tb is not None and sorted((a, b)) in ([6, 7], [4, 5]):
            try:
                s += f"({int(float(loser_tb))})"
            except (TypeError, ValueError):
                pass
        parts.append(s)
    return " ".join(parts)


def _level(rec):
    if rec["slam"]:
        return "G"
    t = str(rec["tourney"] or "").lower()
    if is_lower_tier(t):
        return "C"
    if "finals" in t and ("atp" in t or "wta" in t):
        return "F"
    return "A"


def finished(rec):
    """(winner_index, walkover, retired, score) for a completed record, or None."""
    if not rec["completed"]:
        return None
    walk, ret = _flags(rec)
    wi = _winner_side(rec)
    if wi is None:
        return None
    score = "W/O" if walk else (_score_string(rec, wi) + (" RET" if ret else "")).strip()
    if not score:
        return None
    return wi, walk, ret, score


class Resolver:
    """ESPN 'First Last' -> (history id, display name); unknown players keep their name."""

    def __init__(self, history: pd.DataFrame, years=6):
        self.idx = {}
        if history is None or history.empty:
            return
        d = pd.to_datetime(history["date"], errors="coerce")
        recent = history[d >= d.max() - pd.Timedelta(days=365 * years)]
        for tour in TOURS:
            pi = PlayerIndex()
            pi.add_matches(recent[recent["tour"] == tour])
            self.idx[tour] = pi
        self._memo = {}

    def __call__(self, tour, name, date=None):
        key = (tour, name)
        if key in getattr(self, "_memo", {}):
            return self._memo[key]
        r = None
        if tour in self.idx:
            try:
                r = self.idx[tour].resolve_full(name, date)
            except Exception:
                r = None
        out = (str(r[0]), r[1]) if r else (name, name)
        if hasattr(self, "_memo"):
            self._memo[key] = out
        return out


def gap_rows(recs, resolve, after: str, before: str, surface_of) -> pd.DataFrame:
    """Completed singles with after < date < before as results-only SPEC rows."""
    from .fetch_data import SPEC_COLUMNS, finalize, parse_score
    rows = []
    for rec in recs.values():
        if not (after < rec["date"] < before):
            continue
        f = finished(rec)
        if f is None:
            continue
        wi, walk, ret, score = f
        w, l = rec["players"][wi], rec["players"][1 - wi]
        wid, wn = resolve(rec["tour"], w["name"], rec["date"])
        lid, ln = resolve(rec["tour"], l["name"], rec["date"])
        p = parse_score(score)
        lvl = _level(rec)
        q = str(rec["round"]).startswith("Q")
        rows.append({
            "date": rec["date"], "tour": rec["tour"], "tourney": rec["tourney"], "level": lvl,
            "surface": surface_of(rec["tourney"]), "indoor": np.nan,
            "best_of": 5 if (rec["tour"] == "atp" and lvl == "G" and not q) else 3,
            "round": rec["round"], "w_name": wn, "l_name": ln, "w_id": wid, "l_id": lid,
            "score": score, "retired": p["retired"], "walkover": p["walkover"],
            "w_games": p["w_games"], "l_games": p["l_games"], "w_sets": p["w_sets"],
            "l_sets": p["l_sets"], "w_tb_won": p["w_tb_won"], "l_tb_won": p["l_tb_won"],
            "odds_src": np.nan, "src": "espn",
        })
    if not rows:
        return pd.DataFrame(columns=SPEC_COLUMNS)
    return finalize(pd.DataFrame(rows).reindex(columns=SPEC_COLUMNS))


def result_entry(rec):
    """Completed record -> BOARD.md results item (a/b = id order), or None."""
    from .fetch_data import parse_score
    f = finished(rec)
    if f is None:
        return None
    wi, walk, ret, score = f
    ia, ib = (1, 0) if rec["swapped"] else (0, 1)
    pa, pb = rec["players"][ia], rec["players"][ib]
    winner = "a" if wi == ia else "b"
    p = parse_score(score)

    def pair(wv, lv):
        if wv is None or lv is None or (isinstance(wv, float) and np.isnan(wv)) or \
                (isinstance(lv, float) and np.isnan(lv)):
            return None
        wv, lv = int(wv), int(lv)
        return [wv, lv] if winner == "a" else [lv, wv]

    def stat(k):
        x, y = pa["stats"].get(k), pb["stats"].get(k)
        return [int(x), int(y)] if x is not None and y is not None else None

    return {
        "id": rec["id"], "espn_id": rec["espn_id"], "date": rec["date"], "tour": rec["tour"],
        "tourney": rec["tourney"], "round": rec["round"],
        "a": pa["name"], "b": pb["name"], "winner": winner,
        "games": None if walk else pair(p["w_games"], p["l_games"]),
        "sets": None if walk else pair(p["w_sets"], p["l_sets"]),
        "tb": None if walk else pair(p["w_tb_won"], p["l_tb_won"]),
        "score": score, "retired": int(ret), "walkover": int(walk),
        "aces": stat("aces"), "dfs": stat("dfs"), "bp_won": stat("bp_won"),
    }


# ============================================================ surfaces
class Surfaces:
    def __init__(self, history):
        self.memo = {}
        self.unknown = set()
        self.exact, self.sub = {}, []
        if history is not None and not history.empty and "tourney" in history:
            h = history[["date", "tourney", "surface", "level"]].dropna(subset=["tourney", "surface"])
            h = h.sort_values("date")
            last = h.groupby(h["tourney"].astype(str).str.lower())["surface"].last()
            self.exact = last.to_dict()
            tl = h[h["level"].isin(["G", "M", "A", "F"])]
            lt = tl.groupby(tl["tourney"].astype(str).str.lower())["surface"].last()
            self.sub = sorted(((k, v) for k, v in lt.items() if len(k) >= 5), key=lambda kv: -len(kv[0]))

    def __call__(self, tourney):
        if tourney in self.memo:
            return self.memo[tourney]
        s = live.surface_for(tourney, None)
        t = str(tourney or "").lower()
        if not isinstance(s, str):
            s = self.exact.get(t)
        if not isinstance(s, str):
            s = next((v for k, v in self.sub if k in t), None)
        if not isinstance(s, str):
            self.unknown.add(tourney)
            s = "Hard"
        self.memo[tourney] = s
        return s


# ============================================================ simulation
def simulate_board(ratings, upcoming, resolve, surface_of, n=10000, chunk=40):
    """upcoming: list of records (scheduled).  Returns list of BOARD.md match dicts."""
    jobs = []
    for rec in upcoming:
        ia, ib = (1, 0) if rec["swapped"] else (0, 1)
        na, nb = rec["players"][ia]["name"], rec["players"][ib]["name"]
        ida, _ = resolve(rec["tour"], na, rec["date"])
        idb, _ = resolve(rec["tour"], nb, rec["date"])
        lvl = _level(rec)
        q = str(rec["round"]).startswith("Q")
        bo = 5 if (rec["tour"] == "atp" and lvl == "G" and not q) else 3
        jobs.append(dict(rec=rec, na=na, nb=nb, ida=ida, idb=idb, level=lvl, best_of=bo,
                         surface=surface_of(rec["tourney"])))
    out = []
    for c0 in range(0, len(jobs), chunk):
        part = jobs[c0:c0 + chunk]
        preds = ratings.predict_many(
            [(j["ida"], j["idb"], j["surface"], j["best_of"], j["rec"]["tour"], j["level"]) for j in part],
            n=n, seed=1000 + c0)
        for j, p in zip(part, preds):
            out.append(board_match(j, p))
    return out


def board_match(j, p):
    rec = j["rec"]
    dist = {}
    for side in ("a", "b"):
        d = {k: compact(p[f"{k}_{side}"]) for k in SIDE_KEYS}
        d["fantasy"] = compact(p[f"fantasy_{side}"], half=True)
        dist[side] = d
    dist["match"] = {"total_games": compact(p["total_games"]),
                     "total_sets": compact(p["total_sets"]),
                     "total_tb": compact(np.asarray(p["tb_won_a"]) + np.asarray(p["tb_won_b"]))}
    return {
        "id": rec["id"], "espn_id": rec["espn_id"], "date": rec["date"],
        "start": iso_start(rec["start"]), "tour": rec["tour"], "tourney": rec["tourney"],
        "surface": j["surface"], "round": None if pd.isna(rec["round"]) else str(rec["round"]),
        "best_of": j["best_of"],
        "a": {"name": j["na"], "id": str(j["ida"]), "n": int(p["n_matches_a"]),
              "conf": round(float(p["confidence_a"]), 3)},
        "b": {"name": j["nb"], "id": str(j["idb"]), "n": int(p["n_matches_b"]),
              "conf": round(float(p["confidence_b"]), 3)},
        "p_win_a": round(float(p["p_win_a"]), 4),
        "dist": dist,
    }


# ============================================================ main build
def empty_board(n, error=None, data_through=None, results=None, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    b = {"generated": now.strftime("%Y-%m-%d %H:%M"), "data_through": data_through,
         "n_sims": int(n), "fantasy_formula": FANTASY_FORMULA, "matches": [],
         "results": results or []}
    if error:
        b["error"] = error
    return b


def write_board(board, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(board, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, out)


def build(args, state):
    """Fills `state` as it goes so main() can write a partial board on failure."""
    from .model import fit
    t0 = time.time()
    now = state["now"]
    today = now.date()
    n = args.n

    # ---- history
    hist = pd.read_csv(args.history, low_memory=False) if args.history and Path(args.history).exists() \
        else pd.DataFrame()
    if hist.empty:
        print(f"  ! history {args.history} missing or empty: ratings will be priors only")
    else:
        hist["date"] = pd.to_datetime(hist["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        hist = hist[hist["date"].notna()]
    last_hist = hist["date"].max() if len(hist) else (today - dt.timedelta(days=args.gap_cap + 1)).isoformat()
    print(f"history: {len(hist):,} rows through {last_hist}  ({time.time() - t0:.1f}s)")

    # ---- which days to read from ESPN
    gap_from = max(dt.date.fromisoformat(last_hist) + dt.timedelta(days=1),
                   today - dt.timedelta(days=args.gap_cap))
    res_from = today - dt.timedelta(days=args.results_days)
    up_days = [today + dt.timedelta(days=k) for k in range(args.days + 1)]
    back = sorted({gap_from + dt.timedelta(days=k) for k in range((today - gap_from).days + 1)}
                  | {res_from + dt.timedelta(days=k) for k in range(args.results_days + 1)}, reverse=True)
    # newest first: upcoming + the last few days matter most if the time budget runs out
    order = [(t, d) for d in up_days + [d for d in back if d not in up_days] for t in TOURS]
    src = EspnSource(today, cache_dir=args.cache_dir, fixture_dir=args.fixture_dir,
                     budget_s=args.fetch_budget, workers=args.workers, fetch=state.get("fetch"))
    state["src"] = src
    src.prefetch(order)
    pruned = src.prune(today - dt.timedelta(days=args.gap_cap + 10))
    print(f"ESPN: {len(order)} tour-days wanted, {src.calls} network calls, {src.cache_hits} from cache, "
          f"{src.failures} failed, {src.skipped} skipped (time budget), {src.cached_new} newly cached, "
          f"{pruned} old cache files pruned  ({time.time() - t0:.1f}s)")

    recs, rstats = collect_records((t, src.memo.get((t, d))) for t, d in order)
    print(f"ESPN parse: {rstats}")
    surface_of = Surfaces(hist)
    resolve = Resolver(hist)

    # ---- results (last ~10 days)
    results = []
    for rec in recs.values():
        if res_from.isoformat() <= rec["date"] <= today.isoformat():
            r = result_entry(rec)
            if r:
                results.append(r)
    results.sort(key=lambda r: (r["date"], r["id"]), reverse=True)
    state["results"] = results

    # ---- gap rows -> history
    gap = gap_rows(recs, resolve, last_hist, today.isoformat(), surface_of)
    gap = gap[gap["date"] >= gap_from.isoformat()] if len(gap) else gap
    state["gap_rows"] = len(gap)
    full = pd.concat([hist, gap], ignore_index=True) if len(gap) else hist
    data_through = full.loc[full["date"] < today.isoformat(), "date"].max() if len(full) else None
    state["data_through"] = data_through if isinstance(data_through, str) else None
    print(f"gap: +{len(gap)} results-only rows from ESPN ({gap_from} .. {today - dt.timedelta(days=1)}); "
          f"data through {state['data_through']}")

    # ---- upcoming
    done_ids = {r["id"] for r in results}
    lo_d, hi_d = today.isoformat(), up_days[-1].isoformat()
    upcoming, skipped_lower = [], 0
    for rec in recs.values():
        if rec["completed"] or rec["state"] not in ("pre", "") or rec["id"] in done_ids:
            continue
        if not (lo_d <= rec["date"] <= hi_d):
            continue
        if is_lower_tier(rec["tourney"]):
            skipped_lower += 1
            continue
        upcoming.append(rec)
    upcoming.sort(key=lambda r: (iso_start(r["start"]) or "9999", r["id"]))
    if args.max_matches and len(upcoming) > args.max_matches:
        upcoming = upcoming[:args.max_matches]
    print(f"upcoming: {len(upcoming)} tour-level singles {lo_d}..{hi_d} "
          f"(skipped {skipped_lower} challenger/ITF)")

    matches = []
    if upcoming:
        t1 = time.time()
        ratings = fit(full, today.isoformat())
        print(f"fit: {ratings.n_rows_used:,} rows  ({time.time() - t1:.1f}s)")
        t1 = time.time()
        matches = simulate_board(ratings, upcoming, resolve, surface_of, n=n)
        print(f"simulate: {len(matches)} matches x {n} sims  ({time.time() - t1:.1f}s)")
    if surface_of.unknown:
        print(f"  ! surface unknown (assumed Hard): {sorted(map(str, surface_of.unknown))[:10]}")

    board = empty_board(n, data_through=state["data_through"], results=results, now=now)
    board["matches"] = matches
    if not matches:
        if rstats["competitions"] == 0:
            board["error"] = "ESPN returned no parseable matches"
        else:
            board["error"] = f"no upcoming ATP/WTA tour-level singles on ESPN for {lo_d}..{hi_d}"

    thin = sorted({(m[s]["name"], m[s]["n"]) for m in matches for s in ("a", "b") if m[s]["conf"] < THIN_CONF})
    state["summary"] = dict(matches=len(matches), results=len(results), gap_rows=len(gap),
                            thin_players=len(thin), espn_calls=src.calls, espn_cache_hits=src.cache_hits,
                            espn_failures=src.failures, seconds=round(time.time() - t0, 1))
    if thin:
        print(f"thin history (conf < {THIN_CONF}): " + ", ".join(f"{a} ({k})" for a, k in thin[:25])
              + (" ..." if len(thin) > 25 else ""))
    return board


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Hoop Lens daily tennis board")
    ap.add_argument("--history", default="data/tennis/matches.csv.gz")
    ap.add_argument("--out", default="output/tennis_board.json")
    ap.add_argument("--days", type=int, default=2, help="upcoming window: today .. today+days")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--fixture-dir", default=None,
                    help="offline: read {tour}-YYYYMMDD.json or {tour}.json instead of ESPN")
    ap.add_argument("--cache-dir", default="data/tennis/espn_cache")
    ap.add_argument("--today", default=None, help="override today's UTC date (tests)")
    ap.add_argument("--gap-cap", type=int, default=200)
    ap.add_argument("--results-days", type=int, default=10)
    ap.add_argument("--fetch-budget", type=float, default=420, help="seconds of ESPN fetching")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-matches", type=int, default=400)
    return ap.parse_args(argv)


def main(argv=None, fetch=None):
    args = parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    if args.today:
        now = dt.datetime.combine(dt.date.fromisoformat(args.today), now.time(), dt.timezone.utc)
    state = {"now": now, "results": [], "data_through": None, "fetch": fetch}
    rc = 0
    try:
        board = build(args, state)
    except Exception as e:
        traceback.print_exc()
        board = empty_board(args.n, error=f"board failed: {type(e).__name__}: {e}"[:300],
                            data_through=state.get("data_through"), results=state.get("results"), now=now)
        rc = 1
    try:
        write_board(board, args.out)
    except Exception as e:  # e.g. NaN slipped in: fall back to the bare board
        traceback.print_exc()
        write_board(empty_board(args.n, error=f"write failed: {type(e).__name__}"), args.out)
        rc = 1
    size = Path(args.out).stat().st_size
    s = state.get("summary", {})
    print(f"SUMMARY: matches={len(board['matches'])} results={len(board['results'])} "
          f"thin_players={s.get('thin_players', 0)} gap_rows={state.get('gap_rows', 0)} "
          f"espn_calls={s.get('espn_calls', getattr(state.get('src'), 'calls', 0))} "
          f"cache_hits={s.get('espn_cache_hits', 0)} size={size / 1024:.1f}KB "
          f"error={board.get('error')!r} -> {args.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
