"""Build the normalized tennis match table (SPEC.md section 1).

    python -m tennis.fetch_data --start 2015 --end 2026 --out data/tennis/matches.csv.gz

Sources (each optional; a missing/failed file is logged and skipped, never fatal):
  * Jeff Sackmann tennis_atp / tennis_wta CSVs: results + per-player serve stats.
    Recent years are often not published yet: that is expected and only shows up in the
    coverage summary.
  * tennis-data.co.uk yearly spreadsheets (.xlsx, older years .xls): results with set
    games, indoor/outdoor, and closing odds (Pinnacle, average, max, Bet365).

The two are merged on tour + date window + winner/loser names (see merge_sources).
Unmatched rows from either side are kept: a tennis-data-only row has games/odds but NaN
serve stats; a Sackmann-only row has stats but NaN odds.

Offline/testing: `--local DIR` reads files from DIR/<host>/<path> instead of HTTP (see
url_to_relpath), which is how tests exercise the whole pipeline without network.

Requirements: pandas, numpy, requests, openpyxl (.xlsx) and xlrd>=2 (.xls).
"""
from __future__ import annotations

import argparse
import io
import math
import re
import sys
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from .names import (PlayerIndex, full_name_keys, normalize_name, parse_td_name,
                    td_display_name)

# --------------------------------------------------------------------------- schema
STAT_FIELDS = ["ace", "df", "svpt", "first_in", "first_won", "second_won", "sv_gms",
               "bp_saved", "bp_faced"]
SPEC_COLUMNS = (
    ["date", "tour", "tourney", "level", "surface", "indoor", "best_of", "round",
     "w_name", "l_name", "w_id", "l_id", "score", "retired", "walkover"]
    + [f"w_{s}" for s in STAT_FIELDS] + [f"l_{s}" for s in STAT_FIELDS]
    + ["w_games", "l_games", "w_sets", "l_sets", "w_tb_won", "l_tb_won"]
    + ["w_odds", "l_odds", "odds_src", "total_games_line", "src"]
)
SACK_STAT_MAP = {"ace": "ace", "df": "df", "svpt": "svpt", "1stIn": "first_in",
                 "1stWon": "first_won", "2ndWon": "second_won", "SvGms": "sv_gms",
                 "bpSaved": "bp_saved", "bpFaced": "bp_faced"}

# --------------------------------------------------------------------------- sources
# The original GitHub repos now 404; a public mirror of the same files lives on Hugging Face.
# Override with HL_SACK_BASE if it moves again. License: CC BY-NC-SA 4.0 (research/backtest use).
SACK_BASE = os.environ.get("HL_SACK_BASE", "https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive/resolve/main/")
SACK_ATP = SACK_BASE + "atp/"
SACK_WTA = SACK_BASE + "wta/"
TDATA = "http://www.tennis-data.co.uk/"

SACKMANN_SOURCES = [
    # (label, tour, url template)
    ("sackmann_atp", "atp", SACK_ATP + "atp_matches_{y}.csv"),
    ("sackmann_atp_qual_chall", "atp", SACK_ATP + "atp_matches_qual_chall_{y}.csv"),
    ("sackmann_wta", "wta", SACK_WTA + "wta_matches_{y}.csv"),
    ("sackmann_wta_qual_itf", "wta", SACK_WTA + "wta_matches_qual_itf_{y}.csv"),
]
TDATA_SOURCES = [
    ("tdata_atp", "atp", [TDATA + "{y}/{y}.xlsx", TDATA + "{y}/{y}.xls"]),
    ("tdata_wta", "wta", [TDATA + "{y}w/{y}.xlsx", TDATA + "{y}w/{y}.xls"]),
]
PLAYER_FILES = {"atp": SACK_ATP + "atp_players.csv", "wta": SACK_WTA + "wta_players.csv"}

# tennis-data Date is the match day; Sackmann tourney_date is the tournament start.
# SPEC says [start, start+16d]; we allow 3 days before start too because Slams (and some
# 250s) start on the Sunday/Saturday before the Monday Sackmann records.
DATE_LO, DATE_HI = -3, 16

ROUND_ORDER = {r: i for i, r in enumerate(
    ["Q1", "Q2", "Q3", "Q4", "ER", "R128", "R64", "R32", "R16", "RR", "QF", "SF", "BR", "F"])}

SLAM_NAMES = ("australian open", "roland garros", "french open", "wimbledon", "us open")


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- download
def url_to_relpath(url: str) -> str:
    """'http://www.tennis-data.co.uk/2015w/2015.xlsx' -> 'www.tennis-data.co.uk/2015w/2015.xlsx'."""
    u = urlparse(url)
    return (u.netloc + u.path).lstrip("/")


class Fetcher:
    """HTTP GET with timeout/retries, optional on-disk cache, or a local mirror dir.

    get() returns bytes or None.  404/410 -> None immediately (file doesn't exist);
    other failures retry `retries` times with backoff, then None.  Never raises."""

    def __init__(self, cache_dir=None, local_dir=None, timeout=30, retries=3,
                 sleep=time.sleep, session=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.local_dir = Path(local_dir) if local_dir else None
        self.timeout, self.retries, self.sleep = timeout, retries, sleep
        self._session = session
        self.status: dict[str, str] = {}

    @property
    def session(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
            self._session.headers["User-Agent"] = "hooplens-tennis-data/1.0"
        return self._session

    def get(self, url: str) -> bytes | None:
        rel = url_to_relpath(url)
        if self.local_dir is not None:
            p = self.local_dir / rel
            if p.exists():
                self.status[url] = "ok(local)"
                return p.read_bytes()
            self.status[url] = "404(local)"
            return None
        if self.cache_dir is not None:
            p = self.cache_dir / rel
            if p.exists() and p.stat().st_size > 0:
                self.status[url] = "ok(cache)"
                return p.read_bytes()
        last = "fail"
        for attempt in range(1, self.retries + 1):
            try:
                r = self.session.get(url, timeout=self.timeout)
                if r.status_code in (404, 410):
                    self.status[url] = str(r.status_code)
                    log(f"  - {url}: {r.status_code} (not published), skipping")
                    return None
                if r.status_code == 200 and r.content:
                    self.status[url] = "ok"
                    if self.cache_dir is not None:
                        p = self.cache_dir / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(r.content)
                    return r.content
                last = f"http {r.status_code}"
            except Exception as e:  # requests exceptions, SSL, etc.
                last = f"{type(e).__name__}: {e}"[:160]
            log(f"  ! {url}: attempt {attempt}/{self.retries} failed ({last})")
            if attempt < self.retries:
                self.sleep(2 ** attempt)
        self.status[url] = "fail"
        log(f"  x {url}: giving up ({last})")
        return None


# --------------------------------------------------------------------------- scores
_SET_RE = re.compile(r"(\[)?(\d{1,2})-(\d{1,2})(\])?(?:\((\d+)(?:-(\d+))?\))?")
_RET_WORDS = ("RET", "DEF", "ABD", "ABN", "ABANDON", "UNFINISHED", "IN PROGRESS",
              "PLAYED AND", "DISQ", "AWARDED", "SUSP")
_EMPTY_SCORE = {"w_games": np.nan, "l_games": np.nan, "w_sets": np.nan, "l_sets": np.nan,
                "w_tb_won": np.nan, "l_tb_won": np.nan, "retired": 0, "walkover": 0}


def _is_missing(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def parse_score(score) -> dict:
    """Parse a winner-perspective score string.

    "7-6(4) 3-6 6-3"   -> games 16-15, sets 2-1, tb 1-0
    "6-3 2-1 RET"      -> games 8-4, sets 1-0 (unfinished set not counted), retired
    "W/O"              -> walkover: games/sets/tb NaN (no match was played)
    "6-4 3-6 [10-8]"   -> match tiebreak counts as one game and one tiebreak for its winner
    A set is a tiebreak set if it carries "(n)" or is 7-6/6-7.
    """
    out = dict(_EMPTY_SCORE)
    if _is_missing(score):
        return out
    s = str(score).strip()
    if not s:
        return out
    up = s.upper()
    if "W/O" in up or "WALKOVER" in up or up in ("WO", "W.O.", "W/0"):
        out.update(retired=1, walkover=1)
        return out
    retired = int(any(w in up for w in _RET_WORDS))
    s = re.sub(r"\s+\(", "(", s)
    sets = [m for m in _SET_RE.finditer(s)]
    wg = lg = ws = ls = wt = lt = 0
    n = len(sets)
    for i, m in enumerate(sets):
        a, b = int(m.group(2)), int(m.group(3))
        bracket = bool(m.group(1) or m.group(4))
        if bracket:                       # match tiebreak [10-8]
            if a > b:
                wg, ws, wt = wg + 1, ws + 1, wt + 1
            elif b > a:
                lg, ls, lt = lg + 1, ls + 1, lt + 1
            continue
        wg += a
        lg += b
        tb = m.group(5) is not None or sorted((a, b)) == [6, 7]
        if tb and a != b:
            if a > b:
                wt += 1
            else:
                lt += 1
        last = i == n - 1
        complete = (not (retired and last)) or tb or (max(a, b) >= 6 and abs(a - b) >= 2)
        if complete and a != b:
            if a > b:
                ws += 1
            else:
                ls += 1
    if n == 0 and not retired:
        return out                        # unparseable
    out.update(w_games=float(wg), l_games=float(lg), w_sets=float(ws), l_sets=float(ls),
               w_tb_won=float(wt), l_tb_won=float(lt), retired=retired)
    return out


_score_cache: dict = {}


def parse_score_cached(score) -> dict:
    key = None if _is_missing(score) else str(score)
    if key not in _score_cache:
        _score_cache[key] = parse_score(key)
    return _score_cache[key]


# --------------------------------------------------------------------------- levels
def sack_level(tour: str, lvl) -> str:
    if _is_missing(lvl):
        return "O"
    l = str(lvl).strip()
    if tour == "atp":
        return {"G": "G", "M": "M", "A": "A", "C": "C", "D": "D", "F": "F",
                "S": "O", "O": "O", "E": "O", "J": "O"}.get(l, "O")
    # WTA: G Slam, PM Premier Mandatory/1000, P Premier/500 (Premier 5 can't be told
    # apart in Sackmann's coding, so P -> A), I International/250, T1..T5 old tiers,
    # C = WTA 125, D = Fed/BJK Cup, F = Finals, numeric/W = ITF.
    m = {"G": "G", "PM": "M", "T1": "M", "P": "A", "I": "A", "T2": "A", "T3": "A",
         "T4": "A", "T5": "A", "C": "C", "D": "D", "F": "F", "O": "O"}
    return m.get(l, "O")


def td_level(series) -> str:
    if _is_missing(series):
        return "O"
    s = str(series).strip().lower()
    if "grand slam" in s:
        return "G"
    if "masters cup" in s or "final" in s or "championship" in s:
        return "F"
    if "masters" in s or "1000" in s or "premier mandatory" in s or "premier 5" in s or s == "tier i":
        return "M"
    if "125" in s or "challenger" in s:
        return "C"
    if (s.startswith("atp") or s.startswith("wta") or "international" in s or "premier" in s
            or s.startswith("tier") or "250" in s or "500" in s):
        return "A"
    return "O"


def norm_surface(x):
    if _is_missing(x):
        return np.nan
    s = str(x).strip().lower()
    for k in ("hard", "clay", "grass", "carpet"):
        if k in s:
            return k.capitalize()
    return np.nan


def is_slam(name) -> bool:
    return any(k in str(name).lower() for k in SLAM_NAMES)


# --------------------------------------------------------------------------- Sackmann
def read_csv_bytes(b: bytes) -> pd.DataFrame | None:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(b), dtype=str, encoding=enc,
                               keep_default_na=True, na_values=[""], low_memory=False)
        except UnicodeDecodeError:
            continue
        except Exception as e:
            log(f"  ! could not parse CSV ({type(e).__name__}: {e})")
            return None
    return None


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _clean_id(x):
    if _is_missing(x):
        return np.nan
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s


def sackmann_frame(raw: pd.DataFrame, tour: str, label: str) -> pd.DataFrame:
    """Raw Sackmann match CSV -> intermediate frame (SPEC names + s_date)."""
    if raw is None or raw.empty or "winner_name" not in raw:
        return pd.DataFrame()
    raw = raw[raw["winner_name"].notna() & raw["loser_name"].notna()].copy()
    out = pd.DataFrame(index=raw.index)
    out["tour"] = tour
    out["s_date"] = pd.to_datetime(raw.get("tourney_date"), format="%Y%m%d", errors="coerce")
    out["tourney"] = raw.get("tourney_name", pd.Series(np.nan, index=raw.index)).map(
        lambda x: np.nan if _is_missing(x) else normalize_name(x))
    out["level"] = raw.get("tourney_level", pd.Series(np.nan, index=raw.index)).map(
        lambda x: sack_level(tour, x))
    out["surface"] = raw.get("surface", pd.Series(np.nan, index=raw.index)).map(norm_surface)
    out["indoor"] = np.nan
    out["best_of"] = _num(raw, "best_of")
    out["round"] = raw.get("round", pd.Series(np.nan, index=raw.index))
    out["w_name"] = raw["winner_name"].map(normalize_name)
    out["l_name"] = raw["loser_name"].map(normalize_name)
    wid = raw.get("winner_id", pd.Series(np.nan, index=raw.index)).map(_clean_id)
    lid = raw.get("loser_id", pd.Series(np.nan, index=raw.index)).map(_clean_id)
    out["w_id"] = wid.where(wid.notna(), out["w_name"])
    out["l_id"] = lid.where(lid.notna(), out["l_name"])
    out["score"] = raw.get("score", pd.Series(np.nan, index=raw.index))
    for src_name, f in SACK_STAT_MAP.items():
        out[f"w_{f}"] = _num(raw, f"w_{src_name}")
        out[f"l_{f}"] = _num(raw, f"l_{src_name}")
    out["src_file"] = label
    out = out[out["s_date"].notna()]
    return out.reset_index(drop=True)


def players_frame(raw: pd.DataFrame | None) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["player_id", "name_first", "name_last"])
    cols = {c.lower(): c for c in raw.columns}
    pid = cols.get("player_id") or raw.columns[0]
    first = cols.get("name_first") or (raw.columns[1] if raw.shape[1] > 1 else None)
    last = cols.get("name_last") or (raw.columns[2] if raw.shape[1] > 2 else None)
    if first is None or last is None:
        return pd.DataFrame(columns=["player_id", "name_first", "name_last"])
    out = pd.DataFrame({"player_id": raw[pid].map(_clean_id),
                        "name_first": raw[first].fillna("").map(normalize_name),
                        "name_last": raw[last].fillna("").map(normalize_name)})
    return out[out["player_id"].notna() & (out["name_last"] != "")]


# --------------------------------------------------------------------------- tennis-data
TD_ODDS = [("PSW", "PSL", "pinnacle"), ("AvgW", "AvgL", "avg"), ("BbAvW", "BbAvL", "avg"),
           ("MaxW", "MaxL", "max"), ("BbMxW", "BbMxL", "max"), ("B365W", "B365L", "b365")]
_XLSX_MAGIC, _XLS_MAGIC = b"PK", b"\xd0\xcf\x11\xe0"


def read_excel_bytes(b: bytes) -> pd.DataFrame | None:
    """First sheet of an .xlsx (openpyxl) or .xls (xlrd).  Returns None for HTML error
    pages served with status 200 or unreadable files."""
    if not b:
        return None
    if b[:2] == _XLSX_MAGIC:
        engine = "openpyxl"
    elif b[:4] == _XLS_MAGIC:
        engine = "xlrd"
    else:
        log("  ! not an Excel file (got HTML/text?)")
        return None
    try:
        return pd.read_excel(io.BytesIO(b), sheet_name=0, engine=engine)
    except ImportError as e:
        log(f"  ! missing Excel reader for {engine}: {e} (pip install openpyxl xlrd)")
    except Exception as e:
        log(f"  ! could not read Excel ({type(e).__name__}: {e})")
    return None


def excel_dates(col: pd.Series) -> pd.Series:
    """tennis-data Date cells: real datetimes (normal), Excel serial numbers (some old
    .xls), or 'dd/mm/yyyy' strings."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.to_datetime(col, errors="coerce").astype("datetime64[ns]")
    num = pd.to_numeric(col, errors="coerce")
    serial = pd.to_datetime(num.where(num.between(20000, 80000)), unit="D", origin="1899-12-30",
                            errors="coerce")
    other = pd.Series(pd.NaT, index=col.index, dtype="datetime64[ns]")
    rest = num.isna() & col.notna()
    if rest.any():
        vals = col[rest]
        parsed = []
        for v in vals:
            if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year"):
                parsed.append(pd.Timestamp(v))
                continue
            sv = str(v).strip()
            fmt = "%Y-%m-%d" if re.match(r"\d{4}-\d{2}-\d{2}", sv) else "%d/%m/%Y"
            parsed.append(pd.to_datetime(sv[:10], format=fmt, errors="coerce"))
        other.loc[rest] = pd.to_datetime(pd.Series(parsed, index=vals.index), errors="coerce")
    return serial.astype("datetime64[ns]").fillna(other)


def _td_score_string(row_w, row_l, retired, walkover) -> str:
    parts = []
    for w, l in zip(row_w, row_l):
        if _is_missing(w) or _is_missing(l):
            continue
        try:
            parts.append(f"{int(float(w))}-{int(float(l))}")
        except (TypeError, ValueError):
            continue
    if walkover:
        return "W/O"
    s = " ".join(parts)
    if retired:
        s = (s + " RET").strip()
    return s


def tdata_frame(raw: pd.DataFrame | None, tour: str) -> pd.DataFrame:
    """Raw tennis-data sheet -> intermediate frame."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    if "Winner" not in raw or "Loser" not in raw:
        log("  ! tennis-data sheet without Winner/Loser columns, skipped")
        return pd.DataFrame()
    raw = raw[raw["Winner"].notna() & raw["Loser"].notna()]
    raw = raw[raw["Winner"].astype(str).str.strip() != ""]
    out = pd.DataFrame(index=raw.index)
    out["tour"] = tour
    out["date"] = excel_dates(raw.get("Date", pd.Series(np.nan, index=raw.index)))
    tname = raw.get("Tournament", raw.get("Location", pd.Series(np.nan, index=raw.index)))
    out["td_tourney"] = tname.map(lambda x: np.nan if _is_missing(x) else normalize_name(x))
    series = raw.get("Series", raw.get("Tier", pd.Series(np.nan, index=raw.index)))
    out["level"] = series.map(td_level)
    out["surface"] = raw.get("Surface", pd.Series(np.nan, index=raw.index)).map(norm_surface)
    court = raw.get("Court", pd.Series(np.nan, index=raw.index)).astype(str).str.lower()
    out["indoor"] = np.where(court.str.startswith("indoor"), 1.0,
                             np.where(court.str.startswith("outdoor"), 0.0, np.nan))
    out["best_of"] = _num(raw, "Best of")
    out["td_round"] = raw.get("Round", pd.Series(np.nan, index=raw.index))
    out["w_raw"] = raw["Winner"].astype(str).str.strip()
    out["l_raw"] = raw["Loser"].astype(str).str.strip()
    comment = raw.get("Comment", pd.Series(np.nan, index=raw.index)).astype(str).str.strip().str.lower()
    walk = comment.str.startswith("walk")
    ret = ~(comment.isin(["completed", "nan", "", "none"])) | walk
    wcols = [f"W{i}" for i in range(1, 6)]
    lcols = [f"L{i}" for i in range(1, 6)]
    W = np.column_stack([_num(raw, c).to_numpy() for c in wcols])
    L = np.column_stack([_num(raw, c).to_numpy() for c in lcols])
    out["score"] = [_td_score_string(W[i], L[i], bool(ret.iloc[i]), bool(walk.iloc[i]))
                    for i in range(len(raw))]
    out["retired"] = ret.astype(int).to_numpy()
    out["walkover"] = walk.astype(int).to_numpy()
    # odds: Pinnacle, else market average, else max, else Bet365
    out["w_odds"] = np.nan
    out["l_odds"] = np.nan
    out["odds_src"] = np.nan
    out["odds_src"] = out["odds_src"].astype(object)
    for wc, lc, name in TD_ODDS:
        if wc not in raw or lc not in raw:
            continue
        w, l = _num(raw, wc), _num(raw, lc)
        ok = out["w_odds"].isna() & w.gt(1.0) & l.gt(1.0) & w.lt(1000) & l.lt(1000)
        out.loc[ok, "w_odds"] = w[ok]
        out.loc[ok, "l_odds"] = l[ok]
        out.loc[ok, "odds_src"] = name
    out = out[out["date"].notna()]
    out = out.reset_index(drop=True)
    out["td_round_std"] = td_rounds_to_std(out)
    return out


_TD_ROUND_FIXED = {"quarterfinals": "QF", "quarterfinal": "QF", "semifinals": "SF",
                   "semifinal": "SF", "the final": "F", "final": "F", "round robin": "RR",
                   "3rd place": "BR", "bronze": "BR"}


def td_rounds_to_std(td: pd.DataFrame) -> list:
    """'1st Round' -> R128/R64/R32 from how many numbered rounds the event has
    (a Slam has 1st..4th -> 1st Round = R128).  Approximate for odd draws."""
    year = td["date"].dt.year
    rounds = td["td_round"].astype(str).str.strip().str.lower()
    num = rounds.str.extract(r"^(\d)(?:st|nd|rd|th) round")[0].astype(float)
    grp = pd.Series(list(zip(td["tour"], year, td["td_tourney"])), index=td.index)
    n_pre = num.groupby(grp).transform("max")
    out = []
    for r, n, npre in zip(rounds, num, n_pre):
        if r in _TD_ROUND_FIXED:
            out.append(_TD_ROUND_FIXED[r])
        elif not math.isnan(n) and not math.isnan(npre):
            out.append(f"R{2 ** int(npre - n + 4)}")
        else:
            out.append(np.nan if r in ("nan", "") else r)
    return out


# --------------------------------------------------------------------------- merge
class _KeyCache:
    def __init__(self):
        self.full: dict = {}
        self.td: dict = {}

    def full_keys(self, name):
        if name not in self.full:
            self.full[name] = full_name_keys(name)
        return self.full[name]

    def td_keys(self, name):
        if name not in self.td:
            p = parse_td_name(name)
            self.td[name] = (p["key"], p["loose"])
        return self.td[name]


def merge_sources(sack: pd.DataFrame, td: pd.DataFrame) -> tuple[list, dict]:
    """Match tennis-data rows to Sackmann rows.  Returns (pairs, stats) where pairs is a
    list of (td_pos, sack_pos, swapped).  Each Sackmann row is used at most once.

    Pass 1: strict keys for winner and loser.  Pass 2: loose keys (multi-word / hyphen
    surname components).  Pass 3: strict keys with winner/loser swapped (the sources
    disagree on who won; we keep Sackmann's result and swap the odds)."""
    stats = {"td_rows": len(td), "matched_strict": 0, "matched_loose": 0, "matched_swapped": 0}
    if sack.empty or td.empty:
        return [], stats
    kc = _KeyCache()
    s_tour = sack["tour"].to_numpy()
    s_day = (sack["s_date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    s_round = sack["round"].astype(str).to_numpy()
    w_keys = [kc.full_keys(n) for n in sack["w_name"].tolist()]
    l_keys = [kc.full_keys(n) for n in sack["l_name"].tolist()]
    idx_w = {"strict": defaultdict(list), "loose": defaultdict(list)}
    idx_l = defaultdict(list)
    for j, (ws, wl) in enumerate(w_keys):
        for k in ws:
            idx_w["strict"][(s_tour[j], k)].append(j)
        for k in wl:
            idx_w["loose"][(s_tour[j], k)].append(j)
    for j, (ls, _) in enumerate(l_keys):
        for k in ls:
            idx_l[(s_tour[j], k)].append(j)

    t_tour = td["tour"].to_numpy()
    t_day = (td["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    t_round = td["td_round_std"].astype(str).to_numpy()
    tw = [kc.td_keys(n) for n in td["w_raw"].tolist()]
    tl = [kc.td_keys(n) for n in td["l_raw"].tolist()]
    used = np.zeros(len(sack), dtype=bool)
    matched = np.zeros(len(td), dtype=bool)
    pairs = []

    def choose(i, cands):
        cands = [j for j in set(cands) if not used[j] and DATE_LO <= t_day[i] - s_day[j] <= DATE_HI]
        if not cands:
            return None
        if len(cands) > 1:
            same = [j for j in cands if s_round[j] == t_round[i]]
            cands = same or cands
            cands.sort(key=lambda j: (t_day[i] - s_day[j], j))
        return cands[0]

    def run(kind):
        n = 0
        for i in range(len(td)):
            if matched[i]:
                continue
            t = t_tour[i]
            (wk, wloose), (lk, lloose) = tw[i], tl[i]
            if kind == "strict":
                cands = [j for j in idx_w["strict"].get((t, wk), ()) if lk in l_keys[j][0]]
            elif kind == "loose":
                pool = set()
                for k in wloose | {wk}:
                    pool.update(idx_w["loose"].get((t, k), ()))
                    pool.update(idx_w["strict"].get((t, k), ()))
                cands = [j for j in pool
                         if lk in l_keys[j][0] or (lloose & (l_keys[j][1] | l_keys[j][0]))]
            else:  # swapped: td winner is Sackmann loser
                cands = [j for j in idx_l.get((t, wk), ()) if lk in w_keys[j][0]]
            j = choose(i, cands)
            if j is not None:
                used[j] = True
                matched[i] = True
                pairs.append((i, j, kind == "swapped"))
                n += 1
        return n

    stats["matched_strict"] = run("strict")
    stats["matched_loose"] = run("loose")
    stats["matched_swapped"] = run("swapped")
    return pairs, stats


# --------------------------------------------------------------------------- assemble
def _derive_from_score(df: pd.DataFrame) -> pd.DataFrame:
    parsed = [parse_score_cached(s) for s in df["score"].tolist()]
    p = pd.DataFrame(parsed, index=df.index, columns=list(_EMPTY_SCORE))
    for c in ("w_games", "l_games", "w_sets", "l_sets", "w_tb_won", "l_tb_won"):
        df[c] = p[c].astype(float)
    return p


def build_player_index(sack: pd.DataFrame, players: pd.DataFrame | None, tour: str) -> PlayerIndex:
    idx = PlayerIndex()
    if players is not None and not players.empty:
        for pid, f, l in zip(players["player_id"], players["name_first"], players["name_last"]):
            idx.add(pid, f"{f} {l}".strip(), first=f, last=l, from_matches=False)
    if not sack.empty:
        s = sack[sack["tour"] == tour]
        dates = s["s_date"].dt.strftime("%Y-%m-%d").tolist()
        for side in ("w", "l"):
            for pid, nm, d in zip(s[f"{side}_id"].tolist(), s[f"{side}_name"].tolist(), dates):
                idx.add(pid, nm, date=d)
    return idx


def _mode(values):
    vals = [v for v in values if not _is_missing(v)]
    return Counter(vals).most_common(1)[0][0] if vals else np.nan


def build_table(sack: pd.DataFrame, td: pd.DataFrame, players: dict | None = None,
                report: dict | None = None) -> pd.DataFrame:
    """Merge intermediate Sackmann + tennis-data frames into the SPEC table."""
    players = players or {}
    report = report if report is not None else {}
    sack = sack.reset_index(drop=True) if not sack.empty else sack
    td = td.reset_index(drop=True) if not td.empty else td
    pairs, mstats = merge_sources(sack, td)
    report["merge"] = mstats

    frames = []
    # ---- Sackmann rows (merged or not)
    if not sack.empty:
        S = sack.copy()
        S["date"] = S["s_date"]
        S["w_odds"] = np.nan
        S["l_odds"] = np.nan
        S["odds_src"] = pd.Series(np.nan, index=S.index, dtype=object)
        S["total_games_line"] = np.nan
        S["src"] = "sackmann"
        S["td_score"] = pd.Series(np.nan, index=S.index, dtype=object)
        S["td_ret"] = 0
        S["td_wo"] = 0
        if pairs:
            ti = np.array([p[0] for p in pairs])
            sj = np.array([p[1] for p in pairs])
            sw = np.array([p[2] for p in pairs])
            T = td.iloc[ti]
            S.loc[sj, "date"] = T["date"].to_numpy()
            S.loc[sj, "indoor"] = T["indoor"].to_numpy()
            wo = np.where(sw, T["l_odds"].to_numpy(), T["w_odds"].to_numpy())
            lo = np.where(sw, T["w_odds"].to_numpy(), T["l_odds"].to_numpy())
            S.loc[sj, "w_odds"] = wo
            S.loc[sj, "l_odds"] = lo
            S.loc[sj, "odds_src"] = T["odds_src"].to_numpy()
            S.loc[sj, "src"] = "sackmann+tdata"
            S.loc[sj, "td_score"] = np.where(sw, np.nan, T["score"].to_numpy())
            S.loc[sj, "td_ret"] = T["retired"].to_numpy()
            S.loc[sj, "td_wo"] = T["walkover"].to_numpy()
            fill = S["surface"].isna()
            if fill.any():
                tsurf = pd.Series(np.nan, index=S.index, dtype=object)
                tsurf.loc[sj] = T["surface"].to_numpy()
                S.loc[fill, "surface"] = tsurf[fill]
        # Sackmann score missing -> use tennis-data's
        no_score = S["score"].isna() | (S["score"].astype(str).str.strip() == "")
        S.loc[no_score, "score"] = S.loc[no_score, "td_score"]
        p = _derive_from_score(S)
        S["retired"] = np.maximum(p["retired"].to_numpy(), S["td_ret"].to_numpy().astype(int))
        S["walkover"] = np.maximum(p["walkover"].to_numpy(), S["td_wo"].to_numpy().astype(int))
        # indoor for unmatched Sackmann rows: same event (tour, year, tourney) from matched rows
        yr = S["s_date"].dt.year
        key_y = list(zip(S["tour"], yr, S["tourney"]))
        key_a = list(zip(S["tour"], S["tourney"]))
        by_y, by_a = defaultdict(list), defaultdict(list)
        for ky, ka, v in zip(key_y, key_a, S["indoor"]):
            if not _is_missing(v):
                by_y[ky].append(v)
                by_a[ka].append(v)
        fill = S["indoor"].isna()
        S.loc[fill, "indoor"] = [(_mode(by_y.get(ky, [])) if by_y.get(ky) else _mode(by_a.get(ka, [])))
                                 for ky, ka, f in zip(key_y, key_a, fill) if f]
        frames.append(S)

    # ---- tennis-data-only rows
    matched_td = {p[0] for p in pairs}
    if not td.empty:
        U = td.loc[[i for i in range(len(td)) if i not in matched_td]].copy()
        # event name: the Sackmann name its matched rows were given, else tennis-data's
        name_map = defaultdict(Counter)
        for i, j, _ in pairs:
            name_map[(td.at[i, "tour"], td.at[i, "date"].year, td.at[i, "td_tourney"])][sack.at[j, "tourney"]] += 1
        U["tourney"] = [name_map[(t, d.year, n)].most_common(1)[0][0] if name_map.get((t, d.year, n)) else n
                        for t, d, n in zip(U["tour"], U["date"], U["td_tourney"])]
        U["round"] = U["td_round_std"]
        # resolve names to Sackmann players
        n_res = n_tot = 0
        pindex = {t: build_player_index(sack, players.get(t), t) for t in U["tour"].unique()}
        for side in ("w", "l"):
            ids, names = [], []
            for t, raw, d in zip(U["tour"], U[f"{side}_raw"], U["date"]):
                r = pindex[t].resolve_td(raw, d.strftime("%Y-%m-%d"))
                n_tot += 1
                if r:
                    n_res += 1
                    ids.append(r[0])
                    names.append(r[1])
                else:
                    nm = td_display_name(raw)
                    ids.append(nm)
                    names.append(nm)
            U[f"{side}_id"] = ids
            U[f"{side}_name"] = names
        report["td_only_names_resolved"] = (n_res, n_tot)
        for f in STAT_FIELDS:
            U[f"w_{f}"] = np.nan
            U[f"l_{f}"] = np.nan
        _derive_from_score(U)
        U["total_games_line"] = np.nan
        U["src"] = "tdata"
        frames.append(U)

    if not frames:
        return pd.DataFrame(columns=SPEC_COLUMNS)
    out = pd.concat([f.reindex(columns=SPEC_COLUMNS) for f in frames], ignore_index=True)
    return finalize(out)


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Types, defaults, ordering, and exact SPEC columns."""
    df = df.reindex(columns=SPEC_COLUMNS).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df[df["date"].notna()].copy()
    # best_of: men's Slam main draw = 5, else 3, when the source didn't say
    q = df["round"].astype(str).str.startswith("Q")
    guess = np.where((df["tour"] == "atp") & (df["level"] == "G") & ~q, 5, 3)
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(pd.Series(guess, index=df.index))
    df["best_of"] = df["best_of"].where(df["best_of"].isin([3, 5]), pd.Series(guess, index=df.index)).astype(int)
    df["retired"] = pd.to_numeric(df["retired"], errors="coerce").fillna(0).astype(int)
    df["walkover"] = pd.to_numeric(df["walkover"], errors="coerce").fillna(0).astype(int)
    df["retired"] = np.maximum(df["retired"], df["walkover"])
    df["indoor"] = pd.to_numeric(df["indoor"], errors="coerce")
    num_cols = ([f"{s}_{f}" for s in ("w", "l") for f in STAT_FIELDS]
                + ["w_games", "l_games", "w_sets", "l_sets", "w_tb_won", "l_tb_won",
                   "w_odds", "l_odds", "total_games_line"])
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in ("w_id", "l_id", "w_name", "l_name"):
        df[c] = df[c].astype(str)
    df["level"] = df["level"].fillna("O")
    ro = df["round"].map(ROUND_ORDER).fillna(50)
    df = df.assign(_ro=ro).sort_values(["date", "tour", "tourney", "_ro"], kind="stable",
                                       na_position="last").drop(columns="_ro")
    return df.reset_index(drop=True)[SPEC_COLUMNS]


# --------------------------------------------------------------------------- driver
def collect(fetcher: Fetcher, start: int, end: int, skip_itf=False, skip_sackmann=False,
            skip_tdata=False):
    """Download/parse everything.  Returns (sack, td, players, coverage)."""
    coverage: dict = defaultdict(dict)
    sack_parts, td_parts = [], []
    years = list(range(start, end + 1))
    if not skip_sackmann:
        for label, tour, tmpl in SACKMANN_SOURCES:
            if skip_itf and label == "sackmann_wta_qual_itf":
                continue
            for y in years:
                url = tmpl.format(y=y)
                b = fetcher.get(url)
                if b is None:
                    coverage[label][y] = fetcher.status.get(url, "fail").split("(")[0]
                    continue
                raw = read_csv_bytes(b)
                f = sackmann_frame(raw, tour, label) if raw is not None else pd.DataFrame()
                coverage[label][y] = len(f) if not f.empty else "bad"
                if not f.empty:
                    sack_parts.append(f)
                log(f"  {label} {y}: {coverage[label][y]}")
    if not skip_tdata:
        for label, tour, tmpls in TDATA_SOURCES:
            for y in years:
                got = None
                for tmpl in tmpls:
                    url = tmpl.format(y=y)
                    b = fetcher.get(url)
                    if b is None:
                        continue
                    got = read_excel_bytes(b)
                    if got is not None:
                        break
                if got is None:
                    coverage[label][y] = "missing"
                    continue
                f = tdata_frame(got, tour)
                coverage[label][y] = len(f) if not f.empty else "bad"
                if not f.empty:
                    td_parts.append(f)
                log(f"  {label} {y}: {coverage[label][y]}")
    players = {}
    if not skip_sackmann:
        for tour, url in PLAYER_FILES.items():
            b = fetcher.get(url)
            players[tour] = players_frame(read_csv_bytes(b)) if b else None
            coverage["players"][tour] = len(players[tour]) if players[tour] is not None else "missing"
    sack = pd.concat(sack_parts, ignore_index=True) if sack_parts else pd.DataFrame()
    td = pd.concat(td_parts, ignore_index=True) if td_parts else pd.DataFrame()
    return sack, td, players, coverage


def print_coverage(coverage: dict, start: int, end: int):
    years = list(range(start, end + 1))
    w = max([len(k) for k in coverage] + [10])
    log("\n=== Coverage (rows per source per year; 404/missing = not published) ===")
    log("source".ljust(w) + " " + " ".join(f"{y:>7}" for y in years))
    for label, row in coverage.items():
        if label == "players":
            continue
        log(label.ljust(w) + " " + " ".join(f"{str(row.get(y, '-')):>7}" for y in years))
    if "players" in coverage:
        log("players: " + ", ".join(f"{t}={n}" for t, n in coverage["players"].items()))


def print_report(df: pd.DataFrame, report: dict, td_rows: int, sack: pd.DataFrame):
    m = report.get("merge", {})
    matched = m.get("matched_strict", 0) + m.get("matched_loose", 0) + m.get("matched_swapped", 0)
    log("\n=== Merge ===")
    if td_rows:
        log(f"tennis-data rows matched to Sackmann: {matched}/{td_rows} = {matched / td_rows:.1%} "
            f"(strict {m.get('matched_strict', 0)}, loose {m.get('matched_loose', 0)}, "
            f"winner/loser swapped {m.get('matched_swapped', 0)})")
    else:
        log("no tennis-data rows")
    if not sack.empty and td_rows:
        # match rate of tour-level Sackmann rows in the years tennis-data covers
        lvl = df[(df["level"].isin(["G", "M", "A", "F"])) & ~df["round"].astype(str).str.startswith("Q")
                 & df["src"].str.contains("sackmann")]
        yrs = set(df.loc[df["src"].str.contains("tdata"), "date"].str[:4])
        lvl = lvl[lvl["date"].str[:4].isin(yrs)]
        if len(lvl):
            r = lvl["src"].eq("sackmann+tdata").mean()
            log(f"tour-level Sackmann rows (years with tennis-data) that got odds: {r:.1%} of {len(lvl)}")
    res = report.get("td_only_names_resolved")
    if res and res[1]:
        log(f"tennis-data-only names mapped to Sackmann players: {res[0]}/{res[1]} = {res[0] / res[1]:.1%}")
    log("\n=== Output ===")
    log(f"rows: {len(df)}")
    if len(df):
        log(df.groupby(["tour", "src"]).size().rename("rows").to_string())
        log("rows by year x tour:")
        log(df.assign(year=df["date"].str[:4]).groupby(["year", "tour"]).size().unstack(fill_value=0).to_string())
        log(f"with serve stats: {df['w_svpt'].notna().mean():.1%}   with odds: {df['w_odds'].notna().mean():.1%}"
            f"   with games: {df['w_games'].notna().mean():.1%}")
        log(f"date range: {df['date'].min()} .. {df['date'].max()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build data/tennis/matches.csv.gz (SPEC section 1)")
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--out", default="data/tennis/matches.csv.gz")
    ap.add_argument("--cache", default=None, help="cache raw downloads here (re-runs skip the network)")
    ap.add_argument("--local", default=None, help="read files from this mirror dir instead of HTTP")
    ap.add_argument("--skip-itf", action="store_true", help="skip wta_matches_qual_itf_* (large, no stats)")
    ap.add_argument("--no-sackmann", action="store_true")
    ap.add_argument("--no-tdata", action="store_true")
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args(argv)
    if a.end < a.start:
        ap.error("--end must be >= --start")

    fetcher = Fetcher(cache_dir=a.cache, local_dir=a.local, timeout=a.timeout, retries=a.retries)
    log(f"Fetching tennis data {a.start}-{a.end} ...")
    sack, td, players, coverage = collect(fetcher, a.start, a.end, skip_itf=a.skip_itf,
                                          skip_sackmann=a.no_sackmann, skip_tdata=a.no_tdata)
    print_coverage(coverage, a.start, a.end)
    report: dict = {}
    df = build_table(sack, td, players, report)
    print_report(df, report, len(td), sack)
    if df.empty:
        log("\nNo rows from any source: not writing the output (exit 2).")
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 -> identical data gives an identical file (no empty commits on the branch)
    df.to_csv(out, index=False,
              compression={"method": "gzip", "mtime": 0} if out.suffix == ".gz" else None)
    mb = out.stat().st_size / 1e6
    log(f"\nwrote {out} ({len(df)} rows, {mb:.1f} MB)")
    if mb > 90:
        log("::warning::matches file is over 90 MB; GitHub rejects files over 100 MB (try --skip-itf)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
