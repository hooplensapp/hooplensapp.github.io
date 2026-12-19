"""Player-name normalization and matching across tennis data sources.

Formats we have to reconcile:
  * Jeff Sackmann CSVs:     "Felix Auger Aliassime", "Alex de Minaur", "J J Wolf"
  * tennis-data.co.uk:      "Auger-Aliassime F.", "De Minaur A.", "Struff J.L.", "Wang Xiy."
  * ESPN scoreboard:        "Felix Auger-Aliassime", "Alex de Minaur"

Approach
  * ascii_fold(): strip accents (NFKD) plus a few letters NFKD can't decompose (ø, ł, ß...).
  * squash(): lowercase a-z only, so hyphens/apostrophes/spaces never matter
    ("Auger-Aliassime" == "Auger Aliassime", "O'Connell" == "OConnell").
  * A "strict key" is (squashed last name, first initial).  For a tennis-data name the
    last name is explicit.  For a "First Last" full name we don't know where the first
    name ends, so we emit one key per split point ("Pablo Carreno Busta" ->
    ("carrenobusta","p") and ("busta","p")).  Exact (first, last) is used when the
    Sackmann players file gives it.
  * "Loose keys" are (last-name component, initial) for each space/hyphen component,
    minus particles (de, van, ...), plus a reversed-order key.  They are only used where
    other constraints (tour + date window + opponent) make false positives very unlikely,
    e.g. "Ramos-Vinolas A." vs Sackmann "Albert Ramos".
  * Generational suffixes (Jr, Sr, II, III, IV) are ignored for matching.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict

SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
PARTICLES = {"de", "del", "della", "der", "di", "da", "dos", "das", "du", "la", "le",
             "van", "von", "den", "ten", "ter", "st", "mc", "mac", "al", "el", "bin", "y"}
_SPECIAL = str.maketrans({
    "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ß": "ss", "æ": "ae",
    "Æ": "AE", "œ": "oe", "Œ": "OE", "ı": "i", "þ": "th", "Þ": "Th", "ð": "d", "Ð": "D",
    "’": "'", "‘": "'", "`": "'", "´": "'",
})


def _isna(s) -> bool:
    if s is None:
        return True
    if isinstance(s, float) and math.isnan(s):
        return True
    try:
        import pandas as pd
        return bool(pd.isna(s)) if not isinstance(s, (list, tuple, set, dict)) else False
    except Exception:
        return False


def ascii_fold(s) -> str:
    """Accent-free ASCII copy of s ('' for missing)."""
    if _isna(s):
        return ""
    s = str(s).translate(_SPECIAL)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.encode("ascii", "ignore").decode("ascii")


def normalize_name(s) -> str:
    """Display form: ascii-folded, single-spaced, stripped.  Order is kept as given
    (Sackmann/ESPN are already "First Last")."""
    s = ascii_fold(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def squash(s) -> str:
    return re.sub(r"[^a-z]", "", ascii_fold(s).lower())


def _tokens(s) -> list[str]:
    """Whitespace tokens of a folded name, suffixes (Jr./III) removed."""
    toks = normalize_name(s).replace(",", " ").split()
    # case-sensitive so a first-name abbreviation like "Iv." is not mistaken for "IV"
    return [t for t in toks if t.rstrip(".") not in _SUFFIX_FORMS or len(toks) <= 1]


_SUFFIX_FORMS = {"Jr", "JR", "jr", "Sr", "SR", "sr", "II", "III", "IV"}


def _components(tokens: list[str]) -> list[str]:
    """Squashed space/hyphen components, particles and 1-letter bits dropped."""
    out = []
    for t in tokens:
        for part in re.split(r"[-\s]+", t):
            q = squash(part)
            if len(q) >= 2 and q not in PARTICLES:
                out.append(q)
    return out


def first_parts(first: str) -> list[str]:
    """'Jan-Lennard' -> ['jan','lennard'];  'J J' -> ['j','j']."""
    return [squash(p) for p in re.split(r"[-\s.]+", ascii_fold(first)) if squash(p)]


# ---------------------------------------------------------------- tennis-data names
def parse_td_name(name) -> dict:
    """Parse a tennis-data.co.uk name ("De Minaur A.", "Struff J.L.", "Wang Xiy.",
    "Zhang Shuai").  Returns dict(last=[tokens], key=(squashed_last, initial),
    abbrev=[letter groups], loose=set of keys)."""
    toks = _tokens(name)
    if not toks:
        return {"last": [], "key": ("", ""), "abbrev": [], "loose": set()}
    if len(toks) == 1:
        last, first = toks, []
    else:
        # last token is always the first-name part in tennis-data ("Nadal R.", "Zhang Shuai")
        last, first = toks[:-1], [toks[-1]]
        # "Del Potro J. M." -> pull extra single-letter initials into the first-name part
        while len(last) > 1 and re.fullmatch(r"[A-Za-z]\.", last[-1]):
            first.insert(0, last.pop())
    abbrev = []
    for f in first:
        abbrev += [squash(p) for p in re.split(r"[.\-\s]+", f) if squash(p)]
    initial = abbrev[0][0] if abbrev else ""
    last_sq = squash("".join(last))
    loose = {(c, initial) for c in _components(last)}
    return {"last": last, "key": (last_sq, initial), "abbrev": abbrev, "loose": loose}


def abbrev_compatible(abbrev: list[str], first_name: str) -> bool:
    """Does tennis-data's first-name abbreviation fit a full first name?
    ['xiy'] fits 'Xiyu';  ['j','l'] fits 'Jan-Lennard';  ['shuai'] fits 'Shuai'."""
    if not abbrev:
        return True
    fp = first_parts(first_name)
    if not fp:
        return False
    if len(abbrev) == 1:
        return "".join(fp).startswith(abbrev[0])
    return all(i < len(fp) and fp[i].startswith(a) for i, a in enumerate(abbrev))


# ---------------------------------------------------------------- full names
def full_name_keys(name, first: str | None = None, last: str | None = None) -> tuple[set, set]:
    """(strict keys, loose keys) for a "First Last" name.  If the exact first/last
    split is known (Sackmann players file) only that split is a strict key."""
    if first is not None and last is not None and (squash(first) or squash(last)):
        f, l = squash(first), squash(last)
        strict = {(l, f[:1])}
        loose = {(c, f[:1]) for c in _components(_tokens(last))}
        return strict, loose
    toks = _tokens(name)
    strict, loose = set(), set()
    if len(toks) == 1:
        strict.add((squash(toks[0]), ""))
        return strict, loose
    for k in range(1, len(toks)):
        f, l = toks[:k], toks[k:]
        ini = squash(f[0])[:1]
        strict.add((squash("".join(l)), ini))
        for c in _components(l):
            loose.add((c, ini))
    # reversed order ("Zhang Shuai" written family-name first)
    loose.add((squash(toks[0]), squash(toks[-1])[:1]))
    return strict, loose


def split_first(name, last_key: str) -> str:
    """Given a full name and the squashed last name that matched, return the first-name
    part (used for abbreviation checks)."""
    toks = _tokens(name)
    for k in range(1, len(toks)):
        if squash("".join(toks[k:])) == last_key:
            return " ".join(toks[:k])
    return " ".join(toks[:1])


# ---------------------------------------------------------------- player index
class PlayerIndex:
    """Maps tennis-data / ESPN names to Sackmann (id, "First Last") for one tour.

    Players seen in match files ("active") win over players-file-only entries.  When
    several candidates share a key the first-name abbreviation narrows them down, then
    the candidate whose match activity is closest in time to the match date wins."""

    def __init__(self):
        self.strict = defaultdict(set)
        self.loose = defaultdict(set)
        self.full = defaultdict(set)          # squashed full name -> ids
        self.info: dict[str, dict] = {}

    def add(self, pid, name, first=None, last=None, date=None, from_matches=True):
        if _isna(pid) or _isna(name) or not str(name).strip():
            return
        pid = str(pid)
        disp = normalize_name(name)
        inf = self.info.get(pid)
        if inf is None:
            inf = self.info[pid] = {"name": disp, "first": first, "n": 0,
                                    "dmin": None, "dmax": None, "active": False}
        if from_matches:
            inf["active"] = True
            inf["n"] += 1
            inf["name"] = disp            # latest spelling in match files wins
            if date is not None and not _isna(date):
                d = str(date)[:10]
                inf["dmin"] = d if inf["dmin"] is None or d < inf["dmin"] else inf["dmin"]
                inf["dmax"] = d if inf["dmax"] is None or d > inf["dmax"] else inf["dmax"]
        elif first is not None and inf.get("first") is None:
            inf["first"] = first
        s, l = full_name_keys(disp, first, last)
        for k in s:
            self.strict[k].add(pid)
        for k in l:
            self.loose[k].add(pid)
        self.full[squash(disp)].add(pid)

    def add_matches(self, df, date_col="date"):
        """Bulk add from a frame with w_id/w_name/l_id/l_name (+ date)."""
        dates = df[date_col].astype(str).tolist() if date_col in df else [None] * len(df)
        for side in ("w", "l"):
            for pid, nm, d in zip(df[f"{side}_id"].tolist(), df[f"{side}_name"].tolist(), dates):
                self.add(pid, nm, date=d)

    # -- resolution helpers
    def _first_name(self, pid, last_key):
        inf = self.info[pid]
        if inf.get("first"):
            return inf["first"]
        return split_first(inf["name"], last_key)

    @staticmethod
    def _date_dist(inf, date):
        if not date or inf["dmin"] is None:
            return 10 ** 6
        d = str(date)[:10]
        if inf["dmin"] <= d <= inf["dmax"]:
            return 0
        import datetime as _dt
        a = _dt.date.fromisoformat(d)
        lo = _dt.date.fromisoformat(inf["dmin"])
        hi = _dt.date.fromisoformat(inf["dmax"])
        return min(abs((a - lo).days), abs((a - hi).days))

    def _pick(self, cands, date, last_key, abbrev):
        if not cands:
            return None
        cands = list(cands)
        if abbrev and len(cands) > 1:
            fit = [c for c in cands if abbrev_compatible(abbrev, self._first_name(c, last_key))]
            if fit:
                cands = fit
        if len(cands) == 1:
            return cands[0]
        active = [c for c in cands if self.info[c]["active"]]
        if not active:
            return None                      # several never-seen players: ambiguous
        scored = sorted(active, key=lambda c: (self._date_dist(self.info[c], date), -self.info[c]["n"]))
        best, second = scored[0], scored[1] if len(scored) > 1 else None
        if second is not None:
            b = (self._date_dist(self.info[best], date), -self.info[best]["n"])
            s = (self._date_dist(self.info[second], date), -self.info[second]["n"])
            if b == s:
                return None
        return best

    def resolve_td(self, td_name, date=None):
        """tennis-data name -> (id, "First Last") or None."""
        p = parse_td_name(td_name)
        last_key, ini = p["key"]
        if not last_key:
            return None
        strict = self.strict.get((last_key, ini), set())
        for pool in ([c for c in strict if self.info[c]["active"]], strict):
            pid = self._pick(pool, date, last_key, p["abbrev"])
            if pid:
                return pid, self.info[pid]["name"]
        # loose: only accept a unique active candidate whose first name fits
        loose = set()
        for k in p["loose"]:
            loose |= {c for c in self.loose.get(k, ()) if self.info[c]["active"]}
        if p["abbrev"]:
            loose = {c for c in loose
                     if abbrev_compatible(p["abbrev"], self.info[c].get("first") or self.info[c]["name"].split(" ")[0])}
        if len(loose) == 1:
            pid = loose.pop()
            return pid, self.info[pid]["name"]
        return None

    def resolve_full(self, name, date=None):
        """'First Last' (ESPN) -> (id, name) or None."""
        q = squash(name)
        ids = self.full.get(q, set())
        pick = self._pick(ids, date, "", [])
        if pick:
            return pick, self.info[pick]["name"]
        strict, _ = full_name_keys(name)
        toks = _tokens(name)
        cands = set()
        for k in strict:
            cands |= {c for c in self.strict.get(k, ()) if self.info[c]["active"]}
        if cands:
            first = toks[0] if toks else ""
            fit = {c for c in cands if squash(self.info[c]["name"]).startswith(squash(first)[:3])}
            pick = self._pick(fit or cands, date, "", [])
            if pick:
                return pick, self.info[pick]["name"]
        return None


def td_display_name(td_name) -> str:
    """Fallback display for an unresolved tennis-data name: 'Nadal R.' -> 'R. Nadal'
    (consistent for the same input; still ascii-folded)."""
    p = parse_td_name(td_name)
    last = " ".join(p["last"])
    if not p["abbrev"]:
        return normalize_name(last)
    toks = _tokens(td_name)
    first = toks[len(p["last"]):]
    return normalize_name(" ".join(first) + " " + last)
