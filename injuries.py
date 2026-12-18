"""Tonight's injury report.

Source 1: the NBA's official injury report PDF (published through the day, newest wins).
Source 2 (fallback): ESPN's public injuries feed.
Both are fetched on the Chromebook (home connection) and saved to data/injuries.csv,
which travels to GitHub with the rest of the data.

Out / Doubtful  -> treated as not playing (minutes and usage go to teammates)
Questionable    -> plays, but flagged in the app
"""
from __future__ import annotations

import io
import re

import pandas as pd
import requests

from config import DATA_DIR

HEAD = {"User-Agent": "Mozilla/5.0 (X11; CrOS x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
PDF = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
SUFFIX = r"(?:Jr\.|Sr\.|II|III|IV|V)"
TOK = r"[A-Z][A-Za-z'\.\-]+"
ROW = re.compile(rf"((?:{TOK} ){{0,3}}{TOK}(?: {SUFFIX})?), ({TOK}(?: {TOK})?) ({'|'.join(STATUSES)})\b")


def _slots(now: pd.Timestamp):
    """Report times to try, newest first: quarter-hour and hourly name formats."""
    t = now.floor("15min")
    for _ in range(4 * 30):  # last ~30 hours
        h12 = t.strftime("%I%p")
        yield t.strftime("%Y-%m-%d"), t.strftime("%I_%M%p")
        if t.minute == 0:
            yield t.strftime("%Y-%m-%d"), h12
        t -= pd.Timedelta(minutes=15)


def parse_pdf_text(text: str) -> pd.DataFrame:
    """The PDF's text runs columns together ("Los Angeles Lakers James, LeBron Out ..."),
    so each row yields a few candidate names (1-3 last-name words); only real players match later."""
    rows = []
    for i, (last, first, status) in enumerate(ROW.findall(re.sub(r"\s+", " ", text))):
        suf = re.search(rf" ({SUFFIX})$", last)
        sfx = f" {suf.group(1)}" if suf else ""
        toks = (last[: suf.start()] if suf else last).split(" ")
        for k in range(1, min(3, len(toks)) + 1):
            rows.append(dict(player=f"{first} {' '.join(toks[-k:])}{sfx}", status=status, row=i))
    return pd.DataFrame(rows, columns=["player", "status", "row"]).drop_duplicates("player", keep="last")


def from_nba(now=None):
    from pypdf import PdfReader
    now = now or pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    s = requests.Session()
    for d, t in _slots(now):
        url = PDF.format(d=d, t=t)
        try:
            r = s.get(url, headers=HEAD, timeout=8)
        except requests.RequestException:
            return None  # can't reach the NBA's server from here - don't keep trying
        if r.status_code in (401, 403, 429):
            return None
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(r.content)).pages)
            df = parse_pdf_text(text)
            if len(df):
                df["source"], df["report"] = "NBA official", f"{d} {t.replace('_', ':')}"
                return df
    return None


def from_espn():
    js = requests.get(ESPN, headers=HEAD, timeout=20).json()
    rows = []
    for team in js.get("injuries", []):
        for it in team.get("injuries", []):
            name = (it.get("athlete") or {}).get("displayName")
            st = str(it.get("status") or (it.get("type") or {}).get("description") or "")
            st = {"day-to-day": "Questionable"}.get(st.lower(), st.title())
            if name and st:
                rows.append(dict(player=name, status=st))
    df = pd.DataFrame(rows, columns=["player", "status"])
    df["source"], df["report"] = "ESPN", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    return df if len(df) else None


def update():
    df = None
    try:
        df = from_nba()
    except Exception as e:  # noqa: BLE001
        print("  NBA injury report unavailable:", e)
    if df is None:
        try:
            df = from_espn()
        except Exception as e:  # noqa: BLE001
            print("  ESPN injury feed unavailable:", e)
    if df is None:
        print("  No injury report found - enter players with --out if needed.")
        return None
    df["fetched"] = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "injuries.csv", index=False)
    n = (df.drop_duplicates("row") if "row" in df else df)["status"].value_counts().to_dict()
    print(f"  Injury report ({df['source'].iat[0]}, {df['report'].iat[0]}): "
          + ", ".join(f"{v} {k}" for k, v in n.items()))
    return df


def load(max_age_hours=20):
    p = DATA_DIR / "injuries.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    try:
        age = pd.Timestamp.now(tz="America/New_York").tz_localize(None) - pd.Timestamp(df["fetched"].iat[0])
        if age > pd.Timedelta(hours=max_age_hours):
            return None
    except Exception:  # noqa: BLE001
        pass
    return df


def out_and_flags():
    """(names treated as OUT, {name: status} for questionable/probable)."""
    df = load()
    if df is None:
        return [], {}
    out = df[df["status"].isin(["Out", "Doubtful"])]["player"].tolist()
    flags = dict(df[df["status"].isin(["Questionable", "Probable"])][["player", "status"]].values)
    return out, flags
