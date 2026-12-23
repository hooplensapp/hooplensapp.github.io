"""Tonight's injury report.

Source 1: the NBA's official injury report PDF (published through the day, newest wins).
Source 2 (fallback): ESPN's public injuries feed.
Fetched on every full run (a new official report comes out every 15 minutes, all night) and saved to data/injuries.csv.
Each row knows its game date and team: a midnight report can list two days, and a star who rested last night isn't out
tonight. A team that hasn't reported yet keeps the injuries (not the rest days) from its last game's report.

Out / Doubtful  -> treated as not playing (minutes and usage go to teammates)
Questionable    -> plays, but flagged in the app
"""
from __future__ import annotations

import io
import os
import re
import unicodedata

import pandas as pd
import requests

from config import DATA_DIR

HEAD = {"User-Agent": "Mozilla/5.0 (X11; CrOS x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
PDF = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
SUFFIX = r"(?:Jr\.?|Sr\.?|II|III|IV|V)"
TOK = r"[^\W\d_][^\W\d_'’\.\-]*(?:['’\.\-]+[^\W\d_]*)*"
ROW = rf"(?P<last>(?:{TOK} ){{0,3}}{TOK}(?: {SUFFIX})?), (?P<first>{TOK}(?: {TOK})?) (?P<status>{'|'.join(STATUSES)})\b"
CLUBS = {"Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI",
         "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET", "Golden State Warriors": "GSW",
         "Houston Rockets": "HOU", "Indiana Pacers": "IND", "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
         "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
         "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
         "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA",
         "Washington Wizards": "WAS"}
CLUB = "|".join(CLUBS)
PART = re.compile(rf"(?P<date>\d\d/\d\d/\d{{4}})|(?P<club>{CLUB})|(?P<none>NOT YET SUBMITTED)|(?!(?:{CLUB})){ROW}")
WAITING = "Not yet submitted"
RESTING = re.compile(r"\brest\b|management|reconditioning|trade|assignment|g league|personal|suspension", re.I)
COLS = ["player", "status", "row", "team", "game_date", "reason"]


def _slots(now: pd.Timestamp):
    """Report times to try, newest first: quarter-hour and hourly name formats."""
    t = now.floor("15min")
    for _ in range(4 * 30):  # last ~30 hours
        h12 = t.strftime("%I%p")
        yield t.strftime("%Y-%m-%d"), t.strftime("%I_%M%p")
        if t.minute == 0:
            yield t.strftime("%Y-%m-%d"), h12
        t -= pd.Timedelta(minutes=15)


def _key(name):
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().replace("-", " ").replace(".", "")
    return "".join(re.sub(r"[^a-z]", "", w) for w in n.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def known_players():
    """This and last season's players, spelled as in the game logs."""
    from fetch import load as logs
    pl = logs("player_logs")
    if pl is None:
        return []
    pl = pl.assign(d=pd.to_datetime(pl["GAME_DATE"])).sort_values("d")
    return pl[pl["d"] >= pl["d"].max() - pd.Timedelta(days=420)].drop_duplicates("PLAYER_ID", keep="last")["PLAYER_NAME"].tolist()


def parse_pdf_text(text: str) -> pd.DataFrame:
    """The PDF's text runs its columns together ("... Knee Sprain James, LeBron Out Rest ..."), so a row can start with words of
    the reason before it. A row becomes one player when 1-3 of its last-name words make a known name; otherwise
    each reading is kept (only a real player matches later). Teams that haven't reported get a WAITING row."""
    text = re.sub(r"(?<=\w)- (?=[^\W\d_])", "-", re.sub(r"\s+", " ", text))   # "Jackson- Davis"
    known = {_key(n): n for n in known_players()}
    rows, day, team, hits = [], "", "", list(PART.finditer(text))
    for i, m in enumerate(hits):
        if m["date"]:
            day, team = pd.Timestamp(m["date"]).strftime("%Y-%m-%d"), ""
        elif m["club"]:
            team = CLUBS[m["club"]]
        elif m["none"]:
            rows.append(dict(player="", status=WAITING, row=i, team=team, game_date=day, reason=""))
        else:
            nxt = hits[i + 1] if i + 1 < len(hits) else None    # the next row's last name may have swallowed our reason's end
            reason = (text[m.end(): nxt.start()] + " ".join((nxt["last"] or "").split(" ")[:-1]) if nxt else text[m.end(): m.end() + 80]).strip()
            words = m["last"].split(" ")
            suffix = words.pop() if len(words) > 1 and re.fullmatch(SUFFIX, words[-1]) else ""
            names = [" ".join([m["first"], *words[-k:], *([suffix] if suffix else [])]) for k in range(1, min(3, len(words)) + 1)]
            real = [known[_key(n)] for n in names if _key(n) in known]
            for n in real[:1] or names:
                rows.append(dict(player=n, status=m["status"], row=i, team=team, game_date=day, reason=reason))
    df = pd.DataFrame(rows, columns=COLS)
    return df[~df.duplicated(["player", "game_date", "team"], keep="last")].reset_index(drop=True)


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
            if (df["status"] != WAITING).any():
                df["source"], df["report"] = "NBA official", f"{d} {t.replace('_', ':')}"
                return df
    return None


def from_espn():
    r = requests.get(ESPN, headers=HEAD, timeout=20)
    r.raise_for_status()
    js = r.json()
    rows = []
    for team in js.get("injuries", []):
        for it in team.get("injuries", []):
            name = (it.get("athlete") or {}).get("displayName")
            st = str(it.get("status") or (it.get("type") or {}).get("description") or "")
            low = st.lower()
            st = ("Questionable" if low == "day-to-day" else "Out" if low.startswith(("out", "susp", "inj", "inactive")) else st.title())
            if name and st:
                rows.append(dict(player=name, status=st))
    df = pd.DataFrame(rows, columns=["player", "status"])
    df["source"], df["report"] = "ESPN", pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M")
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
    f = DATA_DIR / "injuries.csv"
    if "game_date" in df and f.exists():   # the report drops yesterday at midnight; teams still to report need it
        old = pd.read_csv(f, keep_default_na=False)
        if "game_date" in old:
            floor = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            df = pd.concat([df, old[(old["game_date"] < min(df["game_date"])) & (old["game_date"] >= floor)][COLS]], ignore_index=True)
            df[["source", "report"]] = df[["source", "report"]].ffill()
    df["fetched"] = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "injuries.csv", index=False)
    now = df[df["game_date"] >= df["game_date"].max()] if "game_date" in df else df
    n = (now.drop_duplicates("row") if "row" in now else now)["status"].value_counts().to_dict()
    print(f"  Injury report ({df['source'].iat[0]}, {df['report'].iat[0]}): "
          + ", ".join(f"{v} {k}" for k, v in n.items()))
    return df


def _read():
    p = DATA_DIR / "injuries.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, keep_default_na=False)
    for c in ("team", "game_date", "reason"):   # older files
        df[c] = df[c].astype(str) if c in df else ""
    return df if len(df) else None


def age_hours(now=None):
    """Hours since the report was published (its own time, not when we downloaded it). None = no readable report."""
    df = _read()
    if df is None:
        return None
    now = (now if now is not None else pd.Timestamp.now(tz="America/New_York")).tz_convert("America/New_York").tz_localize(None)
    m = re.fullmatch(r"(\d{4}-\d\d-\d\d) (\d\d)(?::(\d\d))? ?(AM|PM)?", str(df["report"].iat[0]))
    if not m:
        return None
    h = int(m[2]) % 12 + (12 if m[4] == "PM" else 0) if m[4] else int(m[2])
    return (now - (pd.Timestamp(m[1]) + pd.Timedelta(hours=h, minutes=int(m[3] or 0)))) / pd.Timedelta(hours=1)


def _slate(df, date=None):
    """The rows that count for a game date: that day's, plus known injuries of teams that haven't reported for it yet."""
    date = str(date or os.environ.get("HL_SLATE") or pd.Timestamp.now(tz="America/New_York").date())
    if not (df["game_date"] != "").any():
        return df
    day, before = df[df["game_date"] == date], df[df["game_date"] < date]
    if len(before):
        quiet = set(day[day["status"] == WAITING]["team"]) if len(day) else set(before["team"])
        last = before[before["team"].isin(quiet) & before["status"].isin(["Out", "Doubtful"]) & ~before["reason"].str.contains(RESTING)].copy()
        last = last[last["game_date"] == last.groupby("team")["game_date"].transform("max")]
        day = pd.concat([day, last], ignore_index=True)
    return day[day["status"] != WAITING]


def load(max_age_hours=20, now=None, date=None):
    """The report for a slate (default: HL_SLATE, else today), or None when it's older than max_age_hours."""
    age = age_hours(now)
    return None if age is None or age > max_age_hours else _slate(_read(), date).reset_index(drop=True)


def waiting(date):
    """Teams that haven't handed in their report for a date."""
    df = _read()
    return [] if df is None else sorted(set(df[(df["game_date"] == str(date)) & (df["status"] == WAITING)]["team"]))


def out_and_flags(date=None, now=None):
    """(names treated as OUT, {name: status} for questionable/probable)."""
    df = load(now=now, date=date)
    if df is None:
        return [], {}
    out = df[df["status"].isin(["Out", "Doubtful"])]["player"].tolist()
    flags = dict(df[df["status"].isin(["Questionable", "Probable"])][["player", "status"]].values)
    return out, flags


if __name__ == "__main__":
    update()
