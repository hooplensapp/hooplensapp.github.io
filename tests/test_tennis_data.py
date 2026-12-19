"""Offline tests for the tennis data layer (no network).

    python3 tests/test_tennis_data.py
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tennis import fetch_data as fd  # noqa: E402
from tennis import live  # noqa: E402
from tennis.names import (PlayerIndex, abbrev_compatible, full_name_keys,  # noqa: E402
                          normalize_name, parse_td_name, td_display_name)

FIX = ROOT / "tests" / "fixtures"
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# Literal copy of SPEC.md section 1 so a drift in SPEC_COLUMNS is caught.
SPEC_LITERAL = [
    "date", "tour", "tourney", "level", "surface", "indoor", "best_of", "round",
    "w_name", "l_name", "w_id", "l_id", "score", "retired", "walkover",
    "w_ace", "w_df", "w_svpt", "w_first_in", "w_first_won", "w_second_won", "w_sv_gms",
    "w_bp_saved", "w_bp_faced",
    "l_ace", "l_df", "l_svpt", "l_first_in", "l_first_won", "l_second_won", "l_sv_gms",
    "l_bp_saved", "l_bp_faced",
    "w_games", "l_games", "w_sets", "l_sets", "w_tb_won", "l_tb_won",
    "w_odds", "l_odds", "odds_src", "total_games_line", "src",
]


# ============================================================ score parsing
def _sc(s):
    p = fd.parse_score(s)
    return (p["w_games"], p["l_games"], p["w_sets"], p["l_sets"], p["w_tb_won"], p["l_tb_won"],
            p["retired"], p["walkover"])


@test
def score_normal():
    assert _sc("6-3 6-4") == (12, 7, 2, 0, 0, 0, 0, 0)
    assert _sc("3-6 6-1 6-2") == (15, 9, 2, 1, 0, 0, 0, 0)


@test
def score_tiebreaks():
    assert _sc("7-6(4) 3-6 6-3") == (16, 15, 2, 1, 1, 0, 0, 0)
    # loser wins the first-set breaker; super-TB style "(10-8)" points notation
    assert _sc("6-7(5) 7-6(10-8) 6-4") == (19, 17, 2, 1, 1, 1, 0, 0)
    # 7-6 with no points recorded still counts as a tiebreak
    assert _sc("7-6 7-6") == (14, 12, 2, 0, 2, 0, 0, 0)
    # space before the parenthesis
    assert _sc("7-6 (3) 6-4") == (13, 10, 2, 0, 1, 0, 0, 0)
    # match tiebreak in brackets = one game + one set + one tiebreak
    assert _sc("6-4 3-6 [10-8]") == (10, 10, 2, 1, 1, 0, 0, 0)


@test
def score_retired():
    assert _sc("6-3 2-1 RET") == (8, 4, 1, 0, 0, 0, 1, 0)
    # retirement right after a completed tiebreak set: that set counts
    assert _sc("6-7(3) 7-6(5) RET") == (13, 13, 1, 1, 1, 1, 1, 0)
    assert _sc("RET") == (0, 0, 0, 0, 0, 0, 1, 0)
    assert _sc("6-4 6-7(2) 3-0 DEF")[6] == 1
    assert _sc("6-2 Def.")[6] == 1
    assert _sc("4-1 Played and unfinished")[6] == 1


@test
def score_walkover():
    for s in ("W/O", "w/o", "Walkover"):
        g = _sc(s)
        assert g[6] == 1 and g[7] == 1, s
        assert all(nan(x) for x in g[:6]), s


@test
def score_best_of_5():
    assert _sc("4-6 6-7(5) 7-5 6-4 7-6(10-6)") == (30, 28, 3, 2, 1, 1, 0, 0)
    assert _sc("6-4 3-6 6-7(4) 7-5 13-11") == (35, 33, 3, 2, 0, 1, 0, 0)  # old advantage 5th
    assert _sc("6-1 6-2 6-3") == (18, 6, 3, 0, 0, 0, 0, 0)


@test
def score_missing():
    for s in (None, np.nan, "", "  "):
        g = _sc(s)
        assert all(nan(x) for x in g[:6]) and g[6] == 0 and g[7] == 0


@test
def td_score_string():
    assert fd._td_score_string([6, 7, np.nan], [4, 6, np.nan], False, False) == "6-4 7-6"
    assert fd._td_score_string([6, 2.0], [3, 1.0], True, False) == "6-3 2-1 RET"
    assert fd._td_score_string([np.nan], [np.nan], True, True) == "W/O"


# ============================================================ names
@test
def name_normalization():
    assert normalize_name("Félix  Auger-Aliassime ") == "Felix Auger-Aliassime"
    assert normalize_name("Iga Świątek") == "Iga Swiatek"
    assert normalize_name("Holger Vitus Nødskov Rune") == "Holger Vitus Nodskov Rune"
    assert normalize_name("Hubert Hurkacz") == "Hubert Hurkacz"
    assert normalize_name("Daniel Elahi Galán") == "Daniel Elahi Galan"
    assert normalize_name(np.nan) == ""


@test
def td_name_parsing():
    p = parse_td_name("Auger-Aliassime F.")
    assert p["key"] == ("augeraliassime", "f") and ("aliassime", "f") in p["loose"]
    assert parse_td_name("De Minaur A.")["key"] == ("deminaur", "a")
    assert parse_td_name("Carreno Busta P.")["key"] == ("carrenobusta", "p")
    assert parse_td_name("Bautista Agut R.")["key"] == ("bautistaagut", "r")
    assert parse_td_name("Wong C.")["key"] == ("wong", "c")
    assert parse_td_name("Struff J.L.")["abbrev"] == ["j", "l"]
    assert parse_td_name("Wang Xiy.")["abbrev"] == ["xiy"]
    assert parse_td_name("Del Potro J. M.")["key"] == ("delpotro", "j")
    assert parse_td_name("Zhang Shuai")["key"] == ("zhang", "s")
    assert parse_td_name("O'Connell C.")["key"] == ("oconnell", "c")
    assert parse_td_name("Mello Jr. R.")["key"] == ("mello", "r")
    assert td_display_name("Nadal R.") == "R. Nadal"


@test
def full_name_key_generation():
    s, _ = full_name_keys("Pablo Carreno Busta")
    assert ("carrenobusta", "p") in s and ("busta", "p") in s
    s, _ = full_name_keys("Felix Auger Aliassime")
    assert ("augeraliassime", "f") in s
    s, _ = full_name_keys("Alex de Minaur")
    assert ("deminaur", "a") in s
    s, _ = full_name_keys("Ricardo Mello Jr.")
    assert ("mello", "r") in s
    s, l = full_name_keys("Alex", first="Alex", last="De Minaur")
    assert s == {("deminaur", "a")}
    assert abbrev_compatible(["j", "l"], "Jan-Lennard") and abbrev_compatible(["xiy"], "Xiyu")
    assert not abbrev_compatible(["xiy"], "Xinyu")


def _atp_index():
    idx = PlayerIndex()
    act = [("106421", "Felix Auger Aliassime"), ("200282", "Alex De Minaur"),
           ("105077", "Pablo Carreno Busta"), ("104925", "Roberto Bautista Agut"),
           ("209950", "Chak Lam Coleman Wong"), ("105053", "Jan Lennard Struff"),
           ("104745", "Rafael Nadal"), ("105138", "Albert Ramos"), ("126000", "J J Wolf"),
           ("106000", "Christopher Oconnell"), ("106001", "Mackenzie McDonald"),
           ("103000", "Ricardo Mello Jr.")]
    for pid, nm in act:
        idx.add(pid, nm, date="2023-05-01")
    # an older Wong C. active long ago + a never-active one from the players file
    idx.add("100500", "Chris Wong", date="2001-03-01")
    idx.add("100501", "Carl Wong", first="Carl", last="Wong", from_matches=False)
    return idx


@test
def matcher_tricky_names():
    idx = _atp_index()
    cases = {"Auger-Aliassime F.": "106421", "De Minaur A.": "200282",
             "Carreno Busta P.": "105077", "Bautista Agut R.": "104925",
             "Struff J.L.": "105053", "Nadal R.": "104745", "Ramos-Vinolas A.": "105138",
             "Wolf J.J.": "126000", "O'Connell C.": "106000", "Mcdonald M.": "106001",
             "Mello R.": "103000"}
    for td, pid in cases.items():
        r = idx.resolve_td(td, "2023-06-01")
        assert r is not None and r[0] == pid, (td, r)
    assert idx.resolve_td("De Minaur A.", "2023-06-01")[1] == "Alex De Minaur"
    # Wong C.: the active-in-2024 player wins over the 2001 one and the players-file one
    assert idx.resolve_td("Wong C.", "2024-01-10")[0] == "209950"
    assert idx.resolve_td("Wong C.", "2001-04-01")[0] == "100500"
    assert idx.resolve_td("Nobody X.", "2023-06-01") is None
    # ESPN-style full names
    assert idx.resolve_full("Félix Auger-Aliassime")[0] == "106421"
    assert idx.resolve_full("Alex de Minaur")[0] == "200282"


@test
def matcher_wta_abbreviations():
    idx = PlayerIndex()
    idx.add("1", "Xiyu Wang", date="2023-01-01")
    idx.add("2", "Xinyu Wang", date="2023-01-01")
    idx.add("3", "Su Wei Hsieh", date="2023-01-01")
    idx.add("4", "Shuai Zhang", date="2023-01-01")
    assert idx.resolve_td("Wang Xiy.", "2023-02-01")[0] == "1"
    assert idx.resolve_td("Wang Xin.", "2023-02-01")[0] == "2"
    assert idx.resolve_td("Wang X.", "2023-02-01") is None     # genuinely ambiguous
    assert idx.resolve_td("Hsieh S.W.", "2023-02-01")[0] == "3"
    assert idx.resolve_td("Zhang S.", "2023-02-01")[0] == "4"


# ============================================================ fixtures: Sackmann + tennis-data
SACK_COLS = ["tourney_id", "tourney_name", "surface", "draw_size", "tourney_level", "tourney_date",
             "match_num", "winner_id", "winner_seed", "winner_entry", "winner_name", "winner_hand",
             "winner_ht", "winner_ioc", "winner_age", "loser_id", "loser_seed", "loser_entry",
             "loser_name", "loser_hand", "loser_ht", "loser_ioc", "loser_age", "score", "best_of",
             "round", "minutes", "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
             "w_SvGms", "w_bpSaved", "w_bpFaced", "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon",
             "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced", "winner_rank", "winner_rank_points",
             "loser_rank", "loser_rank_points"]


def _sack_row(tname, surf, lvl, date, wid, wname, lid, lname, score, bo, rnd, stats=None):
    r = dict.fromkeys(SACK_COLS, "")
    r.update(tourney_id=f"2024-{tname[:3]}", tourney_name=tname, surface=surf, tourney_level=lvl,
             tourney_date=date, winner_id=wid, winner_name=wname, loser_id=lid, loser_name=lname,
             score=score, best_of=str(bo), round=rnd)
    st = stats or [10, 2, 80, 50, 40, 15, 12, 3, 4, 5, 3, 85, 55, 35, 14, 12, 6, 9]
    for k, v in zip(["w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon", "w_SvGms",
                     "w_bpSaved", "w_bpFaced", "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon",
                     "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced"], st):
        r[k] = str(v)
    return r


def sack_atp_2024():
    rows = [
        _sack_row("Australian Open", "Hard", "G", "20240115", "106421", "Félix Auger Aliassime",
                  "200282", "Alex De Minaur", "7-6(4) 3-6 6-3 6-4", 5, "R64"),
        _sack_row("Australian Open", "Hard", "G", "20240115", "105077", "Pablo Carreno Busta",
                  "104925", "Roberto Bautista Agut", "6-3 2-1 RET", 5, "R128"),
        _sack_row("Australian Open", "Hard", "G", "20240115", "209950", "Chak Lam Coleman Wong",
                  "105053", "Jan Lennard Struff", "W/O", 5, "R128", stats=[""] * 18),
        # in Sackmann but not in tennis-data (Davis Cup): stays with NaN odds
        _sack_row("Davis Cup WG", "Hard", "D", "20240202", "104745", "Rafael Nadal",
                  "105138", "Albert Ramos", "6-4 6-4", 3, "RR"),
        # sources disagree on the winner -> matched in the swapped pass
        _sack_row("Australian Open", "Hard", "G", "20240115", "126000", "J J Wolf",
                  "106000", "Christopher Oconnell", "6-4 6-4 6-4", 5, "R128"),
        # Ramos-Vinolas in tennis-data vs Albert Ramos here -> loose pass
        _sack_row("Brisbane International", "Hard", "A", "20240101", "105138", "Albert Ramos",
                  "104745", "Rafael Nadal", "6-4 7-6(2)", 3, "R32"),
    ]
    return pd.DataFrame(rows, columns=SACK_COLS)


def td_atp_2024():
    cols = ["ATP", "Location", "Tournament", "Date", "Series", "Court", "Surface", "Round",
            "Best of", "Winner", "Loser", "WRank", "LRank", "W1", "L1", "W2", "L2", "W3", "L3",
            "W4", "L4", "W5", "L5", "Wsets", "Lsets", "Comment", "B365W", "B365L", "PSW", "PSL",
            "MaxW", "MaxL", "AvgW", "AvgL"]
    d = pd.Timestamp
    rows = [
        [1, "Melbourne", "Australian Open", d("2024-01-17"), "Grand Slam", "Outdoor", "Hard",
         "2nd Round", 5, "Auger-Aliassime F.", "De Minaur A.", 20, 10, 7, 6, 3, 6, 6, 3, 6, 4,
         None, None, 3, 1, "Completed", 2.2, 1.7, 2.25, 1.72, 2.4, 1.8, 2.2, 1.7],
        [1, "Melbourne", "Australian Open", d("2024-01-14"), "Grand Slam", "Outdoor", "Hard",
         "1st Round", 5, "Carreno Busta P.", "Bautista Agut R.", 30, 40, 6, 3, 2, 1, None, None,
         None, None, None, None, 1, 0, "Retired", None, None, None, None, None, None, 1.9, 1.9],
        [1, "Melbourne", "Australian Open", d("2024-01-15"), "Grand Slam", "Outdoor", "Hard",
         "1st Round", 5, "Wong C.", "Struff J.L.", 200, 25, None, None, None, None, None, None,
         None, None, None, None, None, None, "Walkover", None, None, None, None, None, None, None, None],
        # tennis-data says O'Connell won, Sackmann says Wolf
        [1, "Melbourne", "Australian Open", d("2024-01-15"), "Grand Slam", "Outdoor", "Hard",
         "1st Round", 5, "O'Connell C.", "Wolf J.J.", 60, 50, 4, 6, 4, 6, 4, 6, None, None,
         None, None, 0, 3, "Completed", 3.0, 1.4, 3.1, 1.41, 3.3, 1.45, 3.0, 1.4],
        # a 3rd/4th round row so "2nd Round" maps to R64 in a 4-round Slam draw
        [1, "Melbourne", "Australian Open", d("2024-01-20"), "Grand Slam", "Outdoor", "Hard",
         "4th Round", 5, "Nadal R.", "Bautista Agut R.", 5, 40, 6, 1, 6, 2, 6, 3, None, None,
         None, None, 3, 0, "Completed", 1.2, 4.5, 1.21, 4.6, 1.25, 4.8, 1.2, 4.4],
        [2, "Brisbane", "Brisbane International", d("2024-01-02"), "ATP250", "Outdoor", "Hard",
         "1st Round", 3, "Ramos-Vinolas A.", "Nadal R.", 60, 600, 6, 4, 7, 6, None, None, None,
         None, None, None, 2, 0, "Completed", 3.5, 1.3, 3.6, 1.32, 3.9, 1.35, 3.5, 1.3],
        # tennis-data only, unknown player stays with a consistent fallback name/id
        [3, "Hong Kong", "Bank of China Hong Kong Tennis Open", d("2024-01-03"), "ATP250", "Indoor",
         "Hard", "1st Round", 3, "Nadal R.", "Newguy Q.", 600, 300, 7, 6, 6, 7, 7, 6, None, None,
         None, None, 2, 1, "Completed", 1.5, 2.5, 1.55, 2.6, 1.6, 2.7, 1.5, 2.5],
    ]
    return pd.DataFrame(rows, columns=cols)


def players_atp():
    return pd.DataFrame({
        "player_id": ["104745", "106421", "200282", "105077", "104925", "209950", "105053",
                      "105138", "126000", "106000"],
        "name_first": ["Rafael", "Felix", "Alex", "Pablo", "Roberto", "Chak Lam Coleman", "Jan Lennard",
                       "Albert", "J J", "Christopher"],
        "name_last": ["Nadal", "Auger Aliassime", "De Minaur", "Carreno Busta", "Bautista Agut", "Wong",
                      "Struff", "Ramos", "Wolf", "Oconnell"],
        "hand": "R", "dob": "", "ioc": "", "height": "", "wikidata_id": ""})


def _xlsx_bytes(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


@test
def xlsx_parsing():
    raw = fd.read_excel_bytes(_xlsx_bytes(td_atp_2024()))
    assert raw is not None and len(raw) == 7
    t = fd.tdata_frame(raw, "atp")
    assert len(t) == 7
    r0 = t.iloc[0]
    assert r0["date"] == pd.Timestamp("2024-01-17") and r0["level"] == "G" and r0["indoor"] == 0
    assert r0["score"] == "7-6 3-6 6-3 6-4" and r0["odds_src"] == "pinnacle"
    assert r0["w_odds"] == 2.25 and r0["l_odds"] == 1.72 and r0["td_round_std"] == "R64"
    r1 = t.iloc[1]
    assert r1["score"] == "6-3 2-1 RET" and r1["retired"] == 1 and r1["odds_src"] == "avg"
    assert r1["td_round_std"] == "R128"
    r2 = t.iloc[2]
    assert r2["score"] == "W/O" and r2["walkover"] == 1 and nan(r2["w_odds"])
    # only "1st Round" exists for this event in the fixture -> treated as a 16 draw (1st Round, then QF)
    assert t.iloc[6]["indoor"] == 1 and t.iloc[6]["level"] == "A" and t.iloc[6]["td_round_std"] == "R16"
    # HTML error page served with 200 -> None, not a crash
    assert fd.read_excel_bytes(b"<html>404</html>") is None
    assert fd.read_excel_bytes(b"") is None
    # Excel serial numbers / dd/mm/yyyy strings / real dates all parse
    got = fd.excel_dates(pd.Series([45306, "17/01/2024", pd.Timestamp("2024-01-17"), None], dtype=object))
    assert [str(x)[:10] for x in got] == ["2024-01-15", "2024-01-17", "2024-01-17", "NaT"], got
    got = fd.excel_dates(pd.Series(pd.to_datetime(["2024-01-17", None])))
    assert str(got.iloc[0])[:10] == "2024-01-17" and pd.isna(got.iloc[1])
    # level mapping
    assert [fd.td_level(s) for s in ["Grand Slam", "Masters 1000", "ATP500", "ATP250", "Masters Cup",
                                       "WTA1000", "WTA500", "Premier Mandatory", "International", "WTA125"]] \
        == ["G", "M", "A", "A", "F", "M", "A", "M", "A", "C"]


def _build(report=None):
    sack = fd.sackmann_frame(sack_atp_2024(), "atp", "sackmann_atp")
    td = fd.tdata_frame(fd.read_excel_bytes(_xlsx_bytes(td_atp_2024())), "atp")
    players = {"atp": fd.players_frame(players_atp())}
    return fd.build_table(sack, td, players, report if report is not None else {})


@test
def merge_schema_and_rows():
    rep = {}
    df = _build(rep)
    assert list(df.columns) == SPEC_LITERAL == fd.SPEC_COLUMNS
    m = rep["merge"]
    assert m["matched_strict"] == 3 and m["matched_loose"] == 1 and m["matched_swapped"] == 1, m
    # 6 Sackmann rows + 2 tennis-data-only rows (Nadal-Bautista R16, Hong Kong)
    assert len(df) == 8, len(df)
    a = df[df["w_name"] == "Felix Auger Aliassime"].iloc[0]
    assert a["date"] == "2024-01-17" and a["src"] == "sackmann+tdata" and a["w_id"] == "106421"
    assert a["l_name"] == "Alex De Minaur" and a["w_odds"] == 2.25 and a["odds_src"] == "pinnacle"
    assert a["w_ace"] == 10 and a["l_bp_faced"] == 9 and a["indoor"] == 0 and a["best_of"] == 5
    assert (a["w_games"], a["l_games"], a["w_sets"], a["l_sets"], a["w_tb_won"], a["l_tb_won"]) == (22, 19, 3, 1, 1, 0)
    assert a["round"] == "R64" and a["level"] == "G" and a["surface"] == "Hard"
    r = df[df["w_name"] == "Pablo Carreno Busta"].iloc[0]
    assert r["retired"] == 1 and r["walkover"] == 0 and r["w_odds"] == 1.9 and r["odds_src"] == "avg"
    w = df[df["w_name"] == "Chak Lam Coleman Wong"].iloc[0]
    assert w["walkover"] == 1 and w["retired"] == 1 and nan(w["w_games"]) and w["src"] == "sackmann+tdata"
    # swapped: Sackmann result kept (Wolf won), odds flipped to Wolf's price
    s = df[df["w_name"] == "J J Wolf"].iloc[0]
    assert s["src"] == "sackmann+tdata" and s["w_odds"] == 1.41 and s["l_odds"] == 3.1
    assert s["w_games"] == 18 and s["l_games"] == 12
    # loose pass
    b = df[df["tourney"] == "Brisbane International"].iloc[0]
    assert b["w_name"] == "Albert Ramos" and b["w_odds"] == 3.6 and b["date"] == "2024-01-02"
    # Sackmann-only row: stats, no odds; indoor unknown
    dc = df[df["tourney"] == "Davis Cup WG"].iloc[0]
    assert dc["src"] == "sackmann" and nan(dc["w_odds"]) and dc["w_svpt"] == 80 and dc["level"] == "D"
    assert nan(dc["odds_src"]) and dc["date"] == "2024-02-02" and nan(dc["indoor"])
    # tennis-data-only: names mapped to Sackmann ids/full names, no stats, odds kept
    t = df[(df["src"] == "tdata") & (df["tourney"] == "Australian Open")].iloc[0]
    assert t["w_name"] == "Rafael Nadal" and t["w_id"] == "104745"
    assert t["l_name"] == "Roberto Bautista Agut" and t["l_id"] == "104925"
    assert nan(t["w_ace"]) and t["w_odds"] == 1.21 and t["tourney"] == "Australian Open"
    assert (t["w_games"], t["l_games"], t["w_sets"]) == (18, 6, 3)
    hk = df[df["tourney"].str.contains("Hong Kong")].iloc[0]
    assert hk["w_id"] == "104745" and hk["l_name"] == "Q. Newguy" and hk["l_id"] == "Q. Newguy"
    assert hk["indoor"] == 1 and hk["best_of"] == 3 and hk["w_tb_won"] == 2 and hk["l_tb_won"] == 1
    # types
    assert df["best_of"].dtype.kind == "i" and df["retired"].dtype.kind == "i"
    assert df["w_odds"].dtype.kind == "f" and set(df["tour"]) == {"atp"}
    assert df["date"].is_monotonic_increasing
    assert rep["td_only_names_resolved"] == (3, 4)


@test
def sackmann_frame_handles_junk():
    raw = sack_atp_2024()
    raw.loc[0, "tourney_date"] = "notadate"
    raw.loc[1, "winner_name"] = np.nan
    f = fd.sackmann_frame(raw, "atp", "x")
    assert len(f) == 4
    assert fd.sackmann_frame(pd.DataFrame(), "atp", "x").empty
    assert fd.sack_level("wta", "PM") == "M" and fd.sack_level("wta", "I") == "A"
    assert fd.sack_level("wta", "25") == "O" and fd.sack_level("atp", "C") == "C"


@test
def empty_sources():
    df = fd.build_table(pd.DataFrame(), pd.DataFrame(), {}, {})
    assert list(df.columns) == SPEC_LITERAL and df.empty
    # only tennis-data
    td = fd.tdata_frame(fd.read_excel_bytes(_xlsx_bytes(td_atp_2024())), "atp")
    df = fd.build_table(pd.DataFrame(), td, {}, {})
    assert len(df) == 7 and set(df["src"]) == {"tdata"} and list(df.columns) == SPEC_LITERAL
    # only Sackmann
    sk = fd.sackmann_frame(sack_atp_2024(), "atp", "s")
    df = fd.build_table(sk, pd.DataFrame(), {}, {})
    assert len(df) == 6 and set(df["src"]) == {"sackmann"} and df["w_odds"].isna().all()
    # every tennis-data row matched -> empty tennis-data-only part must not break
    td_all = td.iloc[[0, 1]].reset_index(drop=True)
    df = fd.build_table(sk, td_all, {}, {})
    assert len(df) == 6 and (df["src"] == "sackmann+tdata").sum() == 2


# ============================================================ download layer
class _Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content


class _Sess:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def get(self, url, timeout=None):
        self.calls += 1
        x = self.script.pop(0)
        if isinstance(x, Exception):
            raise x
        return x


@test
def fetcher_retries_and_404():
    f = fd.Fetcher(session=_Sess([_Resp(404)]), sleep=lambda s: None)
    assert f.get("https://x.org/a.csv") is None and f._session.calls == 1
    f = fd.Fetcher(session=_Sess([_Resp(500), _Resp(200, b"ok")]), sleep=lambda s: None)
    assert f.get("https://x.org/a.csv") == b"ok" and f._session.calls == 2
    f = fd.Fetcher(session=_Sess([TimeoutError("t")] * 3), sleep=lambda s: None)
    assert f.get("https://x.org/a.csv") is None and f._session.calls == 3
    assert f.status["https://x.org/a.csv"] == "fail"
    with tempfile.TemporaryDirectory() as d:
        f = fd.Fetcher(cache_dir=d, session=_Sess([_Resp(200, b"abc")]), sleep=lambda s: None)
        assert f.get("https://x.org/p/a.csv") == b"abc"
        f2 = fd.Fetcher(cache_dir=d, session=_Sess([]), sleep=lambda s: None)
        assert f2.get("https://x.org/p/a.csv") == b"abc"      # served from cache


@test
def cli_end_to_end_local_mirror():
    """Full CLI run against a local mirror: 2024 present, 2025 missing everywhere."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def put(url, data):
            p = d / fd.url_to_relpath(url)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

        put(fd.SACK_ATP + "atp_matches_2024.csv", sack_atp_2024().to_csv(index=False).encode())
        put(fd.SACK_ATP + "atp_players.csv", players_atp().to_csv(index=False).encode())
        put(fd.TDATA + "2024/2024.xlsx", _xlsx_bytes(td_atp_2024()))
        # an HTML page where the WTA xlsx should be: must be skipped, not crash
        put(fd.TDATA + "2024w/2024.xlsx", b"<html>nope</html>")
        out = d / "out" / "matches.csv.gz"
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rc = fd.main(["--start", "2024", "--end", "2025", "--out", str(out), "--local", str(d)])
        finally:
            sys.stdout = old
        text = buf.getvalue()
        assert rc == 0, text
        df = pd.read_csv(out, dtype={"w_id": str, "l_id": str})
        assert list(df.columns) == SPEC_LITERAL and len(df) == 8
        assert "Coverage" in text and "sackmann_atp" in text and "404" in text and "missing" in text
        assert "matched to Sackmann: 5/7" in text, text
        # nothing anywhere -> exit 2, no file
        out2 = d / "none.csv.gz"
        sys.stdout = io.StringIO()
        try:
            rc2 = fd.main(["--start", "2030", "--end", "2030", "--out", str(out2), "--local", str(d)])
        finally:
            sys.stdout = old
        assert rc2 == 2 and not out2.exists()


# ============================================================ ESPN
def _espn():
    return json.loads((FIX / "espn_scoreboard.json").read_text())


@test
def espn_upcoming():
    up = live.parse_upcoming(_espn(), "atp", "2027-01-20")
    assert list(up.columns) == ["date", "tour", "tourney", "surface", "round", "p_a", "p_b",
                                "best_of", "start_time"]
    assert len(up) == 2, up                       # TBD slot, doubles and finished matches dropped
    m = up[up["tour"] == "atp"].iloc[0]
    assert (m["p_a"], m["p_b"]) == ("Felix Auger-Aliassime", "Alex de Minaur")
    assert m["best_of"] == 5 and m["surface"] == "Hard" and m["round"] == "R64"
    assert m["tourney"] == "Australian Open" and m["start_time"] == "2027-01-20T08:00Z"
    w = up[up["tour"] == "wta"].iloc[0]
    assert (w["p_a"], w["p_b"]) == ("Xiyu Wang", "Iga Swiatek") and w["best_of"] == 3
    # same payload from both feeds is de-duplicated; a failed feed is skipped
    calls = []

    def fake(tour, day):
        calls.append((tour, day.isoformat()))
        return _espn() if tour == "atp" else None
    u2 = live.upcoming_matches("2027-01-20", fetch=fake)
    assert len(u2) == 2 and calls == [("atp", "2027-01-20"), ("wta", "2027-01-20")]
    u3 = live.upcoming_matches("2027-01-20", fetch=lambda t, d: _espn())
    assert len(u3) == 2
    assert live.upcoming_matches("2027-01-20", fetch=lambda t, d: None).empty
    assert live.parse_upcoming({}, "atp").empty and live.parse_upcoming({"events": None}, "atp").empty


@test
def espn_results():
    res = live.parse_results(_espn(), "atp")
    assert list(res.columns) == SPEC_LITERAL and len(res) == 3, res
    cb = res[res["w_name"] == "Pablo Carreno Busta"].iloc[0]
    assert cb["score"] == "7-6(4) 3-6 6-3 6-2" and cb["best_of"] == 5 and cb["round"] == "R128"
    assert (cb["w_games"], cb["l_games"], cb["w_sets"], cb["l_sets"], cb["w_tb_won"]) == (22, 17, 3, 1, 1)
    assert cb["src"] == "espn" and cb["level"] == "G" and cb["date"] == "2027-01-19"
    s = res[res["w_name"] == "Jannik Sinner"].iloc[0]
    assert s["score"] == "6-3 2-1 RET" and s["retired"] == 1 and s["l_name"] == "Chak Lam Coleman Wong"
    wo = res[res["w_name"] == "Player One"].iloc[0]
    assert wo["walkover"] == 1 and wo["round"] == "QF" and wo["best_of"] == 3 and nan(wo["w_games"])
    # ids resolved through a PlayerIndex built from history
    idx = _atp_index()
    res2 = live.parse_results(_espn(), "atp", index={"atp": idx})
    cb2 = res2[res2["w_name"] == "Pablo Carreno Busta"].iloc[0]
    assert cb2["w_id"] == "105077" and cb2["l_id"] == "104925"
    # recent_results window + dedupe across days/feeds
    rr = live.recent_results(days=2, today="2027-01-20", fetch=lambda t, d: _espn())
    assert len(rr) == 3 and list(rr.columns) == SPEC_LITERAL
    assert live.recent_results(days=1, today="2027-03-01", fetch=lambda t, d: _espn()).empty


@test
def espn_round_and_surface_helpers():
    assert live._std_round("Round 1", True) == "R128" and live._std_round("Round 3", True) == "R32"
    assert live._std_round("Round 1", False) == "R1"
    assert live._std_round("Quarterfinal", False) == "QF" and live._std_round("Final", False) == "F"
    assert live._std_round("Semifinals", False) == "SF" and live._std_round("Qualifying Round 2", False) == "Q2"
    assert live._std_round("Round of 16", False) == "R16"
    hist = pd.DataFrame({"tourney": ["Obscure Open", "Obscure Open"], "date": ["2023-01-01", "2024-01-01"],
                         "surface": ["Hard", "Clay"]})
    assert live.surface_for("Obscure Open", hist) == "Clay"
    assert live.surface_for("Wimbledon") == "Grass" and nan(live.surface_for("Nowhere Cup"))


# ============================================================ workflow sanity
@test
def workflow_file():
    wf = (ROOT / ".github" / "workflows" / "tennis.yml").read_text()
    for s in ("workflow_dispatch", "contents: write", "group: tennis", "python-version: \"3.11\"",
              "openpyxl", "xlrd", "tennis.fetch_data", "tennis/backtest.py", "Hoop Lens",
              "hooplensapp@users.noreply.github.com", "upload-artifact", "tennis_backtest"):
        assert s in wf, s
    assert "schedule:" not in wf and "push:" not in wf.split("jobs:")[0]
    try:
        import yaml  # optional
        y = yaml.safe_load(wf)
        assert y["concurrency"]["group"] == "tennis"
    except ImportError:
        pass


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"{failed} of {len(TESTS)} tests FAILED")
        sys.exit(1)
    print(f"{len(TESTS)} tests passed")
