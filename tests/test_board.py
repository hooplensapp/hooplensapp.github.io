"""Board payload: the official card, tip-off times, line-gap results, summary.json, and the compact page data
(dashboard._pack in Python, unpack() in app_template.html) giving back exactly what went in.

    python3 -m pytest -q tests/test_board.py     (the JavaScript checks need node; they are skipped without it)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # nothing here writes into the real output/
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import config  # noqa: E402
import dashboard  # noqa: E402
import tracker  # noqa: E402

TPL = (HERE.parent / "app_template.html").read_text(encoding="utf-8")
DAY = "2026-12-23"
node = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")


def cut(a, b):
    i = TPL.index(a)
    return TPL[i:TPL.index(b, i)]


def js(code, data):
    r = subprocess.run(["node", "-e", "const IN=JSON.parse(require('fs').readFileSync(0,'utf8'));" + code],
                       input=json.dumps(data), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def game(d, opp, i, **kw):
    m, dd, _ = d.split("/")
    b = dict(MIN=30.5, PTS=20 + i, REB=5, AST=4, FG3M=2, STL=1, BLK=0, TOV=3, FPTS=31.5)
    b.update(PRA=b["PTS"] + 9, PR=b["PTS"] + 5, PA=b["PTS"] + 4, RA=9, STOCKS=1)
    return dict(d=f"{m}/{dd}", o=opp, full=d, **b, **kw)


def payload():
    order = dashboard.ORDER
    bk = [["DK", 7.5, -125, -105], ["FD", 7.5, -120, -110]]
    book = dict(line=7.5, over=-120.0, under=-105.0, book="DraftKings", dfs=False, bk=bk, pc=.52, nb=2, fl=7.6, obk="FD", ubk="DK")
    pp = dict(line=8.5, over=None, under=None, book="PrizePicks", dfs=True, rl=7.5, ro=-125.0, ru=-105.0, rb="DraftKings", bk=bk, pc=.4, nb=2, fl=7.6)
    alone = dict(line=1.5, over=None, under=None, book="PrizePicks", dfs=True, bk=[], pc=None, nb=0, fl=None)
    # the last 20, plus an older one against tonight's opponent; the "without" games add one that is in neither
    games = [game("11/2/25", "vs BOS", 1)] + [game(f"12/{i}/26", "@LAL" if i == 1 else "vs CHI", i) for i in range(1, 21)]
    stats = {t: 1.5 for t in order}
    proj = {t: 2.25 for t in order}
    wo = dict(m=[dict(n="A Mate", s="Out", out=1, k=2, nw=3, b=0, w={k: 1.25 for k in dashboard.WO_STATS}),
                 dict(n="B Mate", s=None, out=0, k=1, nw=0, b=1, w={})],
              g=[["1/5/26", "@NYK", 2, 28.4, 11, 3, 2, 1, 0, 1, 2, 19.5], ["12/1/26", "@LAL", 1, 30.5, 21, 5, 4, 2, 1, 0, 3, 31.5]])
    ctx = dict(rest=1, b2b=0, total=228, spread=-4.5, pace=99.1, miss=0, missf=None, oppmiss=3, miles=200, dvp={"PTS": 4, "FPTS": -2})
    p = dict(id=1, name="Test </script> Player", jersey="7", status=None, team="WAS", opp="BOS", home=1, pos="G", date="Wed Dec 23", mine=False,
             proj=proj, lines={t: 7.5 if t == "RA" else 2.5 for t in order}, book={"RA": book}, pp={"RA": pp, "BLK": alone},
             pp_alt={"RA": [dict(pp, line=6.5, type="goblin", pc=.6)]}, games=games, season="2026-27",
             avg=dict(season=stats, home={}, away=stats, vs={}), vs_n=1, share=[dict(n="A Mate", v=20.1)], ctx=ctx, notes="", wo=wo)
    q = dict(p, id=2, name="Dončić", status="Questionable", home=0, book={}, pp={}, pp_alt={}, wo=None, date="Thu Dec 24", mine=True,
             lines={t: 2.5 for t in order}, notes="returning")
    rs = dict(pl={"1": dict(z=[[5.0, .5]] * 6, reb={k: 1.5 for k in dashboard.REB_KEYS}, ast={k: 2.5 for k in dashboard.AST_KEYS},
                            sh=dict(l10=[[25, 0, 0], [50, 47, 1]], n10=2, vs=[], nvs=0, to=[["A Mate", 3, .4]], frm=[], astd=.6, gp=9))},
              tz={"BOS": [[.6, 20.0, 3]] * 6}, lz=[.6] * 6, asof=DAY, vso={"BOS|G": [dict(n="X", t="NYK", d="12/2", m=30, s={"PTS": [20, 18.5], "REB": [3, None]})]})
    return dashboard._plain(dict(players=[p, q], disp={}, labels={}, order=order, slate="Wed Dec 23", slate_date=DAY, rs=rs, meta={}, record={"picks": []}))


@node
def test_compact_page_data_comes_back_exactly():
    P = payload()
    got = js(cut("function unpack(D)", "const D=unpack(") + "process.stdout.write(JSON.stringify(unpack(IN)))", dashboard._pack(P))
    full = js(cut("function unpack(D)", "const D=unpack(") + "process.stdout.write(JSON.stringify(unpack(IN)))", P)
    assert full == P                                   # data.json's full shape passes straight through

    def same(a, b, at=""):
        if isinstance(a, dict) or isinstance(b, dict):
            for k in set(a) | set(b):
                same(a.get(k), b.get(k), f"{at}.{k}")  # missing and null read the same in the app
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), at
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{at}[{i}]")
        else:
            assert a == b, f"{at}: {a!r} != {b!r}"
    got.pop("season")
    same(P, got)


@node
def test_app_reaches_the_same_pick_as_the_tracker():
    disp = json.loads((HERE / "fixtures" / "disp.json").read_text())
    rows, want = [], []
    from model import prob_over
    for s, mu, line, mins, pc, nb in (("RA", 7.6, 8.5, 28.0, .41, 8), ("RA", 7.6, 8.5, 28.0, .41, 1), ("PTS", 14.8, 14.5, 25.1, .568, 6),
                                      ("AST", 4.4, 4.0, 30.0, .595, 3), ("FG3M", 1.2, 1.5, 33.0, .5, 0), ("FPTS", 30.0, 28.5, 33.0, .5, 5), ("RA", 7.6, 9.5, 28.0, .39, 8)):
        side, prob, edge, *_ = tracker.make_pick(float(prob_over(disp[s], mu, line, mins)), dfs=True, w=.15, pm=pc)
        play = bool(tracker.PLAY_EDGE <= edge <= dashboard.MAX_EDGE and nb >= 2 and max(pc, 1 - pc) < dashboard.TOO_GOOD)
        want.append([side, round(prob, 5), round(edge, 5), play])
        rows.append(dict(s=s, mu=mu, L=line, mins=mins, b=dict(line=line, dfs=True, pc=pc if nb else None, nb=nb)))
    code = ("const D={disp:IN.disp,blend:.15,ppbe:{standard:.542}},S={mode:'dfs'},CAP=.15;" + cut("function erf(x)", "/* ---------- rows: every line")
            + cut("const good=r=>", "let OFF=null")
            + "process.stdout.write(JSON.stringify(IN.rows.map(r=>{const p={proj:{[r.s]:r.mu,MIN:r.mins},pp:{[r.s]:r.b},book:{}},k=pick(p,r.s,r.L,'dfs');"
              "return [k.side,+k.prob.toFixed(5),+k.edge.toFixed(5),good({p,k,b:r.b})]})))")
    got = js(code, dict(disp=disp, rows=rows))
    for g, w in zip(got, want):
        assert g[0] == w[0] and g[3] == w[3] and abs(g[1] - w[1]) < 2e-5 and abs(g[2] - w[2]) < 2e-5, (g, w)
    assert [w[3] for w in want] == [True, False, False, True, False, False, False]   # the last one is too good to be true


@pytest.fixture
def home(tmp_path, monkeypatch):
    for m in (config, tracker):
        monkeypatch.setattr(m, "OUT_DIR", tmp_path / "output")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tracker, "PICKS", tmp_path / "output" / "tracker_picks.csv")
    (tmp_path / "output").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


def test_card_is_what_was_logged(home, monkeypatch):
    monkeypatch.delattr(tracker, "official_card", raising=False)
    assert dashboard.card_picks(DAY) is None           # nothing logged yet: the app works the picks out itself
    r = dict(game_date=DAY, stat="RA", line=8.5, pick="UNDER", pick_prob=.59, dfs=True, pp_type="standard", logged_at=f"{DAY} 00:10", nb=5, edge=.04)
    rows = [dict(r, player="Book Play", dfs=False, pp_type="", edge=.06), dict(r, player="Play"), dict(r, player="Best", edge=.05),
            dict(r, player="Old log", nb=np.nan, edge=.031), dict(r, player="One book", nb=1), dict(r, player="Small", edge=.02),
            dict(r, player="News", edge=.2), dict(r, player="Goblin", pp_type="goblin"), dict(r, player="Other day", game_date="2026-12-22")]
    pd.DataFrame(rows).to_csv(tracker.PICKS, index=False)
    c = dashboard.card_picks(DAY)
    assert [x["player"] for x in c] == ["Best", "Play", "Old log", "Book Play"]
    assert c[0] == dict(player="Best", stat="RA", line=8.5, pick="UNDER", prob=.59, edge=.05, pp=True, nb=5, at="00:10") and c[2]["nb"] is None
    pd.DataFrame(rows[5:6]).to_csv(tracker.PICKS, index=False)
    assert dashboard.card_picks(DAY) == []             # logged, and no play: "No picks tonight"


def test_tip_times_merge_espn_and_the_lines_file(home):
    fut = pd.DataFrame(dict(PLAYER_NAME=["Ann One", "Bob Two", "Cy Three", "Di Four"], TEAM=["WAS", "BOS", "NYK", "LAL"],
                            OPP=["BOS", "WAS", "LAL", "NYK"], GAME_DATE=pd.Timestamp(DAY)))
    assert dashboard.tip_times(fut, DAY) == {}
    pd.DataFrame(dict(player=["Ann One", "Cy Three", "Nobody"], commence=["2026-12-24T00:00:00Z", "2026-12-24T03:30:00Z", None])
                 ).to_csv(home / "output" / f"props_{DAY}_lines.csv", index=False)
    assert dashboard.tip_times(fut, DAY) == dict(BOS="2026-12-24T00:00:00Z", WAS="2026-12-24T00:00:00Z", LAL="2026-12-24T03:30:00Z", NYK="2026-12-24T03:30:00Z")
    pd.DataFrame(dict(GAME_DATE=[DAY, "2026-12-25"], HOME=["WAS", "NYK"], AWAY=["BOS", "LAL"], TIP_UTC=["2026-12-24T00:30Z", "2026-12-25T17:00Z"])
                 ).to_csv(home / "data" / "tips.csv", index=False)
    t = dashboard.tip_times(fut, DAY)
    assert t["WAS"] == t["BOS"] == "2026-12-24T00:30:00Z" and t["NYK"] == "2026-12-24T03:30:00Z"   # ESPN wins where it has the game


def test_gap_record_counts_the_books_side(home):
    assert dashboard.gap_record() is None
    r = dict(game_date="2026-12-20", dfs=True, pp_type="standard", line=8.5, result="win")
    pd.DataFrame([dict(r, p_market=.40, actual=5), dict(r, p_market=.58, actual=5), dict(r, p_market=.53, actual=9),
                  dict(r, p_market=.6, actual=9, dfs=False), dict(r, p_market=.6, actual=9, pp_type="demon"), dict(r, p_market=.6, actual=9, result="pending")]
                 ).to_csv(home / "output" / "tracker_graded.csv", index=False)
    assert dashboard.gap_record() == dict(n=2, w=1, since="2026-12-20")


def test_summary_keeps_the_losses():
    p = dict(date="2026-12-22", player="A", stat="RA", line=8.5, pick="UNDER", prob=.6, actual=6, result="win", units=.845, pp=True)
    s = dashboard.summary(dict(slate="Wed Dec 23", slate_date=DAY, lines_at=None, meta={"games": 1}, record=dict(picks=[
        dict(p), dict(p, date="2026-12-20", result="loss", units=-1.0), dict(p, date="2026-12-21", result="push", units=0.0)])))
    r = s["record"]
    assert (r["plays"], r["wins"], r["losses"], r["pushes"], r["units"], r["since"]) == (3, 1, 1, 1, -.16, "2026-12-20")
    assert [x["date"] for x in r["last"]] == ["2026-12-22", "2026-12-21", "2026-12-20"] and r["last"][2]["result"] == "loss"
    assert dashboard.summary({})["record"]["plays"] == 0


def test_page_data_is_safe_json(tmp_path):
    P = dict(payload(), extra=[np.nan, np.int64(3), np.float64(2.0)])
    dashboard.render(P, tmp_path / "app.html")
    page = (tmp_path / "app.html").read_text(encoding="utf-8")
    raw = page.split('<script id="hl-data" type="application/json">')[1].split("</script>")[0]
    assert "<" not in raw and json.loads(raw)["extra"] == [None, 3, 2]
    assert json.loads((tmp_path / "data.json").read_text(encoding="utf-8"))["players"][0]["games"][0]["PTS"] == 21
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["slate_date"] == DAY
