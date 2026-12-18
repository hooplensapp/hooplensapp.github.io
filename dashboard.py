"""Builds a phone-friendly, self-contained HTML research dashboard (dark theme):
player list -> player page with game-log bars vs an editable line, hit rates,
home/away averages, teammate shot-share donut, model projection and P(over)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import TARGETS

STAT_LABEL = {"PTS": "Points", "REB": "Rebounds", "AST": "Assists", "FG3M": "3-Pointers",
              "PRA": "Pts+Reb+Ast", "PR": "Pts+Reb", "PA": "Pts+Ast", "RA": "Reb+Ast",
              "STL": "Steals", "BLK": "Blocks", "STOCKS": "Stl+Blk", "TOV": "Turnovers",
              "MIN": "Minutes", "FPTS": "Fantasy Pts"}
ORDER = ["PTS", "REB", "AST", "PRA", "FG3M", "PR", "PA", "RA", "STL", "BLK", "STOCKS", "TOV", "FPTS", "MIN"]
DVP_FOR = {"PTS": "DVP_PTS", "REB": "DVP_REB", "AST": "DVP_AST", "FG3M": "DVP_FG3M",
           "STL": "DVP_STL", "BLK": "DVP_BLK", "FPTS": "DVP_FPTS", "PRA": "DVP_FPTS"}


def _r(x, d=1):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def build_payload(df, model, proj_pred, props=None, roster=()):
    hist = df[df["FUTURE"] == 0]
    fut = df[df["FUTURE"] == 1].copy()
    fut[[f"MU_{t}" for t in TARGETS]] = proj_pred[TARGETS].values
    from main import norm, notes
    props = props or {}
    roster_n = {norm(n) for n in roster}
    try:
        import injuries
        outs, flags = injuries.out_and_flags()
    except Exception:  # noqa: BLE001
        outs, flags = [], {}
    flags = {norm(k): v for k, v in flags.items()}
    live = {norm(n) for n in hist["PLAYER_NAME"].unique()}
    n_out = len({norm(n) for n in outs} & live)
    players = []
    for r in fut.itertuples():
        h = hist[hist["PLAYER_ID"] == r.PLAYER_ID].sort_values("GAME_DATE")
        cur = h[h["SEASON"] == r.SEASON]
        last = h.tail(20)
        games = [dict(d=f"{g.GAME_DATE.month}/{g.GAME_DATE.day}", o=("vs " if g.HOME else "@") + g.OPP,
                      **{t: _r(getattr(g, t), 1) for t in ORDER}) for g in last.itertuples()]
        def avgs(x):
            return {t: _r(x[t].mean()) for t in ORDER} if len(x) else {}
        mates = fut[(fut["TEAM"] == r.TEAM) & (fut["GAME_ID"] == r.GAME_ID)]
        share = mates[["PLAYER_NAME", "FGA_SHARE_EWM"]].dropna().sort_values("FGA_SHARE_EWM", ascending=False).head(5)
        proj = {t: _r(getattr(r, f"MU_{t}"), 2) for t in ORDER}
        book = {t: props[(norm(r.PLAYER_NAME), t)] for t in ORDER if (norm(r.PLAYER_NAME), t) in props}
        book = {t: {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in b.items()}
                for t, b in book.items()}
        lines = {t: book[t]["line"] if t in book else float(np.floor(proj[t] or 0) + 0.5) for t in ORDER}
        jer = None
        if "JERSEY" in h:
            j = h["JERSEY"].dropna().astype(str).str.strip()
            j = j[j != ""]
            jer = j.iloc[-1].split(".")[0] if len(j) else None
        players.append(dict(
            id=int(r.PLAYER_ID), name=r.PLAYER_NAME, jersey=jer, status=flags.get(norm(r.PLAYER_NAME)), team=r.TEAM, opp=r.OPP, home=int(r.HOME), pos=r.POS,
            date=r.GAME_DATE.strftime("%a %b %d"), mine=norm(r.PLAYER_NAME) in roster_n,
            proj=proj, lines=lines, book=book, games=games, season=r.SEASON,
            avg=dict(season=avgs(cur), home=avgs(cur[cur["HOME"] == 1]), away=avgs(cur[cur["HOME"] == 0]),
                     vs=avgs(h[h["OPP"] == r.OPP].tail(6))),
            vs_n=int((h["OPP"] == r.OPP).tail(6).sum()),
            share=[dict(n=s.PLAYER_NAME, v=_r(100 * s.FGA_SHARE_EWM)) for s in share.itertuples()],
            ctx=dict(rest=int(r.REST_DAYS) if pd.notna(r.REST_DAYS) else None, b2b=int(r.B2B),
                     total=_r(r.EST_TOTAL, 0), spread=_r(r.EST_SPREAD), pace=_r(r.EST_PACE),
                     miss=_r(r.MISS_MIN, 0), missf=_r(getattr(r, "MISS_MIN_FRESH", np.nan), 0), oppmiss=_r(r.OPP_MISS_MIN, 0), miles=_r(r.TRAVEL_MILES, 0),
                     dvp={t: _r(100 * (getattr(r, c) - 1), 0) for t, c in DVP_FOR.items() if pd.notna(getattr(r, c, np.nan))}),
            notes=notes(r)))
    slate = fut["GAME_DATE"].min().strftime("%a %b %d") if len(fut) else ""
    meta = dict(games=int(hist["GAME_ID"].nunique()), rows=int(len(hist)), factors=len(model.features),
                matchups=int(fut["GAME_ID"].nunique()), lines=int(sum(len(p["book"]) for p in players)),
                out=n_out)
    return dict(players=players, disp=model.disp, labels=STAT_LABEL, order=ORDER, slate=slate, meta=meta,
                generated=pd.Timestamp.now().strftime("%b %d, %I:%M %p"), record=load_record())


def load_record():
    from config import OUT_DIR
    f = OUT_DIR / "tracker_graded.csv"
    if not f.exists():
        return {"picks": []}
    g = pd.read_csv(f)
    g = g[g["result"].isin(["win", "loss", "push"])]
    # The record counts plays only: picks the board flagged before tip-off (edge >= PLAY_EDGE, not a
    # suspicious >15% edge). Every line is still logged in tracker_graded.csv.
    try:
        from tracker import PLAY_EDGE
    except Exception:  # noqa: BLE001
        PLAY_EDGE = 0.03
    if "edge" in g:
        e = pd.to_numeric(g["edge"], errors="coerce")
        g = g[(e >= PLAY_EDGE) & (e <= 0.15)]
    picks = [dict(date=str(r.game_date), player=r.player, stat=r.stat, line=float(r.line), pick=r.pick,
                  prob=float(r.pick_prob), actual=_r(r.actual), result=r.result, units=round(float(r.units), 3))
             for r in g.itertuples()]
    return {"picks": picks}


def _blend_w():
    try:
        import tracker
        return tracker.blend_w()
    except Exception:  # noqa: BLE001
        return 0.35


def render(payload, path, scoring=None, **extra):
    """Writes the app (app_template.html + data) and a data.json for hosting later."""
    import os
    from pathlib import Path
    site = {}
    try:
        site = json.loads((Path(__file__).parent / "site.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    payload = dict(payload, scoring=(scoring or "espn").upper(), share=bool(os.environ.get("HL_SITE")),
                   waitlist=site.get("waitlist") or None, blend=_blend_w(), **extra)
    data = json.dumps(payload, separators=(",", ":"), default=str).replace("</", "<\\/")
    tpl = (Path(__file__).parent / "app_template.html").read_text(encoding="utf-8")
    path.write_text(tpl.replace("/*DATA*/null", data), encoding="utf-8")
    (path.parent / "data.json").write_text(json.dumps(payload, default=str), encoding="utf-8")
    render_share(data, path.parent / "share.html", tpl)
    return path


def render_share(data, out, app_tpl):
    """Share-card page (story 1080x1920 / feed 1080x1350); make_share.py turns it into PNGs."""
    import re
    import urllib.parse
    from pathlib import Path
    here = Path(__file__).parent
    st = here / "share_template.html"
    if not st.exists():
        return
    tc = re.search(r"const TC=(\{.*?\});", app_tpl, re.S)
    logo = (here / "logo.svg").read_text() if (here / "logo.svg").exists() else ""
    uri = ("data:image/svg+xml," + urllib.parse.quote(logo, safe=" =:/,;'\"-.()")).replace('"', "'")
    html = (st.read_text(encoding="utf-8").replace("/*DATA*/null", data)
            .replace("/*TC*/{}", tc.group(1) if tc else "{}").replace("__LOGO__", uri))
    out.write_text(html, encoding="utf-8")
    rt = here / "recap_template.html"
    if rt.exists():  # morning recap card (last graded night)
        (out.parent / "recap.html").write_text(rt.read_text(encoding="utf-8").replace("/*DATA*/null", data)
                                               .replace("__LOGO__", uri), encoding="utf-8")


