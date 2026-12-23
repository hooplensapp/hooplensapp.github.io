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


WO_STATS = ["MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "FPTS"]  # combos are sums: built in the app
WO_CORE_MIN = 20.0   # a core teammate averages this many minutes over his last 10 games
WO_TOP = 5           # core teammates by minutes (plus anyone flagged tonight)
WO_MAX = 6
WO_FLAG = ("Out", "Doubtful", "Questionable")


def _n(x, d=1):  # rounded, and written as an int when whole (smaller JSON)
    x = _r(x, d)
    return int(x) if x is not None and x == int(x) else x


def _prev_season(s):
    y = int(str(s)[:4]) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def without_data(hist, fut, status=None):
    """'Without' filter for the player sheet: for each player tonight, his core teammates
    (~20+ min over their last 10, top 5 by minutes, plus anyone Out/Doubtful/Questionable or missing
    tonight, listed first) and his games this season + last where at least one of them did not play.

    Returns {PLAYER_ID: dict(m=[mates], g=[rows])}. A mate: n name, s tonight's status, out 1 if not
    playing tonight, k games without him, w = his averages (WO_STATS) in games WITH that mate, nw their count.
    A row: [M/D/YY, opp, bitmask of the mates who sat, *WO_STATS]. A teammate only counts as missing when he
    was on the team then (between his first and last game for it; open-ended if he is still there)."""
    from main import norm
    status = status or {}
    if not len(fut):
        return {}
    cur = str(fut["SEASON"].max())
    h = hist[hist["SEASON"].astype(str).isin([cur, _prev_season(cur)]) & (hist["MIN"] > 0)]
    h = h.sort_values(["GAME_DATE", "GAME_ID"])
    played = {k: set(v) for k, v in h.groupby(["GAME_ID", "TEAM"], sort=False)["PLAYER_ID"]}
    seg, last_team, rmin, name, last_cur = {}, {}, {}, {}, {}
    for pid, g in h.groupby("PLAYER_ID", sort=False):
        teams, dates = g["TEAM"].to_numpy(), g["GAME_DATE"].to_numpy()
        starts = np.flatnonzero(np.r_[True, teams[1:] != teams[:-1]])
        ends = np.r_[starts[1:] - 1, len(teams) - 1]
        seg[pid] = [(teams[a], dates[a], dates[b]) for a, b in zip(starts, ends)]
        last_team[pid] = teams[-1]
        rmin[pid] = float(g["MIN"].tail(10).mean())
        name[pid] = g["PLAYER_NAME"].iat[-1]
        last_cur[pid] = str(g["SEASON"].iat[-1]) == cur

    def on_team(pid, team, date):
        s = seg.get(pid) or ()
        for i, (t, a, b) in enumerate(s):
            if t == team and a <= date and (date <= b or i == len(s) - 1):
                return True
        return False

    core = {}
    for pid, t in last_team.items():
        st = status.get(norm(name[pid]))
        if rmin[pid] >= WO_CORE_MIN and (last_cur[pid] or st in WO_FLAG):
            core.setdefault(t, []).append(pid)
    tonight = {k: set(v) for k, v in fut.groupby(["GAME_ID", "TEAM"], sort=False)["PLAYER_ID"]}
    hp = {pid: g for pid, g in h.groupby("PLAYER_ID", sort=False)}
    out = {}
    for r in fut.itertuples():
        here = tonight.get((r.GAME_ID, r.TEAM), set())
        cand = []
        for x in core.get(r.TEAM, ()):
            if x == r.PLAYER_ID:
                continue
            st = status.get(norm(name[x]))
            gone = x not in here
            if gone:
                st = st if st in ("Out", "Doubtful") else "Out"
            cand.append(dict(pid=x, n=name[x], s=st if st in WO_FLAG else None, out=int(gone), mn=rmin[x]))
        flag = sorted([c for c in cand if c["s"]], key=lambda c: (-c["out"], -c["mn"]))
        rest = sorted([c for c in cand if not c["s"]], key=lambda c: -c["mn"])[:WO_TOP]
        mates = (flag + rest)[:WO_MAX]
        g = hp.get(r.PLAYER_ID)
        if g is None or not mates:
            continue
        vals = g[WO_STATS].to_numpy(float)
        k = [0] * len(mates)
        wsum = np.zeros((len(mates), len(WO_STATS)))
        nw = [0] * len(mates)
        rows = []
        for i, gr in enumerate(g[["GAME_ID", "TEAM", "GAME_DATE", "HOME", "OPP"]].itertuples(index=False)):
            who = played.get((gr.GAME_ID, gr.TEAM), ())
            m = 0
            for j, c in enumerate(mates):
                if c["pid"] in who:
                    nw[j] += 1
                    wsum[j] += np.nan_to_num(vals[i])
                elif on_team(c["pid"], gr.TEAM, gr.GAME_DATE.to_datetime64()):
                    m |= 1 << j
                    k[j] += 1
            if m:
                d = gr.GAME_DATE
                rows.append([f"{d.month}/{d.day}/{d.year % 100:02d}", ("vs " if gr.HOME else "@") + gr.OPP, m]
                            + [_n(v, 1) for v in vals[i]])
        ms = []
        for j, c in enumerate(mates):
            if not k[j] and not c["s"]:
                continue  # never missed a game and nothing tonight: nothing to show
            ms.append(dict(n=c["n"], s=c["s"], out=c["out"], k=k[j], nw=nw[j], b=j,
                           w={s: _r(wsum[j][i] / nw[j], 2) for i, s in enumerate(WO_STATS)} if nw[j] else {}))
        if ms:
            out[int(r.PLAYER_ID)] = dict(m=ms, g=rows[-100:])
    return out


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
    try:
        idf = injuries.load()
        istat = {} if idf is None else {norm(a): b for a, b in idf[["player", "status"]].values}
    except Exception:  # noqa: BLE001
        istat = {}
    try:
        wo = without_data(hist, fut, istat)
    except Exception as e:  # noqa: BLE001  the 'without' filter is an extra: never break the board
        print("without-teammate data skipped:", e)
        wo = {}
    live = {norm(n) for n in hist["PLAYER_NAME"].unique()}
    n_out = len({norm(n) for n in outs} & live)
    players = []
    for r in fut.itertuples():
        h = hist[hist["PLAYER_ID"] == r.PLAYER_ID].sort_values("GAME_DATE")
        cur = h[h["SEASON"] == r.SEASON]
        last = pd.concat([h.tail(20), h[(h["OPP"] == r.OPP)].tail(8)]).drop_duplicates("GAME_ID").sort_values("GAME_DATE")
        games = [dict(d=f"{g.GAME_DATE.month}/{g.GAME_DATE.day}", o=("vs " if g.HOME else "@") + g.OPP,
                      full=f"{g.GAME_DATE.month}/{g.GAME_DATE.day}/{g.GAME_DATE.year % 100:02d}",
                      **{t: _r(getattr(g, t), 1) for t in ORDER}) for g in last.itertuples()]
        def avgs(x):
            return {t: _r(x[t].mean()) for t in ORDER} if len(x) else {}
        mates = fut[(fut["TEAM"] == r.TEAM) & (fut["GAME_ID"] == r.GAME_ID)]
        share = mates[["PLAYER_NAME", "FGA_SHARE_EWM"]].dropna().sort_values("FGA_SHARE_EWM", ascending=False).head(5)
        proj = {t: _r(getattr(r, f"MU_{t}"), 2) for t in ORDER}
        clean = lambda b: {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in b.items()}  # noqa: E731
        book = {t: clean(props[(norm(r.PLAYER_NAME), t)]) for t in ORDER if (norm(r.PLAYER_NAME), t) in props}
        pp = {t: clean(props[(norm(r.PLAYER_NAME), t, "pp")]) for t in ORDER if (norm(r.PLAYER_NAME), t, "pp") in props}
        pp_alt = {t: [clean(e) for e in props[(norm(r.PLAYER_NAME), t, "alt")]]
                  for t in ORDER if (norm(r.PLAYER_NAME), t, "alt") in props}  # goblins & demons (More only)
        lines = {t: book[t]["line"] if t in book else float(np.floor(proj[t] or 0) + 0.5) for t in ORDER}
        jer = None
        if "JERSEY" in h:
            j = h["JERSEY"].dropna().astype(str).str.strip()
            j = j[j != ""]
            jer = j.iloc[-1].split(".")[0] if len(j) else None
        players.append(dict(
            id=int(r.PLAYER_ID), name=r.PLAYER_NAME, jersey=jer, status=flags.get(norm(r.PLAYER_NAME)), team=r.TEAM, opp=r.OPP, home=int(r.HOME), pos=r.POS,
            date=r.GAME_DATE.strftime("%a %b %d"), mine=norm(r.PLAYER_NAME) in roster_n,
            proj=proj, lines=lines, book=book, pp=pp, pp_alt=pp_alt, games=games, season=r.SEASON,
            avg=dict(season=avgs(cur), home=avgs(cur[cur["HOME"] == 1]), away=avgs(cur[cur["HOME"] == 0]),
                     vs=avgs(h[h["OPP"] == r.OPP].tail(6))),
            vs_n=int((h["OPP"] == r.OPP).tail(6).sum()),
            share=[dict(n=s.PLAYER_NAME, v=_r(100 * s.FGA_SHARE_EWM)) for s in share.itertuples()],
            ctx=dict(rest=int(r.REST_DAYS) if pd.notna(r.REST_DAYS) else None, b2b=int(r.B2B),
                     total=_r(r.EST_TOTAL, 0), spread=_r(r.EST_SPREAD), pace=_r(r.EST_PACE),
                     miss=_r(r.MISS_MIN, 0), missf=_r(getattr(r, "MISS_MIN_FRESH", np.nan), 0), oppmiss=_r(r.OPP_MISS_MIN, 0), miles=_r(r.TRAVEL_MILES, 0),
                     dvp={t: _r(100 * (getattr(r, c) - 1), 0) for t, c in DVP_FOR.items() if pd.notna(getattr(r, c, np.nan))}),
            notes=notes(r), wo=wo.get(int(r.PLAYER_ID))))
    slate = fut["GAME_DATE"].min().strftime("%a %b %d") if len(fut) else ""
    slate_date = pd.Timestamp(fut["GAME_DATE"].min()).strftime("%Y-%m-%d") if len(fut) else ""  # videos / Discord: lock check
    meta = dict(games=int(hist["GAME_ID"].nunique()), rows=int(len(hist)), factors=len(model.features),
                matchups=int(fut["GAME_ID"].nunique()), lines=int(sum(len(p["book"]) + len(p["pp"]) for p in players)),
                out=n_out)
    try:
        rs = research(hist, fut)
    except Exception as e:  # noqa: BLE001  research cards are extras: never break the board
        print("research data skipped:", e)
        rs = None
    try:
        corr = {k: v for k, v in slip_corr(hist).items() if k != "phi"}
    except Exception as e:  # noqa: BLE001  the slip falls back to independent legs
        print("slip correlations skipped:", e)
        corr = None
    try:
        from tracker import pp_breakeven
        ppbe = {t: round(pp_breakeven(t), 4) for t in ("standard", "goblin", "demon")}
    except Exception:  # noqa: BLE001
        ppbe = {"standard": 0.542}
    def extra(label, fn, *a):  # board extras: a problem in one never breaks the board
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            print(f"{label} skipped:", e)
            return None
    logged = extra("logged-picks map", logged_picks, slate_date) or {}
    now_line = {f"{p['name']}|{t}|{k}": e["line"] for p in players for k, d in (("book", p["book"]), ("pp", p["pp"])) for t, e in d.items()}
    logged = {k: v for k, v in logged.items() if k in now_line and now_line[k] != v["line"]}  # only shown when the line has moved
    return dict(players=players, disp=model.disp, labels=STAT_LABEL, order=ORDER, slate=slate, slate_date=slate_date, meta=meta, rs=rs, corr=corr, ppbe=ppbe,
                generated=pd.Timestamp.now().strftime("%b %d, %I:%M %p"), record=load_record(), logged=logged,
                card=extra("official card", card_picks, slate_date), tips=extra("tip-off times", tip_times, fut, slate_date) or {},
                next=extra("next game date", next_slate, slate_date), gap_rec=extra("line-gap results", gap_record),
                tuning=load_tuning())


TOO_GOOD = 0.60   # the books' own chance on our side from which a line is "check the news", not a pick (HOT in the app)
MAX_EDGE = 0.15   # an edge above this is a "check the news" flag, not a pick (same cap as load_record and the app)


def card_picks(date):
    """The slate's official picks, exactly as logged (line, chance, time): the board shows these instead of working its
    own out again from the latest model run, so what people see is what gets graded. tracker.official_card decides;
    older trackers don't have it, so the plays are read from the log here.
    None = nothing logged for this date yet (the app then works the picks out itself). [] = logged, and no play."""
    import tracker
    if not date:
        return None
    d = tracker.day_picks(date)
    if not len(d):
        return None
    fn = getattr(tracker, "official_card", None)
    if callable(fn):
        try:
            c = fn(date, 1000)   # its default stops at 12 rows: the headline has to count every play the record will
            if c is not None:
                play = [e for e in c if tracker.PLAY_EDGE <= e["edge"] <= MAX_EDGE and (e.get("nb") is None or e["nb"] >= 2)]
                return play + [e for e in c if e not in play][:max(0, 12 - len(play))]
        except Exception as e:  # noqa: BLE001  the log below still has them
            print("tracker.official_card failed, reading the log instead:", e)
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)  # noqa: E731
    d = d.assign(edge=num("edge"), pick_prob=num("pick_prob"), line=num("line"), nb=num("nb"))
    side = np.where(d["pick"] == "OVER", num("p_market"), 1 - num("p_market"))
    d = d[d["nb"].isna() | ~(side >= TOO_GOOD)]   # rows from before Dec 23 (no nb) keep the rule they were logged under
    d = d[(d["edge"] >= tracker.PLAY_EDGE) & (d["edge"] <= MAX_EDGE) & (d["nb"].isna() | (d["nb"] >= 2)) & ~d["pp_type"].isin(tracker.ALT_TYPES)]
    d = d.sort_values(["dfs", "edge"], ascending=False)
    at = pd.to_datetime(d["logged_at"], errors="coerce").dt.strftime("%H:%M") if "logged_at" in d else pd.Series(None, index=d.index)
    return [dict(player=r["player"], stat=r["stat"], line=float(r["line"]), pick=r["pick"], prob=round(float(r["pick_prob"]), 3),
                 edge=round(float(r["edge"]), 3), pp=bool(r["dfs"]), nb=int(r["nb"]) if pd.notna(r["nb"]) else None, at=t if isinstance(t, str) else None)
            for r, t in zip(d.to_dict("records"), at)]


def _utc(v):
    t = pd.to_datetime(v, utc=True, errors="coerce")
    return None if pd.isna(t) else t


def tip_times(fut, date):
    """{TEAM: "2026-12-24T00:30:00Z"} for the slate's games. ESPN's schedule (data/tips.csv, rewritten every run) wins;
    games it doesn't have fall back to the event time in the lines file. {} when neither knows."""
    from config import DATA_DIR, OUT_DIR
    from main import norm
    if not date:
        return {}
    day = fut[pd.to_datetime(fut["GAME_DATE"]).dt.strftime("%Y-%m-%d") == date]
    opp, out = dict(zip(day["TEAM"], day["OPP"])), {}
    f = OUT_DIR / f"props_{date}_lines.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=lambda c: c in ("player", "commence"))
        if "commence" in d:  # the file has no teams: an event's time belongs to the teams of the players listed in it
            team = {norm(n): t for n, t in zip(day["PLAYER_NAME"], day["TEAM"])}
            d = d.assign(team=d["player"].map(lambda n: team.get(norm(n)))).dropna(subset=["team", "commence"])
            out = {t: x.mode().iat[0] for t, x in d.groupby("team")["commence"]}
            out.update({t: out[o] for t, o in opp.items() if t not in out and o in out})
    f = DATA_DIR / "tips.csv"
    if f.exists():
        d = pd.read_csv(f)
        for r in d[d["GAME_DATE"].astype(str).str[:10] == date].itertuples():
            if _utc(r.TIP_UTC) is not None:
                out[r.HOME] = out[r.AWAY] = r.TIP_UTC
    ok = {t: _utc(v) for t, v in sorted(out.items()) if t in opp}
    return {t: v.strftime("%Y-%m-%dT%H:%M:%SZ") for t, v in ok.items()
            if v is not None and v.tz_convert("America/New_York").strftime("%Y-%m-%d") == date}


def next_slate(date):
    """The next date with games after this slate ("2026-12-25"), so an old board can say when the next one is due."""
    import fetch
    s = fetch.load("schedule")
    if not date or s is None or not len(s):
        return None
    d = pd.to_datetime(s["GAME_DATE"])
    d = d[d > pd.Timestamp(date)]
    return d.min().strftime("%Y-%m-%d") if len(d) else None


def gap_record():
    """How the lines in the "Line gaps" view have really done: every graded standard PrizePicks line whose better side
    had a fair chance (sportsbooks only, no model) of at least the break-even. {n, w, since} or None."""
    from config import OUT_DIR
    from tracker import ALT_TYPES, DFS_BREAKEVEN
    f = OUT_DIR / "tracker_graded.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f)
    if not {"p_market", "dfs", "line", "actual", "result"} <= set(g.columns):
        return None
    g = g[g["result"].isin(["win", "loss"]) & g["dfs"].fillna(False).astype(bool)]
    if "pp_type" in g:
        g = g[~g["pp_type"].fillna("").isin(ALT_TYPES)]
    p, over = pd.to_numeric(g["p_market"], errors="coerce"), pd.to_numeric(g["actual"]) > pd.to_numeric(g["line"])
    m = np.maximum(p, 1 - p) >= DFS_BREAKEVEN
    if not m.any():
        return None
    return dict(n=int(m.sum()), w=int(((p >= 0.5) == over)[m].sum()), since=str(g.loc[m, "game_date"].min()))


def load_tuning():
    """Self-tuning status written at grade time (tracker.write_tuning -> output/tuning.json): per-stat muted /
    winning, minimum play edge, books-gap rank boost. Rebuilt from the graded file if the json is missing."""
    try:
        import tracker
        t = tracker.load_tuning()
        if not t and tracker.OUT_DIR.joinpath("tracker_graded.csv").exists():
            t = tracker.tune(pd.read_csv(tracker.OUT_DIR / "tracker_graded.csv").pipe(tracker.add_gap))
        return t or {}
    except Exception as e:  # noqa: BLE001  a board extra: never break the board
        print("self-tuning status skipped:", e)
        return {}


def logged_picks(date):
    """{"Player|STAT|book" or "Player|STAT|pp": {"line", "side"}} for the slate's locked picks (standard lines
    only: goblin/demon rungs are separate lines). The board says "Logged at X earlier" when the line moved."""
    if not date:
        return {}
    import tracker
    d = tracker.day_picks(date)
    if not len(d):
        return {}
    d = d[~d["pp_type"].isin(tracker.ALT_TYPES)]
    return {f"{r['player']}|{r['stat']}|{'pp' if r['dfs'] else 'book'}": dict(line=float(r["line"]), side=str(r["pick"]))
            for r in d.to_dict("records") if pd.notna(r.get("line")) and pd.notna(r.get("pick"))}


def slip_corr(hist, min_minutes=20):
    """How much prop legs move together, for the slip builder's Gaussian copula.

    Every player-game (20+ min) is turned into a normal score per stat *within that player's season*
    (rank -> inverse normal), so "above his own usual" is the latent event the copula models. Then:
      same: same player, stat a vs stat b in the same game     (e.g. PTS vs PRA)
      tm:   two teammates in the same game, stat a vs stat b   (usage fights vs pace / blowouts)
      op:   two opponents in the same game, stat a vs stat b   (game total / pace)
    Pearson correlation of normal scores = the Gaussian-copula rho. Also stores phi of the
    plain over-his-average indicators for reference. Cached in output/corr.json keyed by data date."""
    from scipy.stats import norm as _nd
    from config import OUT_DIR
    stats = [s for s in ORDER if s in hist.columns]
    h = hist[(hist["MIN"] >= min_minutes)][["PLAYER_ID", "GAME_ID", "TEAM", "OPP", "SEASON", "GAME_DATE", *stats]].dropna(subset=stats)
    key = f"{pd.to_datetime(h['GAME_DATE']).max().date()}|{len(h)}|{','.join(stats)}|{min_minutes}"
    f = OUT_DIR / "corr.json"
    try:
        c = json.loads(f.read_text())
        if c.get("key") == key:
            return c
    except Exception:  # noqa: BLE001
        pass
    g = h.groupby(["PLAYER_ID", "SEASON"])
    h = h[g["GAME_ID"].transform("size") >= 10].copy()  # need a real "usual" to be above/below
    g = h.groupby(["PLAYER_ID", "SEASON"])
    n = g["GAME_ID"].transform("size").to_numpy(float)
    Z = np.column_stack([_nd.ppf((g[s].rank(method="average").to_numpy() - .5) / n) for s in stats])
    O = np.column_stack([(h[s] > g[s].transform("mean")).to_numpy(float) for s in stats])

    def cc(A, B):  # cross-correlation matrix of columns of A vs columns of B
        A = (A - A.mean(0)) / (A.std(0) + 1e-12)
        B = (B - B.mean(0)) / (B.std(0) + 1e-12)
        return A.T @ B / len(A)

    def rnd(M):
        M = (M + M.T) / 2  # pairs are counted both ways: make it exactly symmetric
        return [[round(float(v), 3) for v in row] for row in M]

    idx = pd.DataFrame({"i": np.arange(len(h)), "PLAYER_ID": h["PLAYER_ID"].to_numpy(), "GAME_ID": h["GAME_ID"].to_numpy(),
                        "TEAM": h["TEAM"].to_numpy()})
    pr = idx.merge(idx, on="GAME_ID")
    pr = pr[pr["PLAYER_ID_x"] != pr["PLAYER_ID_y"]]
    tm, op = pr[pr["TEAM_x"] == pr["TEAM_y"]], pr[pr["TEAM_x"] != pr["TEAM_y"]]
    out = dict(key=key, stats=stats,
               same=rnd(cc(Z, Z)), tm=rnd(cc(Z[tm["i_x"]], Z[tm["i_y"]])), op=rnd(cc(Z[op["i_x"]], Z[op["i_y"]])),
               phi=dict(same=rnd(cc(O, O)), tm=rnd(cc(O[tm["i_x"]], O[tm["i_y"]])), op=rnd(cc(O[op["i_x"]], O[op["i_y"]]))),
               n=dict(games=int(h["GAME_ID"].nunique()), rows=int(len(h)), tm=int(len(tm) // 2), op=int(len(op) // 2)),
               asof=str(pd.to_datetime(h["GAME_DATE"]).max().date()))
    try:
        f.write_text(json.dumps(out))
    except Exception:  # noqa: BLE001
        pass
    return out


ZONES = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Left Corner 3", "Right Corner 3", "Above the Break 3"]


def _latest(name):
    """Most recent as-of snapshot (season averages per game) uploaded from the Chromebook."""
    try:
        import fetch
        d = fetch.load(name)
    except Exception:  # noqa: BLE001
        return None
    if d is None or not len(d) or "SNAP_DATE" not in d:
        return None
    return d[d["SNAP_DATE"] == d["SNAP_DATE"].max()]


def research(hist, fut):
    """Data behind the player sheet's research cards: shot zones vs the opponent's zone defense,
    rebound/assist chances, and how players at the same position have done against tonight's opponents."""
    out = {"pl": {}, "tz": {}, "lz": None, "asof": None, "vso": {}}
    tri = {}
    if "TEAM_ID" in hist:
        tri = hist.dropna(subset=["TEAM_ID"]).drop_duplicates("TEAM_ID", keep="last").set_index("TEAM_ID")["TEAM"].to_dict()
    want = set(fut["PLAYER_ID"].astype(int))
    tz = _latest("snap_tzone")
    if tz is not None:
        out["asof"] = str(pd.to_datetime(tz["SNAP_DATE"].iloc[0]).date())
        fgm = [tz[f"{z}|OPP_FGM"].sum() for z in ZONES]
        fga = [tz[f"{z}|OPP_FGA"].sum() for z in ZONES]
        out["lz"] = [_r(m / a, 3) if a else None for m, a in zip(fgm, fga)]
        for r in tz.itertuples(index=False):
            t = tri.get(r[0]) or tri.get(int(r[0]))
            if not t:
                continue
            row = tz[tz["TEAM_ID"] == r[0]].iloc[0]
            out["tz"][t] = [[_r(row[f"{z}|OPP_FG_PCT"], 3), _r(row[f"{z}|OPP_FGA"], 1)] for z in ZONES]
        for i, z in enumerate(ZONES):  # rank 1 = stingiest defense in that zone
            ranks = pd.Series({t: v[i][0] for t, v in out["tz"].items() if v[i][0] is not None}).rank(method="min")
            for t, rk in ranks.items():
                out["tz"][t][i].append(int(rk))
    pz, rb, ps = _latest("snap_pzone"), _latest("snap_reb"), _latest("snap_pass")
    def put(pid, k, v):
        out["pl"].setdefault(str(int(pid)), {})[k] = v
    if pz is not None:
        for _, row in pz[pz["PLAYER_ID"].isin(want)].iterrows():
            put(row["PLAYER_ID"], "z", [[_r(row[f"{z}|FGA"], 1), _r(row[f"{z}|FG_PCT"], 3)] for z in ZONES])
    if rb is not None:
        rk = rb[rb["GP"] >= 5]
        pct = rk["REB_CHANCES"].rank(pct=True)
        for i, row in rb[rb["PLAYER_ID"].isin(want)].iterrows():
            put(row["PLAYER_ID"], "reb", dict(reb=_r(row["REB"]), ch=_r(row["REB_CHANCES"]), conv=_r(row["REB_CHANCE_PCT"], 3),
                                            con=_r(row["REB_CONTEST_PCT"], 3), oc=_r(row["OREB_CHANCES"]), dc=_r(row["DREB_CHANCES"]),
                                            dist=_r(row["AVG_REB_DIST"]), pctl=_r(pct.get(i), 2)))
    if ps is not None:
        rk = ps[ps["GP"] >= 5]
        pct = rk["POTENTIAL_AST"].rank(pct=True)
        for i, row in ps[ps["PLAYER_ID"].isin(want)].iterrows():
            put(row["PLAYER_ID"], "ast", dict(ast=_r(row["AST"]), pot=_r(row["POTENTIAL_AST"]), passes=_r(row["PASSES_MADE"]),
                                            recv=_r(row["PASSES_RECEIVED"]), sec=_r(row["SECONDARY_AST"]), ftast=_r(row["FT_AST"]),
                                            pts=_r(row["AST_POINTS_CREATED"]), conv=_r(row["AST_TO_PASS_PCT"], 3), pctl=_r(pct.get(i), 2)))
    # shot dots + passing network from ESPN play-by-play (data/shots.csv.gz, built by pbp.py)
    try:
        from config import DATA_DIR
        from espn import norm as enorm
        f = DATA_DIR / "shots.csv.gz"
        sh = pd.read_csv(f) if f.exists() else None
    except Exception:  # noqa: BLE001
        sh = None
    if sh is not None and len(sh):
        key = lambda n: " ".join(enorm(n))  # noqa: E731
        sh["k"] = sh["player"].map(key)
        sh["ak"] = sh["ast"].fillna("").map(key)
        sh = sh.sort_values("date")
        out["shots_games"] = int(sh["eid"].nunique())
        for r in fut.drop_duplicates("PLAYER_ID").itertuples():
            k = key(r.PLAYER_NAME)
            mine = sh[sh["k"] == k]
            if not len(mine):
                continue
            eids = mine["eid"].drop_duplicates().tolist()
            last10 = mine[mine["eid"].isin(eids[-10:])]
            vs = mine[mine["opp"] == r.OPP].tail(150)
            gp = max(1, len(eids))
            team = mine["team"].iloc[-1]
            to = sh[(sh["ak"] == k) & (sh["team"] == team)].groupby("player").size().sort_values(ascending=False).head(5)
            frm = mine[(mine["ast"].fillna("") != "") & (mine["team"] == team)].groupby("ast").size().sort_values(ascending=False).head(5)
            put(r.PLAYER_ID, "sh", dict(l10=last10[["x", "y", "made"]].values.tolist()[-260:], n10=int(min(10, gp)),
                                        vs=vs[["x", "y", "made"]].values.tolist(), nvs=int(vs["eid"].nunique()),
                                        to=[[n, int(c), _r(c / gp, 1)] for n, c in to.items()],
                                        frm=[[n, int(c), _r(c / gp, 1)] for n, c in frm.items()],
                                        astd=_r(mine["made"].sum() and (mine["ast"].fillna("") != "").sum() / mine["made"].sum(), 3), gp=gp))
    # same-position players vs tonight's opponents (last 60 days, real minutes)
    h = hist[(hist["MIN"] >= 20)].copy()
    h["GAME_DATE"] = pd.to_datetime(h["GAME_DATE"])
    since = h["GAME_DATE"].max() - pd.Timedelta(days=60)
    cur = h[h["SEASON"] == h["SEASON"].max()]
    avg = cur.groupby("PLAYER_ID")[ORDER].mean()
    rec = h[h["GAME_DATE"] >= since]
    for opp in set(fut["OPP"]):
        g = rec[rec["OPP"] == opp].sort_values("GAME_DATE", ascending=False)
        for pos, x in g.groupby("POS"):
            rows = []
            for r in x.head(8).itertuples():
                a = avg.loc[r.PLAYER_ID] if r.PLAYER_ID in avg.index else None
                rows.append(dict(n=r.PLAYER_NAME, t=r.TEAM, d=f"{r.GAME_DATE.month}/{r.GAME_DATE.day}", m=_r(r.MIN, 0),
                                 s={t: [_r(getattr(r, t), 0), _r(a[t]) if a is not None else None] for t in ORDER if pd.notna(getattr(r, t, np.nan))}))
            out["vso"][f"{opp}|{pos}"] = rows
    return out


# ------------------------------------------------------------------ the public record
RECORD_ROWS = 300               # most graded rows the app carries: every play, then the newest leans. Totals cover everything
RES_NIGHTS = 4                  # nights of final stats sent along, so a visitor's own saved slips can be graded
NEW_PRICES_FROM = "2026-12-23"  # first slate priced against every sportsbook
CLOSE_FROM = "2026-12-23"       # the evening price check never worked before this slate: older rows have no closing price
MAX_EDGE = 0.15                 # past this the line is almost always missing news, so it is never a play
NEWS_AT = 0.60                  # and so is one the sportsbooks themselves put at 60% or more on our side (standard lines)
LINE_KEY = ["game_date", "player", "stat", "line"]


def _be(o):  # break-even win rate at the pick's odds
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def _col(d, c):
    return pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)


def _wilson(k, n, z=1.96):
    """95% range for a hit rate. Unlike the plain +/- formula it never leaves 0-100% (1-3 used to read "-19% to 69%")."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, float(mid - half)), min(1.0, float(mid + half))


def _hit(d):
    """Win rate vs break-even with a 95% range, for decided plays (no pushes). None when empty.
    said = the average chance we printed. need = plays still missing before a true win rate of `said` could be told
    apart from the break-even; it does not depend on the results so far, so a 1-3 start can't shrink it."""
    n = len(d)
    if not n:
        return None
    k = int((d["result"] == "win").sum())
    bev = float(d["pick_odds"].map(_be).mean()) if "pick_odds" in d else 0.5238
    lo, hi = _wilson(k, n)
    said = _col(d, "pick_prob").mean()
    said = None if pd.isna(said) else float(said)
    room = said - bev if said is not None else 0
    need = int(np.ceil(1.96 ** 2 * said * (1 - said) / room ** 2)) if room > 0.005 else None
    return dict(n=n, wp=round(k / n, 4), be=round(bev, 4), lo=round(lo, 4), hi=round(hi, 4),
                said=None if said is None else round(said, 4), need=None if need is None else max(0, need - n))


def _gap_split(d):
    """Books disagree vs agree: PrizePicks plays split by where the sportsbooks' line sat (tracker.add_gap)."""
    import tracker
    if "book_gap" not in d:
        d = tracker.add_gap(d)
    bg = pd.to_numeric(d["book_gap"], errors="coerce")
    d = d[bg.notna()]
    bg = bg[bg.notna()]
    if not len(d):
        return None
    bk = bg.map(tracker.gap_bucket)
    rows = [("agree", "Books agree (same line)", d[bg.abs() < 1e-9]),
            ("disagree", "Books disagree, line on our side", d[bg > 1e-9])]
    rows += [(lab, f"{lab}{'' if lab == '1 pt' else ' pts'} our way", d[bk == lab]) for lab in ("1 pt", "1.5–2", "2.5+")]
    rows.append(("against", "Books lean the other way", d[bg < -1e-9]))
    out = [dict(k=k, b=lab, **h) for k, lab, x in rows if (h := _hit(x))]
    return out or None


def _proof(plays, gaps=True):
    """The plays' win rate against the break-even, and (PrizePicks) split by where the sportsbooks' line sat."""
    out = {}
    d = plays[plays["result"] != "push"]
    if len(d):
        out["hit"] = _hit(d)
        if gaps:
            try:
                gs = _gap_split(d)
            except Exception as e:  # noqa: BLE001  a record extra: never break the record
                print("books-gap split skipped:", e)
                gs = None
            if gs:
                out["gap"] = gs
    return out


def _kinds(g):
    """What each logged line was. Nothing is judged again afterwards, so a pick never changes sides:
      play  the tracker's own `play` flag, set when the pick was logged. Rows from before that flag: edge PLAY_EDGE to 15%
      lean  edge 0 to PLAY_EDGE, or bigger but not a play (fewer than two sportsbooks behind it). Shown, never counted
      far   too good to be true: edge over 15%, or the sportsbooks at 60%+ on our side and not a play. Nearly always news
            we had not seen. Shown as a total, never counted
      ''    pass"""
    try:
        from tracker import PLAY_EDGE
    except Exception:  # noqa: BLE001
        PLAY_EDGE = 0.03
    if "edge" not in g:
        return np.full(len(g), "play", dtype=object)
    e = _col(g, "edge")
    big = (e >= PLAY_EDGE) & (e <= MAX_EDGE)
    flag = g["play"].map(lambda v: {"true": 1.0, "1": 1.0, "1.0": 1.0, "false": 0.0, "0": 0.0, "0.0": 0.0}.get(str(v).lower())
                         ).astype(float) if "play" in g else pd.Series(np.nan, index=g.index)
    pm, raw = _col(g, "pc").fillna(_col(g, "p_market")), _col(g, "edge_raw").fillna(e)
    ours = pm.where(g["pick"].astype(str) == "OVER", 1 - pm).round(4)
    play = (flag == 1) | (flag.isna() & big)
    far = (e > MAX_EDGE) | (raw > MAX_EDGE) | ((flag == 0) & (raw >= PLAY_EDGE) & (ours >= NEWS_AT))
    return np.select([play, far, big | ((e >= 0) & (e < PLAY_EDGE))], ["play", "far", "lean"], "").astype(object)


def _wl(d):
    r = d["result"]
    return dict(n=len(d), w=int((r == "win").sum()), l=int((r == "loss").sum()), p=int((r == "push").sum()))


def _rate(hit, who):
    """Hit rate with a 95% range. One player's lines from one game land together (points, points+rebounds, ...), so ten of
    them are worth far less than ten separate ones: the range uses the effective number of lines, not the raw count."""
    n, p = len(hit), float(hit.mean())
    v0 = p * (1 - p) / n
    v = float(((hit - p).groupby(who).sum() ** 2).sum()) / n ** 2
    ne = n / max(1.0, v / v0) if v0 > 0 else who.nunique()
    lo, hi = _wilson(p * ne, ne)
    return dict(n=n, g=int(who.nunique()), hit=round(p, 4), lo=round(lo, 4), hi=round(hi, 4))


def _checks(allg):
    """Honesty checks on every graded line (Passes too), each line once even if a sportsbook and PrizePicks both had it:
      cal   when we said 55-60%, how often did it hit?
      src   the sportsbooks, our projection alone and the mix we print: chance each gave its favorite vs how often that
            hit, and the log loss (lower = closer to what happened, a coin flip scores 0.6931)
      diff  PrizePicks' line differs from the sportsbooks' line: how often did the sportsbooks' side hit?"""
    d = allg.assign(pm=_col(allg, "p_market"), po=_col(allg, "p_over"), pb=_col(allg, "p_blend"), a=_col(allg, "actual"),
                    line=_col(allg, "line"), ref=_col(allg, "ref_line"))
    d = d[(d["a"] != d["line"]) & d["a"].notna() & d["line"].notna()]
    d = d.assign(y=(d["a"] > d["line"]).astype(float), who=d["game_date"] + "|" + d["player"].astype(str))
    out = {}
    x = d[d["dfs"] & d["ref"].notna() & (d["ref"] != d["line"]) & d["pm"].notna()].drop_duplicates(LINE_KEY)
    if len(x):
        up = x["ref"] > x["line"]
        be = float(x["pick_odds"].map(_be).mean()) if "pick_odds" in x else 0.542
        out["diff"] = dict(_rate(x["y"].where(up, 1 - x["y"]), x["who"]), be=round(be, 4),
                           said=round(float(x["pm"].where(up, 1 - x["pm"]).mean()), 4))
    u = d.sort_values("dfs", kind="stable").drop_duplicates(LINE_KEY)     # the sportsbook row first: it has a price
    x = u[(u["pb"] - 0.5).abs() > 1e-9]
    if len(x):
        q, h = x["pb"].where(x["pb"] > 0.5, 1 - x["pb"]), x["y"].where(x["pb"] > 0.5, 1 - x["y"])
        bins = pd.cut(q.round(6), [0.4999, .55, .60, .65, 1.0], labels=["50-55%", "55-60%", "60-65%", "65%+"], right=False)
        out["cal"] = [dict(b=str(b), said=round(float(q[i].mean()), 4), **_rate(h[i], x["who"][i]))
                      for b, i in x.groupby(bins, observed=True).groups.items() if len(i)]
    # only lines a sportsbook priced: a PrizePicks line with no book behind it carries a flat 50% that says nothing
    x = u[u["pm"].notna() & u["po"].notna() & (((u["pm"] - 0.5).abs() > 1e-9) | u["ref"].notna() | ~u["dfs"])]
    if len(x):
        def score(p):
            f, q = (p - 0.5).abs() > 1e-9, p.clip(1e-4, 1 - 1e-4)
            fav = lambda v: round(float(v[f].where(p[f] > 0.5, 1 - v[f]).mean()), 4) if f.any() else None  # noqa: E731
            return dict(said=fav(p), hit=fav(x["y"]), ll=round(float(-(x["y"] * np.log(q) + (1 - x["y"]) * np.log(1 - q)).mean()), 4))
        out["src"] = dict(n=len(x), g=int(x["who"].nunique()), coin=round(float(np.log(2)), 4), market=score(x["pm"]),
                          model=score(x["po"]), mix=score(x["pb"]) if x["pb"].notna().all() else None)
    return out


def _closing(d):
    """Did the sportsbooks move toward our side after we logged the pick? (Good picks and leans together.) None until a
    later price has really been recorded."""
    c = d[(d["game_date"] >= CLOSE_FROM) & _col(d, "clv").notna()]
    if "p_market_close" in c:
        c = c[_col(c, "p_market_close").notna()]
    if not len(c):
        return None
    b = _col(c, "clv_beat")
    up, down = int((b == 1).sum()), int((b == 0).sum())
    return dict(n=len(c), up=up, down=down, same=len(c) - up - down, avg=round(float(_col(c, "clv").mean()), 4))


def _results(d, upto):
    """{date: {player: {stat: final number}}} for the last few nights, from the lines we logged: enough to grade a saved
    slip on a later visit. None instead of stats = that night is finished and he has no box score (did not play)."""
    out, room = {}, RECORD_ROWS
    for day in sorted(set(d["game_date"]), reverse=True)[:RES_NIGHTS]:
        x, night = d[d["game_date"] == day], {}
        for who, y in x.groupby("player"):
            got = {s: _n(a) for s, a in zip(y["stat"], _col(y, "actual")) if pd.notna(a)}
            if got:
                parts = {"PRA": ("PTS", "REB", "AST"), "PR": ("PTS", "REB"), "PA": ("PTS", "AST"), "RA": ("REB", "AST"),
                         "STOCKS": ("STL", "BLK")}   # a sum the app can redo itself is left out
                night[who] = {s: a for s, a in got.items() if not all(k in got for k in parts.get(s, ("?",)))}
            elif upto and day < upto:
                night[who] = None
        if len(night) > room:
            break
        if night:
            out[day], room = night, room - len(night)
    return out


def load_record():
    """Everything the Record tab shows, from output/tracker_graded.csv. `picks` are the plays (what the headline W-L counts,
    and what the recap / share / landing pages read); leans, passes and checks are extras that never touch that count."""
    from config import OUT_DIR
    f = OUT_DIR / "tracker_graded.csv"
    if not f.exists():
        return {"picks": []}
    raw = pd.read_csv(f)
    raw = raw.assign(game_date=raw["game_date"].astype(str),
                     dfs=raw["dfs"].fillna(False).astype(bool) if "dfs" in raw else False)
    raw["kind"] = _kinds(raw)
    done = raw["result"].isin(["win", "loss", "push"])
    # goblins & demons are graded too, but kept out of the main record: their win rates sit far from 50%
    # by design and their payouts are assumed (tracker.PP_PAYOUT_MULT), so they get their own proof block
    is_alt = (raw["pp_type"].astype(object).fillna("").astype(str) if "pp_type" in raw else pd.Series("", index=raw.index)).isin(["goblin", "demon"])
    std, alt = raw[~is_alt], raw[is_alt & done & (raw["kind"] == "play")]
    allg = std[done[~is_alt]]
    # The record counts plays only: picks the board flagged before tip-off (see _kinds). Every line is still
    # logged in tracker_graded.csv.
    g = allg[allg["kind"] == "play"]
    try:
        import tracker
        g = tracker.add_gap(g)   # graded files from before the gap fields: derive them here
    except Exception:  # noqa: BLE001
        pass
    since, upto = (allg["game_date"].min(), allg["game_date"].max()) if len(allg) else (None, None)

    def pick(r, **kw):
        nb, gap = getattr(r, "nb", None), getattr(r, "book_gap", None)
        return dict(date=r.game_date, player=r.player, stat=r.stat, line=float(r.line), pick=r.pick, prob=float(r.pick_prob),
                    **kw, pp=bool(r.dfs), **({"gap": _n(gap, 1)} if pd.notna(gap) else {}), **({"nb": int(nb)} if pd.notna(nb) else {}))
    show = g.sort_values("game_date", kind="stable").tail(RECORD_ROWS)
    picks = [pick(r, actual=_r(r.actual), result=r.result, units=round(float(r.units), 3)) for r in show.itertuples()]
    wait = std[(std["result"] == "pending") & (std["kind"] == "play")]
    pend = [pick(r, st="none" if upto and r.game_date < upto else "wait") for r in wait.itertuples()]
    # leans: one per player and stat (PrizePicks' line first), and never a prop that was already a play that night
    prop = ["game_date", "player", "stat"]
    seen = set(map(tuple, pd.concat([g[prop], wait[prop]]).values))
    ln = allg[allg["kind"] == "lean"].sort_values("dfs", ascending=False, kind="stable").drop_duplicates(prop)
    ln = ln[[tuple(k) not in seen for k in ln[prop].values]] if len(ln) else ln
    rows = {}
    if len(ln):
        for r in ln.sort_values(["game_date", "edge"], ascending=False, kind="stable").head(max(0, RECORD_ROWS - len(picks))).itertuples():
            rows.setdefault(r.game_date, []).append([r.player, r.stat, _n(r.line), str(r.pick)[:1], round(float(r.pick_prob), 3),
                                                     _n(r.actual), r.result[0], int(r.dfs)])
    days = []
    for day in sorted(set(allg["game_date"]) | set(wait["game_date"])):
        x, y = _wl(g[g["game_date"] == day]), _wl(ln[ln["game_date"] == day])
        days.append(dict(d=day, w=x["w"], l=x["l"], p=x["p"], u=round(float(g.loc[g["game_date"] == day, "units"].sum()), 3),
                         lw=y["w"], ll=y["l"], lp=y["p"], props=len(std.loc[std["game_date"] == day, prop].drop_duplicates())))
    proof = {"all": _proof(g)}
    if g["dfs"].any():
        proof["pp"] = _proof(g[g["dfs"]])
    if len(alt):
        proof["alt"] = _proof(alt, gaps=False)   # goblin/demon lines sit off the book line by design
    try:
        checks = _checks(allg) if len(allg) else {}
    except Exception as e:  # noqa: BLE001  a record extra: never break the record
        print("record checks skipped:", e)
        checks = {}
    try:   # the same checks on lines priced the new way only, so a change can be judged on its own
        late = allg[allg["game_date"] >= NEW_PRICES_FROM]
        after = dict(_checks(late), **{"from": NEW_PRICES_FROM}) if len(late) and since < NEW_PRICES_FROM else None
    except Exception:  # noqa: BLE001
        after = None
    return dict(picks=picks, proof=proof, since=since, upto=upto, pend=pend, days=days,
                tot=dict(_wl(g), units=round(float(g["units"].sum()), 3)), leans=dict(_wl(ln), rows=rows), lines=_wl(allg),
                far=_wl(allg[allg["kind"] == "far"]), cal=checks.get("cal"), src=checks.get("src"), diff=checks.get("diff"), after=after,
                clv=_closing(pd.concat([g, ln]) if len(ln) else g), res=_results(std, upto))


def _blend_w():
    try:
        import tracker
        return tracker.blend_w()
    except Exception:  # noqa: BLE001
        return 0.05


# ------------------------------------------------------------------ the app's compact copy of the payload
# A 10-game board was 2.9 MB of HTML, most of it the same keys written thousands of times. _pack() writes the app's copy
# as plain arrays and unpack() (top of app_template.html) turns it back into exactly the shape build_payload returns, so
# nothing that reads D has to know. data.json keeps the full shape. tests/test_board.py runs both and compares.
AVG_KEYS = ["season", "home", "away", "vs"]
CTX_KEYS = ["rest", "b2b", "total", "spread", "pace", "miss", "missf", "oppmiss", "miles"]
REB_KEYS = ["reb", "ch", "conv", "con", "oc", "dc", "dist", "pctl"]
AST_KEYS = ["ast", "pot", "passes", "recv", "sec", "ftast", "pts", "conv", "pctl"]
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
DAY0 = pd.Timestamp("2020-01-01")
PACKED = {"proj", "lines", "games", "wo", "avg", "share", "ctx", "book", "pp", "pp_alt"}  # player fields with a compact form; others are copied


def _plain(o):
    """JSON-safe copy: NaN and infinity become null (JSON.parse rejects them), numpy numbers become Python ones, and
    whole floats become ints (12, not 12.0)."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        return None if not np.isfinite(o) else int(o) if o == int(o) else o
    return o


class _Table(dict):
    """value -> its index, in order of first use."""
    def __missing__(self, k):
        self[k] = len(self)
        return self[k]


def _pack(P):
    """The app's compact copy of a (plain) payload. See the note above; undone by unpack() in app_template.html."""
    names, teams, shares = _Table(), _Table(), _Table()
    order, season = P["order"], (P["players"][0]["season"] if P["players"] else "")
    row = lambda d, keys: [d.get(k) for k in keys]  # noqa: E731
    dots = lambda a: "".join(B64[min(63, max(0, int(x)))] + B64[min(63, max(0, int(y)))] + str(int(m)) for x, y, m in a)  # noqa: E731
    links = lambda a: [v for n, c, pg in a for v in (names[n], c, pg)]  # noqa: E731

    def day(d):
        m, dd, y = d.split("/")
        return (pd.Timestamp(2000 + int(y), int(m), int(dd)) - DAY0).days

    def log(p):
        """Every game the sheet can show, once: [day, opponent (minus = away), nine stats, teammates who sat] x n, flat.
        The recent games and the "without a teammate" games mostly overlap."""
        rows = {g["full"]: [g["o"], *row(g, WO_STATS), 0] for g in p["games"]}
        for r in (p.get("wo") or {}).get("g", ()):
            rows.setdefault(r[0], [r[1], *r[3:], 0])[-1] = r[2]
        rows = sorted((day(d), r) for d, r in rows.items())
        return [v for d, r in rows for v in (d, (1 + teams[r[0][-3:]]) * (-1 if r[0][0] == "@" else 1), *r[1:])]

    def line(e, bk):
        """A line without what the reader can work out: nulls, and what it shares with the sportsbooks' own entry."""
        e = {k: v for k, v in e.items() if v is not None and k != "dfs"}
        if bk is None:
            return e
        e = {k: v for k, v in e.items() if (k, v) != ("book", "PrizePicks")}
        same = {"rl": "line", "ro": "over", "ru": "under", "rb": "book", "bk": "bk", "nb": "nb", "fl": "fl"}
        for k, b in same.items():
            if bk.get(b) is not None:
                if e.get(k) == bk[b]:
                    del e[k]
                else:
                    e.setdefault(k, None)   # really missing here, though the book entry has one
        return e

    def player(p):
        easy = {"jersey": None, "status": None, "home": 0, "mine": False, "notes": "", "vs_n": 0, "date": P["slate"], "season": season}
        o = {k: v for k, v in p.items() if k not in PACKED and (k not in easy or v != easy[k])}
        bk = p["book"]
        o.update(proj=row(p["proj"], order), log=log(p), avg=[row(p["avg"][k], order) if p["avg"][k] else 0 for k in AVG_KEYS],
                 share=shares[json.dumps(p["share"])], ctx=row(p["ctx"], CTX_KEYS) + row(p["ctx"]["dvp"], DVP_FOR))
        if bk:
            o["book"] = {t: line(e, None) for t, e in bk.items()}
        if p["pp"]:
            o["pp"] = {t: line(e, bk.get(t) or {}) for t, e in p["pp"].items()}
        if p["pp_alt"]:
            o["pp_alt"] = {t: [line(e, bk.get(t) or {}) for e in a] for t, a in p["pp_alt"].items()}
        if p.get("wo"):
            o["wo"] = [[m["n"], m["s"], m["out"], m["k"], m["nw"], m["b"], row(m["w"], WO_STATS) if m["w"] else 0] for m in p["wo"]["m"]]
        return o

    def study(v):  # the research cards' numbers for one player
        o = dict(v)
        for k, keys in (("reb", REB_KEYS), ("ast", AST_KEYS)):
            if k in v:
                o[k] = row(v[k], keys)
        if "sh" in v:
            h = v["sh"]
            o["sh"] = [dots(h["l10"]), h["n10"], dots(h["vs"]), h["nvs"], links(h["to"]), links(h["frm"]), h["astd"], h["gp"]]
        return o
    out = dict(P, players=[player(p) for p in P["players"]], season=season)
    if P.get("rs"):
        rs = P["rs"]
        out["rs"] = dict(rs, pl={k: study(v) for k, v in rs["pl"].items()},
                         vso={k: [[x["n"], x["t"], x["d"], x["m"], *(v for t in order for v in (x["s"].get(t) or (None, None)))] for x in a]
                              for k, a in rs["vso"].items()})
    out["pack"] = dict(names=list(names), teams=list(teams), shares=[json.loads(k) for k in shares], games=WO_STATS, avg=AVG_KEYS,
                       ctx=CTX_KEYS, dvp=list(DVP_FOR), reb=REB_KEYS, ast=AST_KEYS)
    return out


def summary(payload):
    """The few numbers the landing page shows (site/summary.json), so it doesn't have to download the whole board."""
    g = sorted((payload.get("record") or {}).get("picks") or [], key=lambda p: p["date"])
    n = {k: sum(p["result"] == k for p in g) for k in ("win", "loss", "push")}
    keep = ("date", "player", "stat", "line", "pick", "result", "actual", "pp")
    return dict(generated=payload.get("generated"), built=payload.get("built"), slate=payload.get("slate"), slate_date=payload.get("slate_date"), lines_at=payload.get("lines_at"),
                meta=payload.get("meta"), next=payload.get("next"),
                record=dict(plays=len(g), wins=n["win"], losses=n["loss"], pushes=n["push"], units=round(sum(p["units"] for p in g), 2),
                            since=g[0]["date"] if g else None, last=[{k: p.get(k) for k in keep} for p in g[::-1][:8]]))


def render(payload, path, scoring=None, **extra):
    """Writes the app (app_template.html + a compact copy of the data), data.json (the full data, for anything else that
    reads it), summary.json (the landing page's few numbers) and the share pages."""
    import os
    import time
    from pathlib import Path
    site = {}
    try:
        site = json.loads((Path(__file__).parent / "site.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    payload = dict(payload, scoring=(scoring or "espn").upper(), share=bool(os.environ.get("HL_SITE")),
                   waitlist=site.get("waitlist") or None, blend=_blend_w(), built=int(time.time()), **extra)
    payload = _plain(payload)
    dump = lambda o: json.dumps(o, separators=(",", ":"), default=str)  # noqa: E731
    data, tpl = dump(payload), (Path(__file__).parent / "app_template.html").read_text(encoding="utf-8")
    try:
        app = dump(_pack(payload))
    except Exception as e:  # noqa: BLE001  the app reads the full shape too: a bigger page beats no page
        print("compact app data skipped, writing the full payload:", repr(e))
        app = data
    path.write_text(tpl.replace("/*DATA*/null", app.replace("<", "\\u003c")), encoding="utf-8")
    (path.parent / "data.json").write_text(data, encoding="utf-8")
    (path.parent / "summary.json").write_text(dump(summary(payload)), encoding="utf-8")
    render_share(data.replace("</", "<\\/"), path.parent / "share.html", tpl)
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


