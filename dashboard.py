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
                            + [_n(v, 0 if s == "MIN" else 1) for s, v in zip(WO_STATS, vals[i])])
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
    try:
        logged = logged_picks(slate_date)
    except Exception as e:  # noqa: BLE001  a board extra: never break the board
        print("logged-picks map skipped:", e)
        logged = {}
    return dict(players=players, disp=model.disp, labels=STAT_LABEL, order=ORDER, slate=slate, slate_date=slate_date, meta=meta, rs=rs, corr=corr, ppbe=ppbe,
                generated=pd.Timestamp.now().strftime("%b %d, %I:%M %p"), record=load_record(), logged=logged,
                tuning=load_tuning())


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


def _be(o):  # break-even win rate at the pick's odds
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def _hit(d):
    """Win rate vs break-even with a 95% range, for decided plays (no pushes). None when empty."""
    n = len(d)
    if not n:
        return None
    wp = float((d["result"] == "win").mean())
    bev = float(d["pick_odds"].map(_be).mean()) if "pick_odds" in d else 0.5238
    half = 1.96 * np.sqrt(max(wp * (1 - wp), 0.2) / n)
    gap = abs(wp - bev)
    need = int(np.ceil(1.96 ** 2 * max(wp * (1 - wp), 0.2) / gap ** 2)) if gap > 0.005 else None
    return dict(n=n, wp=round(wp, 4), be=round(bev, 4), lo=round(wp - half, 4), hi=round(wp + half, 4),
                need=max(0, need - n) if need else None)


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


def _proof(allg, plays, gaps=True):
    """How do we know it isn't a coin flip? Scored every morning from graded results."""
    out = {}
    d = plays[plays["result"] != "push"]
    n = len(d)
    if n:
        out["hit"] = _hit(d)
        if gaps:
            try:
                gs = _gap_split(d)
            except Exception as e:  # noqa: BLE001  a record extra: never break the record
                print("books-gap split skipped:", e)
                gs = None
            if gs:
                out["gap"] = gs
    # model vs market: whose probabilities were closer to what happened (every graded line, not just plays)
    m = allg.copy()
    for c in ("p_over", "p_market", "p_blend", "actual", "line"):
        if c in m:
            m[c] = pd.to_numeric(m[c], errors="coerce")
    if {"p_over", "p_market", "actual", "line"} <= set(m.columns):
        m = m.dropna(subset=["p_over", "p_market", "actual", "line"])
        m = m[(m["actual"] != m["line"]) & ((m["p_market"] - 0.5).abs() > 1e-9)]  # a flat 50/50 says nothing
        if len(m):
            y = (m["actual"] > m["line"]).astype(float)
            ll = lambda p: float(-(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1))).mean())  # noqa: E731
            out["vs"] = dict(n=int(len(m)), model=round(ll(m["p_over"]), 4), market=round(ll(m["p_market"]), 4),
                             blend=round(ll(m["p_blend"]), 4) if "p_blend" in m and m["p_blend"].notna().all() else None)
    # closing-line value: did the books' price move toward our side between the noon pull and 6 pm?
    if "clv_beat" in plays:
        c = plays.assign(cb=pd.to_numeric(plays["clv_beat"], errors="coerce"),
                         cv=pd.to_numeric(plays["clv"], errors="coerce") if "clv" in plays else np.nan)
        tot = int(c["cv"].notna().sum())
        c = c[c["cb"].notna()]
        if len(c):
            out["clv"] = dict(n=int(len(c)), beat=round(float(c["cb"].mean()), 4), avg=round(float(c["cv"].mean()), 4),
                              tracked=tot)
    if n:
        bins = pd.cut(d["pick_prob"].astype(float), [0, .55, .60, .65, 1.0], labels=["50-55%", "55-60%", "60-65%", "65%+"])
        out["cal"] = [dict(b=str(b), n=int(len(x)), said=round(float(x["pick_prob"].mean()), 3),
                           hit=round(float((x["result"] == "win").mean()), 3))
                      for b, x in d.groupby(bins, observed=True) if len(x)]
    return out


def load_record():
    from config import OUT_DIR
    f = OUT_DIR / "tracker_graded.csv"
    if not f.exists():
        return {"picks": []}
    allg = pd.read_csv(f)
    allg = allg[allg["result"].isin(["win", "loss", "push"])]
    # goblins & demons are graded too, but kept out of the main record: their win rates sit far from 50%
    # by design and their payouts are assumed (tracker.PP_PAYOUT_MULT), so they get their own proof block
    t = allg["pp_type"].fillna("").astype(str) if "pp_type" in allg else pd.Series("", index=allg.index)
    alt_all, allg = allg[t.isin(["goblin", "demon"])], allg[~t.isin(["goblin", "demon"])]
    g = allg
    # The record counts plays only: picks the board flagged before tip-off (edge >= PLAY_EDGE, not a
    # suspicious >15% edge). Every line is still logged in tracker_graded.csv.
    try:
        from tracker import PLAY_EDGE
    except Exception:  # noqa: BLE001
        PLAY_EDGE = 0.03
    if "edge" in g:
        e = pd.to_numeric(g["edge"], errors="coerce")
        g = g[(e >= PLAY_EDGE) & (e <= 0.15)]
    dfs = g["dfs"].fillna(False).astype(bool) if "dfs" in g else pd.Series(False, index=g.index)
    try:
        import tracker
        g = tracker.add_gap(g)   # graded files from before the gap fields: derive them here
    except Exception:  # noqa: BLE001
        pass
    gp = pd.to_numeric(g["book_gap"], errors="coerce") if "book_gap" in g else pd.Series(np.nan, index=g.index)
    picks = [dict(date=str(r.game_date), player=r.player, stat=r.stat, line=float(r.line), pick=r.pick,
                  prob=float(r.pick_prob), actual=_r(r.actual), result=r.result, units=round(float(r.units), 3),
                  pp=bool(x), **({"gap": _n(gv, 1)} if pd.notna(gv) else {}))
             for r, x, gv in zip(g.itertuples(), dfs, gp)]
    proof = {"all": _proof(allg, g)}
    if dfs.any():
        proof["pp"] = _proof(allg[allg["dfs"].fillna(False).astype(bool)], g[dfs])
    if len(alt_all) and "edge" in alt_all:
        e = pd.to_numeric(alt_all["edge"], errors="coerce")
        ap = alt_all[(e >= PLAY_EDGE) & (e <= 0.15)]
        if len(ap):
            proof["alt"] = _proof(alt_all, ap, gaps=False)   # goblin/demon lines sit off the book line by design
    return {"picks": picks, "proof": proof}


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


