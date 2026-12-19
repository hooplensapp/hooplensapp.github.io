"""Vertical 9:16 videos for TikTok / Reels / Shorts (1080x1920, 30 fps, H.264).

    python make_video.py daily <app index.html> <share dir> [--force]   -> share/daily.mp4 + daily.jpg (~17 s)
    python make_video.py recap <share dir>                              -> share/recap.mp4 + recap.jpg (~10 s)
    python make_video.py auto  <app index.html> <share dir>             -> what the nightly run calls

daily: hook card ("Tonight's top 3 PrizePicks plays" + date) -> the PrizePicks board scrolling -> the #1 play's
player sheet (probability ring, last-games bars, shot chart vs the opponent's defense) -> end card (site + disclaimer).
It records the real app (Chromium screencast), so it always matches what people see on the site.
recap: last night's recap card (share/recap-story.png) with a slow zoom, then the end card.

auto (Eastern time): the daily video only between 11 am (lines are pulled at ~11:47 am) and the 6:50 pm pick lock,
only for tonight's slate and only with 3+ plays (edge >= 3%). The recap video whenever share/recap-story.png exists (it's the same card all day, so the
app's VIDEO button keeps working on every run). After the lock it carries tonight's video over from the live site.
Reads share/top3.json and share/recap.json written by make_share.py. No music: add a sound inside TikTok
(those are licensed there).
HL_NOW=2026-12-18T11:50 (Eastern) pretends it's that time - for testing the time windows.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
URL = os.environ.get("HL_URL", "hooplensapp.github.io")
LOCK = (18, 50)          # picks lock at 6:50 pm ET (main.py)
OPEN = 11                # tonight's video from 11 am ET (the line pull runs at ~11:47 am)
PLAY_EDGE = 0.03
W, H = 405, 720          # CSS viewport (a phone) recorded at 1080x1920
SCALE = 1080 / W
DISCLAIMER = "Not financial advice. Age limits and legality vary by state."


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # pip install imageio-ffmpeg (static build with libx264)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        sys.exit("ffmpeg not found (apt install ffmpeg, or pip install imageio-ffmpeg)")


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart"]


def logo_uri() -> str:
    f = HERE / "logo.svg"
    return "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else ""


def end_card(full_page: bool = False) -> str:
    """The closing card. Same markup is laid over the app (daily) or rendered on its own (recap)."""
    inner = f"""<div id="hl-endin" style="text-align:center;padding:0 26px;opacity:0;transform:translateY(10px) scale(.97);transition:opacity .45s .05s,transform .45s .05s">
<img src="{logo_uri()}" style="width:92px;height:92px;border-radius:24px;box-shadow:0 0 44px rgba(138,127,255,.55)">
<div style="margin-top:20px;font:800 34px/1 'Archivo',Inter,sans-serif;letter-spacing:6px;color:#eef4ff">HOOP<span style="margin-left:8px;background:linear-gradient(100deg,#3cf0ff,#6fb4ff 50%,#a15eff);-webkit-background-clip:text;background-clip:text;color:transparent">LENS</span></div>
<div style="margin-top:14px;font:700 13px 'Archivo',Inter,sans-serif;letter-spacing:2.5px;color:#8b97b6">FULL BOARD · PLAYER RESEARCH · GRADED RECORD</div>
<div style="margin:22px auto 0;display:inline-block;padding:13px 20px;border-radius:14px;background:linear-gradient(100deg,#3cf0ff,#6fb4ff 50%,#a15eff);color:#fff;font:800 19px 'Archivo',Inter,sans-serif;letter-spacing:.6px;box-shadow:0 0 26px rgba(138,127,255,.5)">{URL}</div>
<div style="margin-top:12px;font:600 13px 'Archivo',Inter,sans-serif;letter-spacing:1.5px;color:#b4ffd6">LINK IN BIO</div>
<div style="margin-top:34px;font:600 12.5px/1.5 Inter,sans-serif;color:#c8d3ea">{DISCLAIMER}</div>
<div style="margin-top:4px;font:500 11px/1.5 Inter,sans-serif;color:#8b97b6">Model estimates, not guarantees. Gambling problem? Call <span style=\"white-space:nowrap\">1-800-GAMBLER</span>.</div></div>"""
    bg = ("radial-gradient(600px 300px at 50% 18%,rgba(138,127,255,.28),transparent 70%),"
          "radial-gradient(500px 400px at 110% 90%,rgba(161,94,255,.10),transparent 60%),#060810")
    if full_page:
        return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>*{{margin:0;box-sizing:border-box}}html,body{{width:{W}px;height:{H}px;overflow:hidden}}</style></head>
<body style="display:grid;place-items:center;background:{bg}">{inner}</body></html>"""
    return f'<div id="hl-end" style="position:fixed;inset:0;z-index:300;display:grid;place-items:center;background:{bg};opacity:0;transition:opacity .4s">{inner}</div>'


HOOK_JS = """([date,logo])=>{const d=document.createElement('div');d.id='hl-hook';
d.style.cssText='position:fixed;inset:0;z-index:300;display:flex;flex-direction:column;justify-content:center;padding:0 30px 40px;transition:opacity .35s,transform .35s;'+
 'background:radial-gradient(520px 340px at 50% 8%,rgba(138,127,255,.30),transparent 70%),radial-gradient(420px 420px at 105% 85%,rgba(161,94,255,.12),transparent 60%),radial-gradient(380px 380px at -10% 70%,rgba(70,245,154,.07),transparent 60%),#060810';
d.innerHTML=`<div style="display:flex;align-items:center;gap:11px"><img src="${logo}" style="width:42px;height:42px;border-radius:12px;box-shadow:0 0 22px rgba(138,127,255,.5)">
<div style="font:800 21px/1 var(--d);letter-spacing:3px">HOOP<span style="margin-left:5px;background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent">LENS</span></div></div>
<div style="margin-top:30px;font:800 47px/1.02 var(--d);letter-spacing:-.6px;color:var(--tx)">Today's<br>daily<br><span style="background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent;filter:drop-shadow(0 0 18px rgba(87,201,255,.45))">picks</span><br>plays</div>
<div style="margin-top:24px;display:flex;gap:8px;flex-wrap:wrap"><span style="font:700 13px var(--d);letter-spacing:2px;padding:8px 13px;border-radius:999px;border:1px solid rgba(138,127,255,.55);box-shadow:0 0 14px rgba(138,127,255,.25);color:#eef4ff">${date}</span>
<span style="font:700 13px var(--d);letter-spacing:2px;padding:8px 13px;border-radius:999px;border:1px solid var(--ln);color:var(--mu)">MODEL VS THE LINE</span></div>
<div style="position:absolute;left:30px;right:30px;bottom:44px;height:3px;border-radius:3px;background:var(--grad);box-shadow:0 0 14px rgba(87,201,255,.6)"></div>`;
document.body.appendChild(d)}"""

CAP_JS = """(t)=>{let c=document.getElementById('hl-cap');if(!t){if(c)c.style.opacity=0;return}
if(!c){c=document.createElement('div');c.id='hl-cap';c.style.cssText='position:fixed;left:16px;right:16px;top:64px;z-index:250;text-align:center;pointer-events:none;transition:opacity .25s,transform .25s';document.body.appendChild(c)}
c.innerHTML=`<span style="display:inline-block;padding:9px 14px;border-radius:13px;background:rgba(6,8,16,.86);backdrop-filter:blur(8px);border:1px solid rgba(138,127,255,.55);box-shadow:0 0 18px rgba(138,127,255,.3),0 8px 24px rgba(0,0,0,.5);font:800 15.5px/1.25 var(--d);letter-spacing:.2px;color:#eef4ff">${t}</span>`;
c.style.opacity=0;c.style.transform='translateY(-6px)';requestAnimationFrame(()=>requestAnimationFrame(()=>{c.style.opacity=1;c.style.transform='none'}))}"""

SCROLL_JS = """([sel,to,ms])=>new Promise(r=>{const el=sel?document.querySelector(sel):document.scrollingElement;if(!el)return r();
const y0=el.scrollTop,dy=Math.max(0,Math.min(to,el.scrollHeight-el.clientHeight))-y0,t0=performance.now();
const f=t=>{const k=Math.min(1,(t-t0)/ms),e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;el.scrollTop=y0+dy*e;k<1?requestAnimationFrame(f):r()};requestAnimationFrame(f)})"""

# y (inside the sheet's scroll area) that puts element `sel` just under the caption
SHEET_Y = """(sel)=>{const s=document.getElementById('sheet'),e=s.querySelector(sel);if(!e)return null;
return Math.round(e.getBoundingClientRect().top-s.getBoundingClientRect().top+s.scrollTop-56)}"""


def now_et() -> datetime:
    """Eastern time now; HL_NOW (ISO, Eastern if no offset) overrides it for tests."""
    fake = os.environ.get("HL_NOW", "").strip()
    if fake:
        t = datetime.fromisoformat(fake)
        return t.replace(tzinfo=ET) if t.tzinfo is None else t.astimezone(ET)
    return datetime.now(ET)


def daily_window(now: datetime, slate: str) -> str:
    """What auto does about tonight's video: 'make', 'locked' (carry it over), 'early' or 'not-tonight'."""
    if slate != now.strftime("%Y-%m-%d"):
        return "not-tonight"
    if (now.hour, now.minute) >= LOCK:
        return "locked"
    if now.hour < OPEN:
        return "early"
    return "make"


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plays_of(top: dict) -> list:
    return [p for p in top.get("plays", []) if (p.get("edge") or 0) >= PLAY_EDGE]


def nice_date(top: dict) -> str:
    try:
        return datetime.strptime(top["date"], "%Y-%m-%d").strftime("%a %b %-d").upper()
    except Exception:  # noqa: BLE001
        return (top.get("slate") or datetime.now(ET).strftime("%a %b %-d")).upper()


def encode_frames(frames, stop_ts, out: Path, tmp: Path):
    """CDP screencast frames (only sent when the screen changes) -> constant 30 fps H.264."""
    lst = tmp / "list.txt"
    with lst.open("w") as f:
        for i, (ts, data) in enumerate(frames):
            fp = tmp / f"f{i:05d}.jpg"
            fp.write_bytes(base64.b64decode(data))
            nxt = frames[i + 1][0] if i + 1 < len(frames) else stop_ts
            f.write(f"file '{fp}'\nduration {max(nxt - ts, 0.001):.4f}\n")
        f.write(f"file '{fp}'\n")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "scale=1080:1920:flags=lanczos,fps=30,format=yuv420p", *ENC, str(out)], check=True)


def poster(mp4: Path, at: float, out: Path):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{at}", "-i", str(mp4), "-frames:v", "1",
                    "-q:v", "3", str(out)], check=True)


def make_daily(app: Path, share: Path, chrome: str | None = None) -> Path:
    from playwright.sync_api import sync_playwright
    top = json.loads((share / "top3.json").read_text())
    plays = plays_of(top)
    if len(plays) < 3:
        raise SystemExit(f"Daily video skipped: only {len(plays)} plays tonight (need 3)")
    p1 = top["plays"][0]
    out = share / "daily.mp4"
    frames, tmp = [], Path(tempfile.mkdtemp())
    t0 = time.time()
    with sync_playwright() as pw:
        b = pw.chromium.launch(**({"executable_path": chrome} if chrome else {}))
        ctx = b.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE,
                            reduced_motion="no-preference", has_touch=False)
        page = ctx.new_page()
        page.goto(app.resolve().as_uri() + "?pro=1", wait_until="load")   # Pro view: the full board
        page.wait_for_selector(".play", timeout=20000)
        try:
            page.evaluate("document.fonts.ready.then(()=>1)")
        except Exception:  # noqa: BLE001
            pass
        # board on the #1 play's market + stat, so its card is the one we tap
        if not p1.get("dfs") and page.locator('[data-m="book"]').count():
            page.click('[data-m="book"]')
        if page.locator(f'.chip[data-s="{p1["stat"]}"]').count():
            page.click(f'.chip[data-s="{p1["stat"]}"]')
        page.wait_for_timeout(400)
        card = f'.play[data-id="{p1["id"]}"]'
        if not page.locator(card).count():
            card = ".play"
        page.evaluate("window.scrollTo(0,0)")
        page.evaluate(HOOK_JS, [nice_date(top), logo_uri()])
        page.wait_for_timeout(250)

        cdp = ctx.new_cdp_session(page)

        def on_frame(ev):
            frames.append((ev["metadata"]["timestamp"], ev["data"]))
            try:
                cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            except Exception:  # noqa: BLE001
                pass
        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": 1080, "maxHeight": 1920, "everyNthFrame": 1})
        wait = page.wait_for_timeout
        wait(1500)                                                   # 1.5 s hook card
        page.evaluate("(()=>{const h=document.getElementById('hl-hook');h.style.opacity=0;h.style.transform='scale(1.03)'})()")
        wait(350)
        page.evaluate("document.getElementById('hl-hook').remove()")
        wait(700)                                                    # the headline, clean
        page.evaluate(CAP_JS, "Every PrizePicks line vs the model")
        page.evaluate(SCROLL_JS, [None, 520, 2300])                  # the board scrolling
        wait(350)
        page.evaluate(SCROLL_JS, [None, 0, 900])
        page.evaluate(CAP_JS, "")
        page.locator(card).first.scroll_into_view_if_needed()
        wait(250)
        box = page.locator(card).first.bounding_box()                # tap the #1 play
        x, y = box["x"] + box["width"] * 0.42, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        wait(110)
        page.mouse.up()
        wait(150)
        call = f'{_esc(p1["side"])} {p1["line"]} {_esc(p1["label"])}'
        page.evaluate(CAP_JS, f'#1 · {_esc(p1["player"])} <span style="color:{"#46f59a" if p1["side"] in ("MORE", "OVER") else "#ff5b78"}">{call}</span>')
        wait(2300)                                                   # ring fills, AI read
        yb = page.evaluate(SHEET_Y, ".bars")
        if yb is not None:
            page.evaluate(CAP_JS, "Every recent game vs tonight's line")
            page.evaluate(SCROLL_JS, ["#sheet", yb - 40, 1000])
            wait(2100)
        yc = page.evaluate(SHEET_Y, ".court")
        if yc is not None:
            page.evaluate(CAP_JS, f"Where he shoots · {_esc(p1['opp'])} defense by zone")
            page.evaluate(SCROLL_JS, ["#sheet", yc - 60, 1000])
            wait(1100)
            if page.locator('[data-shot="def"]').count():           # flip to the opponent's zone defense
                page.locator('[data-shot="def"]').first.click()
            wait(1500)
        page.evaluate(CAP_JS, "")
        page.evaluate("(h)=>{document.body.insertAdjacentHTML('beforeend',h);requestAnimationFrame(()=>requestAnimationFrame(()=>{document.getElementById('hl-end').style.opacity=1;const i=document.getElementById('hl-endin');i.style.opacity=1;i.style.transform='none'}))}", end_card())
        wait(2900)                                                   # end card
        stop = time.time()
        cdp.send("Page.stopScreencast")
        b.close()
    if len(frames) < 20:
        raise SystemExit(f"Recording failed: only {len(frames)} frames")
    # CDP timestamps are wall-clock seconds; the last frame is held until we stopped
    stop_ts = max(frames[-1][0] + 0.5, stop) if abs(frames[0][0] - t0) < 600 else frames[-1][0] + 2.5
    encode_frames(frames, stop_ts, out, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    poster(out, 0.8, share / "daily.jpg")
    (share / "daily.json").write_text(json.dumps({"date": top.get("date"), "made": datetime.now(ET).isoformat(timespec="minutes"),
                                                  "plays": top["plays"][:3]}, indent=1))
    print(f"saved {out} ({len(frames)} frames, {stop_ts - frames[0][0]:.1f}s, {time.time() - t0:.0f}s to make)")
    return out


def make_recap(share: Path, chrome: str | None = None) -> Path:
    from playwright.sync_api import sync_playwright
    src = share / "recap-story.png"
    if not src.exists():
        raise SystemExit("Recap video skipped: no recap-story.png (no graded picks yet)")
    t0, tmp = time.time(), Path(tempfile.mkdtemp())
    end = tmp / "end.png"
    with sync_playwright() as pw:
        b = pw.chromium.launch(**({"executable_path": chrome} if chrome else {}))
        pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        pg.set_content(end_card(full_page=True).replace("opacity:0;transform:translateY(10px) scale(.97);", ""), wait_until="load")
        try:
            pg.evaluate("document.fonts.ready.then(()=>1)")
        except Exception:  # noqa: BLE001
            pass
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(end))
        b.close()
    out, A, F, E = share / "recap.mp4", 7.6, 0.5, 2.9          # card 7.6 s, 0.5 s crossfade, end card
    n = int(A * 30)
    zoom = (f"[0:v]scale=2160:3840:flags=lanczos,zoompan=z='1+0.06*on/{n}':x='(iw-iw/zoom)/2':"
            f"y='(ih-ih/zoom)*0.35*on/{n}':d=1:s=1080x1920:fps=30,format=yuv420p,setsar=1[a];"
            f"[1:v]scale=1080:1920,fps=30,format=yuv420p,setsar=1[b];"
            f"[a][b]xfade=transition=fade:duration={F}:offset={A - F},format=yuv420p[v]")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", f"{A}", "-i", str(src),
                    "-loop", "1", "-framerate", "30", "-t", f"{E}", "-i", str(end),
                    "-filter_complex", zoom, "-map", "[v]", *ENC, str(out)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    poster(out, 0.3, share / "recap.jpg")
    print(f"saved {out} ({A + E - F:.1f}s, {time.time() - t0:.0f}s to make)")
    return out


def carry_over(share: Path, slate: str) -> bool:
    """After the lock, keep tonight's video on the site (the site is rebuilt every run)."""
    base = f"https://{URL}/share/"
    try:
        info = json.loads(urllib.request.urlopen(base + "daily.json", timeout=20).read())
        if info.get("date") != slate:
            return False
        for f in ("daily.mp4", "daily.jpg", "daily.json"):
            (share / f).write_bytes(urllib.request.urlopen(base + f, timeout=60).read())
        print("Kept tonight's video from the live site")
        return True
    except Exception as e:  # noqa: BLE001
        print("No video to carry over:", str(e).splitlines()[0] if str(e) else e)
        return False


def auto(app: Path, share: Path):
    now = now_et()
    today = now.strftime("%Y-%m-%d")
    if (share / "recap-story.png").exists():
        try:
            make_recap(share)
        except SystemExit as e:
            print(e)
        except Exception as e:  # noqa: BLE001
            print("Recap video failed:", e)
    top = json.loads((share / "top3.json").read_text()) if (share / "top3.json").exists() else {}
    slate = top.get("date") or ""
    w = daily_window(now, slate) if top else None
    if not top:
        print("Daily video skipped: no top3.json (share images didn't run)")
    elif w == "not-tonight":
        print(f"Daily video skipped: board is for {slate or '?'}, not tonight ({today})")
    elif w == "locked":
        print("Daily video skipped: picks are locked (6:50 pm ET)")
        carry_over(share, slate)
    elif w == "early":
        print("Daily video skipped: lines come in at ~11:47 am ET")
    else:
        make_daily(app, share)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    force = "--force" in sys.argv
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "daily":
        app, share = Path(a[1]), Path(a[2] if len(a) > 2 else "site/share")
        top = json.loads((share / "top3.json").read_text())
        now = now_et()
        if not force and daily_window(now, top.get("date") or "") in ("not-tonight", "locked"):
            sys.exit("Not tonight's slate, or past the 6:50 pm lock (use --force to make it anyway)")
        make_daily(app, share)
    elif cmd == "recap":
        make_recap(Path(a[1] if len(a) > 1 else "site/share"))
    elif cmd == "auto":
        auto(Path(a[1]), Path(a[2] if len(a) > 2 else "site/share"))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
