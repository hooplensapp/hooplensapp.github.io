"""Record a 9:16 TikTok/Reels/Shorts clip of the app (1080x1920, ~18 s).

    python make_video.py <app index.html> <out.mp4> [chrome path]

Storyboard: boot intro + hook text -> board with tonight's edges -> tap the best play ->
player sheet (AI read, game bars) -> end card (link in bio, 21+). No music: add a
TikTok sound in the app (those are licensed for use there).
"""
import base64
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

SRC = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "tonight.mp4").resolve()
CHROME = sys.argv[3] if len(sys.argv) > 3 else None
W, H, SCALE = 405, 720, 1080 / 405

HOOK = """(()=>{const d=document.createElement('div');d.id='hook';d.innerHTML='I trained an AI on <b>every NBA game</b>.<br>Here\\'s what it likes tonight.';
d.style.cssText='position:fixed;left:14px;right:14px;top:118px;z-index:200;text-align:center;font:800 23px/1.2 "Chakra Petch","Inter Display",Inter,sans-serif;color:#fff;'+
'text-shadow:0 2px 12px rgba(0,0,0,.9);padding:12px 10px;border-radius:16px;background:rgba(5,7,13,.55);backdrop-filter:blur(6px);border:1px solid rgba(60,240,255,.35);transition:opacity .4s';
d.querySelector('b').style.cssText='background:linear-gradient(120deg,#3cf0ff,#a35cff);-webkit-background-clip:text;background-clip:text;color:transparent';
document.body.appendChild(d)})()"""
END = """(()=>{const d=document.createElement('div');d.style.cssText='position:fixed;inset:0;z-index:300;display:grid;place-items:center;background:rgba(5,7,13,.0);transition:background .5s';
d.innerHTML=`<div style="text-align:center;opacity:0;transform:scale(.9);transition:all .5s .1s" id="endin">
<div class="logo" style="width:96px;height:96px;border-radius:26px;margin:auto;box-shadow:0 0 50px rgba(60,240,255,.6)"></div>
<div style="margin-top:22px;font:800 34px 'Chakra Petch','Inter Display',Inter,sans-serif;letter-spacing:6px;color:#fff">HOOP <span style="background:linear-gradient(120deg,#3cf0ff,#a35cff);-webkit-background-clip:text;background-clip:text;color:transparent">LENS</span></div>
<div style="margin-top:14px;font:700 19px 'Chakra Petch','Inter Display',Inter,sans-serif;letter-spacing:2px;color:#9fefff">FULL BOARD + FREE APP</div>
<div style="margin:18px auto 0;display:inline-block;padding:12px 22px;border-radius:14px;background:linear-gradient(120deg,#3cf0ff,#a35cff);color:#05070d;font:800 20px 'Chakra Petch','Inter Display',Inter,sans-serif;letter-spacing:2px">LINK IN BIO</div>
<div style="margin-top:26px;font:500 12px Inter,sans-serif;color:#8590b0">Model estimates, not guarantees. 21+. 1-800-GAMBLER</div></div>`;
document.body.appendChild(d);requestAnimationFrame(()=>{d.style.background='rgba(5,7,13,.93)';const i=document.getElementById('endin');i.style.opacity=1;i.style.transform='none'})})()"""


def smooth_scroll(page, sel, dy, ms):
    page.evaluate("""([sel,dy,ms])=>new Promise(r=>{const el=sel?document.querySelector(sel):document.scrollingElement;const y0=el.scrollTop,t0=performance.now();
      const f=t=>{const k=Math.min(1,(t-t0)/ms),e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;el.scrollTop=y0+dy*e;k<1?requestAnimationFrame(f):r()};requestAnimationFrame(f)})""", [sel, dy, ms])


def tap(page, sel):
    box = page.locator(sel).first.bounding_box()
    x, y = box["x"] + box["width"] * 0.42, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.wait_for_timeout(110)
    page.mouse.up()


def main():
    frames, tmp = [], Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": CHROME} if CHROME else {}))
        ctx = b.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
        page = ctx.new_page()
        cdp = ctx.new_cdp_session(page)

        def on_frame(ev):
            frames.append((ev["metadata"]["timestamp"], ev["data"]))
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        cdp.on("Page.screencastFrame", on_frame)
        page.goto(SRC.as_uri() + "?pro=1")  # Pro view: the full board shows
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "maxWidth": 1080, "maxHeight": 1920, "everyNthFrame": 1})
        page.evaluate("try{sessionStorage.clear()}catch(e){}")
        page.reload()
        page.evaluate(HOOK)
        page.wait_for_timeout(2600)                        # boot intro under the hook
        page.evaluate("document.getElementById('hook').style.opacity=0")
        page.wait_for_timeout(1400)                        # board: count-up, cards rise
        smooth_scroll(page, None, 330, 2200)
        page.wait_for_timeout(500)
        smooth_scroll(page, None, -330, 1100)
        page.wait_for_timeout(300)
        tap(page, ".play")                                 # best play -> player sheet
        page.wait_for_timeout(1700)
        smooth_scroll(page, "#sheet", 300, 1800)
        page.wait_for_timeout(1500)
        smooth_scroll(page, "#sheet", 260, 1400)
        page.wait_for_timeout(900)
        page.evaluate(END)
        page.wait_for_timeout(2600)
        cdp.send("Page.stopScreencast")
        b.close()
    if len(frames) < 10:
        sys.exit("Recording failed: too few frames")
    lst = tmp / "list.txt"
    with lst.open("w") as f:
        for i, (ts, data) in enumerate(frames):
            fp = tmp / f"f{i:05d}.jpg"
            fp.write_bytes(base64.b64decode(data))
            dur = (frames[i + 1][0] - ts) if i + 1 < len(frames) else 0.5
            f.write(f"file '{fp}'\nduration {max(dur, 0.001):.4f}\n")
        f.write(f"file '{fp}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "scale=1080:1920:flags=lanczos,fps=30,format=yuv420p", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", str(OUT)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"saved {OUT} ({len(frames)} frames captured, {frames[-1][0] - frames[0][0]:.1f}s)")


if __name__ == "__main__":
    main()
