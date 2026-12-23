"""Vertical 9:16 videos for TikTok / Reels / Shorts (1080x1920, 30 fps, H.264, no sound: add one inside TikTok).

    python make_video.py daily <app index.html> <share dir> [--force]   -> share/daily.mp4 + daily.jpg (12-18 s)
    python make_video.py recap <share dir>                              -> share/recap.mp4 + recap.jpg
    python make_video.py auto  <app index.html> <share dir>             -> what the nightly run calls

daily: how many lines we checked and how many made it -> each pick (up to 3) with the gap drawn on the line scale ->
the real record -> end card. On a day with no picks: how the lines fell away, the closest one and why we passed.
recap: the last graded picks one by one, line against final stat, misses shown exactly like hits.
Everything on screen comes from share/top3.json and share/recap.json (make_share.py), so it matches the cards and the
official record. The scenes live in video_template.html; this script steps its clock and films it frame by frame.

auto (Eastern time): today's video when today's lines are in and a game with a pick is still to start; after that the
one already on the live site is kept. The recap video whenever there's a recap.
It never fails the build and it can't run long: if frames come slowly it films fewer of them (BUDGET seconds a video).
The app argument isn't used any more (it's kept so the workflow line stays the same).
HL_NOW=2026-12-18T15:50 (Eastern) pretends it's that time - for testing.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
URL = os.environ.get("HL_URL", "hooplensapp.github.io")
LOCK = (18, 50)          # used only when tip-off times aren't known
LEAD = timedelta(minutes=10)   # a pick whose game starts sooner than this is too late to post
FPS, BUDGET = 30, 80     # seconds of filming per video before it starts skipping frames
VF = "scale=1080:1920:in_range=full:in_color_matrix=bt601:out_range=limited:out_color_matrix=bt709,format=yuv420p"
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), "-colorspace", "bt709",
       "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # pip install imageio-ffmpeg (static build with libx264)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        raise SystemExit("ffmpeg not found (apt install ffmpeg, or pip install imageio-ffmpeg)")


def now_et() -> datetime:
    """Eastern time now; HL_NOW (ISO, Eastern if no offset) overrides it for tests."""
    fake = os.environ.get("HL_NOW", "").strip()
    if fake:
        t = datetime.fromisoformat(fake)
        return t.replace(tzinfo=ET) if t.tzinfo is None else t.astimezone(ET)
    return datetime.now(ET)


def _utc(s):
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def upcoming(now: datetime, tip) -> bool:
    """Is there still time to post something about a game with this tip-off?"""
    t = _utc(tip) if tip else None
    return now + LEAD < t if t is not None and t.tzinfo else (now.hour, now.minute) < LOCK


def daily_window(now: datetime, top: dict) -> str:
    """What auto does about today's video: 'make', 'locked' (keep the one that's up), 'early' or 'not-tonight'."""
    if (top.get("date") or "") != now.strftime("%Y-%m-%d"):
        return "not-tonight"
    if top.get("mode") == "picks":
        return "make" if any(upcoming(now, p.get("tip")) for p in top.get("plays") or []) else "locked"
    if top.get("mode") == "none":
        return "make" if upcoming(now, top.get("last_tip")) else "locked"
    return "early"


def film(kind: str, data: dict, out: Path, poster_at: float, chrome: str | None = None, **extra) -> Path:
    from playwright.sync_api import sync_playwright
    t0, tmp, part = time.time(), Path(tempfile.mkdtemp()), out.with_name(out.stem + ".part.mp4")
    page = tmp / "video.html"
    blob = json.dumps(dict(kind=kind, data=data, **extra)).replace("<", "\\u003c")
    page.write_text((HERE / "video_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob), encoding="utf-8")
    shutil.copytree(HERE / "fonts", tmp / "fonts")
    shutil.copyfile(HERE / "logo.svg", tmp / "logo.svg")
    enc = None
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--no-sandbox"], **({"executable_path": chrome} if chrome else {}))
            pg = b.new_page(viewport={"width": 1080, "height": 1920})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(page.as_uri())
            try:
                pg.wait_for_selector("body[data-ready]", state="attached", timeout=15000)
            except Exception:  # noqa: BLE001
                raise SystemExit("video page didn't load: " + "; ".join(errs or ["timeout"]))
            cdp = pg.context.new_cdp_session(pg)
            shot = lambda: base64.b64decode(cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 92, "optimizeForSpeed": True})["data"])  # noqa: E731
            dur = pg.evaluate("DUR")
            total, key, jpg, drawn, step = round(dur * FPS), None, b"", 0, 1
            enc = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                                    "-vf", VF, *ENC, str(part)], stdin=subprocess.PIPE)
            film_t0 = time.time()
            for i in range(total):
                if i % step == 0 or i == total - 1:
                    k = pg.evaluate("t=>seek(t)", i / FPS)
                    if k != key:      # nothing moved: the last picture still stands
                        key, jpg, drawn = k, shot(), drawn + 1
                enc.stdin.write(jpg)
                if i and i % 30 == 0:   # slow machine: film every 2nd, 3rd... frame of what's left
                    spent = time.time() - film_t0
                    step = min(6, max(step, int(-(-(spent * step / (i + 1) * (total - i)) // max(5.0, BUDGET - spent)))))
            enc.stdin.close()
            if enc.wait(timeout=60):
                raise SystemExit("ffmpeg couldn't write the video")
            pg.evaluate("t=>seek(t)", poster_at)
            out.with_suffix(".jpg").write_bytes(shot())
            b.close()
        part.replace(out)
        print(f"saved {out} ({dur:.1f}s, {drawn} of {total} frames drawn{f', every {step}' if step > 1 else ''}, {time.time() - t0:.0f}s to make)")
        return out
    finally:
        if enc and enc.poll() is None:
            enc.kill()
        part.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)


def same_film(note: Path, video: Path, kind: str, data: dict, extra=None):
    """(signature, True if this exact video is already there): site/share is cached between runs, so don't film it twice."""
    sig = hashlib.sha1((json.dumps([kind, data, extra], sort_keys=True) + (HERE / "video_template.html").read_text(encoding="utf-8")).encode()).hexdigest()[:16]
    try:
        same = video.exists() and json.loads(note.read_text()).get("sig") == sig
    except Exception:  # noqa: BLE001
        same = False
    if same:
        print(f"{video.name} is already up to date")
    return sig, same


def drop_old(share: Path, date: str):
    """A cached video from an earlier day must not pass for today's."""
    try:
        old = json.loads((share / "daily.json").read_text()).get("date") != date
    except Exception:  # noqa: BLE001
        old = True
    for f in ("daily.mp4", "daily.jpg", "daily.json") if old else ():
        (share / f).unlink(missing_ok=True)


def make_daily(share: Path, chrome: str | None = None, now: datetime | None = None) -> Path:
    top = json.loads((share / "top3.json").read_text())
    if top.get("mode") not in ("picks", "none"):
        raise SystemExit("Daily video skipped: today's lines aren't in yet")
    if now is not None and top["mode"] == "picks":   # only picks people can still look at
        top["plays"] = [p for p in top["plays"] if upcoming(now, p.get("tip"))]
    out, note = share / "daily.mp4", share / "daily.json"
    sig, same = same_film(note, out, "daily", top)
    if same:
        return out
    film("daily", top, out, 2.3, chrome)
    note.write_text(json.dumps({"sig": sig, "date": top.get("date"), "made": now_et().isoformat(timespec="minutes"), "mode": top["mode"],
                                                  "plays": top["plays"]}, indent=1))
    return out


def make_recap(share: Path, chrome: str | None = None) -> Path:
    f = share / "recap.json"
    if not f.exists():
        raise SystemExit("Recap video skipped: no graded picks yet")
    r = json.loads(f.read_text())
    if not r.get("rows"):
        raise SystemExit("Recap video skipped: recap.json has no picks in it")
    last = r["day"] == (now_et() - timedelta(days=1)).strftime("%Y-%m-%d")
    out, note = share / "recap.mp4", share / "recap-video.json"
    sig, same = same_film(note, out, "recap", r, last)
    if not same:
        film("recap", r, out, .9, chrome, last=last)
        note.write_text(json.dumps({"sig": sig, "day": r["day"]}))
    return out


def carry_over(share: Path, slate: str) -> bool:
    """Once games have started, keep today's video on the site (the site is rebuilt every run)."""
    base = f"https://{URL}/share/"
    try:
        info = json.loads(urllib.request.urlopen(base + "daily.json", timeout=20).read())
        if info.get("date") != slate:
            return False
        for f in ("daily.mp4", "daily.jpg", "daily.json"):
            (share / f).write_bytes(urllib.request.urlopen(base + f, timeout=60).read())
        print("Kept today's video from the live site")
        return True
    except Exception as e:  # noqa: BLE001
        print("No video to carry over:", str(e).splitlines()[0] if str(e) else e)
        return False


def auto(share: Path, chrome: str | None = None):
    now = now_et()
    try:
        top = json.loads((share / "top3.json").read_text())
    except Exception:  # noqa: BLE001
        top = {}
    w = daily_window(now, top)
    drop_old(share, top.get("date") or "")
    jobs = []
    if not top:
        print("Daily video skipped: no top3.json (share images didn't run)")
    elif w == "not-tonight":
        print(f"Daily video skipped: the board is for {top.get('date') or '?'}, not today")
    elif w == "early":
        print("Daily video skipped: today's lines aren't in yet")
    elif w == "locked":
        print("Daily video skipped: the games are starting")
        if not (share / "daily.mp4").exists():
            carry_over(share, top["date"])
    else:
        jobs.append(("Daily", lambda: make_daily(share, chrome, now)))
    jobs.append(("Recap", lambda: make_recap(share, chrome)))   # today's video first: it's the one with a deadline
    for name, job in jobs:
        try:
            job()
        except SystemExit as e:
            print(e)
        except Exception as e:  # noqa: BLE001  a video is an extra: never break the build
            print(f"{name} video failed:", repr(e))


def main():
    a = sys.argv[1:]
    chrome = a.pop(a.index("--chrome") + 1) if "--chrome" in a[:-1] else None
    force, a = "--force" in a, [x for x in a if not x.startswith("--")]
    cmd = a[0] if a else ""
    share = Path(a[-1]) if len(a) > 1 else Path("site/share")
    if cmd == "daily":
        w = daily_window(now_et(), json.loads((share / "top3.json").read_text()))
        if not force and w != "make":
            raise SystemExit(f"Not making it: {w} (use --force to make it anyway)")
        make_daily(share, chrome, None if force else now_et())
    elif cmd == "recap":
        make_recap(share, chrome)
    elif cmd == "auto":
        auto(share, chrome)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
