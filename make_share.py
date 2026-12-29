"""Pictures for sharing, made from the pages the nightly run just built. Nothing here can fail the build: a card that
won't draw is skipped and the rest carry on.

    python make_share.py output/share.html site/share [chrome path]

  story.png (1080x1920), feed.png (1080x1350)   today's picks, or an honest "No picks today" / "Lines aren't in yet"
  recap-story.png, recap-feed.png               the last graded day (from output/recap.html)
  app-board.webp, app-player.webp, app-record.webp   real screens of the app (site/app/index.html) for the landing page
  top3.json, recap.json                         what the cards show, for make_video.py, make_captions.py and Discord
  index.html                                    the posting kit: today's images, videos and captions on one page
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = "https://hooplensapp.github.io"
SCREENS = ("app-board.webp", "app-player.webp", "app-record.webp")
SIZES = (("story", 1920), ("feed", 1350))


def cards(b, page: Path, dst: Path, prefix: str, side: str):
    """story + feed pictures of one page, and the data behind them (body[data-top] / body[data-recap]) as JSON."""
    for f, h in SIZES:
        name = f"{prefix}{f}"
        pg = b.new_page(viewport={"width": 1080, "height": h})
        try:
            pg.goto(f"{page.resolve().as_uri()}?f={f}")
            pg.wait_for_selector("body[data-ready]", state="attached", timeout=15000)
            if pg.evaluate("!!document.body.dataset.empty"):
                print("no graded picks yet:", name)
                continue
            pg.wait_for_timeout(150)
            pg.screenshot(path=str(dst / f"{name}.png"))
            print("saved", dst / f"{name}.png")
            info = pg.evaluate("document.body.dataset.top||document.body.dataset.recap||''") if f == "story" else ""
            if info:
                (dst / side).write_text(json.dumps(json.loads(info), indent=1))
        except Exception as e:  # noqa: BLE001  one bad card shouldn't stop the others
            print("skipped", name, "-", str(e).splitlines()[0])
        finally:
            pg.close()


def screens(b, app: Path, dst: Path) -> bool:
    """Three real phone screens of the app for the landing page. Only when the board has PrizePicks lines on it: the
    morning board has none yet, and then yesterday's screens are kept (see keep_screens)."""
    ctx = b.new_context(viewport={"width": 390, "height": 780}, device_scale_factor=2, reduced_motion="reduce")
    pg = ctx.new_page()
    pg.set_default_timeout(8000)
    done = 0
    try:
        pg.goto(app.resolve().as_uri() + "?pro=1#board", wait_until="load")
        pg.wait_for_selector(".play", state="attached")
        pg.wait_for_timeout(700)
        cdp = ctx.new_cdp_session(pg)

        def snap(name):
            d = cdp.send("Page.captureScreenshot", {"format": "webp", "quality": 80})
            (dst / name).write_bytes(base64.b64decode(d["data"]))
            print("saved", dst / name)

        snap(SCREENS[0])
        done = 1
        for i, step in ((1, lambda: pg.locator(".play:visible").first.click()),
                        (2, lambda: (pg.goto(app.resolve().as_uri() + "?pro=1", wait_until="load"), pg.wait_for_timeout(500),
                                     pg.get_by_text("Record", exact=True).last.click()))):
            try:
                step()
                pg.wait_for_timeout(900)
                snap(SCREENS[i])
                done += 1
            except Exception as e:  # noqa: BLE001  the landing page drops a missing screen
                print("skipped", SCREENS[i], "-", str(e).splitlines()[0])
    except Exception as e:  # noqa: BLE001
        print("app screens skipped -", str(e).splitlines()[0])
    finally:
        ctx.close()
    return done > 0


def keep_screens(dst: Path):
    """No lines on the board yet: carry the live site's screens over (the site is rebuilt from scratch every run)."""
    for name in SCREENS:
        try:
            data = urllib.request.urlopen(f"{SITE}/share/{name}", timeout=20).read()
            if data[:4] == b"RIFF":
                (dst / name).write_bytes(data)
                print("kept", name, "from the live site")
        except Exception as e:  # noqa: BLE001
            print("no", name, "to keep -", str(e).splitlines()[0] if str(e) else type(e).__name__)


def main():
    from playwright.sync_api import sync_playwright
    a = sys.argv[1:]
    src, dst = Path(a[0] if a else "output/share.html"), Path(a[1] if len(a) > 1 else "site/share")
    dst.mkdir(parents=True, exist_ok=True)
    if (HERE / "fonts").is_dir():   # the card pages load their fonts from a folder next to them
        shutil.copytree(HERE / "fonts", src.resolve().parent / "fonts", dirs_exist_ok=True)
    if (HERE / "share_kit.html").exists():
        shutil.copyfile(HERE / "share_kit.html", dst / "index.html")
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"], **({"executable_path": a[2]} if len(a) > 2 else {}))
        cards(b, src, dst, "", "top3.json")
        rec = src.parent / "recap.html"
        if rec.exists():
            cards(b, rec, dst, "recap-", "recap.json")
        app = dst.parent / "app" / "index.html"
        if app.exists():
            try:
                lines = json.loads((dst / "top3.json").read_text()).get("checked", 0)
            except Exception:  # noqa: BLE001
                lines = 0
            if not (lines and screens(b, app, dst)):
                keep_screens(dst)
        b.close()


if __name__ == "__main__":
    main()
