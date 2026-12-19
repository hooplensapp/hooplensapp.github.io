"""Turn output/share.html into share/story.png + feed.png, and output/recap.html into share/recap-story.png + recap-feed.png.
Also saves what the cards show as share/top3.json and share/recap.json (used by make_video.py and discord_post.py)."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

src = Path(sys.argv[1] if len(sys.argv) > 1 else "output/share.html").resolve()
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "site/share")
dst.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(**({"executable_path": sys.argv[3]} if len(sys.argv) > 3 else {}))
    jobs = [(src, name, name, h) for name, h in (("story", 1920), ("feed", 1350))]
    rec = src.parent / "recap.html"
    if rec.exists():
        jobs += [(rec, f"recap-{name}", name, h) for name, h in (("story", 1920), ("feed", 1350))]
    for page, name, f, h in jobs:
        pg = b.new_page(viewport={"width": 1080, "height": h})
        pg.goto(f"file://{page}?f={f}")
        try:
            pg.wait_for_selector("body[data-ready]", state="attached", timeout=15000)
        except Exception as e:  # one bad card shouldn't stop the others
            print("skipped", name, "-", str(e).splitlines()[0])
            continue
        if pg.evaluate("!!document.body.dataset.empty"):
            print("no graded picks yet:", name)
            continue
        try:
            pg.evaluate("document.fonts.ready")
        except Exception:
            pass
        pg.wait_for_timeout(600)
        pg.screenshot(path=str(dst / f"{name}.png"))
        print("saved", dst / f"{name}.png")
        side = {"story": "top3.json", "recap-story": "recap.json"}.get(name)
        info = pg.evaluate("document.body.dataset.top||document.body.dataset.recap||''") if side else ""
        if info:
            (dst / side).write_text(json.dumps(json.loads(info), indent=1))
    b.close()
