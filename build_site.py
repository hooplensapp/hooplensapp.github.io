"""Puts the website together in site/ (python build_site.py). By rule, so a new page or image needs no change here:
  every .html page except templates and share_kit.html (landing.html becomes the front page), every image, manifest, robots.txt, sitemap.xml,
  site.json and the asset folders go to /; the board, its data and a copy of the images go to /app/.
Prints links that lead nowhere. site/share (images and videos) is filled later or comes from the cache."""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

IMAGES = (".png", ".svg", ".ico", ".jpg", ".webp", ".webmanifest")
FILES = ("robots.txt", "sitemap.xml", "site.json", "llms.txt", "CNAME")
FOLDERS = ("fonts", "static", "img", "assets")


def build(src: Path, out: Path, site: Path) -> list[str]:
    app = site / "app"
    app.mkdir(parents=True, exist_ok=True)
    board = out / "dashboard.html"
    if not board.exists() or not board.stat().st_size:
        raise SystemExit("::error::No board was built (output/dashboard.html is missing or empty).")
    for f in sorted(src.iterdir()):
        if f.is_dir() and f.name in FOLDERS:
            shutil.copytree(f, site / f.name, dirs_exist_ok=True)
        elif f.suffix == ".html" and not f.name.endswith("_template.html") and f.name != "share_kit.html":
            shutil.copyfile(f, site / ("index.html" if f.name == "landing.html" else f.name))
        elif f.suffix in IMAGES or f.name in FILES:
            shutil.copyfile(f, site / f.name)
            if f.suffix in IMAGES:
                shutil.copyfile(f, app / f.name)
    shutil.copyfile(board, app / "index.html")
    for name, to in (("data.json", (site, app)), ("summary.json", (site, app)), ("tracker.html", (app,))):
        for d in to if (out / name).exists() else ():
            shutil.copyfile(out / name, d / name)
    return broken(site)


def broken(site: Path) -> list[str]:
    bad = []
    for page in sorted(site.glob("*.html")):
        for u in sorted(set(re.findall(r'(?:href|src)="([^"]*)"', page.read_text(encoding="utf-8", errors="replace")))):
            u = re.split(r"[?#]", u)[0]
            if not u or "$" in u or re.match(r"[a-z]+:|//", u) or "share/" in u:
                continue
            p = site / u.lstrip("/")
            if not (p / "index.html" if p.is_dir() else p).exists():
                bad.append(f"{page.name} -> {u}")
    return bad


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for b in build(root, Path(os.environ.get("NBA_HOME") or root) / "output", Path(sys.argv[1] if len(sys.argv) > 1 else "site")):
        print(f"::warning::Broken link: {b}")
