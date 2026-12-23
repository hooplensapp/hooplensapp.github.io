"""build_site.py: new pages, images and folders are picked up by rule, not by a list."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_site  # noqa: E402


@pytest.fixture
def src(tmp_path):
    root = tmp_path / "repo"
    for f in ("landing.html how-it-works.html 404.html app_template.html share_template.html video_template.html share_kit.html og.png icon-180.png logo.svg robots.txt "
              "sitemap.xml site.json manifest.webmanifest requirements.txt constraints.txt roster_example.txt props_example.csv main.py README.md props_today.csv "
              "fonts/inter.woff2 tests/x.html data/y.html output/share.html output/dashboard.html output/data.json output/summary.json output/tracker.html output/runs.json").split():
        p = root / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(f)
    return root


def files(d):
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}


def test_site(src, tmp_path):
    build_site.build(src, src / "output", tmp_path / "site")
    assert files(tmp_path / "site") == {
        "index.html", "how-it-works.html", "404.html", "og.png", "icon-180.png", "logo.svg", "robots.txt", "sitemap.xml", "site.json", "manifest.webmanifest",
        "fonts/inter.woff2", "data.json", "summary.json", "app/index.html", "app/data.json", "app/summary.json", "app/tracker.html",
        "app/icon-180.png", "app/logo.svg", "app/og.png", "app/manifest.webmanifest"}
    assert (tmp_path / "site/index.html").read_text() == "landing.html" and (tmp_path / "site/app/index.html").read_text() == "output/dashboard.html"


def test_optional_outputs_may_be_missing(src, tmp_path):
    (src / "output/summary.json").unlink(); (src / "output/tracker.html").unlink()
    build_site.build(src, src / "output", tmp_path / "site")
    assert "summary.json" not in files(tmp_path / "site")


def test_no_board_no_site(src, tmp_path):
    (src / "output/dashboard.html").write_text("")
    with pytest.raises(SystemExit):
        build_site.build(src, src / "output", tmp_path / "site")


def test_media_from_the_cache_is_kept(src, tmp_path):
    (tmp_path / "site/share").mkdir(parents=True); (tmp_path / "site/share/story.png").write_text("x")
    build_site.build(src, src / "output", tmp_path / "site")
    assert "share/story.png" in files(tmp_path / "site")


def test_broken_links_are_reported(src, tmp_path):
    (src / "404.html").write_text('<a href="/app/">x</a><a href="gone.html">x</a><img src="share/later.png"><a href="https://x.y/z">x</a><a href="${u}">x</a><link href="/logo.svg?v=2">')
    assert build_site.build(src, src / "output", tmp_path / "site") == ["404.html -> gone.html"]
