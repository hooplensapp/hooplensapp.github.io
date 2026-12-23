"""Draws the link-preview image and the extra app icons. Run by hand when the brand changes, then commit the results.

    python make_og.py [chrome path]      -> og.png (1200x630), icon-192.png, icon-maskable-512.png

og.png is what iMessage, Discord, X and TikTok show when someone shares a link. It carries no picks and no results on
purpose: those apps keep a preview for days, so anything dated would soon be wrong. The nightly run doesn't call this.
Needs playwright (Chromium) and Pillow.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def font_css() -> str:
    """The site's own fonts, inlined, so the picture never waits on a font server."""
    b = lambda f: base64.b64encode((HERE / "fonts" / f).read_bytes()).decode()  # noqa: E731
    face = '@font-face{font-family:"%s";font-weight:%s;src:url(data:font/woff2;base64,%s) format("woff2")}'
    return (face % ("Archivo Black", 400, b("archivo-black.woff2")) + face % ("Inter", 600, b("inter-600.woff2")))


def og_html() -> str:
    x = lambda v: 620 + (v - 8.5) * 292  # noqa: E731  one unit of the scale = 292 px; the sportsbooks' 8.5 sits here
    ticks = "".join(
        f'<line x1="{x(v / 10):.1f}" x2="{x(v / 10):.1f}" y1="0" y2="{34 if v % 10 == 0 else 23 if v % 5 == 0 else 12}" '
        f'stroke="{"#93a5cd" if v % 10 == 0 else "#50628e"}" stroke-width="{3 if v % 10 == 0 else 2}"/>'
        for v in range(60, 110))
    nums = "".join(f'<text x="{x(n)}" y="64" fill="#8fa0c6" font-family="Inter" font-weight="600" font-size="23" '
                   f'text-anchor="middle">{n}</text>' for n in (7, 8, 9, 10))
    a, b = x(8.5), x(9.5)
    corner = lambda cx, cy, sx, sy: (f'<path d="M{cx} {cy + sy * 27}V{cy + sy * 9}q0 {-sy * 9} {sx * 9} {-sy * 9}h{sx * 18}"/>')  # noqa: E731
    logo = "data:image/svg+xml;base64," + base64.b64encode((HERE / "logo.svg").read_bytes()).decode()
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{font_css()}
*{{margin:0;box-sizing:border-box}}body{{width:1200px;height:630px;overflow:hidden;position:relative;color:#eef4ff;
background:radial-gradient(900px 520px at 64% 76%,#17294f 0,#0b1326 55%,#060810 100%);font-family:Inter}}
.b{{position:absolute;left:60px;top:46px;display:flex;align-items:center;gap:18px;font:400 27px/1 "Archivo Black";letter-spacing:.16em}}.b img{{width:58px;height:58px}}
h1{{position:absolute;left:58px;top:132px;font:400 98px/.97 "Archivo Black";letter-spacing:-.028em}}
svg{{position:absolute;left:0;top:372px}}
p{{position:absolute;bottom:38px;font-size:25px;font-weight:600;color:#c3cfe9}}
</style></head><body>
<div class="b"><img src="{logo}">HOOP LENS</div>
<h1>Know when a<br>PrizePicks line is off.</h1>
<svg width="1200" height="200" viewBox="0 0 1200 200"><defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{a}" x2="{b}" y1="0" y2="0"><stop offset="0" stop-color="#3cf0ff"/><stop offset="1" stop-color="#a15eff"/></linearGradient></defs>
<g transform="translate(0 78)">{ticks}{nums}</g>
<rect x="{a}" y="74" width="{b - a}" height="8" rx="4" fill="url(#g)"/>
<rect x="{a - 3}" y="52" width="6" height="66" rx="3" fill="#3cf0ff"/><rect x="{b - 3}" y="52" width="6" height="66" rx="3" fill="#a15eff"/>
<g fill="none" stroke="#eef4ff" stroke-width="6" stroke-linecap="round">{corner(a - 34, 34, 1, 1)}{corner(b + 34, 34, -1, 1)}{corner(a - 34, 134, 1, -1)}{corner(b + 34, 134, -1, -1)}</g>
<g font-family="Archivo Black" font-size="46" letter-spacing="-1"><text x="{a - 58}" y="64" text-anchor="end" fill="#3cf0ff">8.5</text><text x="{b + 58}" y="64" fill="#bd93ff">9.5</text></g>
<g font-family="Inter" font-weight="600" font-size="24"><text x="{a - 58}" y="22" text-anchor="end" fill="#3cf0ff">Sportsbooks</text><text x="{b + 58}" y="22" fill="#bd93ff">PrizePicks</text><text x="60" y="64" fill="#8fa0c6">Example</text></g></svg>
<p style="left:60px">Every pick graded in public, losses included</p><p style="right:60px">21+</p>
</body></html>"""


def main():
    from PIL import Image, ImageColor, ImageFilter
    from playwright.sync_api import sync_playwright
    exe = {"executable_path": sys.argv[1]} if len(sys.argv) > 1 else {}
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"], **exe)
        pg = b.new_page(viewport={"width": 1200, "height": 630})
        pg.set_content(og_html())
        pg.evaluate("document.fonts.ready.then(()=>1)")
        pg.wait_for_timeout(200)
        shot = pg.screenshot()
        b.close()
    # 256 colours with dithering, a fifth of the size (some chat apps skip large previews). The palette is picked from
    # the picture plus enlarged copies of the logo, the gradient bar and the text colours: the background would use up
    # every colour otherwise.
    im = Image.open(io.BytesIO(shot)).convert("RGB")
    pal = Image.new("RGB", (1200, 1530))
    pal.paste(im, (0, 0))
    pal.paste(im.crop((616, 447, 916, 453)).resize((1200, 420)), (0, 630))
    pal.paste(im.crop((60, 46, 118, 104)).resize((180, 180)), (0, 1050))
    for i, c in enumerate(("#bd93ff", "#3cf0ff", "#a15eff", "#8fa0c6", "#93a5cd", "#50628e", "#eef4ff", "#c3cfe9")):
        pal.paste(ImageColor.getrgb(c), (i * 150, 1230, i * 150 + 150, 1530))
    im.quantize(palette=pal.quantize(256), dither=Image.Dither.FLOYDSTEINBERG).save(HERE / "og.png", optimize=True)
    im = Image.open(HERE / "icon-512.png").convert("RGB")
    im.resize((192, 192), Image.LANCZOS).save(HERE / "icon-192.png")
    # Android crops maskable icons to a circle: shrink the art so the brackets stay inside the safe zone
    m = Image.new("RGB", (512, 512), im.getpixel((2, 2)))
    soft = Image.new("L", (448, 448), 0)
    soft.paste(255, (40, 40, 408, 408))
    m.paste(im.resize((448, 448), Image.LANCZOS), (32, 32), soft.filter(ImageFilter.GaussianBlur(18)))
    m.save(HERE / "icon-maskable-512.png")
    for f in ("og.png", "icon-192.png", "icon-maskable-512.png"):
        print("saved", f, (HERE / f).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
