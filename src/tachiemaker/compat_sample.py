"""Task 1.1: a small hand-split sample PSD to check YMM4 compatibility.

Run: ``python -m tachiemaker.compat_sample [out_dir]``

The sample is drawn from simple shapes, so it is original and free to share.
"Right"/"left" are the character's own sides (her right arm is on the
viewer's left). Things the sample lets a reviewer see:
- The body is finished under both arms: raise the right arm and the
  shoulder and jacket side are closed, with their own outline.
- The hair under the pin is finished: remove the pin and the light
  stripe on the bangs runs through unbroken.
- 「検品用目印」 (hidden by default) circles the shoulder joints and the pin.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .export import (
    BACKGROUNDS,
    PartAssets,
    combo_renders,
    inspect_psd,
    write_psd,
)
from .schema import PartSet, dump_partset

W, H = 320, 480
SS = 4  # supersampling for soft (semi-transparent) edges

OUT = (35, 32, 45, 255)
HAIR = (48, 58, 110, 255)
HAIR_HI = (110, 132, 200, 255)
SKIN = (255, 224, 200, 255)
CHEEK = (245, 170, 170, 255)
JACKET = (246, 240, 222, 255)
JACKET_SHADE = (214, 204, 180, 255)
SKIRT = (72, 74, 96, 255)
SHOE = (60, 45, 40, 255)
PIN = (226, 182, 60, 255)
MOUTH = (200, 70, 80, 255)
GUIDE = (255, 0, 200, 255)
GUIDE2 = (0, 200, 255, 255)

HEAD = (160, 118)
HEAD_R = 56
R_SHOULDER = (112, 214)  # character's right = viewer's left
L_SHOULDER = (208, 214)
PIN_AT = (193, 85)

PARTSET = PartSet.model_validate({
    "set_id": "compat-sample",
    "canvas": {"width": W, "height": H},
    "slots": [
        {"id": "body", "label": "胴体", "default": "standard",
         "options": [{"id": "standard", "label": "標準"}]},
        {"id": "left_arm", "label": "左腕", "default": "down",
         "options": [{"id": "down", "label": "下ろす"}]},
        {"id": "right_arm", "label": "右腕", "default": "down",
         "options": [{"id": "down", "label": "下ろす"}, {"id": "up", "label": "上げる"}]},
        {"id": "face", "label": "顔", "default": "neutral",
         "options": [{"id": "neutral", "label": "通常"}, {"id": "smile", "label": "笑顔"}]},
        {"id": "ornament", "label": "髪飾り", "default": "none",
         "options": [{"id": "none", "label": "なし"}, {"id": "pin", "label": "星ピン"}]},
    ],
    "fixed": [
        {"id": "back-hair", "label": "後ろ髪"},
        {"id": "bangs", "label": "前髪"},
        {"id": "guides", "label": "検品用目印", "visible": False},
    ],
    "draw_order": ["back-hair", "body", "left_arm", "right_arm", "face", "bangs", "ornament", "guides"],
})


# -- drawing helpers (coordinates in 1x pixels) ------------------------------
class Canvas:
    def __init__(self) -> None:
        self.img = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def _p(pts):
        return [(x * SS, y * SS) for x, y in pts]

    def poly(self, pts, fill):
        self.d.polygon(self._p(pts), fill=fill)

    def stroke(self, pts, width, fill=OUT):
        """Closed outline centered on the edges (half of it shows outside the fill)."""
        p = self._p(pts)
        self.d.line(p + [p[0]], fill=fill, width=int(width * SS), joint="curve")
        r = width * SS / 2
        for x, y in p:
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=fill)

    def circle(self, c, r, fill=None, outline=None, width=0):
        x, y = c
        self.d.ellipse(self._p([(x - r, y - r), (x + r, y + r)]), fill=fill, outline=outline,
                       width=int(width * SS))

    def ellipse(self, box, fill=None, outline=None, width=0):
        self.d.ellipse(self._p([box[:2], box[2:]]), fill=fill, outline=outline, width=int(width * SS))

    def rect(self, box, fill):
        self.d.rectangle(self._p([box[:2], box[2:]]), fill=fill)

    def line(self, pts, fill, width):
        self.d.line(self._p(pts), fill=fill, width=int(width * SS), joint="curve")

    def arc(self, c, r, start, end, fill, width):
        x, y = c
        self.d.arc(self._p([(x - r, y - r), (x + r, y + r)]), start, end, fill=fill, width=int(width * SS))

    def pieslice(self, c, r, start, end, fill):
        x, y = c
        self.d.pieslice(self._p([(x - r, y - r), (x + r, y + r)]), start, end, fill=fill)

    def done(self) -> Image.Image:
        return self.img.resize((W, H), Image.Resampling.BOX)


def _outlined_poly(cv: Canvas, pts, fill, stroke=3):
    cv.stroke(pts, stroke * 2)
    cv.poly(pts, fill)


# -- parts ---------------------------------------------------------------------
def back_hair() -> Image.Image:
    cv = Canvas()
    cv.ellipse((96 - 3, 56 - 3, 224 + 3, 236 + 3), OUT)
    cv.ellipse((96, 56, 224, 236), HAIR)
    return cv.done()


def body() -> Image.Image:
    cv = Canvas()
    torso = [(112, 198), (208, 198), (216, 330), (104, 330)]
    skirt = [(104, 326), (216, 326), (230, 400), (90, 400)]
    # legs and shoes
    for x0 in (128, 170):
        cv.rect((x0 - 3, 396, x0 + 25, 452), OUT)
        cv.rect((x0, 396, x0 + 22, 452), SKIN)
        cv.ellipse((x0 - 9, 444, x0 + 29, 470), OUT)
        cv.ellipse((x0 - 6, 447, x0 + 26, 467), SHOE)
    # neck
    cv.rect((143, 160, 177, 208), OUT)
    cv.rect((146, 160, 174, 208), SKIN)
    # outline pass for jacket + shoulder caps (finished under the arms)
    cv.stroke(torso, 6)
    for c in (R_SHOULDER, L_SHOULDER):
        cv.circle(c, 21, OUT)
    _outlined_poly(cv, skirt, SKIRT)
    cv.poly(torso, JACKET)
    for c in (R_SHOULDER, L_SHOULDER):
        cv.circle(c, 18, JACKET)
    cv.line([(146, 200), (160, 228), (174, 200)], OUT, 3)
    for y in (252, 288):
        cv.circle((160, y), 4.5, OUT)
    return cv.done()


def _rot(pivot, angle_deg, pts):
    """Rotate local arm points (y down = along the arm) about the shoulder."""
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    px, py = pivot
    return [(px + x * ca - y * sa, py + x * sa + y * ca) for x, y in pts]


def arm(pivot, angle_deg) -> Image.Image:
    """angle 0 = straight down; positive turns toward the viewer's right."""
    cv = Canvas()
    sleeve = [(-15, 0), (15, 0), (13, 118), (-13, 118)]
    cuff = [(-14, 108), (14, 108), (14, 124), (-14, 124)]
    hand_c = _rot(pivot, angle_deg, [(0, 134)])[0]
    s, cf = _rot(pivot, angle_deg, sleeve), _rot(pivot, angle_deg, cuff)
    # outline pass
    cv.circle(hand_c, 15, OUT)
    cv.stroke(s, 6)
    cv.stroke(cf, 6)
    cv.circle(pivot, 23, OUT)
    # fill pass
    cv.circle(hand_c, 12, SKIN)
    cv.poly(s, JACKET)
    cv.circle(pivot, 20, JACKET)
    cv.poly(cf, JACKET_SHADE)
    return cv.done()


def face(kind: str) -> Image.Image:
    cv = Canvas()
    cv.circle(HEAD, HEAD_R + 3, OUT)
    cv.circle(HEAD, HEAD_R, SKIN)
    for x in (134, 186):
        cv.ellipse((x - 7, 146, x + 7, 154), CHEEK)
    if kind == "neutral":
        for x in (140, 180):
            cv.ellipse((x - 5, 121, x + 5, 137), OUT)
            cv.circle((x + 1.5, 126), 2, (255, 255, 255, 255))
        cv.line([(152, 154), (168, 154)], OUT, 2.5)
    elif kind == "smile":
        for x in (140, 180):
            cv.arc((x, 133), 8, 200, 340, OUT, 3)
        cv.d.chord(Canvas._p([(147, 142), (173, 166)]), 0, 180, fill=OUT)
        cv.d.chord(Canvas._p([(149.5, 144), (170.5, 163.5)]), 0, 180, fill=MOUTH)
    else:
        raise ValueError(kind)
    return cv.done()


def bangs() -> Image.Image:
    cv = Canvas()
    cv.pieslice(HEAD, HEAD_R + 7, 180, 360, OUT)
    cv.pieslice(HEAD, HEAD_R + 4, 180, 360, HAIR)
    # zigzag fringe: cut triangles out of the lower edge
    clear = (0, 0, 0, 0)
    xs = list(range(108, 214, 20))
    for x in xs:
        cv.poly([(x, HEAD[1] + 1), (x + 20, HEAD[1] + 1), (x + 10, 98)], clear)
    # light stripe; it runs under the pin, so a removed pin leaves it unbroken
    cv.arc(HEAD, 46, 205, 335, HAIR_HI, 5)
    return cv.done()


def star(c, r_out, r_in):
    pts = []
    for i in range(10):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(-90 + i * 36)
        pts.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return pts


def pin() -> Image.Image:
    cv = Canvas()
    pts = star(PIN_AT, 14, 6.2)
    cv.stroke(pts, 4)
    cv.poly(pts, PIN)
    return cv.done()


def guides() -> Image.Image:
    cv = Canvas()
    for c in (R_SHOULDER, L_SHOULDER):
        cv.circle(c, 27, outline=GUIDE, width=2)
        cv.line([(c[0] - 6, c[1]), (c[0] + 6, c[1])], GUIDE, 1.5)
        cv.line([(c[0], c[1] - 6), (c[0], c[1] + 6)], GUIDE, 1.5)
    cv.circle(PIN_AT, 20, outline=GUIDE2, width=2)
    cv.line([(PIN_AT[0] - 6, PIN_AT[1]), (PIN_AT[0] + 6, PIN_AT[1])], GUIDE2, 1.5)
    cv.line([(PIN_AT[0], PIN_AT[1] - 6), (PIN_AT[0], PIN_AT[1] + 6)], GUIDE2, 1.5)
    return cv.done()


def build_assets() -> PartAssets:
    return PartAssets(
        options={
            ("body", "standard"): body(),
            ("left_arm", "down"): arm(L_SHOULDER, -12),
            ("right_arm", "down"): arm(R_SHOULDER, 12),
            ("right_arm", "up"): arm(R_SHOULDER, 150),
            ("face", "neutral"): face("neutral"),
            ("face", "smile"): face("smile"),
            ("ornament", "pin"): pin(),
        },
        fixed={"back-hair": back_hair(), "bangs": bangs(), "guides": guides()},
    )


# -- review images ---------------------------------------------------------------
def _on(img: Image.Image, bg) -> Image.Image:
    base = Image.new("RGBA", img.size, bg + (255,))
    return Image.alpha_composite(base, img).convert("RGB")


def write_review(out: Path, psd_path: Path) -> list[Path]:
    states = out / "review" / "states"
    states.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=11)
    rendered = list(combo_renders(psd_path, PARTSET))
    written = []
    for cid, _, img in rendered:
        p = states / f"{cid}.png"
        img.save(p)
        written.append(p)
    # sheet: every state on white (top row) and black (bottom row)
    label_h = 30
    sheet = Image.new("RGB", (W * len(rendered), (H + label_h) * 2), (128, 128, 128))
    d = ImageDraw.Draw(sheet)
    for row, bg in enumerate(BACKGROUNDS.values()):
        for col, (cid, sel, img) in enumerate(rendered):
            x, y = col * W, row * (H + label_h)
            sheet.paste(_on(img, bg), (x, y + label_h))
            d.text((x + 4, y + 2), f"R:{sel['right_arm']} face:{sel['face']}", fill=(0, 0, 0), font=font)
            d.text((x + 4, y + 15), f"ornament:{sel['ornament']}", fill=(0, 0, 0), font=font)
    p = out / "review" / "sheet.png"
    sheet.save(p)
    written.append(p)
    # zoom: shoulder (arm down / up) and pin (on / off), 3x, white and black
    by_sel = {(s["right_arm"], s["face"], s["ornament"]): img for _, s, img in rendered}
    z, k = 60, 3

    def crop(img, c):
        return img.crop((c[0] - z, c[1] - z, c[0] + z, c[1] + z)).resize((2 * z * k, 2 * z * k), Image.Resampling.NEAREST)

    tiles = [
        ("right arm down", by_sel[("down", "smile", "none")], R_SHOULDER),
        ("right arm up", by_sel[("up", "smile", "none")], R_SHOULDER),
        ("pin on", by_sel[("up", "smile", "pin")], PIN_AT),
        ("pin off", by_sel[("up", "smile", "none")], PIN_AT),
    ]
    tw = 2 * z * k
    zoom = Image.new("RGB", (tw * len(tiles), (tw + label_h) * 2), (128, 128, 128))
    d = ImageDraw.Draw(zoom)
    for row, bg in enumerate(BACKGROUNDS.values()):
        for col, (name, img, c) in enumerate(tiles):
            x, y = col * tw, row * (tw + label_h)
            zoom.paste(crop(_on(img, bg), c), (x, y + label_h))
            d.text((x + 4, y + 8), f"{name} ({'white' if row == 0 else 'black'})", fill=(0, 0, 0), font=font)
    p = out / "review" / "zoom.png"
    zoom.save(p)
    written.append(p)
    return written


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else Path("examples") / "compat"
    out.mkdir(parents=True, exist_ok=True)
    assets = build_assets()
    (out / "partset.json").write_text(dump_partset(PARTSET), encoding="utf-8")
    psd_path = write_psd(out / "compat-sample.psd", PARTSET, assets)
    checks = inspect_psd(psd_path, PARTSET, assets)
    review = write_review(out, psd_path)
    print(f"PSD: {psd_path.resolve()}")
    for c in checks:
        print(f"[{'OK' if c.ok else 'NG'}] {c.name}: {c.detail}")
    print(f"検品用画像: {len(review)} 枚 -> {(out / 'review').resolve()}")
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
