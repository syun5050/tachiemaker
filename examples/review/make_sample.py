"""Build the task-9 registration sample on the 320x480 compat canvas.

Run from the repository root:
    python examples/review/make_sample.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from tachiemaker.compat_sample import (
    HEAD,
    HEAD_R,
    L_SHOULDER,
    PIN_AT,
    R_SHOULDER,
    Canvas,
    HEAD_R,
    OUT,
    SKIN,
    CHEEK,
    MOUTH,
    build_assets as compat_assets,
    body,
    arm,
    back_hair,
    bangs,
    face,
    guides,
    pin,
)
from tachiemaker.export import compose
from tachiemaker.review import review_parts
from tachiemaker.schema import PartSet, dump_partset

ROOT = Path(__file__).resolve().parent
W, H = 320, 480


def face_surprise() -> Image.Image:
    cv = Canvas()
    cv.circle(HEAD, HEAD_R + 3, OUT)
    cv.circle(HEAD, HEAD_R, SKIN)
    for x in (134, 186):
        cv.ellipse((x - 7, 146, x + 7, 154), CHEEK)
    for x in (140, 180):
        cv.ellipse((x - 10, 116, x + 10, 140), (255, 255, 255, 255), OUT, 2)
        cv.circle((x, 128), 6, (62, 103, 142, 255))
        cv.circle((x, 128), 3, OUT)
        cv.circle((x - 2, 126), 1.5, (255, 255, 255, 255))
    cv.arc((160, 158), 9, 0, 360, OUT, 3)
    cv.d.chord(Canvas._p([(152, 154), (168, 172)]), 0, 180, fill=OUT)
    return cv.done()



def body_vest() -> Image.Image:
    image = body().copy()
    draw = ImageDraw.Draw(image)
    draw.polygon(
        [(122, 224), (150, 210), (162, 250), (162, 322), (120, 322), (110, 270)],
        fill=(96, 66, 92, 255),
        outline=OUT,
        width=3,
    )
    draw.line([(158, 226), (158, 318)], fill=OUT, width=2)
    for y in (250, 282, 310):
        draw.ellipse((154, y, 162, y + 8), fill=(226, 182, 60, 255), outline=OUT, width=1)
    return image


def left_hand_on() -> Image.Image:
    return arm(L_SHOULDER, 55)



PARTSET = PartSet.model_validate({
    "set_id": "review-sample",
    "canvas": {"width": W, "height": H},
    "slots": [
        {"id": "body", "label": "胴体", "default": "standard",
         "options": [{"id": "standard", "label": "標準"}, {"id": "vest", "label": "ベスト"}]},
        {"id": "left_arm", "label": "左腕", "default": "down",
         "options": [{"id": "down", "label": "下ろす"}, {"id": "hand-on", "label": "手を添える"}]},
        {"id": "right_arm", "label": "右腕", "default": "down",
         "options": [{"id": "down", "label": "下ろす"}, {"id": "up", "label": "上げる"}]},
        {"id": "face", "label": "顔", "default": "neutral",
         "options": [
             {"id": "neutral", "label": "通常"},
             {"id": "smile", "label": "笑顔"},
             {"id": "surprise", "label": "驚き"},
         ]},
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

SELECTIONS = {
    "idle": {"body": "standard", "left_arm": "down", "right_arm": "down", "face": "neutral", "ornament": "none"},
    "wave-smile": {"body": "standard", "left_arm": "down", "right_arm": "up", "face": "smile", "ornament": "none"},
    "wave-surprise": {"body": "standard", "left_arm": "down", "right_arm": "up", "face": "surprise", "ornament": "none"},
}


def write_rgba(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    assets = compat_assets()
    assets.options[("face", "surprise")] = face_surprise()
    assets.options[("body", "vest")] = body_vest()
    assets.options[("left_arm", "hand-on")] = left_hand_on()
    partset_path = ROOT / "partset.json"
    partset_path.write_text(dump_partset(PARTSET), encoding="utf-8")

    candidates = ROOT / "candidates"
    masks = ROOT / "masks"
    assets_dir = ROOT / "assets"
    for name, selection in SELECTIONS.items():
        write_rgba(compose(PARTSET, assets, selection), candidates / f"{name}.png")

    for name, path in {
        "body": assets.options[("body", "standard")],
        "body_vest": assets.options[("body", "vest")],
        "left_arm_down": assets.options[("left_arm", "down")],
        "left_arm_hand_on": assets.options[("left_arm", "hand-on")],
        "right_arm_down": assets.options[("right_arm", "down")],
        "pin": assets.options[("ornament", "pin")],
        "back_hair": assets.fixed["back-hair"],
        "bangs": assets.fixed["bangs"],
        "guides": assets.fixed["guides"],
    }.items():
        write_rgba(path, assets_dir / f"{name}.png")

    for name, key in {
        "right_arm_up": ("right_arm", "up"),
        "face_base": ("face", "neutral"),
        "face_smile": ("face", "smile"),
        "face_surprise": ("face", "surprise"),
    }.items():
        alpha = assets.options[key].getchannel("A")
        write_rgba(alpha.convert("L"), masks / f"{name}.png")

    features = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(features)
    for x in (140, 180):
        draw.ellipse((x - 13, 112, x + 13, 142), fill=255)
    draw.ellipse((144, 142, 176, 170), fill=255)
    features.save(masks / "face_features.png")

    config = {
        "schema": 1,
        "partset": "partset.json",
        "references": {
            "canvas": [W, H],
            "ground": [160, 470],
            "neck": [160, 208],
            "shoulders": {"left": [L_SHOULDER[0], L_SHOULDER[1]], "right": [R_SHOULDER[0], R_SHOULDER[1]]},
            "face": [HEAD[0], HEAD[1]],
            "ornament": [PIN_AT[0], PIN_AT[1]],
        },
        "fixed": {
            "back-hair": {"image": "assets/back_hair.png"},
            "bangs": {"image": "assets/bangs.png"},
            "guides": {"image": "assets/guides.png"},
        },
        "options": [
            {"slot": "body", "option": "standard", "image": "assets/body.png"},
            {"slot": "body", "option": "vest", "image": "assets/body_vest.png"},
            {"slot": "left_arm", "option": "down", "image": "assets/left_arm_down.png"},
            {"slot": "left_arm", "option": "hand-on", "image": "assets/left_arm_hand_on.png"},
            {"slot": "right_arm", "option": "down", "image": "assets/right_arm_down.png"},
            {
                "slot": "right_arm", "option": "up",
                "source": "candidates/wave-smile.png",
                "mask": "masks/right_arm_up.png",
                "anchor": {"source": [R_SHOULDER[0], R_SHOULDER[1]], "canvas": [R_SHOULDER[0], R_SHOULDER[1]]},
            },
            {
                "slot": "face", "option": "neutral",
                "source": "candidates/idle.png",
                "mask": "masks/face_base.png",
                "anchor": {"source": [160, 208], "canvas": [160, 208]},
            },
            {"slot": "ornament", "option": "pin", "image": "assets/pin.png"},
        ],
        "face": {
            "base": "neutral",
            "base_mask": "masks/face_base.png",
            "base_points": [[140, 126], [180, 126]],
            "expressions": {
                "smile": {
                    "source": "candidates/wave-smile.png",
                    "mask": "masks/face_features.png",
                    "points": [[140, 126], [180, 126]],
                },
                "surprise": {
                    "source": "candidates/wave-surprise.png",
                    "mask": "masks/face_features.png",
                    "points": [[140, 126], [180, 126]],
                },
            },
        },
    }
    (ROOT / "review.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = review_parts(ROOT, "review", ROOT / "review.json")
    print("manifest", result.manifest_path)
    print("parts", len(result.manifest.options), "fixed", len(result.manifest.fixed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
