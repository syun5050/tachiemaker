"""Task 9 sleeve correction sample for the 832x1216 idle__neutral.

The task-8 matte lost both white sleeves. The original opaque portrait still
has them. This review registers the corrected left/right arms by adding a
sleeve mask correction to the matte-derived base mask, then writes full-size
before/after previews. The original task-8 inspection.json is not modified.

Run from the repository root:
    python examples/original/review_sleeve/make_sample.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tachiemaker.export import compose
from tachiemaker.review import load_reviewed_assets, review_parts
from tachiemaker.schema import PartSet, dump_partset, load_partset

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1] / "original"
W, H = 832, 1216


def learn_masks(project: Path) -> dict[str, Image.Image]:
    original = Image.open(project / "imports" / "full" / "idle__neutral.png").convert("RGBA")
    matte = Image.open(project / "runs" / "demo" / "matte" / "idle__neutral.png").convert("RGBA")
    alpha = np.asarray(matte, dtype=np.uint8)[..., 3]
    regions = {
        "left_arm": [
            (345, 440), (300, 450), (260, 480), (245, 600), (245, 690),
            (245, 775), (315, 780), (330, 720), (330, 640), (330, 520),
        ],
        "right_arm": [
            (500, 440), (545, 450), (580, 480), (605, 600), (605, 690),
            (605, 775), (530, 780), (515, 720), (510, 640), (510, 520),
        ],
    }
    out: dict[str, Image.Image] = {}
    masks = ROOT / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    for name, points in regions.items():
        region = Image.new("L", (W, H), 0)
        ImageDraw.Draw(region).polygon(points, fill=255)
        base = Image.fromarray(
            np.minimum(alpha, np.asarray(region, dtype=np.uint8)), "L"
        )
        base.save(masks / f"{name}_base.png")
        region.save(masks / f"{name}_correction.png")
        out[name] = region
    return out


def main() -> int:
    partset = PartSet.model_validate({
        "set_id": "idle-sleeve-review",
        "canvas": {"width": W, "height": H},
        "slots": [
            {"id": "body", "label": "胴体", "default": "standard",
             "options": [{"id": "standard", "label": "標準"}]},
            {"id": "left_arm", "label": "左腕", "default": "down",
             "options": [{"id": "down", "label": "下ろす"}]},
            {"id": "right_arm", "label": "右腕", "default": "down",
             "options": [{"id": "down", "label": "下ろす"}]},
            {"id": "face", "label": "顔", "default": "neutral",
             "options": [{"id": "neutral", "label": "通常"}]},
            {"id": "ornament", "label": "髪飾り", "default": "none",
             "options": [{"id": "none", "label": "なし"}, {"id": "pin", "label": "星ピン"}]},
        ],
        "fixed": [],
        "draw_order": ["body", "left_arm", "right_arm", "face", "ornament"],
    })
    (ROOT / "partset.json").write_text(dump_partset(partset), encoding="utf-8")
    assets = ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    transparent = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    transparent.save(assets / "face_neutral.png")
    transparent.save(assets / "ornament_pin.png")
    learn_masks(PROJECT)

    config = {
        "schema": 1,
        "partset": "review_sleeve/partset.json",
        "references": {
            "canvas": [W, H],
            "ground": [416, 1130],
            "neck": [416, 430],
            "shoulders": {"left": [545, 470], "right": [287, 470]},
            "face": [416, 300],
            "ornament": [470, 200],
        },
        "fixed": {},
        "options": [
            {"slot": "body", "option": "standard", "image": "runs/demo/matte/idle__neutral.png"},
            {
                "slot": "left_arm", "option": "down",
                "source": "imports/full/idle__neutral.png",
                "mask": "review_sleeve/masks/left_arm_base.png",
                "mask_correction": "review_sleeve/masks/left_arm_correction.png",
                "anchor": {"source": [0, 0], "canvas": [0, 0]},
                "note": "袖は要修正: matte のマスクに白い袖を追加",
            },
            {
                "slot": "right_arm", "option": "down",
                "source": "imports/full/idle__neutral.png",
                "mask": "review_sleeve/masks/right_arm_base.png",
                "mask_correction": "review_sleeve/masks/right_arm_correction.png",
                "anchor": {"source": [0, 0], "canvas": [0, 0]},
                "note": "袖は要修正: matte のマスクに白い袖を追加",
            },
            {"slot": "face", "option": "neutral", "image": "review_sleeve/assets/face_neutral.png"},
            {"slot": "ornament", "option": "pin", "image": "review_sleeve/assets/ornament_pin.png"},
        ],
    }
    (ROOT / "review.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = review_parts(PROJECT, "demo", ROOT / "review.json")

    reviewed, manifest = load_reviewed_assets(
        result.manifest_path, load_partset(ROOT / "partset.json")
    )
    before = Image.open(PROJECT / "runs" / "demo" / "matte" / "idle__neutral.png").convert("RGBA")
    after = compose(
        load_partset(ROOT / "partset.json"),
        reviewed,
        {"body": "standard", "left_arm": "down", "right_arm": "down", "face": "neutral", "ornament": "none"},
    )
    acceptance = PROJECT / "runs" / "demo" / "review" / "acceptance"
    acceptance.mkdir(parents=True, exist_ok=True)

    def on(image, color):
        base = Image.new("RGBA", image.size, color + (255,))
        base.alpha_composite(image)
        return base.convert("RGB")

    for color, name in (((255, 255, 255), "white"), ((0, 0, 0), "black")):
        on(before, color).save(acceptance / f"sleeve_before_{name}.png")
        on(after, color).save(acceptance / f"sleeve_after_{name}.png")
    sheet = Image.new("RGB", (W * 2, H * 2))
    sheet.paste(on(before, (255, 255, 255)), (0, 0))
    sheet.paste(on(after, (255, 255, 255)), (W, 0))
    sheet.paste(on(before, (0, 0, 0)), (0, H))
    sheet.paste(on(after, (0, 0, 0)), (W, H))
    sheet.save(acceptance / "sleeve_compare.png")

    correction = {
        "schema": 1,
        "sample": "idle__neutral",
        "status": "fixed",
        "finding": "袖は要修正",
        "original_inspection": "runs/demo/matte/inspection.json",
        "before": "runs/demo/matte/idle__neutral.png",
        "after": "runs/demo/review/parts/body/standard.png + arms",
        "left_arm": manifest.options["left_arm:down"].image,
        "right_arm": manifest.options["right_arm:down"].image,
        "masks": {
            "left_base": "review_sleeve/masks/left_arm_base.png",
            "left_correction": "review_sleeve/masks/left_arm_correction.png",
            "right_base": "review_sleeve/masks/right_arm_base.png",
            "right_correction": "review_sleeve/masks/right_arm_correction.png",
        },
        "previews": {
            "compare": str((acceptance / "sleeve_compare.png").relative_to(PROJECT)).replace("\\", "/"),
            "before_white": str((acceptance / "sleeve_before_white.png").relative_to(PROJECT)).replace("\\", "/"),
            "before_black": str((acceptance / "sleeve_before_black.png").relative_to(PROJECT)).replace("\\", "/"),
            "after_white": str((acceptance / "sleeve_after_white.png").relative_to(PROJECT)).replace("\\", "/"),
            "after_black": str((acceptance / "sleeve_after_black.png").relative_to(PROJECT)).replace("\\", "/"),
        },
    }
    (ROOT / "correction.json").write_text(json.dumps(correction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("review", result.manifest_path)
    print("compare", acceptance / "sleeve_compare.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
