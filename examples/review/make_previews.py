"""Write the task-9 acceptance previews from the reviewed sample."""

from pathlib import Path

from PIL import Image, ImageDraw

from tachiemaker.export import compose
from tachiemaker.review import load_reviewed_assets
from tachiemaker.schema import load_partset

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "review"
OUT = RUN / "acceptance"
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def on(rgba: Image.Image, color) -> Image.Image:
    base = Image.new("RGBA", rgba.size, color + (255,))
    base.alpha_composite(rgba)
    return base.convert("RGB")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    partset = load_partset(ROOT / "partset.json")
    assets, manifest = load_reviewed_assets(
        RUN / "review" / "parts.json", partset
    )

    def selection(right="down", face="neutral", ornament="none"):
        return {
            "body": "standard",
            "left_arm": "down",
            "right_arm": right,
            "face": face,
            "ornament": ornament,
        }

    body = manifest.fixed["back-hair"]
    body_only = assets.fixed["back-hair"].copy()
    # The body asset under the arms: compose only body + visible fixed hair/face.
    body_only = Image.new("RGBA", (partset.canvas.width, partset.canvas.height), (0, 0, 0, 0))
    body_only.alpha_composite(assets.fixed["back-hair"])
    body_only.alpha_composite(assets.options[("body", "standard")])
    body_only.alpha_composite(assets.options[("face", "neutral")])
    body_only.alpha_composite(assets.fixed["bangs"])
    for color, name in ((WHITE, "white"), (BLACK, "black")):
        on(body_only, color).save(OUT / f"body_under_arm_{name}.png")

    for ornament in ("none", "pin"):
        image = compose(partset, assets, selection("down", "neutral", ornament))
        for color, name in ((WHITE, "white"), (BLACK, "black")):
            on(image, color).save(OUT / f"ornament_{ornament}_{name}.png")

    face_images = {}
    for right in ("down", "up"):
        image = compose(partset, assets, selection(right, "smile", "none"))
        face_images[right] = image
        for color, name in ((WHITE, "white"), (BLACK, "black")):
            on(image, color).save(OUT / f"face_smile_right_{right}_{name}.png")

    # 2x2 full-size sheet: arm down/up x white/black.
    sheet = Image.new("RGB", (partset.canvas.width * 2, partset.canvas.height * 2))
    order = [("down", WHITE), ("up", WHITE), ("down", BLACK), ("up", BLACK)]
    for index, (right, color) in enumerate(order):
        x = (index % 2) * partset.canvas.width
        y = (index // 2) * partset.canvas.height
        sheet.paste(on(face_images[right], color), (x, y))
    sheet.save(OUT / "face_shared_sheet.png")

    print("acceptance", OUT)
    for path in sorted(OUT.iterdir()):
        print(path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
