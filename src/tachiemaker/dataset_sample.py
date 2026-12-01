"""Task 2 demo: a mixed, freely shareable preprocess sample.

Run: python -m tachiemaker.dataset_sample [out_dir]

Everything is drawn from simple shapes here, so the sample is original and
free to share under MIT-0. The mix covers what task 2 asks for:

    portrait.jpg                 portrait JPEG stored sideways, EXIF orientation 6
    figure-palette.png           palette PNG with a transparent background
    figure-palette-alias.png     byte-identical copy under another name
    figure-palette-alias2.png    another copy with a contradicting .txt
    damaged.jpg                  not a decodable image
    unclear.png                  learning use not confirmed
    forbidden.png                learning use denied
    empty.png                    fully transparent
    edge.png                     crop outside the image
    stray.png                    on disk but missing from rights.jsonl

It writes <out>/sources (originals, sidecars, rights.jsonl), runs the same
conversion the CLI runs into <out>/dataset/demo, then writes
<out>/preview/*-before-after.png and <out>/README.md.

The demo uses background #fff6e0 so the filled margins and the filled
transparency are visible in the previews.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .dataset import (
    ConversionResult,
    ConversionSettings,
    Size,
    convert_project,
    format_table,
    load_oriented_rgba,
)
from .prepare import PrepareResult, prepare_dataset

BACKGROUND = "#fff6e0"
DATASET_ID = "demo"
DEMO_TRIGGER = "demochar"
PREVIEW_HEIGHT = 520


# -- drawings --------------------------------------------------------------
def _star(centre: tuple[float, float], outer: float, inner: float) -> list[tuple[float, float]]:
    import math

    points = []
    for index in range(10):
        radius = outer if index % 2 == 0 else inner
        angle = math.radians(-90 + index * 36)
        points.append((centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)))
    return points


def _vertical_gradient(
    size: tuple[int, int], top: tuple[int, int, int], bottom: tuple[int, int, int]
) -> Image.Image:
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    width, height = size
    for y in range(height):
        ratio = y / max(1, height - 1)
        colour = tuple(round(top[i] + (bottom[i] - top[i]) * ratio) for i in range(3))
        draw.line([(0, y), (width, y)], fill=colour)
    return image


def draw_portrait() -> Image.Image:
    """300 x 450 upright scene; a yellow star marks the top right."""
    image = _vertical_gradient((300, 450), (208, 226, 246), (246, 236, 222))
    draw = ImageDraw.Draw(image)
    draw.polygon(_star((248, 54), 26, 11), fill=(250, 196, 40), outline=(120, 84, 20))
    draw.ellipse((36, 404, 264, 442), fill=(206, 208, 216))
    for x in (118, 158):
        draw.rounded_rectangle((x, 336, x + 28, 412), radius=10, fill=(62, 74, 104))
        draw.rounded_rectangle((x - 8, 404, x + 40, 430), radius=9, fill=(40, 44, 60))
    draw.polygon([(96, 226), (204, 226), (222, 360), (78, 360)], fill=(56, 140, 124))
    draw.polygon([(96, 226), (150, 226), (128, 268), (104, 258)], fill=(206, 64, 72))
    draw.rounded_rectangle((70, 238, 96, 336), radius=13, fill=(56, 140, 124))
    draw.rounded_rectangle((204, 238, 230, 336), radius=13, fill=(56, 140, 124))
    draw.rectangle((136, 190, 164, 232), fill=(248, 218, 192))
    draw.ellipse((98, 92, 202, 200), fill=(255, 226, 202))
    draw.pieslice((92, 78, 208, 194), 180, 360, fill=(58, 48, 76))
    draw.rectangle((98, 136, 114, 176), fill=(58, 48, 76))
    draw.rectangle((186, 136, 202, 176), fill=(58, 48, 76))
    draw.ellipse((130, 140, 144, 156), fill=(40, 40, 52))
    draw.ellipse((156, 140, 170, 156), fill=(40, 40, 52))
    draw.arc((136, 160, 164, 180), 20, 160, fill=(150, 70, 80), width=3)
    return image


def draw_figure() -> Image.Image:
    """200 x 260 RGBA figure with a transparent background (palette source)."""
    image = Image.new("RGBA", (200, 260), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((66, 196, 96, 252), radius=8, fill=(52, 62, 92, 255))
    draw.rounded_rectangle((104, 196, 134, 252), radius=8, fill=(52, 62, 92, 255))
    draw.polygon([(58, 118), (142, 118), (154, 214), (46, 214)], fill=(226, 138, 58, 255))
    draw.polygon([(58, 118), (100, 118), (86, 158), (62, 148)], fill=(240, 196, 84, 255))
    draw.rounded_rectangle((34, 126, 58, 196), radius=11, fill=(226, 138, 58, 255))
    draw.rounded_rectangle((142, 126, 166, 196), radius=11, fill=(226, 138, 58, 255))
    draw.rectangle((88, 92, 112, 122), fill=(252, 220, 194, 255))
    draw.ellipse((54, 20, 146, 110), fill=(255, 228, 204, 255))
    draw.pieslice((50, 12, 150, 100), 180, 360, fill=(64, 52, 88, 255))
    draw.ellipse((78, 58, 90, 72), fill=(38, 38, 50, 255))
    draw.ellipse((110, 58, 122, 72), fill=(38, 38, 50, 255))
    draw.arc((86, 74, 114, 94), 20, 160, fill=(150, 70, 80, 255), width=3)
    draw.ellipse((44, 150, 62, 168), fill=(64, 120, 220, 255))
    return image


def palette_with_transparency(image: Image.Image, colours: int = 255) -> Image.Image:
    """Quantise to a palette PNG whose index 0 is the transparent colour."""
    rgba = image.convert("RGBA")
    paletted = rgba.convert("RGB").quantize(
        colors=colours, method=Image.Quantize.MEDIANCUT
    )
    indices = bytearray(paletted.tobytes())
    for index, alpha in enumerate(rgba.getchannel("A").tobytes()):
        indices[index] = 0 if alpha == 0 else indices[index] + 1
    result = Image.frombytes("P", paletted.size, bytes(indices))
    palette = (paletted.getpalette() or [])[: 255 * 3]
    result.putpalette([0, 0, 0] + palette)
    result.info["transparency"] = 0
    return result


def draw_badge(size: tuple[int, int], colour: tuple[int, int, int], slash: bool = False) -> Image.Image:
    image = Image.new("RGB", size, (250, 250, 252))
    draw = ImageDraw.Draw(image)
    width, height = size
    draw.ellipse(
        (width * 0.15, height * 0.15, width * 0.85, height * 0.85), fill=colour
    )
    if slash:
        draw.line(
            (width * 0.25, height * 0.25, width * 0.75, height * 0.75),
            fill=(255, 255, 255),
            width=max(3, width // 12),
        )
    return image


# -- sample project --------------------------------------------------------
def _save_jpeg_with_orientation(image: Image.Image, path: Path, orientation: int) -> None:
    """Store the pixels so that applying the EXIF orientation restores image."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored = image.transpose(Image.Transpose.ROTATE_90) if orientation == 6 else image
    stored.save(path, format="JPEG", quality=95, subsampling=0, exif=exif)


def _ledger_rows() -> list[dict]:
    origin = "自作（コードで描いた図形）"
    terms = "MIT-0（自作の見本）"

    def row(source_id: str, path: str, **extra: object) -> dict:
        data = {
            "source_id": source_id,
            "path": path,
            "rights_id": f"rights-demo-{source_id}",
            "origin": origin,
            "terms": terms,
            "learning_use": "allowed",
            "publishable": True,
        }
        data.update(extra)
        return data

    palette_crop = {"x": 10, "y": 10, "width": 180, "height": 240}
    return [
        row(
            "portrait",
            "portrait.jpg",
            group="demo-portrait",
            holdout=True,
            crop={"x": 40, "y": 30, "width": 220, "height": 400},
        ),
        row("figure-palette", "figure-palette.png", group="demo-palette", crop=palette_crop),
        row(
            "figure-palette-alias",
            "figure-palette-alias.png",
            group="demo-palette",
            crop=palette_crop,
        ),
        row(
            "figure-palette-alias2",
            "figure-palette-alias2.png",
            group="demo-palette",
            crop=palette_crop,
        ),
        row(
            "unclear",
            "unclear.png",
            group="demo-unclear",
            learning_use="unconfirmed",
            note="利用条件の確認待ち",
        ),
        row(
            "forbidden",
            "forbidden.png",
            group="demo-denied",
            learning_use="denied",
        ),
        row("damaged", "damaged.jpg", group="demo-damaged"),
        row("empty", "empty.png", group="demo-empty"),
        row("edge", "edge.png", group="demo-edge", crop={"x": 80, "y": 80, "width": 40, "height": 40}),
    ]


def build_project(root: str | Path) -> Path:
    """Write <root>/sources. Existing known files are overwritten."""
    root = Path(root)
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)

    _save_jpeg_with_orientation(draw_portrait(), sources / "portrait.jpg", 6)
    (sources / "portrait.txt").write_text(
        "EXIF の向き補正とクロップの見本\n", encoding="utf-8", newline="\n"
    )
    (sources / "portrait.tags").write_text(
        "portrait, orientation, crop\n", encoding="utf-8", newline="\n"
    )

    # Index 0 is transparent: the alpha comes from the tRNS chunk, as it does
    # in real palette PNGs, not from a stored alpha channel.
    palette_with_transparency(draw_figure()).save(
        sources / "figure-palette.png", transparency=0
    )

    shutil.copyfile(sources / "figure-palette.png", sources / "figure-palette-alias.png")
    shutil.copyfile(sources / "figure-palette.png", sources / "figure-palette-alias2.png")
    (sources / "figure-palette.txt").write_text(
        "パレット透過の立ち絵見本\n", encoding="utf-8", newline="\n"
    )
    (sources / "figure-palette-alias2.txt").write_text(
        "パレット透過の立ち絵見本\n", encoding="utf-8", newline="\n"
    )

    draw_badge((120, 160), (120, 128, 148)).save(sources / "unclear.png")
    draw_badge((90, 120), (188, 66, 72), slash=True).save(sources / "forbidden.png")
    (sources / "damaged.jpg").write_bytes(b"this is not a decodable image\n")
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(sources / "empty.png")
    draw_badge((90, 90), (58, 138, 148)).save(sources / "edge.png")
    draw_badge((70, 70), (86, 150, 96)).save(sources / "stray.png")

    lines = [json.dumps(row, ensure_ascii=False) for row in _ledger_rows()]
    (sources / "rights.jsonl").write_text(
        "".join(line + "\n" for line in lines), encoding="utf-8", newline="\n"
    )
    return root


def demo_settings() -> ConversionSettings:
    return ConversionSettings(
        background=BACKGROUND,
        buckets=[Size(width=832, height=1216), Size(width=1024, height=1024)],
    )


def run_demo(root: str | Path) -> ConversionResult:
    root = build_project(root)
    return convert_project(root, DATASET_ID, demo_settings())


# -- previews --------------------------------------------------------------
def _checkerboard(size: tuple[int, int], cell: int = 12) -> Image.Image:
    board = Image.new("RGB", size, (255, 255, 255))
    dark = Image.new("RGB", (cell, cell), (222, 222, 230))
    for y in range(0, size[1], cell):
        for x in range(0, size[0], cell):
            if (x // cell + y // cell) % 2:
                board.paste(dark, (x, y))
    return board


def _on_checkerboard(image: Image.Image) -> Image.Image:
    background = _checkerboard(image.size).convert("RGBA")
    return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")


def _fit_height(image: Image.Image, height: int) -> Image.Image:
    scale = height / image.height
    return image.resize(
        (max(1, round(image.width * scale)), height), Image.Resampling.LANCZOS
    )


def _comparison(
    before: Image.Image,
    crop_box: tuple[int, int, int, int] | None,
    after: Image.Image,
    label_before: str,
    label_after: str,
    path: Path,
) -> Path:
    before = before.copy()
    if crop_box is not None:
        ImageDraw.Draw(before).rectangle(
            crop_box, outline=(214, 40, 60), width=max(2, before.width // 120)
        )
    left, right = _fit_height(before, PREVIEW_HEIGHT), _fit_height(after, PREVIEW_HEIGHT)
    margin, gap, label_height = 16, 16, 34
    width = margin * 2 + left.width + gap + right.width
    canvas = Image.new(
        "RGB", (width, margin * 2 + label_height + PREVIEW_HEIGHT), (244, 244, 248)
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    draw.text((margin, margin + 8), label_before, fill=(40, 40, 48), font=font)
    draw.text(
        (margin + left.width + gap, margin + 8), label_after, fill=(40, 40, 48), font=font
    )
    canvas.paste(left, (margin, margin + label_height))
    canvas.paste(right, (margin + left.width + gap, margin + label_height))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def write_previews(root: str | Path, result: ConversionResult) -> list[Path]:
    root = Path(root)
    sources = root / "sources"
    preview_dir = root / "preview"
    accepted = {record.source_id: record for record in result.accepted}
    written: list[Path] = []

    portrait = load_oriented_rgba(sources / "portrait.jpg")
    record = accepted["portrait"]
    with Image.open(result.dataset_dir / record.image) as image:
        after = image.convert("RGB")
    written.append(
        _comparison(
            _on_checkerboard(portrait.image),
            (40, 30, 260, 430),
            after,
            "original: EXIF orientation applied, crop in red",
            f"converted: {record.output_size[0]}x{record.output_size[1]}"
            f", background {record.background}",
            preview_dir / "portrait-before-after.png",
        )
    )

    figure = load_oriented_rgba(sources / "figure-palette.png")
    record = accepted["figure-palette"]
    with Image.open(result.dataset_dir / record.image) as image:
        after = image.convert("RGB")
    written.append(
        _comparison(
            _on_checkerboard(figure.image),
            None,
            after,
            "original: palette PNG, transparent background",
            f"converted: {record.output_size[0]}x{record.output_size[1]}"
            f", background {record.background}",
            preview_dir / "figure-palette-before-after.png",
        )
    )
    return written


# -- README ----------------------------------------------------------------
def write_readme(
    root: str | Path, result: ConversionResult, prepared: PrepareResult
) -> Path:
    root = Path(root)
    table = format_table(result.records).replace("\n", "\n    ")
    if prepared.rows:
        train_block = "\n".join("    " + row.as_line() for row in prepared.rows)
        train_note = f"採用済み train 行から {len(prepared.rows)} 行を書き出しました。"
    else:
        train_block = "    （学習行 0 件）"
        train_note = prepared.reason or "学習行が 0 件です。"
    text = f"""# 原画の前処理と引き渡しの見本（タスク2→3）

タスク2の変換とタスク3の prepare を、そのまま再実行できる形で置いた見本です。
図形はすべてコードで描いた自作のため、MIT-0 で公開できます（素材台帳の
origin / terms も同じ）。

## 作り直す

リポジトリのルートで次を実行します（src を PYTHONPATH に通すか、pip install -e . 済みの環境）。

    python -m tachiemaker.dataset_sample examples/preprocess

見本の生成時に convert_project() と prepare_dataset() を続けて実行し、
dataset/demo/train.jsonl まで更新します。

## 何を混ぜているか

- portrait.jpg: 縦長の絵を横向きに保存し、EXIF の向き 6（90 度回転）を付けた JPEG
- figure-palette.png: 背景が透明なパレット PNG（tRNS）
- figure-palette-alias.png: 同じ画素・説明なしの別名ファイル
- figure-palette-alias2.png: 同じ画素・同じ説明文の別名ファイル（重複として除外）
- damaged.jpg: デコードできないファイル
- unclear.png: 学習利用が未確認（保留）
- forbidden.png: 学習利用が不可（除外）
- empty.png: 完全に透明（除外）
- edge.png: 範囲外のクロップを指定（除外）
- stray.png: 台帳に載っていないファイル（保留）

## 設定

- 背景色: {result.settings.background}（余白と透明部分の両方をこの色で埋める）
- 許可寸法: 832x1216 と 1024x1024（クロップの縦横比に近い方を選ぶ）
- 補間: {result.settings.resample}
- キャラ識別語: {DEMO_TRIGGER}（各学習キャプションにちょうど 1 回）

## 素材台帳（rights.jsonl）

1 行 1 画像の JSONL です。必須は source_id、path（sources からの相対）、
rights_id、origin（出所）、terms（利用条件）。learning_use は
allowed / denied / unconfirmed で、省略すると unconfirmed（保留）に
なります。publishable は true / false / null（未確認）、crop は向き補正後の
x, y, width, height、group は原画グループ、holdout は検証用の印です。
見本の publishable はすべて true です。

## 入力ごとの判定

    {table}

## train.jsonl（タスク3）

採用済みかつ split=train の行だけを使い、説明文のある行を 1 行 1 JSON で
書きます。識別語 {DEMO_TRIGGER} を本文から除いたうえで先頭に 1 回だけ置き、
説明文（なければ NFC 正規化したタグ）を続けます。画像パスは dataset
フォルダからの相対パスです。

{train_block}

{train_note}

## 学習引き渡し（training.md）

training.md に Base、外部トレーナーの commit、識別語、データセット指紋、
inspect_data・キャッシュ・学習・アダプター登録の手順を書きます。見本では
Base の revision とトレーナーの commit が未指定のため、実学習前に固定して
再実行してください。

単独で prepare を試す場合:

    python -m tachiemaker.prepare --project examples/preprocess --dataset-id demo --trigger {DEMO_TRIGGER} --background "#fff6e0"

## 出力

    dataset/{DATASET_ID}/images/portrait.png
    dataset/{DATASET_ID}/images/figure-palette.png
    dataset/{DATASET_ID}/provenance.jsonl
    dataset/{DATASET_ID}/train.jsonl
    dataset/{DATASET_ID}/training.md

provenance.jsonl は 1 入力 1 行で、採用・保留・除外と理由、原画と変換後の
SHA-256、向き補正後のクロップ、出力寸法、余白、背景色、原画グループ、
train/holdout、権利台帳 ID を持ちます。prepare は sidecar の原文を
caption_before、整形後のキャプションを caption_after に記録します。

## 比較画像

- preview/portrait-before-after.png
- preview/figure-palette-before-after.png
"""
    path = root / "README.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path("examples") / "preprocess"
    result = run_demo(root)
    prepared = prepare_dataset(
        root, DATASET_ID, conversion=result, trigger=DEMO_TRIGGER
    )
    previews = write_previews(root, result)
    readme = write_readme(root, result, prepared)
    print(format_table(result.records))
    print()
    print(result.summary())
    print(f"データセット: {result.dataset_dir}")
    print()
    print(prepared.summary())
    for row in prepared.rows:
        print(row.as_line())
    for record, why in prepared.skipped:
        print(f"[要入力] {record.source_id}: {why}")
    if prepared.training_path is not None:
        print(f"training.md: {prepared.training_path}")
    if prepared.fingerprint is not None:
        print(f"データセット指紋: {prepared.fingerprint}")
    if not prepared.rows:
        print(prepared.reason)
    print(f"説明: {readme}")
    for path in previews:
        print(f"比較画像: {path}")
    return 0 if prepared.rows else 2

if __name__ == "__main__":
    raise SystemExit(main())
