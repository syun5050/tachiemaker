"""Task 2: selection, orientation, crop, backgrounds, duplicates, handoff."""

import json
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from tachiemaker.dataset import (
    ConversionSettings,
    CropRect,
    RightsEntry,
    Size,
    choose_bucket,
    convert_project,
    convert_sources,
    default_buckets,
    file_sha256,
    format_table,
    load_oriented_rgba,
    load_records,
    main as dataset_main,
    parse_color,
    render_training_image,
)
from tachiemaker.dataset_sample import run_demo

# Inverse of the transpose the loader applies for each EXIF orientation.
INVERSE_ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def _sources(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    return sources


def _save_with_orientation(image, path, orientation, fmt="PNG", **kwargs):
    stored = image if orientation == 1 else image.transpose(INVERSE_ORIENTATION[orientation])
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored.save(path, format=fmt, exif=exif, **kwargs)


def _row(source_id, path, **extra):
    row = {
        "source_id": source_id,
        "path": path,
        "rights_id": f"rights-{source_id}",
        "origin": "test (generated)",
        "terms": "test only",
        "learning_use": "allowed",
        "publishable": True,
    }
    row.update(extra)
    return row


def _write_ledger(sources, rows):
    (sources / "rights.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _convert(tmp_path, rows, settings=None):
    sources = tmp_path / "sources"
    _write_ledger(sources, rows)
    return convert_sources(
        sources, sources / "rights.jsonl", tmp_path / "dataset" / "demo", settings
    )


def _by_id(result):
    return {record.source_id: record for record in result.records if record.source_id}


def _close(pixel, expected, tolerance=8):
    return all(abs(int(actual) - wanted) <= tolerance for actual, wanted in zip(pixel, expected))


# -- orientation ------------------------------------------------------------
@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_is_applied(tmp_path, orientation):
    sources = _sources(tmp_path)
    upright = Image.new("RGBA", (7, 5))
    for x in range(7):
        for y in range(5):
            upright.putpixel((x, y), (x * 31 % 256, y * 53 % 256, (x * y * 17) % 256, 255))
    _save_with_orientation(upright, sources / "o.png", orientation)

    loaded = load_oriented_rgba(sources / "o.png")
    assert loaded.orientation == orientation
    assert loaded.image.size == (7, 5)
    assert loaded.image.tobytes() == upright.tobytes()
    expected_stored = (7, 5) if orientation in (1, 2, 3, 4) else (5, 7)
    assert loaded.original_size == expected_stored


def test_portrait_jpeg_orientation_crop_and_padding(tmp_path):
    sources = _sources(tmp_path)
    upright = Image.new("RGB", (200, 300), (245, 245, 245))
    draw = ImageDraw.Draw(upright)
    draw.rectangle((0, 0, 99, 149), fill=(220, 30, 40))
    draw.rectangle((100, 0, 199, 149), fill=(240, 200, 20))
    draw.rectangle((0, 150, 199, 299), fill=(20, 40, 220))
    _save_with_orientation(
        upright, sources / "portrait.jpg", 6, fmt="JPEG", quality=98, subsampling=0
    )

    settings = ConversionSettings(
        background="#112233", buckets=[Size(width=320, height=480)]
    )
    crop = {"x": 0, "y": 50, "width": 200, "height": 200}
    result = _convert(tmp_path, [_row("portrait", "portrait.jpg", crop=crop)], settings)

    assert result.counts() == {"accepted": 1, "held": 0, "excluded": 0}
    record = result.records[0]
    assert record.orientation == 6
    assert record.original_size == (300, 200)  # stored sideways
    assert record.corrected_size == (200, 300)
    assert record.crop == crop
    assert record.output_size == (320, 480)
    assert record.scaled_size == (320, 320)
    assert record.offset == (0, 80)
    assert record.margins == (0, 80, 0, 80)
    assert record.background == "#112233"

    with Image.open(result.dataset_dir / record.image) as image:
        assert image.mode == "RGB"
        assert image.size == (320, 480)
        pixels = np.asarray(image, dtype=int)
    assert tuple(pixels[5, 5]) == (0x11, 0x22, 0x33)
    assert tuple(pixels[470, 300]) == (0x11, 0x22, 0x33)
    assert _close(pixels[130, 80], (220, 30, 40))
    assert _close(pixels[130, 240], (240, 200, 20))
    assert _close(pixels[320, 160], (20, 40, 220))


# -- transparency and backgrounds ------------------------------------------
def test_palette_png_transparency_is_filled_with_background(tmp_path):
    sources = _sources(tmp_path)
    paletted = Image.new("P", (120, 160), 0)
    paletted.putpalette([0, 0, 0, 10, 120, 240] + [0, 0, 0] * 254)
    for y in range(40, 120):
        for x in range(30, 90):
            paletted.putpixel((x, y), 1)
    paletted.save(sources / "figure.png", transparency=0)

    settings = ConversionSettings(background="#fff6e0", buckets=[Size(width=96, height=128)])
    result = _convert(tmp_path, [_row("figure", "figure.png")], settings)
    record = result.records[0]
    assert record.status == "accepted"
    assert record.output_size == (96, 128)

    with Image.open(result.dataset_dir / record.image) as image:
        assert image.mode == "RGB"
        pixels = np.asarray(image, dtype=int)
    assert tuple(pixels[5, 5]) == (255, 246, 224)  # transparent margin filled
    assert tuple(pixels[80, 48]) == (10, 120, 240)  # opaque figure kept
    with Image.open(sources / "figure.png") as original:
        assert original.mode == "P"  # the palette original was not rewritten


def test_downscale_does_not_drag_hidden_colour_into_edges(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGBA", (400, 400), (255, 0, 0, 0))  # hidden red
    ImageDraw.Draw(image).rectangle((100, 100, 299, 299), fill=(0, 0, 255, 255))
    image.save(sources / "edge.png")
    settings = ConversionSettings(background="#00ff00", buckets=[Size(width=200, height=200)])

    result = _convert(tmp_path, [_row("edge", "edge.png")], settings)
    record = result.records[0]
    assert record.status == "accepted"
    with Image.open(result.dataset_dir / record.image) as image_out:
        pixels = np.asarray(image_out, dtype=int)
    # Neither the hidden red nor anything else may bleed into the edges.
    assert pixels[:, :, 0].max() == 0
    assert tuple(pixels[5, 5]) == (0, 255, 0)
    assert tuple(pixels[100, 100]) == (0, 0, 255)


def test_fully_transparent_image_is_excluded(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(sources / "empty.png")
    result = _convert(tmp_path, [_row("empty", "empty.png")])
    record = result.records[0]
    assert record.status == "excluded"
    assert record.reason_code == "fully-transparent"
    assert not list((result.dataset_dir / "images").glob("*.png"))


def test_crop_of_a_transparent_region_is_excluded(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((0, 0, 49, 99), fill=(120, 60, 200, 255))
    image.save(sources / "half.png")
    crop = {"x": 50, "y": 0, "width": 50, "height": 100}
    result = _convert(tmp_path, [_row("half", "half.png", crop=crop)])
    record = result.records[0]
    assert record.status == "excluded"
    assert record.reason_code == "crop-transparent"
    assert record.crop == crop


# -- crop bounds ------------------------------------------------------------
@pytest.mark.parametrize(
    "crop",
    [
        {"x": 90, "y": 0, "width": 20, "height": 10},
        {"x": 0, "y": 95, "width": 10, "height": 10},
        {"x": 0, "y": 0, "width": 101, "height": 100},
    ],
)
def test_crop_outside_the_corrected_image_is_excluded(tmp_path, crop):
    sources = _sources(tmp_path)
    Image.new("RGB", (100, 100), (30, 30, 30)).save(sources / "a.png")
    result = _convert(tmp_path, [_row("a", "a.png", crop=crop)])
    record = result.records[0]
    assert record.status == "excluded"
    assert record.reason_code == "crop-out-of-range"
    assert record.crop == crop
    assert "外に出ています" in record.reason


def test_crop_at_the_exact_edge_is_accepted(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (100, 100), (30, 30, 30)).save(sources / "a.png")
    crop = {"x": 90, "y": 90, "width": 10, "height": 10}
    result = _convert(tmp_path, [_row("a", "a.png", crop=crop)])
    assert result.records[0].status == "accepted"


# -- duplicates -------------------------------------------------------------
def test_duplicate_alias_is_excluded_and_one_image_is_kept(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGB", (80, 100), (200, 10, 10))
    ImageDraw.Draw(image).rectangle((10, 10, 40, 40), fill=(0, 0, 0))
    image.save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")

    result = _convert(tmp_path, [_row("a", "a.png"), _row("b", "b.png")])
    by_id = _by_id(result)
    assert by_id["a"].status == "accepted"
    assert by_id["b"].status == "excluded"
    assert by_id["b"].reason_code == "duplicate"
    assert by_id["b"].duplicate_of == "a"
    assert by_id["b"].reason_label == "同一画素の重複"
    assert by_id["b"].source_sha256 == file_sha256(sources / "b.png")
    assert result.counts()["accepted"] == 1
    assert len(list((result.dataset_dir / "images").glob("*.png"))) == 1


def test_conflicting_captions_hold_every_copy(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (60, 80), (30, 120, 200)).save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")
    shutil.copyfile(sources / "a.png", sources / "c.png")
    (sources / "a.txt").write_text("赤い服\n", encoding="utf-8")
    (sources / "b.txt").write_text("青い服\n", encoding="utf-8")

    rows = [_row("a", "a.png"), _row("b", "b.png"), _row("c", "c.png")]
    result = _convert(tmp_path, rows)
    by_id = _by_id(result)
    assert {by_id[name].status for name in ("a", "b", "c")} == {"held"}
    assert {by_id[name].reason_code for name in ("a", "b", "c")} == {
        "duplicate-caption-conflict"
    }
    assert "説明文が異なります" in by_id["a"].reason
    assert "赤い服" in by_id["a"].reason and "青い服" in by_id["a"].reason
    # The canonical first copy points at the other caption, the rest at it.
    assert by_id["a"].duplicate_of == "b"
    assert by_id["b"].duplicate_of == "a"
    assert by_id["c"].duplicate_of == "a"
    assert by_id["a"].caption_files == ["a.txt"]
    assert by_id["c"].caption_files == []
    assert "説明文を直して再実行" in " ".join(by_id["a"].notes)
    assert not list((result.dataset_dir / "images").glob("*.png"))
    assert result.counts() == {"accepted": 0, "held": 3, "excluded": 0}


def test_duplicate_group_prefers_a_copy_with_a_caption(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (50, 70), (100, 40, 200)).save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "z.png")
    (sources / "z.txt").write_text("説明のある方\n", encoding="utf-8")

    result = _convert(tmp_path, [_row("a", "a.png"), _row("z", "z.png")])
    by_id = _by_id(result)
    assert by_id["z"].status == "accepted"
    assert by_id["z"].image == "images/z.png"
    assert by_id["a"].status == "excluded"
    assert by_id["a"].duplicate_of == "z"
    assert len(list((result.dataset_dir / "images").glob("*.png"))) == 1


def test_same_captions_keep_the_canonical_first_copy(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (50, 70), (40, 180, 100)).save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")
    (sources / "a.txt").write_text("同じ説明\n", encoding="utf-8")
    (sources / "b.txt").write_text("同じ説明\n", encoding="utf-8")

    result = _convert(tmp_path, [_row("a", "a.png"), _row("b", "b.png")])
    by_id = _by_id(result)
    assert by_id["a"].status == "accepted"
    assert by_id["b"].status == "excluded"
    assert by_id["b"].duplicate_of == "a"


def test_fixing_the_captions_lifts_the_hold(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (40, 60), (200, 120, 30)).save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")
    (sources / "a.txt").write_text("説明A\n", encoding="utf-8")
    (sources / "b.txt").write_text("説明B\n", encoding="utf-8")
    rows = [_row("a", "a.png"), _row("b", "b.png")]

    first = _convert(tmp_path, rows)
    assert all(record.status == "held" for record in first.records)

    (sources / "b.txt").write_text("説明A\n", encoding="utf-8")
    second = _convert(tmp_path, rows)
    by_id = _by_id(second)
    assert by_id["a"].status == "accepted"
    assert by_id["b"].status == "excluded"
    assert by_id["b"].duplicate_of == "a"
    assert (second.dataset_dir / by_id["a"].image).is_file()


def test_holdout_unifies_group_and_original(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (30, 30), (200, 10, 10)).save(sources / "member-keep.png")
    Image.new("RGB", (30, 30), (10, 200, 10)).save(sources / "member-hold.png")
    Image.new("RGB", (60, 40), (10, 10, 200)).save(sources / "shared.png")
    rows = [
        _row("member-keep", "member-keep.png", group="same-group"),
        _row("member-hold", "member-hold.png", group="same-group", holdout=True),
        _row(
            "shared-left",
            "shared.png",
            group="left-group",
            crop={"x": 0, "y": 0, "width": 30, "height": 40},
        ),
        _row(
            "shared-right",
            "shared.png",
            group="right-group",
            holdout=True,
            crop={"x": 30, "y": 0, "width": 30, "height": 40},
        ),
    ]
    result = _convert(tmp_path, rows)
    by_id = _by_id(result)
    assert {record.status for record in by_id.values()} == {"accepted"}
    assert by_id["member-keep"].split == "holdout"
    assert by_id["member-hold"].split == "holdout"
    assert by_id["shared-left"].split == "holdout"  # same original as a holdout row
    assert by_id["shared-right"].split == "holdout"


def test_same_original_with_other_name_and_group_is_all_holdout(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGB", (100, 100), (200, 20, 20))
    ImageDraw.Draw(image).rectangle((50, 0, 99, 99), fill=(20, 20, 200))
    image.save(sources / "left.png")
    shutil.copyfile(sources / "left.png", sources / "right.png")

    rows = [
        _row(
            "orig-left",
            "left.png",
            group="g-train",
            crop={"x": 0, "y": 0, "width": 50, "height": 100},
        ),
        _row(
            "orig-right",
            "right.png",
            group="g-holdout",
            holdout=True,
            crop={"x": 50, "y": 0, "width": 50, "height": 100},
        ),
    ]
    for order in (rows, list(reversed(rows))):
        _write_ledger(sources, order)
        result = convert_sources(sources, sources / "rights.jsonl", tmp_path / "dataset" / "demo")
        by_id = _by_id(result)
        # Different crops are different training examples, but the same
        # orientation-corrected, pre-crop original makes both holdout.
        assert by_id["orig-left"].status == "accepted"
        assert by_id["orig-right"].status == "accepted"
        assert by_id["orig-left"].split == "holdout"
        assert by_id["orig-right"].split == "holdout"


def test_ledger_order_does_not_change_records(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (40, 40), (10, 20, 30)).save(sources / "conflict-a.png")
    shutil.copyfile(sources / "conflict-a.png", sources / "conflict-b.png")
    shutil.copyfile(sources / "conflict-a.png", sources / "conflict-c.png")
    (sources / "conflict-a.txt").write_text("A\n", encoding="utf-8")
    (sources / "conflict-b.txt").write_text("B\n", encoding="utf-8")

    Image.new("RGB", (30, 30), (120, 10, 10)).save(sources / "plain-a.png")
    shutil.copyfile(sources / "plain-a.png", sources / "plain-z.png")
    (sources / "plain-z.txt").write_text("説明\n", encoding="utf-8")

    Image.new("RGB", (20, 20), (10, 120, 10)).save(sources / "dup-a.png")
    shutil.copyfile(sources / "dup-a.png", sources / "dup-b.png")

    Image.new("RGB", (25, 25), (10, 10, 120)).save(sources / "group-keep.png")
    Image.new("RGB", (25, 25), (80, 80, 10)).save(sources / "group-hold.png")
    Image.new("RGB", (35, 45), (90, 90, 90)).save(sources / "train-ok.png")

    rows = [
        _row("conflict-a", "conflict-a.png"),
        _row("conflict-b", "conflict-b.png"),
        _row("conflict-c", "conflict-c.png"),
        _row("plain-a", "plain-a.png"),
        _row("plain-z", "plain-z.png"),
        _row("dup-a", "dup-a.png"),
        _row("dup-b", "dup-b.png"),
        _row("group-keep", "group-keep.png", group="mixed-group"),
        _row("group-hold", "group-hold.png", group="mixed-group", holdout=True),
        _row("train-ok", "train-ok.png"),
    ]
    _write_ledger(sources, rows)
    first = convert_sources(sources, sources / "rights.jsonl", tmp_path / "first")
    _write_ledger(sources, list(reversed(rows)))
    second = convert_sources(sources, sources / "rights.jsonl", tmp_path / "second")

    assert [record.model_dump() for record in first.records] == [
        record.model_dump() for record in second.records
    ]
    assert len(first.records) == 10
    by_id = _by_id(first)
    assert by_id["conflict-a"].status == "held"
    assert by_id["conflict-b"].status == "held"
    assert by_id["conflict-c"].status == "held"
    assert by_id["plain-z"].status == "accepted"
    assert by_id["dup-a"].status == "accepted"
    assert by_id["group-keep"].split == "holdout"


def test_identical_pixels_with_different_crops_are_both_kept(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGB", (100, 100), (200, 20, 20))
    ImageDraw.Draw(image).rectangle((50, 0, 99, 99), fill=(20, 20, 200))
    image.save(sources / "a.png")

    settings = ConversionSettings(buckets=[Size(width=64, height=64)])
    rows = [
        _row("left", "a.png", group="trims", crop={"x": 0, "y": 0, "width": 50, "height": 100}),
        _row("right", "a.png", group="trims", crop={"x": 50, "y": 0, "width": 50, "height": 100}),
    ]
    result = _convert(tmp_path, rows, settings)
    by_id = _by_id(result)
    assert by_id["left"].status == "accepted"
    assert by_id["right"].status == "accepted"

    with Image.open(result.dataset_dir / by_id["left"].image) as left:
        left_pixels = np.asarray(left, dtype=int)
    with Image.open(result.dataset_dir / by_id["right"].image) as right:
        right_pixels = np.asarray(right, dtype=int)
    assert tuple(left_pixels[32, 32]) == (200, 20, 20)
    assert tuple(right_pixels[32, 32]) == (20, 20, 200)


# -- rights and input problems ---------------------------------------------
def test_unconfirmed_and_denied_rights_never_produce_images(tmp_path):
    sources = _sources(tmp_path)
    for name in ("ok.png", "unclear.png", "forbidden.png"):
        Image.new("RGB", (40, 60), (90, 120, 150)).save(sources / name)
    rows = [
        _row("ok", "ok.png"),
        _row("unclear", "unclear.png", learning_use="unconfirmed", publishable=None),
        _row("forbidden", "forbidden.png", learning_use="denied", publishable=False),
    ]
    result = _convert(tmp_path, rows)
    by_id = _by_id(result)
    assert by_id["ok"].status == "accepted"
    assert by_id["unclear"].status == "held"
    assert by_id["unclear"].reason_code == "learning-use-unconfirmed"
    assert by_id["unclear"].image is None
    assert by_id["unclear"].source_sha256 == file_sha256(sources / "unclear.png")
    assert by_id["forbidden"].status == "excluded"
    assert by_id["forbidden"].reason_code == "rights-denied"
    assert by_id["forbidden"].image is None
    assert len(list((result.dataset_dir / "images").glob("*.png"))) == 1


def test_decode_failure_is_per_file_and_batch_continues(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (40, 50), (10, 200, 10)).save(sources / "good.png")
    (sources / "damaged.jpg").write_bytes(b"not an image at all")
    result = _convert(tmp_path, [_row("good", "good.png"), _row("damaged", "damaged.jpg")])
    by_id = _by_id(result)
    assert by_id["good"].status == "accepted"
    assert by_id["damaged"].status == "excluded"
    assert by_id["damaged"].reason_code == "decode-failed"
    reason = by_id["damaged"].reason
    assert "デコードできません" in reason
    assert "damaged.jpg" in reason
    assert str(tmp_path) not in reason
    assert str(tmp_path).replace("\\", "\\\\") not in reason
    assert result.counts()["accepted"] == 1


def test_missing_original_and_unregistered_file_are_reported(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (30, 30), (50, 100, 150)).save(sources / "stray.png")
    result = _convert(tmp_path, [_row("missing", "missing.png")])
    by_id = _by_id(result)
    assert by_id["missing"].status == "excluded"
    assert by_id["missing"].reason_code == "file-missing"

    stray = [record for record in result.records if record.source_id is None]
    assert len(stray) == 1
    assert stray[0].status == "held"
    assert stray[0].reason_code == "ledger-missing"
    assert stray[0].source_path == "stray.png"
    assert stray[0].source_sha256 == file_sha256(sources / "stray.png")


def test_bad_ledger_lines_become_rows_and_do_not_stop_the_batch(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (30, 40), (100, 50, 200)).save(sources / "good.png")
    lines = [
        json.dumps(_row("good", "good.png")),
        "{not json",
        json.dumps({**_row("bad-field", "good.png"), "surprise": 1}),
        json.dumps(_row("good", "good.png")),
    ]
    (sources / "rights.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = convert_sources(
        sources, sources / "rights.jsonl", tmp_path / "dataset" / "demo"
    )
    good = [record for record in result.records if record.source_id == "good"]
    assert good[0].status == "accepted"
    assert good[1].status == "excluded"
    assert good[1].reason_code == "ledger-duplicate-id"
    invalid = [record for record in result.records if record.reason_code == "ledger-invalid"]
    assert len(invalid) == 2
    assert any("2 行目" in record.reason for record in invalid)
    assert any("surprise" in record.reason for record in invalid)
    assert result.counts()["accepted"] == 1
    assert not [record for record in result.records if record.reason_code == "ledger-missing"]


def test_unexpected_error_still_leaves_the_batch_running(tmp_path, monkeypatch):
    import tachiemaker.dataset as dataset_module

    sources = _sources(tmp_path)
    Image.new("RGB", (40, 60), (10, 200, 10)).save(sources / "good.png")
    Image.new("RGB", (40, 60), (200, 10, 10)).save(sources / "boom.png")
    real_choose = dataset_module.choose_bucket
    calls = {"count": 0}

    def choose(width, height, buckets):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated failure")
        return real_choose(width, height, buckets)

    monkeypatch.setattr(dataset_module, "choose_bucket", choose)
    result = _convert(
        tmp_path, [_row("boom", "boom.png"), _row("good", "good.png")]
    )
    by_id = _by_id(result)
    assert by_id["boom"].status == "excluded"
    assert by_id["boom"].reason_code == "internal-error"
    assert "simulated failure" in by_id["boom"].reason
    assert by_id["good"].status == "accepted"


def test_originals_and_ledger_are_not_modified(tmp_path):
    sources = _sources(tmp_path)
    image = Image.new("RGB", (70, 90), (20, 160, 80))
    ImageDraw.Draw(image).rectangle((5, 5, 30, 30), fill=(0, 0, 0))
    image.save(sources / "a.png")
    (sources / "a.txt").write_text("caption\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])

    def snapshot():
        return {
            path.relative_to(tmp_path).as_posix(): (file_sha256(path), path.stat().st_mtime_ns)
            for path in sources.rglob("*")
            if path.is_file()
        }

    before = snapshot()
    result = convert_sources(
        sources, sources / "rights.jsonl", tmp_path / "dataset" / "demo"
    )
    assert result.counts()["accepted"] == 1
    assert snapshot() == before


# -- handoff to task 3 -----------------------------------------------------
def test_provenance_is_ready_for_task_3(tmp_path):
    project = tmp_path / "project"
    sources = project / "sources"
    sources.mkdir(parents=True)
    Image.new("RGB", (60, 80), (10, 80, 160)).save(sources / "sora_001.png")
    Image.new("RGB", (60, 80), (160, 80, 10)).save(sources / "sora_002.png")
    (sources / "sora_001.txt").write_text("説明文\n", encoding="utf-8")
    (sources / "sora_001.tags").write_text("tag1, tag2\n", encoding="utf-8")
    _write_ledger(
        sources,
        [
            _row("sora_001", "sora_001.png", group="sora-front", holdout=True),
            _row("sora_002", "sora_002.png", group="sora-front-2"),
        ],
    )

    result = convert_project(project, "demo", ConversionSettings(background="#eeeeee"))
    assert result.dataset_dir == project / "dataset" / "demo"
    assert result.provenance_path == result.dataset_dir / "provenance.jsonl"

    records = load_records(result.provenance_path)
    accepted = {record.source_id: record for record in records if record.status == "accepted"}
    assert set(accepted) == {"sora_001", "sora_002"}

    first = accepted["sora_001"]
    assert first.image == "images/sora_001.png"
    assert (project / "dataset" / "demo" / first.image).is_file()
    assert first.split == "holdout"
    assert accepted["sora_002"].split == "train"
    assert first.caption_files == ["sora_001.txt", "sora_001.tags"]
    assert first.caption_before is None and first.caption_after is None
    assert first.source_sha256 == file_sha256(sources / "sora_001.png")
    assert first.image_sha256 == file_sha256(project / "dataset" / "demo" / first.image)
    assert first.rights_id == "rights-sora_001"
    assert (first.origin, first.terms) == ("test (generated)", "test only")
    assert first.learning_use == "allowed"
    assert first.publishable is True
    assert first.group == "sora-front"
    assert first.background == "#eeeeee"
    assert first.original_size == (60, 80)
    assert first.orientation == 1
    assert first.corrected_size == (60, 80)
    assert first.crop == {"x": 0, "y": 0, "width": 60, "height": 80}
    assert first.output_size == (832, 1216)
    assert first.scaled_size == (832, 1109)
    assert first.offset == (0, 53)
    assert first.margins == (0, 53, 0, 54)


def test_bad_dataset_id_is_refused(tmp_path):
    project = tmp_path / "project"
    (project / "sources").mkdir(parents=True)
    _write_ledger(project / "sources", [])
    with pytest.raises(ValueError):
        convert_project(project, "Bad_ID")


# -- settings, helpers, CLI -------------------------------------------------
def test_settings_and_ledger_validation():
    with pytest.raises(ValidationError):
        ConversionSettings(background="cream")
    with pytest.raises(ValidationError):
        ConversionSettings(buckets=[])
    with pytest.raises(ValidationError):
        ConversionSettings(resample="nearest")

    base = {"source_id": "a", "path": "a.png", "rights_id": "r", "origin": "o", "terms": "t"}
    with pytest.raises(ValidationError):
        RightsEntry.model_validate({**base, "path": "../outside.png"})
    with pytest.raises(ValidationError):
        RightsEntry.model_validate({**base, "path": "C:/outside.png"})
    with pytest.raises(ValidationError):
        RightsEntry.model_validate({**base, "source_id": "Upper"})
    assert RightsEntry.model_validate({**base, "path": "sub\\a.png"}).path == "sub/a.png"
    assert CropRect(x=1, y=2, width=3, height=4).box == (1, 2, 4, 6)


def test_bucket_choice_and_rendered_padding():
    assert choose_bucket(200, 150, default_buckets()) == Size(width=1024, height=1024)
    assert choose_bucket(600, 1200, default_buckets()) == Size(width=832, height=1216)
    assert parse_color("#FFF6E0") == (255, 246, 224)

    source = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(source).rectangle((0, 0, 49, 99), fill=(200, 0, 0, 255))
    rgb, scaled, offset = render_training_image(
        source, CropRect(x=0, y=0, width=50, height=100), Size(width=64, height=64), "#00ff00"
    )
    assert (rgb.mode, rgb.size) == ("RGB", (64, 64))
    assert scaled == (32, 64)
    assert offset == (16, 0)
    pixels = np.asarray(rgb)
    assert tuple(pixels[0, 0]) == (0, 255, 0)
    assert tuple(pixels[32, 32]) == (200, 0, 0)


def test_table_shows_status_labels_and_output(tmp_path):
    sources = _sources(tmp_path)
    Image.new("RGB", (30, 40), (100, 50, 200)).save(sources / "ok.png")
    (sources / "damaged.jpg").write_bytes(b"broken")
    rows = [_row("ok", "ok.png"), _row("damaged", "damaged.jpg")]
    result = _convert(tmp_path, rows)
    table = format_table(result.records)
    assert "採用" in table and "除外" in table
    assert "images/ok.png" in table


def test_cli_prints_the_table_and_exits_zero(tmp_path, capsys):
    sources = _sources(tmp_path)
    Image.new("RGB", (40, 60), (120, 140, 160)).save(sources / "ok.png")
    _write_ledger(sources, [_row("ok", "ok.png")])

    code = dataset_main(
        ["--project", str(tmp_path), "--dataset-id", "demo", "--background", "#101010"]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "ok" in captured.out
    assert "採用" in captured.out
    assert "provenance.jsonl" in captured.out


def test_cli_exits_two_when_nothing_is_accepted(tmp_path, capsys):
    sources = _sources(tmp_path)
    Image.new("RGB", (40, 60), (1, 2, 3)).save(sources / "unclear.png")
    _write_ledger(
        sources, [_row("unclear", "unclear.png", learning_use="unconfirmed")]
    )
    code = dataset_main(["--project", str(tmp_path), "--dataset-id", "demo"])
    assert code == 2


# -- the committed sample ---------------------------------------------------
def test_sample_project_matches_its_documented_table(tmp_path):
    result = run_demo(tmp_path / "preprocess")
    by_id = {record.source_id: record for record in result.records if record.source_id}
    assert result.counts() == {"accepted": 2, "held": 2, "excluded": 6}
    assert len(result.records) == 10  # 9 ledger rows + 1 unregistered file

    assert by_id["portrait"].status == "accepted"
    assert by_id["portrait"].split == "holdout"
    assert by_id["figure-palette"].status == "accepted"
    assert by_id["figure-palette"].split == "train"
    assert by_id["figure-palette-alias"].status == "excluded"
    assert by_id["figure-palette-alias"].reason_code == "duplicate"
    assert by_id["figure-palette-alias"].duplicate_of == "figure-palette"
    assert by_id["figure-palette-alias2"].status == "excluded"
    assert by_id["figure-palette-alias2"].reason_code == "duplicate"
    assert by_id["figure-palette-alias2"].duplicate_of == "figure-palette"
    assert by_id["unclear"].status == "held"
    assert by_id["forbidden"].status == "excluded"
    assert by_id["damaged"].status == "excluded"
    assert by_id["damaged"].reason_code == "decode-failed"
    assert by_id["empty"].status == "excluded"
    assert by_id["edge"].status == "excluded"
    assert by_id["edge"].reason_code == "crop-out-of-range"
    assert str(tmp_path) not in by_id["damaged"].reason
    assert str(tmp_path).replace("\\", "\\\\") not in by_id["damaged"].reason

    stray = [record for record in result.records if record.source_id is None]
    assert stray[0].source_path == "stray.png"
    assert stray[0].status == "held"
