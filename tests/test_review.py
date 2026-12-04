"""Task 9: review registration, masks, face alignment, reproduction."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tachiemaker.export import compose
from tachiemaker.review import (
    PartsManifest,
    ReviewError,
    _face_expression,
    load_reviewed_assets,
    review_parts,
)
from tachiemaker.schema import load_partset

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "review"
SLEEVE_PROJECT = ROOT / "examples" / "original"
SLEEVE_CONFIG = SLEEVE_PROJECT / "review_sleeve" / "review.json"
SLEEVE_MANIFEST = SLEEVE_PROJECT / "runs" / "demo" / "review" / "parts.json"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



def _manifest(path: Path) -> PartsManifest:
    return PartsManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _run_dir(manifest_path: Path) -> Path:
    return manifest_path.parent.parent


def _replay_extracted(project: Path, manifest_path: Path, key: str):
    manifest = _manifest(manifest_path)
    run_dir = _run_dir(manifest_path)
    record = manifest.options[key]
    assert record.kind == "extracted"
    source = np.asarray(
        Image.open(project / record.source).convert("RGBA"), dtype=np.uint8
    )
    mask = np.asarray(
        Image.open(run_dir / record.mask).convert("L"), dtype=np.uint8
    )
    height, width = mask.shape
    out = np.zeros((height, width, 4), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.uint16)
    dx, dy = record.offset or (0, 0)
    x0, y0 = max(0, dx), max(0, dy)
    sx0, sy0 = max(0, -dx), max(0, -dy)
    copy_w = min(source.shape[1] - sx0, width - x0)
    copy_h = min(source.shape[0] - sy0, height - y0)
    assert copy_w > 0 and copy_h > 0
    out[y0:y0 + copy_h, x0:x0 + copy_w, :] = source[
        sy0:sy0 + copy_h, sx0:sx0 + copy_w, :
    ]
    alpha[y0:y0 + copy_h, x0:x0 + copy_w] = source[
        sy0:sy0 + copy_h, sx0:sx0 + copy_w, 3
    ]
    out[..., 3] = (
        alpha * mask.astype(np.uint16) // 255
    ).astype(np.uint8)
    return out, record


@_needs(SAMPLE / "runs" / "review" / "review" / "parts.json")
def test_extracted_arm_replays_saved_mask_and_offset():
    replay, record = _replay_extracted(SAMPLE, Path(SAMPLE / "runs" / "review" / "review" / "parts.json"), "right_arm:up")
    asset = np.asarray(
        Image.open(_run_dir(SAMPLE / "runs" / "review" / "review" / "parts.json") / record.image).convert("RGBA"),
        dtype=np.uint8,
    )
    assert np.array_equal(replay, asset)
    assert record.anchor is not None
    assert tuple(record.anchor.source) == (112, 214)
    assert tuple(record.anchor.canvas) == (112, 214)
    assert tuple(record.offset or ()) == (0, 0)
    assert record.mask_sha256


@_needs(SAMPLE / "runs" / "review" / "review" / "parts.json")
def test_face_expression_replays_saved_mask_and_points():
    manifest_path = SAMPLE / "runs" / "review" / "review" / "parts.json"
    manifest = _manifest(manifest_path)
    run_dir = _run_dir(manifest_path)
    assert manifest.face is not None
    base = np.asarray(
        Image.open(run_dir / manifest.options["face:neutral"].image).convert("RGBA"),
        dtype=np.uint8,
    )
    base_mask = np.asarray(
        Image.open(run_dir / manifest.face.base_mask).convert("L"),
        dtype=np.uint8,
    )
    expression = manifest.face.expressions["smile"]
    source = Image.open(SAMPLE / expression["source"]).convert("RGBA")
    features = np.asarray(
        Image.open(run_dir / expression["mask"]).convert("L"),
        dtype=np.uint8,
    )
    result, forward, inv = _face_expression(
        Image.fromarray(base, "RGBA"),
        base_mask,
        source,
        features,
        tuple(tuple(p) for p in expression["points"]),
        tuple(tuple(p) for p in manifest.face.base_points),
    )
    expected = np.asarray(
        Image.open(run_dir / manifest.options["face:smile"].image).convert("RGBA"),
        dtype=np.uint8,
    )
    assert np.array_equal(np.asarray(result, dtype=np.uint8), expected)
    assert forward == expression["transform"]
    assert inv


@_needs(SAMPLE / "runs" / "review" / "review" / "parts.json")
def test_face_shared_and_body_pin_previews():
    partset = load_partset(SAMPLE / "partset.json")
    manifest_path = SAMPLE / "runs" / "review" / "review" / "parts.json"
    assets, manifest = load_reviewed_assets(manifest_path, partset)
    assert "face:smile" in manifest.options
    assert assets.options[("face", "smile")] is not None
    assert not any("right_arm" in key and "face" in key for key in manifest.options)
    run_dir = _run_dir(manifest_path)
    for name in (
        "body_under_arm_white.png",
        "body_under_arm_black.png",
        "ornament_none_white.png",
        "ornament_none_black.png",
        "ornament_pin_white.png",
        "ornament_pin_black.png",
        "face_shared_sheet.png",
    ):
        assert (run_dir / "acceptance" / name).is_file()
    body_alpha = np.asarray(assets.options[("body", "standard")].getchannel("A"))
    assert (body_alpha > 0).any()
    assert assets.fixed["bangs"].getchannel("A").getbbox() is not None
    assert assets.options[("ornament", "pin")].getchannel("A").getbbox() is not None


@_needs(SLEEVE_MANIFEST)
def test_sleeve_correction_replays_and_keeps_inspection():
    manifest = _manifest(SLEEVE_MANIFEST)
    run_dir = _run_dir(SLEEVE_MANIFEST)
    for key in ("left_arm:down", "right_arm:down"):
        replay, record = _replay_extracted(SLEEVE_PROJECT, SLEEVE_MANIFEST, key)
        asset = np.asarray(
            Image.open(run_dir / record.image).convert("RGBA"), dtype=np.uint8
        )
        assert np.array_equal(replay, asset)
        assert record.mask_correction == f"review_sleeve/masks/{key.split(':')[0]}_correction.png"
        assert record.note and "袖は要修正" in record.note
    left = manifest.options["left_arm:down"]
    base = np.asarray(
        Image.open(SLEEVE_PROJECT / "review_sleeve" / "masks" / "left_arm_base.png").convert("L")
    )
    correction = np.asarray(
        Image.open(SLEEVE_PROJECT / "review_sleeve" / "masks" / "left_arm_correction.png").convert("L")
    )
    effective = np.asarray(
        Image.open(run_dir / left.mask).convert("L")
    )
    arm = np.asarray(Image.open(run_dir / left.image).convert("RGBA"))
    missing = np.argwhere((correction > 0) & (base == 0))
    assert missing.size > 0
    y, x = (int(v) for v in missing[0])
    assert int(effective[y, x]) == 255
    assert int(arm[y, x, 3]) == 255
    inspection = json.loads(
        (SLEEVE_PROJECT / "runs" / "demo" / "matte" / "inspection.json").read_text(encoding="utf-8")
    )
    assert "袖は要修正" in json.dumps(inspection, ensure_ascii=False)
    correction_record = json.loads(
        (SLEEVE_PROJECT / "review_sleeve" / "correction.json").read_text(encoding="utf-8")
    )
    assert correction_record["status"] == "fixed"
    compare = SLEEVE_PROJECT / correction_record["previews"]["compare"]
    assert Image.open(compare).size == (832 * 2, 1216 * 2)
    assert (SLEEVE_PROJECT / correction_record["previews"]["after_white"]).is_file()


def test_review_state_reuses_same_manifest(tmp_path):
    project = tmp_path / "review"
    shutil.copytree(
        SAMPLE, project,
        ignore=shutil.ignore_patterns("runs", ".tachiemaker.lock", "__pycache__"),
    )
    first = review_parts(project, "review", project / "review.json")
    assert first.reused is False
    manifest_before = first.manifest_path.read_text(encoding="utf-8")
    second = review_parts(project, "review", project / "review.json")
    assert second.reused is True
    assert second.manifest_path.read_text(encoding="utf-8") == manifest_before
    state = json.loads(first.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["job_id"] == "review:review"


def test_review_rejects_duplicate_option(tmp_path):
    project = tmp_path / "review"
    shutil.copytree(
        SAMPLE, project,
        ignore=shutil.ignore_patterns("runs", ".tachiemaker.lock", "__pycache__"),
    )
    config_path = project / "review.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["options"].append(dict(config["options"][0]))
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ReviewError) as caught:
        review_parts(project, "review", config_path)
    assert "重複" in str(caught.value)
