"""Task 10: completed set export, PSD readback, and failure preservation."""

import csv
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from psd_tools import PSDImage

from tachiemaker.export import inspect_psd, max_diff_on_backgrounds
from tachiemaker.jobs import sha256_file
from tachiemaker.review import load_reviewed_assets
from tachiemaker.schema import load_partset
from tachiemaker.sets import ExportError, ExportInterrupted, _render_from_table, export_set

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "review"
OK = ROOT / "examples" / "review_export"
SET = OK / "sets" / "verify-48"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



def _tree_hash(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*")) if p.is_file()
    }


@_needs(SAMPLE / "runs" / "review" / "review" / "parts.json")
def test_current_24_needs_review_blocks_export():
    set_dir = SAMPLE / "sets" / "should-fail"
    with pytest.raises(ExportError, match="24"):
        export_set(
            SAMPLE, "review", SAMPLE / "partset.json",
            SAMPLE / "runs" / "review" / "review" / "parts.json",
            set_id="should-fail",
        )
    assert not set_dir.exists()
    assert not any(SAMPLE.joinpath("sets").glob(".should-fail.*")) if (SAMPLE / "sets").exists() else True


@_needs(SET / "set.json")
def test_exported_set_reads_back_48_states_from_mapping():
    record = json.loads((SET / "set.json").read_text(encoding="utf-8"))
    partset = load_partset(OK / "partset.json")
    assert record["combo_count"] == len(list(partset.combinations())) == 48
    assert record["png_count"] == 48
    assert record["state_count"] == 48
    assert len(record["slots"]) == 5
    assert record["draw_order"] == list(partset.draw_order)
    assert record["default_selection"] == partset.default_selection()
    assert any(c["name"] == "全 48 状態の再現" and c["ok"] for c in record["checks"])
    assert all(c["ok"] for c in record["checks"])
    assert (SET / "character.psd").is_file()
    assert (SET / "layers.csv").is_file()
    assert len(list((SET / "png").glob("*.png"))) == 48

    assets, _ = load_reviewed_assets(
        OK / "runs" / "review" / "review" / "parts.json", partset
    )
    checks = inspect_psd(SET / "character.psd", partset, assets)
    assert not [f"{c.name}: {c.detail}" for c in checks if not c.ok]

    psd = PSDImage.open(SET / "character.psd")
    worst = {"white": 0, "black": 0}
    count = 0
    for entry in record["combos"]:
        expected = Image.open(SET / entry["png"]).convert("RGBA")
        rendered = _render_from_table(psd, record, entry["visible_layers"])
        diff = max_diff_on_backgrounds(rendered, expected)
        for key in worst:
            worst[key] = max(worst[key], diff[key])
        assert max(diff.values()) <= 1
        count += 1
    assert count == 48
    assert worst == {"white": 0, "black": 0}
    assert record["max_rgb_diff"] == {"white": 0, "black": 0}


@_needs(OK / "runs" / "review" / "review" / "combos.json", SET / "set.json")
def test_failures_keep_previous_completed_set(tmp_path):
    base = tmp_path / "base"
    shutil.copytree(OK, base)
    old_set = base / "sets" / "verify-48"
    old_hash = _tree_hash(old_set)
    assert old_hash

    # Missing material.
    missing = tmp_path / "missing"
    shutil.copytree(base, missing)
    (missing / "runs" / "review" / "review" / "parts" / "face" / "smile.png").unlink()
    with pytest.raises(ExportError, match="素材"):
        export_set(
            missing, "review", missing / "partset.json",
            missing / "runs" / "review" / "review" / "parts.json",
            set_id="fail-missing",
        )
    assert _tree_hash(missing / "sets" / "verify-48") == old_hash
    assert not (missing / "sets" / "fail-missing").exists()

    # Accepted fingerprint mismatch.
    fingerprint = tmp_path / "fingerprint"
    shutil.copytree(base, fingerprint)
    review_path = fingerprint / "runs" / "review" / "review" / "review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8"))
    first = sorted(reviews["decisions"])[0]
    reviews["decisions"][first]["combo_fingerprint"] = "not-the-current-fingerprint"
    review_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ExportError, match="指紋"):
        export_set(
            fingerprint, "review", fingerprint / "partset.json",
            fingerprint / "runs" / "review" / "review" / "parts.json",
            set_id="fail-fingerprint",
        )
    assert _tree_hash(fingerprint / "sets" / "verify-48") == old_hash
    assert not (fingerprint / "sets" / "fail-fingerprint").exists()

    # Output collision: same set id, different decision reason => different set fingerprint.
    collision = tmp_path / "collision"
    shutil.copytree(base, collision)
    review_path = collision / "runs" / "review" / "review" / "review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8"))
    reviews["decisions"][first]["reason"] = "衝突テスト用の別理由"
    review_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ExportError, match="衝突"):
        export_set(
            collision, "review", collision / "partset.json",
            collision / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert _tree_hash(collision / "sets" / "verify-48") == old_hash

    # Interruption after the PSD is written: no new completed set.
    interrupted = tmp_path / "interrupted"
    shutil.copytree(base, interrupted)
    with pytest.raises(ExportInterrupted):
        export_set(
            interrupted, "review", interrupted / "partset.json",
            interrupted / "runs" / "review" / "review" / "parts.json",
            set_id="fail-interrupt", stop_after="psd",
        )
    assert not (interrupted / "sets" / "fail-interrupt").exists()
    assert not list((interrupted / "sets").glob(".fail-interrupt.*"))
    assert _tree_hash(interrupted / "sets" / "verify-48") == old_hash


@_needs(OK / "runs" / "review" / "review" / "combos.json", SET / "set.json")
def test_actual_material_and_draw_order_fingerprints_block_export(tmp_path):
    base = tmp_path / "base"
    shutil.copytree(OK, base)
    old_set = base / "sets" / "verify-48"
    old_hash = _tree_hash(old_set)

    # Replace only the right-arm-up PNG with another same-size image.
    material = tmp_path / "material"
    shutil.copytree(base, material)
    parts = material / "runs" / "review" / "review" / "parts"
    shutil.copy2(parts / "right_arm" / "down.png", parts / "right_arm" / "up.png")
    with pytest.raises(ExportError) as excinfo:
        export_set(
            material, "review", material / "partset.json",
            material / "runs" / "review" / "review" / "parts.json",
            set_id="actual-material",
        )
    message = str(excinfo.value)
    assert "24" in message
    assert "指紋" in message
    assert _tree_hash(material / "sets" / "verify-48") == old_hash
    assert not (material / "sets" / "actual-material").exists()

    # Change only the draw order in the part set.
    order = tmp_path / "order"
    shutil.copytree(base, order)
    partset_path = order / "partset.json"
    partset = json.loads(partset_path.read_text(encoding="utf-8"))
    draw_order = partset["draw_order"]
    body = draw_order.index("body")
    left = draw_order.index("left_arm")
    draw_order[body], draw_order[left] = draw_order[left], draw_order[body]
    partset_path.write_text(json.dumps(partset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ExportError) as excinfo:
        export_set(
            order, "review", partset_path,
            order / "runs" / "review" / "review" / "parts.json",
            set_id="draw-order",
        )
    message = str(excinfo.value)
    assert "48" in message
    assert "指紋" in message
    assert _tree_hash(order / "sets" / "verify-48") == old_hash
    assert not (order / "sets" / "draw-order").exists()


@_needs(OK / "runs" / "review" / "review" / "combos.json", SET / "set.json")
def test_reuse_rejects_corrupt_sets_and_keeps_them(tmp_path):
    normal = export_set(
        OK, "review", OK / "partset.json",
        OK / "runs" / "review" / "review" / "parts.json",
        set_id="verify-48",
    )
    assert normal.reused is True
    assert len(normal.record["combos"]) == 48

    first_png = sorted((SET / "png").glob("*.png"))[0]

    # Missing PNG.
    missing = tmp_path / "missing-set"
    shutil.copytree(OK, missing)
    (missing / "sets" / "verify-48" / "png" / first_png.name).unlink()
    broken = missing / "sets" / "verify-48"
    before = _tree_hash(broken)
    with pytest.raises(ExportError, match="既存セット|PNG"):
        export_set(
            missing, "review", missing / "partset.json",
            missing / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert _tree_hash(broken) == before
    assert not (broken / "png" / first_png.name).exists()

    # Corrupt PSD.
    corrupt = tmp_path / "corrupt-psd"
    shutil.copytree(OK, corrupt)
    broken = corrupt / "sets" / "verify-48"
    (broken / "character.psd").write_bytes(b"not a psd")
    before = _tree_hash(broken)
    with pytest.raises(ExportError, match="既存セット|PSD"):
        export_set(
            corrupt, "review", corrupt / "partset.json",
            corrupt / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert _tree_hash(broken) == before
    assert (broken / "character.psd").read_bytes() == b"not a psd"

    # Rewrite one visible-layer mapping in set.json only.
    mapping = tmp_path / "mapping"
    shutil.copytree(OK, mapping)
    broken = mapping / "sets" / "verify-48"
    record_path = broken / "set.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["combos"][0]["visible_layers"] = list(record["combos"][1]["visible_layers"])
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    before = _tree_hash(broken)
    with pytest.raises(ExportError, match="既存セット|対応表|レイヤー"):
        export_set(
            mapping, "review", mapping / "partset.json",
            mapping / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert _tree_hash(broken) == before


@_needs(OK / "runs" / "review" / "review" / "combos.json", SET / "set.json")
def test_reuse_rejects_bad_csv_png_ref_and_duplicate_row(tmp_path):
    normal = export_set(
        OK, "review", OK / "partset.json",
        OK / "runs" / "review" / "review" / "parts.json",
        set_id="verify-48",
    )
    assert normal.reused is True

    # CSV PNG reference points at the neighbouring combo.
    bad_ref = tmp_path / "bad-ref"
    shutil.copytree(OK, bad_ref)
    broken = bad_ref / "sets" / "verify-48"
    csv_path = broken / "layers.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    first_id = rows[0]["combo_id"]
    rows[0]["png"] = rows[1]["png"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    before = _tree_hash(broken)
    with pytest.raises(ExportError) as excinfo:
        export_set(
            bad_ref, "review", bad_ref / "partset.json",
            bad_ref / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert first_id in str(excinfo.value)
    assert "PNG参照" in str(excinfo.value)
    assert _tree_hash(broken) == before

    # Duplicate row for the same combo.
    duplicate = tmp_path / "duplicate"
    shutil.copytree(OK, duplicate)
    broken = duplicate / "sets" / "verify-48"
    csv_path = broken / "layers.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    first_id = rows[0]["combo_id"]
    rows.append(dict(rows[0]))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    before = _tree_hash(broken)
    with pytest.raises(ExportError) as excinfo:
        export_set(
            duplicate, "review", duplicate / "partset.json",
            duplicate / "runs" / "review" / "review" / "parts.json",
            set_id="verify-48",
        )
    assert first_id in str(excinfo.value)
    assert "重複" in str(excinfo.value)
    assert _tree_hash(broken) == before
