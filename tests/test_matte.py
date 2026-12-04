"""Task 8: CPU matte, alpha preservation, failures and previews."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tachiemaker.jobs import sha256_file
from tachiemaker.matte import (
    MODEL_DEFAULT as MODEL,
    MODEL_REVISION,
    MODEL_SHA256,
    MatteBatchError,
    MatteModelError,
    ModelRecord,
    ModelVerificationError,
    OnnxAlphaEstimator,
    matte_images,
    main as matte_main,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = (
    ROOT / "examples" / "original" / "imports" / "full" / "idle__neutral.png"
)
SAMPLE_PART = (
    ROOT
    / "examples"
    / "original"
    / "runs"
    / "demo"
    / "parts"
    / "right_arm"
    / "up.png"
)

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



def _run(tmp_path):
    project = tmp_path / "project"
    run = project / "runs" / "demo"
    (run / "raw").mkdir(parents=True)
    (run / "parts").mkdir()
    return project, run


def _rgba(run, relative, alpha):
    path = run / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (64, 64), (120, 80, 60, 0))
    image.putalpha(Image.fromarray(alpha, mode="L"))
    image.save(path)
    return relative


def _copy_part(run):
    target = run / "parts" / "right_arm" / "up.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SAMPLE_PART, target)
    return "parts/right_arm/up.png"


class _FakeEstimator:
    def __init__(self, value):
        self.value = value
        self.model = ModelRecord(
            repo="fake/anime-seg",
            revision="test",
            file="fake.onnx",
            sha256="0" * 64,
            license="test",
            input_size=(64, 64),
        )

    def estimate(self, rgb):
        height, width = rgb.shape[:2]
        return (
            np.full((height, width), self.value, dtype=np.float32),
            {
                "model_size": [64, 64],
                "scaled_size": [width, height],
                "offset": [0, 0],
                "scale": 1.0,
            },
        )


@_needs(SAMPLE_PART)
def test_preserves_existing_part_alpha_and_reuses(tmp_path):
    project, run = _run(tmp_path)
    relative = _copy_part(run)
    source = np.asarray(
        Image.open(run / relative).convert("RGBA"), dtype=np.uint8
    )[..., 3]

    result = matte_images(project, "demo", [relative])
    record = result.records[0]
    assert record.alpha_mode == "preserved"
    assert record.alpha_preserved is True
    assert record.model is None
    assert record.output == "matte/parts/right_arm/up.png"
    assert record.source_alpha_sha256 == record.output_alpha_sha256
    assert record.semi_transparent_pixels == int(
        ((source > 0) & (source < 255)).sum()
    )
    assert record.semi_transparent_pixels > 0
    output = np.asarray(
        Image.open(run / record.output).convert("RGBA"), dtype=np.uint8
    )[..., 3]
    assert np.array_equal(source, output)
    assert set(np.unique(output).tolist()) == {0, 128, 255}
    assert int((output == 128).sum()) > 0
    assert set(record.previews) == {"white", "black", "compare"}
    for preview in record.previews.values():
        assert (run / preview).is_file()
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert len(state["stages"]["matte"]["outputs"]) == 5

    again = matte_images(project, "demo", [relative])
    assert again.reused is True
    assert [r.model_dump() for r in again.records] == [
        r.model_dump() for r in result.records
    ]


def test_all_transparent_fails_then_retries(tmp_path):
    project, run = _run(tmp_path)
    relative = "raw/clear.png"
    _rgba(run, relative, np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(MatteBatchError) as caught:
        matte_images(project, "demo", [relative])
    assert "全面透明" in str(caught.value)
    state_path = run / "matte.state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert not (run / "matte" / "clear.png").exists()
    record = json.loads(
        (run / "matte.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["status"] == "failed"
    assert record["output"] is None

    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[20:40, 20:40] = 128
    _rgba(run, relative, alpha)
    retried = matte_images(project, "demo", [relative])
    assert retried.records[0].status == "ok"
    assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == (
        "completed"
    )
    assert (run / "matte" / "clear.png").is_file()


def test_all_opaque_estimate_is_a_failure(tmp_path):
    project, run = _run(tmp_path)
    relative = "raw/flat.png"
    path = run / relative
    Image.new("RGB", (64, 64), (40, 90, 120)).save(path)
    with pytest.raises(MatteBatchError) as caught:
        matte_images(
            project, "demo", [relative], estimator=_FakeEstimator(1.0)
        )
    assert "全面不透明" in str(caught.value)
    assert not (run / "matte" / "flat.png").exists()
    state = json.loads(
        (run / "matte.state.json").read_text(encoding="utf-8")
    )
    assert state["status"] == "failed"
    record = json.loads(
        (run / "matte.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["alpha_mode"] == "estimated"
    assert record["status"] == "failed"
    assert record["model"]["input_size"] == [64, 64]


def test_edge_contact_warns(tmp_path):
    project, run = _run(tmp_path)
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[0, :] = 255
    relative = _rgba(run, "raw/edge.png", alpha)
    result = matte_images(project, "demo", [relative])
    record = result.records[0]
    assert record.edge_contact is True
    assert any("上" in warning for warning in record.warnings)
    assert json.loads(
        result.state_path.read_text(encoding="utf-8")
    )["status"] == "completed"
    assert (run / record.output).is_file()


def test_model_fingerprint_and_missing_model_errors(tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not the anime-seg model")
    with pytest.raises(ModelVerificationError) as caught:
        OnnxAlphaEstimator(bad)
    message = str(caught.value)
    assert MODEL_SHA256 in message
    assert MODEL_REVISION in message
    assert "huggingface.co" in message

    with pytest.raises(MatteModelError) as missing:
        OnnxAlphaEstimator(tmp_path / "missing.onnx")
    assert MODEL_REVISION in str(missing.value)
    assert MODEL_SHA256 in str(missing.value)


@_needs(SAMPLE_PART)
def test_state_isolation_and_plan_import_untouched(tmp_path):
    project, run = _run(tmp_path)
    relative = _copy_part(run)
    plan_state = run / "state.json"
    import_state = run / "import.state.json"
    plan_state.write_text('{"sentinel":"plan"}\n', encoding="utf-8")
    import_state.write_text('{"sentinel":"import"}\n', encoding="utf-8")
    plan_before = sha256_file(plan_state)
    import_before = sha256_file(import_state)

    result = matte_images(project, "demo", [relative])
    assert sha256_file(plan_state) == plan_before
    assert sha256_file(import_state) == import_before
    assert result.state_path == run / "matte.state.json"
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["kind"] == "matte"
    assert state["job_id"] == "matte:demo"


@_needs(SAMPLE_PART)
def test_corrupt_matte_jsonl_is_repaired(tmp_path):
    project, run = _run(tmp_path)
    relative = _copy_part(run)
    first = matte_images(project, "demo", [relative])
    first.output_path.write_text("broken\n", encoding="utf-8")
    second = matte_images(project, "demo", [relative])
    assert second.reused is False
    assert any("matte.jsonl" in item for item in second.repaired_outputs)
    assert len(second.records) == 1
    output = next(
        ref
        for ref in json.loads(
            second.state_path.read_text(encoding="utf-8")
        )["stages"]["matte"]["outputs"]
        if ref["path"] == "matte.jsonl"
    )
    assert output["sha256"] == sha256_file(second.output_path)


@_needs(SAMPLE_PART)
def test_cli_json_and_reuse(tmp_path, capsys):
    project, run = _run(tmp_path)
    relative = _copy_part(run)
    code = matte_main(
        [
            "--project",
            str(project),
            "--run-id",
            "demo",
            "--input",
            relative,
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["alpha_mode"] == "preserved"
    assert record["output"] == "matte/parts/right_arm/up.png"

    code = matte_main(
        [
            "--project",
            str(project),
            "--run-id",
            "demo",
            "--input",
            relative,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "再利用: matte" in captured.out


@pytest.mark.skipif(not MODEL.is_file(), reason="real anime-seg model absent")
@_needs(SAMPLE_PART)
def test_real_model_portrait_and_part(tmp_path):
    project, run = _run(tmp_path)
    shutil.copyfile(SAMPLE_IMAGE, run / "raw" / "idle__neutral.png")
    part = _copy_part(run)
    result = matte_images(
        project,
        "demo",
        ["raw/idle__neutral.png", part],
        model_path=MODEL,
    )
    by_input = {record.input: record for record in result.records}
    full = by_input["raw/idle__neutral.png"]
    assert full.alpha_mode == "estimated"
    assert full.status == "ok"
    assert (full.width, full.height) == (832, 1216)
    assert full.model is not None
    assert full.model.sha256 == MODEL_SHA256
    assert full.model.revision == MODEL_REVISION
    assert full.model.input_size == (1024, 1024)
    assert full.letterbox == {
        "model_size": [1024, 1024],
        "scaled_size": [700, 1024],
        "offset": [162, 0],
        "scale": pytest.approx(1024 / 1216),
    }
    output = np.asarray(
        Image.open(run / full.output).convert("RGBA"), dtype=np.uint8
    )
    assert output.shape == (1216, 832, 4)
    alpha = output[..., 3]
    assert int(alpha.min()) == 0
    assert int(alpha.max()) == 255
    assert int(((alpha > 0) & (alpha < 255)).sum()) > 0

    part_record = by_input[part]
    assert part_record.alpha_mode == "preserved"
    assert part_record.model is None
    assert part_record.source_alpha_sha256 == part_record.output_alpha_sha256
    for record in result.records:
        for preview in record.previews.values():
            assert (run / preview).is_file()
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert len(state["stages"]["matte"]["outputs"]) == 9


class _ExplodingEstimator:
    def __init__(self):
        self.model = ModelRecord(
            repo="never/used",
            revision="never",
            file="never.onnx",
            sha256="0" * 64,
            license="never",
            input_size=(64, 64),
        )

    def estimate(self, rgb):
        raise AssertionError("tRNS 入力でモデルを呼んではいけません")


def _rgb_trns(path):
    image = Image.new("RGB", (64, 64), (180, 50, 70))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 31, 63), fill=(0, 255, 0))
    image.save(path, format="PNG", transparency=(0, 255, 0))
    return path


def _gray_trns(path):
    image = Image.new("L", (64, 64), 180)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 31, 63), fill=0)
    image.save(path, format="PNG", transparency=0)
    return path


def test_rgb_and_grayscale_trns_keep_existing_alpha(tmp_path):
    project, run = _run(tmp_path)
    paths = {
        "raw/rgb-trns.png": _rgb_trns(run / "raw" / "rgb-trns.png"),
        "raw/gray-trns.png": _gray_trns(run / "raw" / "gray-trns.png"),
    }
    expected = {}
    modes = {}
    for relative, path in paths.items():
        with Image.open(path) as source:
            assert "transparency" in source.info
            modes[relative] = source.mode
            expected[relative] = np.asarray(
                source.convert("RGBA"), dtype=np.uint8
            )[..., 3]
        assert int(expected[relative].min()) == 0
        assert int(expected[relative].max()) == 255
    assert modes == {
        "raw/rgb-trns.png": "RGB",
        "raw/gray-trns.png": "L",
    }

    result = matte_images(
        project,
        "demo",
        list(paths),
        estimator=_ExplodingEstimator(),
    )
    by_input = {record.input: record for record in result.records}
    for relative, source_alpha in expected.items():
        record = by_input[relative]
        assert record.alpha_mode == "preserved"
        assert record.alpha_preserved is True
        assert record.model is None
        assert record.source_alpha_sha256 == record.output_alpha_sha256
        output_alpha = np.asarray(
            Image.open(run / record.output).convert("RGBA"),
            dtype=np.uint8,
        )[..., 3]
        assert np.array_equal(output_alpha, source_alpha)
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"


def test_output_collision_is_rejected_before_write(tmp_path, capsys):
    project, run = _run(tmp_path)
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[16:48, 16:48] = 128
    _rgba(run, "raw/idle.png", alpha)
    Image.new("RGB", (64, 64), (30, 100, 160)).save(
        run / "raw" / "idle.jpg", format="JPEG"
    )
    existing = run / "matte" / "idle.png"
    existing.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (16, 16), (10, 20, 30, 128)).save(
        existing, format="PNG"
    )
    before = sha256_file(existing)

    code = matte_main(
        [
            "--project",
            str(project),
            "--run-id",
            "demo",
            "--input",
            "raw/idle.png",
            "--input",
            "raw/idle.jpg",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "raw/idle.png" in captured.err
    assert "raw/idle.jpg" in captured.err
    assert "matte/idle.png" in captured.err
    assert sha256_file(existing) == before
    assert not (run / "matte.jsonl").exists()
    assert not (run / "matte.state.json").exists()


@_needs(ROOT / "examples" / "original" / "runs" / "demo" / "matte" / "inspection.json")
def test_sample_inspection_records_sleeve_fix():
    path = (
        ROOT
        / "examples"
        / "original"
        / "runs"
        / "demo"
        / "matte"
        / "inspection.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "袖は要修正" in json.dumps(data, ensure_ascii=False)
