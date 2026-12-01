"""Task 7: external image import by variant/part ID.

Covers re-orderable full-body tables, painted RGBA parts, unknown generation
fields, unknown/duplicate/dimension errors, and task-5 retry state.
"""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tachiemaker.importer import (
    ImportValidationError,
    import_images,
    main as import_main,
)
from tachiemaker.jobs import sha256_file
from tachiemaker.plan import run_plan

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "original" / "project.yaml"
PARTSET = ROOT / "examples" / "compat" / "partset.json"

VARIANTS = (
    "idle__neutral",
    "idle__smile",
    "idle__surprise",
    "wave__neutral",
    "wave__smile",
    "wave__surprise",
)
COLORS = (
    (224, 122, 95),
    (242, 180, 92),
    (136, 178, 112),
    (99, 155, 190),
    (144, 124, 188),
    (200, 130, 160),
)


def _project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "project.yaml").write_text(
        EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    plan_path = project / "runs" / "demo" / "plan.jsonl"
    run_plan(
        project / "project.yaml",
        plan_path,
        run_id="demo",
        state_path=plan_path.parent / "state.json",
    )

    imports = project / "imports"
    (imports / "full").mkdir(parents=True)
    (imports / "parts").mkdir()
    for variant, colour in zip(VARIANTS, COLORS):
        Image.new("RGB", (832, 1216), colour).save(
            imports / "full" / f"{variant}.png"
        )
    part = Image.new("RGBA", (320, 480), (0, 0, 0, 0))
    draw = ImageDraw.Draw(part)
    draw.rectangle((50, 50, 150, 150), fill=(210, 120, 70, 128))
    draw.rectangle((60, 60, 90, 90), fill=(240, 200, 80, 255))
    part.save(imports / "parts" / "right_arm_up.png")

    rows = [
        {
            "variant_id": "idle__neutral",
            "image": "imports/full/idle__neutral.png",
            "seed": 9001,
            "model": "external-demo",
            "model_revision": "rev-a",
        },
    ]
    rows.extend(
        {
            "variant_id": variant,
            "image": f"imports/full/{variant}.png",
        }
        for variant in VARIANTS[1:]
    )
    rows.append(
        {
            "part_id": "right_arm",
            "option_id": "up",
            "image": "imports/parts/right_arm_up.png",
        }
    )
    return project, rows


def _write_table(project, rows, name="table.jsonl"):
    path = project / "imports" / name
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    return path


def test_import_maps_full_body_and_painted_part(tmp_path):
    project, rows = _project(tmp_path)
    table = _write_table(project, rows)
    plan_state = project / "runs" / "demo" / "state.json"
    plan_before = sha256_file(plan_state)

    result = import_images(project, "demo", table, PARTSET)
    assert len(result.records) == 7
    assert not result.reused
    full = {
        record.variant_id: record
        for record in result.records
        if record.kind == "full_body"
    }
    assert set(full) == set(VARIANTS)
    for variant in VARIANTS:
        record = full[variant]
        assert record.source_image == f"imports/full/{variant}.png"
        assert record.stored_image == f"raw/{variant}.png"
        assert record.source_sha256 == record.stored_sha256
        assert record.origin == "external"
        assert record.width == 832 and record.height == 1216
        assert (
            result.output_path.parent / record.stored_image
        ).is_file()

    part = next(
        record for record in result.records if record.kind == "part"
    )
    assert (part.part_id, part.option_id) == ("right_arm", "up")
    assert part.set_id == "compat-sample"
    assert part.stored_image == "parts/right_arm/up.png"
    assert (part.width, part.height) == (320, 480)
    stored = Image.open(result.output_path.parent / part.stored_image)
    assert stored.mode == "RGBA"
    assert stored.convert("RGBA").getpixel((100, 100))[3] == 128

    assert result.state_path == project / "runs" / "demo" / "import.state.json"
    assert result.state_path != plan_state
    assert sha256_file(plan_state) == plan_before
    assert sha256_file(plan_state)  # still a valid prepare/plan state
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["stages"]["import"]["status"] == "completed"
    assert len(state["stages"]["import"]["outputs"]) == 8


def test_reversed_table_reuses_the_same_mapping(tmp_path):
    project, rows = _project(tmp_path)
    table = _write_table(project, rows)
    first = import_images(project, "demo", table, PARTSET)
    first_lines = first.output_path.read_text(encoding="utf-8")

    reversed_table = _write_table(
        project, list(reversed(rows)), "table-reversed.jsonl"
    )
    second = import_images(project, "demo", reversed_table, PARTSET)
    assert second.reused
    assert [record.model_dump() for record in second.records] == [
        record.model_dump() for record in first.records
    ]
    assert second.output_path.read_text(encoding="utf-8") == first_lines
    by_image = {
        record.source_image: record.variant_id
        for record in second.records
        if record.kind == "full_body"
    }
    for row in rows:
        if "variant_id" in row:
            assert by_image[row["image"]] == row["variant_id"]


def test_unknown_conditions_are_not_filled_from_plan(tmp_path):
    project, rows = _project(tmp_path)
    table = _write_table(project, rows)
    result = import_images(project, "demo", table, PARTSET)

    known = next(
        record
        for record in result.records
        if record.variant_id == "idle__neutral"
    )
    assert known.generation.seed == 9001
    assert known.generation.model == "external-demo"
    assert known.generation.model_revision == "rev-a"
    assert known.generation_known
    assert known.known_conditions == ["seed", "model", "model_revision"]

    unknown = next(
        record
        for record in result.records
        if record.variant_id == "idle__smile"
    )
    assert unknown.generation.seed is None
    assert unknown.generation.model is None
    assert unknown.generation.model_revision is None
    assert unknown.generation_known is False
    assert unknown.known_conditions == []

    part = next(
        record for record in result.records if record.kind == "part"
    )
    assert part.generation.seed is None
    assert part.generation.model is None
    assert part.generation_known is False

    plan_rows = {
        row["variant_id"]: row
        for row in (
            json.loads(line)
            for line in (
                project / "runs" / "demo" / "plan.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    assert plan_rows["idle__smile"]["seed"] == 4137
    assert unknown.generation.seed != plan_rows["idle__smile"]["seed"]


def test_unknown_id_reports_id_file_and_failed_state(tmp_path, capsys):
    project, rows = _project(tmp_path)
    bad = [dict(row) for row in rows]
    bad[1] = {
        "variant_id": "idle__angry",
        "image": "imports/full/idle__smile.png",
    }
    table = _write_table(project, bad, "bad-unknown.jsonl")
    code = import_main(
        [
            "--project",
            str(project),
            "--run-id",
            "demo",
            "--table",
            str(table),
            "--partset",
            str(PARTSET),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "idle__angry" in captured.err
    assert "imports/full/idle__smile.png" in captured.err

    state_path = project / "runs" / "demo" / "import.state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["stages"]["import"]["status"] == "failed"
    assert "idle__angry" in state["stages"]["import"]["error"]
    assert not (project / "runs" / "demo" / "import.jsonl").exists()


def test_duplicate_id_reports_both_files(tmp_path):
    project, rows = _project(tmp_path)
    shutil.copyfile(
        project / "imports" / "full" / "idle__neutral.png",
        project / "imports" / "full" / "duplicate.png",
    )
    bad = list(rows) + [
        {
            "variant_id": "idle__neutral",
            "image": "imports/full/duplicate.png",
        }
    ]
    table = _write_table(project, bad, "bad-duplicate.jsonl")
    with pytest.raises(ImportValidationError) as caught:
        import_images(project, "demo", table, PARTSET)
    message = str(caught.value)
    assert "idle__neutral" in message
    assert "imports/full/idle__neutral.png" in message
    assert "imports/full/duplicate.png" in message
    state = json.loads(
        (project / "runs" / "demo" / "import.state.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["status"] == "failed"
    assert not (project / "runs" / "demo" / "import.jsonl").exists()


def test_dimension_mismatch_reports_id_sizes_and_file(tmp_path):
    project, rows = _project(tmp_path)
    Image.new("RGB", (800, 1200), (1, 2, 3)).save(
        project / "imports" / "full" / "wrong.png"
    )
    bad = [dict(row) for row in rows]
    bad[0] = {
        "variant_id": "idle__neutral",
        "image": "imports/full/wrong.png",
    }
    table = _write_table(project, bad, "bad-size.jsonl")
    with pytest.raises(ImportValidationError) as caught:
        import_images(project, "demo", table, PARTSET)
    message = str(caught.value)
    assert "idle__neutral" in message
    assert "832x1216" in message
    assert "800x1200" in message
    assert "imports/full/wrong.png" in message


def test_part_unknown_option_reports_part_and_file(tmp_path):
    project, rows = _project(tmp_path)
    bad = [dict(row) for row in rows]
    bad[-1] = {
        "part_id": "right_arm",
        "option_id": "wave",
        "image": "imports/parts/right_arm_up.png",
    }
    table = _write_table(project, bad, "bad-part.jsonl")
    with pytest.raises(ImportValidationError) as caught:
        import_images(project, "demo", table, PARTSET)
    message = str(caught.value)
    assert "right_arm:wave" in message
    assert "imports/parts/right_arm_up.png" in message


def test_failed_import_retries_after_fixing_table(tmp_path):
    project, rows = _project(tmp_path)
    bad = [dict(row) for row in rows]
    bad[0] = {"variant_id": "idle__angry", "image": "imports/full/idle__neutral.png"}
    table = _write_table(project, bad, "retry.jsonl")
    with pytest.raises(ImportValidationError):
        import_images(project, "demo", table, PARTSET)
    state_path = project / "runs" / "demo" / "import.state.json"
    assert json.loads(
        state_path.read_text(encoding="utf-8")
    )["status"] == "failed"

    _write_table(project, rows, "retry.jsonl")
    result = import_images(project, "demo", table, PARTSET)
    assert not result.reused
    assert len(result.records) == 7
    assert json.loads(
        state_path.read_text(encoding="utf-8")
    )["status"] == "completed"
    assert (project / "runs" / "demo" / "import.jsonl").is_file()


def test_corrupt_import_jsonl_is_repaired(tmp_path):
    project, rows = _project(tmp_path)
    table = _write_table(project, rows)
    first = import_images(project, "demo", table, PARTSET)
    first.output_path.write_text("broken\n", encoding="utf-8")

    second = import_images(project, "demo", table, PARTSET)
    assert not second.reused
    assert any("import.jsonl" in item for item in second.repaired_outputs)
    assert len(second.records) == 7
    state = json.loads(
        second.state_path.read_text(encoding="utf-8")
    )
    output = next(
        ref
        for ref in state["stages"]["import"]["outputs"]
        if ref["path"] == "import.jsonl"
    )
    assert output["sha256"] == sha256_file(second.output_path)


def test_import_does_not_touch_plan_state(tmp_path):
    project, rows = _project(tmp_path)
    plan_state = project / "runs" / "demo" / "state.json"
    plan_before = sha256_file(plan_state)
    plan_data = json.loads(plan_state.read_text(encoding="utf-8"))
    table = _write_table(project, rows)
    import_images(project, "demo", table, PARTSET)
    assert sha256_file(plan_state) == plan_before
    assert json.loads(plan_state.read_text(encoding="utf-8")) == plan_data
    import_state = json.loads(
        (project / "runs" / "demo" / "import.state.json").read_text(
            encoding="utf-8"
        )
    )
    assert import_state["kind"] == "import"
    assert import_state["job_id"] == "import:demo"


def test_part_dimension_mismatch_reports_part_sizes_and_file(tmp_path):
    project, rows = _project(tmp_path)
    Image.new("RGBA", (319, 480), (0, 0, 0, 0)).save(
        project / "imports" / "parts" / "part-wrong.png"
    )
    bad = [dict(row) for row in rows]
    bad[-1] = {
        "part_id": "right_arm",
        "option_id": "up",
        "image": "imports/parts/part-wrong.png",
    }
    table = _write_table(project, bad, "bad-part-size.jsonl")
    with pytest.raises(ImportValidationError) as caught:
        import_images(project, "demo", table, PARTSET)
    message = str(caught.value)
    assert "right_arm:up" in message
    assert "320x480" in message
    assert "319x480" in message
    assert "imports/parts/part-wrong.png" in message


def test_import_cli_json_prints_records(tmp_path, capsys):
    project, rows = _project(tmp_path)
    table = _write_table(project, rows)
    code = import_main(
        [
            "--project",
            str(project),
            "--run-id",
            "demo",
            "--table",
            str(table),
            "--partset",
            str(PARTSET),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 7
    parsed = [json.loads(line) for line in lines]
    assert {record["kind"] for record in parsed} == {"full_body", "part"}
    output = project / "runs" / "demo" / "import.jsonl"
    assert output.read_text(encoding="utf-8").splitlines() == lines
