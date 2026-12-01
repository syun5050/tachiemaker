"""Task 4: six-row plan, stable IDs/seeds and expression-only changes."""

import json
from pathlib import Path

from tachiemaker.cli import main as cli_main
from tachiemaker.plan import main as plan_main
from tachiemaker.prompts import build_plan
from tachiemaker.schema import ProjectConfig, count_trigger, load_project

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "original" / "project.yaml"
PARTSET = ROOT / "examples" / "compat" / "partset.json"

VARIANTS = {
    "idle__neutral",
    "idle__smile",
    "idle__surprise",
    "wave__neutral",
    "wave__smile",
    "wave__surprise",
}


def _project():
    return load_project(EXAMPLE)


def test_plan_has_six_rows_and_one_base_per_pose():
    plan = build_plan(_project())
    assert len(plan.rows) == 6
    assert {row.variant_id for row in plan.rows} == VARIANTS
    assert len(plan.by_variant()) == 6
    for pose in plan.project.poses:
        base_id = f"{pose.id}__{pose.base_expression}"
        base_rows = [
            row
            for row in plan.rows
            if row.pose_id == pose.id and row.variant_id == base_id
        ]
        assert len(base_rows) == 1
        assert base_rows[0].variant_id == base_rows[0].base_variant_id
        assert all(
            row.base_variant_id == base_id
            for row in plan.rows
            if row.pose_id == pose.id
        )


def test_reordering_poses_preserves_every_id_and_seed():
    project = _project()
    reordered = project.model_copy(
        update={"poses": list(reversed(project.poses))}
    )
    first = {
        row.variant_id: row.model_dump() for row in build_plan(project).rows
    }
    plan = build_plan(reordered)
    second = {row.variant_id: row.model_dump() for row in plan.rows}
    assert first == second
    assert {variant: row["seed"] for variant, row in first.items()} == {
        variant: row["seed"] for variant, row in second.items()
    }
    assert [row.variant_id for row in plan.rows][0] == "wave__neutral"
    assert {
        row.seed for row in plan.rows if row.variant_id.startswith("idle__")
    } == {4137}
    assert {
        row.seed for row in plan.rows if row.variant_id.startswith("wave__")
    } == {8231}


def test_expression_change_only_changes_the_expression():
    rows = build_plan(_project()).by_variant()
    neutral = rows["idle__neutral"]
    smile = rows["idle__smile"]
    neutral_data = neutral.model_dump()
    smile_data = smile.model_dump()
    changed = {
        key
        for key in neutral_data
        if neutral_data[key] != smile_data[key]
    }
    assert changed == {"variant_id", "expression_id", "prompt"}
    assert neutral.seed == smile.seed == 4137
    assert neutral.base_expression == smile.base_expression == "neutral"
    assert neutral.base_variant_id == smile.base_variant_id == "idle__neutral"
    assert neutral.model == smile.model
    assert neutral.lora == smile.lora
    assert neutral.inference == smile.inference
    assert neutral.negative == smile.negative
    assert neutral.width == smile.width
    assert neutral.height == smile.height
    assert neutral.generation_known == smile.generation_known
    assert neutral.prompt.replace(
        "relaxed eyebrows and closed mouth",
        "cheerful eyes and a small open smile",
    ) == smile.prompt


def test_adding_a_pose_does_not_change_existing_rows():
    project = _project()
    data = project.model_dump(mode="json")
    data["poses"].append(
        {
            "id": "sit",
            "prompt": "sitting on a stool",
            "seed": 9999,
            "base_expression": "neutral",
        }
    )
    extended = ProjectConfig.model_validate(data)
    old = {
        row.variant_id: row.model_dump() for row in build_plan(project).rows
    }
    new = {
        row.variant_id: row.model_dump() for row in build_plan(extended).rows
    }
    for variant, row in old.items():
        assert new[variant] == row
    assert new["sit__neutral"]["seed"] == 9999


def test_plan_prompts_are_fixed_pose_expression_and_trigger_once():
    project = _project()
    plan = build_plan(project)
    prefix = (
        f"{project.trigger}, {project.identity}, {project.outfit}, "
        f"{project.framing}, {project.style}, "
    )
    for row in plan.rows:
        assert row.prompt.startswith(prefix)
        assert count_trigger(row.prompt, project.trigger) == 1
        assert row.negative == project.negative
        assert (row.width, row.height) == (
            project.canvas.width,
            project.canvas.height,
        )
        assert row.model is not None
        assert row.model.repo == "OpenMOSS-Team/MOSS-Image-Base"
        assert row.lora is not None
        assert row.lora.name == "sorachar-v1"
        assert row.lora.strength == 1.0
        assert row.lora.fingerprint_status == "unverified"
        assert row.inference is not None
        assert row.inference.steps == 50
        assert row.inference.sampler == "euler"
        assert row.generation_known is True
        assert row.image is None


def test_character_left_right_phrases_are_preserved():
    rows = build_plan(_project()).by_variant()
    wave = rows["wave__neutral"].prompt
    assert "waving with her right hand" in wave
    assert "brass star pin on her left collar" in wave
    assert "her right collar" not in wave


def test_import_mode_plan_has_null_generation_but_keeps_prompts():
    project = _project()
    data = project.model_dump(mode="json")
    data["generation"] = {"mode": "import"}
    imported = ProjectConfig.model_validate(data)
    plan = build_plan(imported)
    assert len(plan.rows) == 6
    for row in plan.rows:
        assert row.model is None
        assert row.lora is None
        assert row.inference is None
        assert row.generation_known is False
        assert count_trigger(row.prompt, imported.trigger) == 1


def test_plan_cli_writes_six_lines_and_prints_json(tmp_path, capsys):
    out = tmp_path / "plan.jsonl"
    code = plan_main(
        [
            "--project",
            str(EXAMPLE.parent),
            "--run-id",
            "demo-test",
            "--out",
            str(out),
            "--partset",
            str(PARTSET),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    rows = [json.loads(line) for line in lines]
    assert {row["variant_id"] for row in rows} == VARIANTS
    assert captured.out.splitlines() == lines


def test_plan_cli_prints_table_and_run_path(tmp_path, capsys):
    out = tmp_path / "plan.jsonl"
    code = plan_main(
        [
            "--project",
            str(EXAMPLE.parent),
            "--run-id",
            "demo-table",
            "--out",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "idle__neutral" in captured.out
    assert "行数: 6" in captured.out
    assert str(out) in captured.out
    assert "unverified" in captured.out


def test_plan_cli_defaults_to_runs_directory(tmp_path):
    config = tmp_path / "project.yaml"
    config.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    code = plan_main(["--project", str(tmp_path), "--run-id", "demo"])
    assert code == 0
    plan_path = tmp_path / "runs" / "demo" / "plan.jsonl"
    assert plan_path.is_file()
    assert len(plan_path.read_text(encoding="utf-8").splitlines()) == 6
    assert (tmp_path / "runs" / "demo" / "state.json").is_file()


def test_plan_cli_rejects_bad_run_id(tmp_path):
    code = plan_main(
        [
            "--project",
            str(EXAMPLE.parent),
            "--run-id",
            "Bad ID",
            "--out",
            str(tmp_path / "bad.jsonl"),
        ]
    )
    assert code == 1
    assert not (tmp_path / "bad.jsonl").exists()


def test_cli_dispatcher_runs_plan(tmp_path):
    out = tmp_path / "cli-plan.jsonl"
    code = cli_main(
        [
            "plan",
            "--project",
            str(EXAMPLE.parent),
            "--run-id",
            "cli-test",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 6
    assert cli_main([]) == 2
    assert cli_main(["unknown"]) == 2
