"""Task 1 settings: project contract, round-trip and rejection tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tachiemaker.schema import (
    ProjectConfig,
    dump_project,
    load_partset,
    load_project,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "original" / "project.yaml"
PARTSET = ROOT / "examples" / "compat" / "partset.json"


def _project():
    return load_project(EXAMPLE)


def _data():
    return _project().model_dump(mode="json")


def _revalidate(data):
    return ProjectConfig.model_validate(data)


def test_example_has_two_poses_three_expressions_and_unique_ids():
    project = _project()
    assert [pose.id for pose in project.poses] == ["idle", "wave"]
    assert [expression.id for expression in project.expressions] == [
        "neutral",
        "smile",
        "surprise",
    ]
    assert len({pose.id for pose in project.poses}) == 2
    assert len({expression.id for expression in project.expressions}) == 3
    variants = [
        f"{pose.id}__{expression.id}"
        for pose in project.poses
        for expression in project.expressions
    ]
    assert len(variants) == 6
    assert len(set(variants)) == 6
    assert project.generation.mode == "local"
    assert project.generation.lora is not None
    assert project.generation.lora.name == "sorachar-v1"
    assert (project.canvas.width, project.canvas.height) == (832, 1216)


def test_example_round_trips_json_and_yaml(tmp_path):
    project = _project()
    json_path = tmp_path / "project.json"
    json_path.write_text(dump_project(project, "json"), encoding="utf-8")
    assert load_project(json_path) == project
    yaml_path = tmp_path / "project.yaml"
    yaml_path.write_text(dump_project(project, "yaml"), encoding="utf-8")
    assert load_project(yaml_path) == project


def test_duplicate_yaml_keys_are_refused(tmp_path):
    path = tmp_path / "dup.yaml"
    path.write_text("trigger: first\ntrigger: second\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複"):
        load_project(path)


def test_duplicate_pose_and_expression_ids_are_refused():
    data = _data()
    data["poses"].append(dict(data["poses"][0]))
    with pytest.raises(ValidationError, match="ポーズ ID"):
        _revalidate(data)

    data = _data()
    data["expressions"].append(dict(data["expressions"][0]))
    with pytest.raises(ValidationError, match="表情 ID"):
        _revalidate(data)

    data = _data()
    data["expressions"][1]["label"] = data["expressions"][0]["label"]
    with pytest.raises(ValidationError, match="表示名"):
        _revalidate(data)


def test_reserved_and_invalid_ids_are_refused():
    for pose_id in ("con", "Up", "with space", ""):
        data = _data()
        data["poses"][0]["id"] = pose_id
        with pytest.raises(ValidationError):
            _revalidate(data)

    data = _data()
    data["expressions"][0]["id"] = "nul"
    with pytest.raises(ValidationError):
        _revalidate(data)

    data = _data()
    data["character_id"] = "PRN"
    with pytest.raises(ValidationError):
        _revalidate(data)


def test_pose_ids_are_independent_of_part_ids():
    data = _data()
    data["poses"][0]["id"] = "up"  # also a right_arm option ID
    project = _revalidate(data)
    assert project.poses[0].id == "up"
    assert project.default_parts["right_arm"] == "down"


def test_generation_size_must_be_positive_multiple_of_16():
    for width, height in ((833, 1216), (832, 0), (832, 1217), (-16, 1216)):
        data = _data()
        data["canvas"] = {"width": width, "height": height}
        with pytest.raises(ValidationError):
            _revalidate(data)

    data = _data()
    data["canvas"] = {"width": 848, "height": 1216}  # 53 * 16
    assert _revalidate(data).canvas.width == 848


def test_fixed_fields_cannot_be_overridden():
    data = _data()
    data["poses"][0]["identity"] = "a different character"
    with pytest.raises(ValidationError):
        _revalidate(data)

    data = _data()
    data["poses"][0]["prompt"] = "standing, sorachar, arms relaxed"
    with pytest.raises(ValidationError, match="識別語"):
        _revalidate(data)

    data = _data()
    data["poses"][0]["prompt"] = f"standing, {data['framing']}"
    with pytest.raises(ValidationError, match="固定項目"):
        _revalidate(data)

    data = _data()
    data["expressions"][0]["prompt"] = f"smile, {data['outfit']}"
    with pytest.raises(ValidationError, match="固定項目"):
        _revalidate(data)

    data = _data()
    data["poses"] = {
        "idle": {
            "id": "idle",
            "prompt": "standing upright",
            "seed": 4137,
            "base_expression": "neutral",
        }
    }
    with pytest.raises(ValidationError, match="id を重ねて"):
        _revalidate(data)


def test_identity_cannot_contain_the_trigger():
    data = _data()
    data["identity"] = f"{data['trigger']} with a short bob"
    with pytest.raises(ValidationError, match="固定項目 identity"):
        _revalidate(data)


def test_local_generation_requires_one_lora_base_and_inference():
    for key in ("base", "lora", "inference"):
        data = _data()
        del data["generation"][key]
        with pytest.raises(ValidationError):
            _revalidate(data)

    data = _data()
    data["generation"]["lora"] = [
        data["generation"]["lora"],
        data["generation"]["lora"],
    ]
    with pytest.raises(ValidationError):
        _revalidate(data)


def test_import_mode_allows_unknown_generation_fields():
    data = _data()
    data["generation"] = {"mode": "import"}
    project = _revalidate(data)
    assert project.generation.mode == "import"
    assert project.generation.base is None
    assert project.generation.lora is None
    assert project.generation.inference is None
    assert project.generation.generation_known is False


def test_base_expression_must_exist():
    data = _data()
    data["poses"][0]["base_expression"] = "angry"
    with pytest.raises(ValidationError, match="基準表情"):
        _revalidate(data)


def test_anchor_must_be_inside_canvas():
    data = _data()
    data["anchor"] = {"x": 833, "y": 1152}
    with pytest.raises(ValidationError, match="キャンバス"):
        _revalidate(data)

    data = _data()
    data["anchor"] = {"x": 416, "y": 1217}
    with pytest.raises(ValidationError, match="キャンバス"):
        _revalidate(data)


def test_default_parts_are_checked_against_the_existing_partset():
    project = _project()
    project.check_default_parts(load_partset(PARTSET))

    data = _data()
    data["default_parts"]["body"] = "missing"
    broken = _revalidate(data)
    with pytest.raises(ValueError, match="素材セット"):
        broken.check_default_parts(load_partset(PARTSET))

    data = _data()
    del data["default_parts"]["body"]
    with pytest.raises(ValidationError):
        _revalidate(data)
