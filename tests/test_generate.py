"""Task 6: pinned runner conversion, validation, and failure-isolated resume."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from tachiemaker.generate import GenerateError, run_generate
from tachiemaker.jobs import sha256_file

GEN = Path(__file__).resolve().parents[1] / "examples" / "generate"
BASE = "0123456789abcdef0123456789abcdef01234567"
RUNNER = "89abcdef0123456789abcdef0123456789abcdef"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "generate"
    shutil.copytree(GEN, target)
    shutil.rmtree(target / "runs" / "smoke" / "generate", ignore_errors=True)
    for name in ("generate.state.json", "generate.json"):
        (target / "runs" / "smoke" / name).unlink(missing_ok=True)
    return target


def _run(root: Path, variant: str, runner: Path | None = None, strength=None):
    return run_generate(
        root / "project.yaml", "smoke", variant, runner or root / "runner.json",
        strength=strength,
    )


def _flaky_runner(root: Path, marker: Path) -> Path:
    data = json.loads((root / "runner.json").read_text(encoding="utf-8"))
    data["command"] = data["command"] + [
        "--fail-variant", "idle__smile", "--fail-marker", str(marker),
    ]
    path = root / "runner-flaky.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_success_converts_plan_and_collects_attempt_outputs(tmp_path):
    root = _copy(tmp_path)
    result = _run(root, "idle__neutral")
    assert result.reused is False
    assert result.image.is_file()
    from PIL import Image
    with Image.open(result.image) as img:
        assert img.size == (832, 1216)
    attempt_dir = result.attempt_dir
    for name in ("input.json", "result.json", "settings.json", "attempt.json", "log.txt", "image.png"):
        assert (attempt_dir / name).is_file()
    input_data = json.loads((attempt_dir / "input.json").read_text(encoding="utf-8"))
    assert input_data["schema"] == "kohakumoss/sample-v1"
    assert input_data["variant_id"] == "idle__neutral"
    assert input_data["size"] == [1216, 832]
    assert len(input_data["adapters"]) == 1
    adapter = input_data["adapters"][0]
    assert adapter["sha256"] == "9d9b0743cf09ddd41e503f51656316238eb4878c398d92ceb70e49786487bc27"
    assert adapter["target_layers"] == ["blocks.0", "blocks.1"]
    attempt = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["status"] == "success"
    assert attempt["runner_commit"] == RUNNER
    assert attempt["base_revision"] == BASE
    assert attempt["strength"] == 1.0
    assert attempt["effective_mode"] == "merge"
    assert attempt["applied_layer_count"] == 2
    assert attempt["lora_source"]["trainer_commit"] == "fedcba9876543210fedcba9876543210fedcba98"
    settings = json.loads((attempt_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["actual_lora_sha256"] == adapter["sha256"]
    assert settings["runner_commit"] == RUNNER
    assert (root / "runs" / "smoke" / "generate.json").is_file()

    again = _run(root, "idle__neutral")
    assert again.reused is True
    assert again.attempt_dir == result.attempt_dir
    assert again.image_sha256 == result.image_sha256


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_failed_candidate_gets_second_attempt_and_other_outputs_survive(tmp_path):
    root = _copy(tmp_path)
    marker = tmp_path / "failed.once"
    runner = _flaky_runner(root, marker)
    a = _run(root, "idle__neutral", runner)
    a_hash = a.image_sha256
    a_dir = a.attempt_dir
    with pytest.raises(GenerateError, match="idle__smile"):
        _run(root, "idle__smile", runner)
    assert (root / "runs" / "smoke" / "generate" / "idle__smile" / "attempt-001" / "attempt.json").is_file()
    state = json.loads((root / "runs" / "smoke" / "generate.state.json").read_text(encoding="utf-8"))
    assert state["stages"]["candidate:idle__smile"]["status"] == "failed"
    # Successful A is still reusable; its files do not move.
    again = _run(root, "idle__neutral", runner)
    assert again.reused is True
    assert again.attempt_dir == a_dir
    assert again.image_sha256 == a_hash
    # Retry B: a new attempt and success, A is untouched.
    b = _run(root, "idle__smile", runner)
    assert b.attempt_dir.name == "attempt-002"
    assert b.reused is False
    assert (root / "runs" / "smoke" / "generate" / "idle__smile" / "attempt-001").exists()
    assert sha256_file(a.image) == a_hash


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_version_shape_key_and_zero_layer_failures(tmp_path):
    # Base revision mismatch.
    root = _copy(tmp_path / "base")
    root = tmp_path / "base" / "generate"
    path = root / "loras" / "char.safetensors.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["base_revision"] = "f" * 40
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="Base revision"):
        _run(root, "idle__neutral")

    # Tensor shape mismatch.
    root = _copy(tmp_path / "shape")
    path = root / "loras" / "char.safetensors.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tensor_shapes"]["blocks.0.lora_down.weight"] = [8, 32]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="形状"):
        _run(root, "idle__neutral")

    # Tensor key mismatch.
    root = _copy(tmp_path / "key")
    path = root / "loras" / "char.safetensors.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tensor_keys"] = data["tensor_keys"][:-1]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="キー"):
        _run(root, "idle__neutral")

    # Zero target layers.
    root = _copy(tmp_path / "zero")
    path = root / "loras" / "char.safetensors.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["target_layers"] = []
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="対象層"):
        _run(root, "idle__neutral")


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_runner_commit_and_multiple_adapter_failures(tmp_path):
    # Result reports a different runner commit.
    root = _copy(tmp_path / "runner")
    path = root / "runner.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    command = data["command"]
    command[command.index("--runner-commit") + 1] = "f" * 40
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="runner commit"):
        _run(root, "idle__neutral")

    # Runner result reports two adapters.
    root = _copy(tmp_path / "two")
    path = root / "runner.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["command"] = data["command"] + ["--two-adapters"]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="1 本"):
        _run(root, "idle__neutral")


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_strength_zero_is_recorded_as_bypass_control(tmp_path):
    root = _copy(tmp_path)
    result = _run(root, "idle__neutral", strength=0.0)
    attempt = json.loads((result.attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["strength"] == 0.0
    assert attempt["effective_mode"] == "not_loaded"
    assert attempt["applied_layer_count"] == 0
    assert result.image.is_file()


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_quantized_mode_is_distinct_from_not_loaded(tmp_path):
    root = _copy(tmp_path)
    path = root / "runner.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["command"] = data["command"] + ["--quantized"]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = _run(root, "idle__neutral")
    attempt = json.loads((result.attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["strength"] == 1.0
    assert attempt["effective_mode"] == "merge+bypass"
    assert attempt["applied_layer_count"] == 2
    assert attempt["bypassed_layers"] == 2


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_partial_planned_layers_hold_acceptance(tmp_path):
    root = _copy(tmp_path)
    path = root / "runner.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["command"] = data["command"] + ["--missing-layer"]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="一部が未適用"):
        _run(root, "idle__neutral")
    attempt_dir = root / "runs" / "smoke" / "generate" / "idle__neutral" / "attempt-001"
    attempt = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["status"] == "failed"
    assert "一部が未適用" in attempt["error"]


@_needs(GEN / "runs" / "smoke" / "plan.jsonl")
def test_trainer_python_placeholder_is_used(tmp_path):
    root = _copy(tmp_path)
    spec = json.loads((root / "runner.json").read_text(encoding="utf-8"))
    spec["python"] = sys.executable
    spec["command"] = [part.replace("{python}", "{trainer_python}") for part in spec["command"]]
    path = root / "runner-trainer.json"
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = _run(root, "idle__neutral", path)
    assert result.image.is_file()
    attempt = json.loads((result.attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["status"] == "success"
