"""Run the real main-PC adapter against a fake pinned Git checkout."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "examples" / "generate"
RUNNER = GEN / "moss_runner.py"
INPUT = GEN / "runs" / "smoke" / "generate" / "idle__neutral" / "attempt-001" / "input.json"
FAKE = ROOT / "tests" / "fake_upstream"
OFFICIAL = "0123456789abcdef0123456789abcdef01234567"
REPACK = "2929efe3cdd506c0a430bcfca70a9a8d805cc095"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



def _git(args, cwd):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=True,
    ).stdout.strip()


def _fake_git(tmp: Path):
    fake = tmp / "fake_trainer"
    shutil.copytree(FAKE, fake)
    _git(["init"], fake)
    _git(["config", "user.email", "cpu@example.invalid"], fake)
    _git(["config", "user.name", "CPU fixture"], fake)
    _git(["add", "-A"], fake)
    _git(["commit", "-m", "fake pinned trainer"], fake)
    head = _git(["rev-parse", "HEAD"], fake)
    return fake, head


def _run(tmp: Path, strength: float, partial: bool = False, wrong_dit=False,
         wrong_official=False, expected=None, second_commit=False, mutate=False,
         no_git=False):
    tmp.mkdir(parents=True, exist_ok=True)
    calls = tmp / "calls.jsonl"
    model = tmp / "model"
    model.mkdir(exist_ok=True)
    dit = model / "moss_image_base_int8_convrot.safetensors"
    dit.write_bytes(b"fake dit weights")
    dit_sha = hashlib.sha256(dit.read_bytes()).hexdigest()
    if no_git:
        base = Path(tempfile.mkdtemp(prefix="fake-no-git-"))
        fake = base / "fake_trainer"
        shutil.copytree(FAKE, fake)
        head = "f" * 40
    else:
        fake, head = _fake_git(tmp)
    if second_commit:
        with (fake / "kohakumoss" / "inference" / "__init__.py").open("a", encoding="utf-8") as stream:
            stream.write("\n# second commit\n")
        _git(["add", "-A"], fake)
        _git(["commit", "-m", "second"], fake)
        expected = expected or head
        actual_head = _git(["rev-parse", "HEAD"], fake)
        assert actual_head != head
        head = actual_head
    if mutate:
        with (fake / "kohakumoss" / "inference" / "__init__.py").open("a", encoding="utf-8") as stream:
            stream.write("\n# uncommitted\n")
    expected = expected or head
    base_pin = tmp / "base-pin.json"
    base_pin.write_text(json.dumps({
        "official_repo": "OpenMOSS-Team/MOSS-Image-Base",
        "official_revision": ("f" * 40) if wrong_official else OFFICIAL,
        "repack_repo": "Comfy-Org/MOSS-Image",
        "repack_revision": REPACK,
        "dit_file": dit.name,
        "dit_sha256": ("f" * 64) if wrong_dit else dit_sha,
    }, indent=2) + "\n", encoding="utf-8")
    payload = json.loads(INPUT.read_text(encoding="utf-8"))
    payload["adapters"][0]["strength"] = strength
    input_path = tmp / f"input-{strength}.json"
    input_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out = tmp / f"out-{strength}"
    env = {
        **os.environ,
        "PYTHONPATH": str(fake) + os.pathsep + str(GEN),
        "FAKE_CALLS": str(calls),
        "FAKE_DIT": str(dit),
        "PYTHONIOENCODING": "utf-8",
    }
    if partial:
        env["FAKE_PARTIAL"] = "1"
    cmd = [sys.executable, str(RUNNER), "--input", str(input_path),
           "--output-dir", str(out), "--log", str(out / "log.txt"),
           "--runner-commit", expected, "--model-dir", str(model),
           "--base-pin", str(base_pin)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    calls_data = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    return result, calls_data, head, fake


@_needs(INPUT)
def test_real_adapter_uses_pinned_api_for_zero_and_active_strength(tmp_path):
    zero, zero_calls, head, fake = _run(tmp_path / "zero", 0.0)
    assert zero["adapters"][0]["loaded"] is False
    assert zero["adapters"][0]["requested_mode"] == "none"
    assert zero["adapters"][0]["effective_mode"] == "not_loaded"
    assert zero["adapters"][0]["applied_layers"] == []
    assert zero["trainer_commit"] == head
    assert zero["trainer_commit_method"] == "git-head-from-import-file"
    assert zero["trainer_import_file"] == str(fake / "kohakumoss" / "__init__.py")
    assert zero["trainer_checkout_root"] == str(fake)
    assert zero["trainer_worktree_clean"] is True
    from_zero = next(c for c in zero_calls if c["call"] == "from_pretrained")
    assert from_zero["kwargs"]["adapters"] == []
    assert set(from_zero["kwargs"]) == {
        "variant", "dtype", "device", "adapters", "adapter_mode",
        "text_plan", "vae_plan", "memory",
    }
    assert zero["settings"]["trainer_commit_source"]["head"] == head

    active, active_calls, head, fake = _run(tmp_path / "active", 1.0)
    adapter = active["adapters"][0]
    assert adapter["loaded"] is True
    assert adapter["requested_mode"] == "merge"
    assert adapter["effective_mode"] == "merge+bypass"
    assert adapter["bypassed_layers"] == 2
    assert adapter["applied_layers"] == ["blocks.0", "blocks.1"]
    assert adapter["missing_layers"] == []
    assert active["trainer_commit"] == head
    from_active = next(c for c in active_calls if c["call"] == "from_pretrained")
    assert len(from_active["kwargs"]["adapters"]) == 1
    assert from_active["kwargs"]["adapter_mode"] == "merge"
    generate = next(c for c in active_calls if c["call"] == "generate")
    assert set(generate["kwargs"]) == {
        "prompts", "negative_prompts", "sizes", "seeds", "steps",
        "cfg", "shift", "batch", "cfg_mode", "progress",
    }
    assert generate["kwargs"]["sizes"] == [[1216, 832]]


@_needs(INPUT)
def test_real_adapter_reports_partial_planned_layers(tmp_path):
    active, _, _, _ = _run(tmp_path / "partial", 1.0, partial=True)
    adapter = active["adapters"][0]
    assert adapter["applied_layers"] == ["blocks.0"]
    assert adapter["missing_layers"] == ["blocks.1"]


@_needs(INPUT)
def test_wrong_commit_modified_code_and_no_origin_are_stopped(tmp_path):
    with pytest.raises(AssertionError):
        _run(tmp_path / "other", 0.0, expected="f" * 40)
    with pytest.raises(AssertionError):
        _run(tmp_path / "second", 0.0, second_commit=True)
    with pytest.raises(AssertionError):
        _run(tmp_path / "modified", 0.0, mutate=True)
    with pytest.raises(AssertionError):
        _run(tmp_path / "no-git", 0.0, no_git=True)


@_needs(INPUT)
def test_base_and_dit_mismatches_are_stopped(tmp_path):
    with pytest.raises(AssertionError):
        _run(tmp_path / "dit", 0.0, wrong_dit=True)
    with pytest.raises(AssertionError):
        _run(tmp_path / "official", 0.0, wrong_official=True)


def test_layer_targets_use_module_boundaries():
    sys.path.insert(0, str(GEN))
    from layer_match import target_matches
    assert target_matches("blocks.1", "blocks.1.attn") is True
    assert target_matches("blocks.1", "blocks.1") is True
    assert target_matches("blocks.1", "blocks.10.attn") is False
    assert target_matches("blocks.1", "blocks.10") is False
