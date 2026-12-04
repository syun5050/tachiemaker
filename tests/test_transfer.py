"""Task 6 handoff ZIP: pinned runner, real templates, separated CPU fixture."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "dist" / "tachiemaker-task6-main.zip"
COMMIT = "78416a26f947ea075feb1c4d48db5f069d515c02"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



@_needs(ZIP)
def test_main_transfer_zip_is_pinned_and_separates_fixtures():
    assert ZIP.is_file()
    with zipfile.ZipFile(ZIP) as archive:
        names = set(archive.namelist())
        prefix = "tachiemaker-task6-main/"
        runner = json.loads(archive.read(prefix + "runner-main.json"))
        assert runner["commit"] == COMMIT
        assert runner["python"] == "<TRAINER_PYTHON>"
        assert runner["base_revision"] == "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
        assert runner["cwd"] == ".."
        assert "--base-pin" in runner["command"]
        assert "{trainer_python}" in runner["command"][0]
        assert "78416a26f947ea075feb1c4d48db5f069d515c02" in archive.read(
            prefix + "moss_runner.py"
        ).decode("utf-8")
        assert prefix + "base-pin.json" in names
        assert prefix + "layer_match.py" in names
        assert prefix + "wheel/tachiemaker-0.0.1-py3-none-any.whl" in names
        pin = json.loads(archive.read(prefix + "base-pin.json"))
        assert pin["official_revision"] == "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
        assert pin["repack_revision"] == "2929efe3cdd506c0a430bcfca70a9a8d805cc095"
        assert pin["dit_sha256"] == "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f"
        assert prefix + "real/project.yaml.template" in names
        assert prefix + "real/loras/char.safetensors.json.template" in names
        assert prefix + "real/loras/char.safetensors" not in names
        assert prefix + "cpu-fixture/loras/char.safetensors" in names
        assert prefix + "cpu-fixture/fake_runner.py" in names
        assert prefix + "cpu-fixture/runner.json" in names
        assert prefix + "cpu-fixture/runs/smoke/plan.jsonl" in names
        assert prefix + "README.md" in names
        readme = archive.read(prefix + "README.md").decode("utf-8")
        assert "CPU fixture" in readme
        assert COMMIT in readme
        manifest = archive.read(prefix + "MANIFEST.sha256").decode("utf-8")
        for line in manifest.splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest


@_needs(ZIP)
def test_empty_transfer_runs_installed_cli_and_real_adapter():
    import subprocess
    import sys
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "generate" / "verify_empty_transfer.py")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**__import__("os").environ, "PYTHONPATH": "src", "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '"source_used": false' in proc.stdout
    assert '"trainer_commit_method": "git-head-from-import-file"' in proc.stdout
