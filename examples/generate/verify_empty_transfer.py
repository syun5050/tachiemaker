"""Verify the transfer ZIP from an empty folder without the source checkout.

CPU mock: Tachiemaker comes from the bundled wheel in a clean target; the
external moss_runner.py runs under a separate trainer Python with a fake
upstream package. The real adapter checks imported commit, Base pin and DiT hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "dist" / "tachiemaker-task6-main.zip"
FAKE = ROOT / "tests" / "fake_upstream"
COMMIT = "78416a26f947ea075feb1c4d48db5f069d515c02"
FIXTURE_BASE = "0123456789abcdef0123456789abcdef01234567"


def run(cmd, cwd, env, timeout=120):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("command failed:\n" + " ".join(map(str, cmd)) + "\n" + proc.stdout + proc.stderr)
    return proc


def main() -> int:
    print("start", flush=True)
    work = Path(tempfile.mkdtemp(prefix="tachie-transfer-"))
    extract = work / "empty"
    extract.mkdir()
    with zipfile.ZipFile(ZIP) as archive:
        archive.extractall(extract)
    root = extract / "tachiemaker-task6-main"
    wheel = next((root / "wheel").glob("*.whl"))

    print("extracted", root, flush=True)
    target = work / "tach-site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(target)
    current_site = sysconfig.get_paths()["purelib"]
    print("wheel unpacked", target, flush=True)
    trainer_py = Path(sys._base_executable)
    print("trainer python", trainer_py, flush=True)

    fake_dit = work / "model" / "moss_image_base_int8_convrot.safetensors"
    fake_dit.parent.mkdir()
    fake_dit.write_bytes(b"fake dit for empty transfer test")
    dit_sha = hashlib.sha256(fake_dit.read_bytes()).hexdigest()
    calls = work / "calls.jsonl"

    base_pin = json.loads((root / "base-pin.json").read_text(encoding="utf-8"))
    base_pin["official_revision"] = FIXTURE_BASE
    base_pin["dit_file"] = fake_dit.name
    base_pin["dit_sha256"] = dit_sha
    (root / "base-pin.json").write_text(json.dumps(base_pin, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fake = work / "fake_trainer"
    shutil.copytree(FAKE, fake)
    run(["git", "-C", str(fake), "init"], root, os.environ)
    run(["git", "-C", str(fake), "config", "user.email", "cpu@example.invalid"], root, os.environ)
    run(["git", "-C", str(fake), "config", "user.name", "CPU fixture"], root, os.environ)
    run(["git", "-C", str(fake), "add", "-A"], root, os.environ)
    run(["git", "-C", str(fake), "commit", "-m", "fake pinned trainer"], root, os.environ)
    fake_head = run(["git", "-C", str(fake), "rev-parse", "HEAD"], root, os.environ).stdout.strip()
    print("fake trainer head", fake_head, flush=True)

    runner = json.loads((root / "runner-main.json").read_text(encoding="utf-8"))
    runner["python"] = str(trainer_py)
    runner["base_revision"] = FIXTURE_BASE
    runner["commit"] = fake_head
    cmd = runner["command"]
    cmd[cmd.index("--runner-commit") + 1] = fake_head
    cmd[cmd.index("--model-dir") + 1] = str(fake_dit.parent)
    (root / "runner-main.json").write_text(json.dumps(runner, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cpu_lora = root / "cpu-fixture" / "loras"
    real_lora = root / "real" / "loras"
    shutil.copy2(cpu_lora / "char.safetensors", real_lora / "char.safetensors")
    sidecar = json.loads((cpu_lora / "char.safetensors.json").read_text(encoding="utf-8"))
    lora_sha = hashlib.sha256((real_lora / "char.safetensors").read_bytes()).hexdigest()
    sidecar["sha256"] = lora_sha
    sidecar["base_revision"] = FIXTURE_BASE
    (real_lora / "char.safetensors.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    project = (root / "real" / "project.yaml.template").read_text(encoding="utf-8")
    project = project.replace("85975793d8b3d432f1b6e27f352abaa4c2a4c0d3", FIXTURE_BASE)
    project = project.replace("<REAL_LORA_SHA256>", lora_sha)
    (root / "real" / "project.yaml").write_text(project, encoding="utf-8")

    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(target), current_site, str(fake)]),
        "FAKE_DIT": str(fake_dit),
        "FAKE_CALLS": str(calls),
        "PYTHONIOENCODING": "utf-8",
    }
    print("prepared", flush=True)
    tach_py = sys.executable
    probe = run([tach_py, "-c", "import tachiemaker, sys; print(tachiemaker.__file__)"], root, env)
    tach_file = probe.stdout.strip()
    assert str(target) in tach_file, tach_file
    assert str(ROOT / "src") not in tach_file, tach_file

    print("installed", tach_file, flush=True)
    run([tach_py, "-m", "tachiemaker.cli", "plan",
         "--project", "real/project.yaml", "--run-id", "main"], root, env)
    plan = root / "real" / "runs" / "main" / "plan.jsonl"
    assert len(plan.read_text(encoding="utf-8").splitlines()) == 4
    print("plan ok", flush=True)

    run([tach_py, "-m", "tachiemaker.cli", "generate",
         "--project", "real/project.yaml", "--run-id", "main",
         "--variant-id", "idle__neutral", "--runner", "runner-main.json",
         "--strength", "1.0"], root, env)
    print("generate command finished", flush=True)
    attempt = root / "real" / "runs" / "main" / "generate" / "idle__neutral" / "attempt-001"
    record = json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))
    assert record["status"] == "success"
    assert record["trainer_commit"] == fake_head
    assert record["trainer_commit_method"] == "git-head-from-import-file"
    assert record["trainer_checkout_root"] == str(fake)
    assert record["applied_layer_count"] == 2
    assert record["official_base_revision"] == FIXTURE_BASE
    assert record["repack_revision"] == "2929efe3cdd506c0a430bcfca70a9a8d805cc095"
    assert record["image"] == "image.png" and (attempt / "image.png").is_file()
    settings = json.loads((attempt / "settings.json").read_text(encoding="utf-8"))
    assert settings["result"]["trainer_commit"] == fake_head
    assert settings["result"]["dit_sha256"] == dit_sha
    assert settings["result"]["settings"]["trainer_python"] == str(trainer_py)
    print(json.dumps({
        "extracted": str(root),
        "tachiemaker_installed": tach_file,
        "source_used": False,
        "trainer_python": str(trainer_py),
        "plan_rows": 4,
        "attempt": str(attempt),
        "image": str(attempt / "image.png"),
        "trainer_commit": record["trainer_commit"],
        "trainer_commit_method": record["trainer_commit_method"],
        "trainer_checkout_root": record["trainer_checkout_root"],
        "applied_layers": record["applied_layers"],
        "official_base_revision": record["official_base_revision"],
        "repack_revision": record["repack_revision"],
        "dit_sha256": record["dit_sha256"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
