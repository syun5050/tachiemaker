"""Build the main-PC transfer ZIP for task 6.

The ZIP keeps the real-GPU scaffold (runner-main.json, moss_runner.py, real/
templates) separate from the CPU fixture (cpu-fixture/ with fake_runner.py and
the sample LoRA).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import base64
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "examples" / "generate"
OUT = ROOT / "dist" / "tachiemaker-task6-main"
ZIP = ROOT / "dist" / "tachiemaker-task6-main.zip"
COMMIT = "78416a26f947ea075feb1c4d48db5f069d515c02"
BASE_REV = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
FIXTURE_BASE = "0123456789abcdef0123456789abcdef01234567"
LORA_SHA = "9d9b0743cf09ddd41e503f51656316238eb4878c398d92ceb70e49786487bc27"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_wheel(out: Path) -> Path:
    """Build a standards-compliant pure wheel without setuptools in this environment."""
    name = "tachiemaker-0.0.1-py3-none-any.whl"
    dist = "tachiemaker-0.0.1.dist-info"
    source = ROOT / "src" / "tachiemaker"
    files: dict[str, bytes] = {}
    for path in sorted(source.rglob("*.py")):
        files[path.relative_to(ROOT / "src").as_posix()] = path.read_bytes()
    metadata = """Metadata-Version: 2.1
Name: tachiemaker
Version: 0.0.1
Summary: Character standing-picture harness: parts, PSD export for YMM4
Requires-Python: >=3.11
Requires-Dist: pydantic>=2.7,<3
Requires-Dist: pillow>=10
Requires-Dist: numpy>=1.26
Requires-Dist: onnxruntime>=1.17,<2
Requires-Dist: psd-tools==1.27.0
Requires-Dist: pyyaml>=6
"""
    files[f"{dist}/METADATA"] = metadata.encode("utf-8")
    files[f"{dist}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: tachiemaker-transfer\n"
        "Root-Is-Purelib: true\nTag: py3-none-any\n"
    ).encode("utf-8")
    files[f"{dist}/entry_points.txt"] = (
        "[console_scripts]\ntachiemaker = tachiemaker.cli:main\n"
    ).encode("utf-8")
    records = []
    for path, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        records.append(f"{path},sha256={digest},{len(data)}")
    records.append(f"{dist}/RECORD,,")
    files[f"{dist}/RECORD"] = ("\n".join(records) + "\n").encode("utf-8")
    target = out / name
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in sorted(files.items()):
            archive.writestr(path, data)
    return target


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "real" / "loras").mkdir(parents=True)
    (OUT / "wheel").mkdir(parents=True)
    (OUT / "cpu-fixture" / "loras").mkdir(parents=True)
    (OUT / "cpu-fixture" / "runs" / "smoke").mkdir(parents=True)

    shutil.copy2(GEN / "moss_runner.py", OUT / "moss_runner.py")
    shutil.copy2(GEN / "layer_match.py", OUT / "layer_match.py")
    shutil.copy2(GEN / "runner-main.json", OUT / "runner-main.json")
    shutil.copy2(GEN / "base-pin.json", OUT / "base-pin.json")

    wheel_dir = OUT / "wheel"
    _build_wheel(wheel_dir)

    project = (GEN / "project.yaml").read_text(encoding="utf-8")
    real_project = project.replace(FIXTURE_BASE, BASE_REV).replace(
        LORA_SHA, "<REAL_LORA_SHA256>"
    )
    (OUT / "real" / "project.yaml.template").write_text(real_project, encoding="utf-8")

    manifest = json.loads((GEN / "loras" / "char.safetensors.json").read_text(encoding="utf-8"))
    manifest["base_revision"] = BASE_REV
    manifest["sha256"] = "<REAL_LORA_SHA256>"
    manifest["source"] = {
        "dataset_fingerprint": "<DATASET_FINGERPRINT>",
        "trainer_repo": "KohakuBlueleaf/KohakuMossTrainer",
        "trainer_commit": "<TRAINER_TRAINING_COMMIT>",
    }
    manifest["target_layers"] = ["<TARGET_LAYER_1>", "<TARGET_LAYER_2>"]
    manifest["tensor_keys"] = ["<REAL_TENSOR_KEY_1>"]
    manifest["tensor_shapes"] = {"<REAL_TENSOR_KEY_1>": [0, 0]}
    (OUT / "real" / "loras" / "char.safetensors.json.template").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "real" / "loras" / "README.md").write_text(
        """# Real character LoRA

Place the real exported character LoRA here as:

    char.safetensors

Then copy char.safetensors.json.template to char.safetensors.json and fill:

- base_revision: the pinned real MOSS-Image-Base commit (40 hex)
- sha256: sha256 of char.safetensors
- source.dataset_fingerprint, source.trainer_commit: real training provenance
- target_layers: the DiT layers the real adapter targets
- tensor_keys / tensor_shapes: the actual exported safetensors keys/shapes

The small LoRA under cpu-fixture/ is a CPU fake fixture and must not be used for
the real GPU acceptance.

Compute the hash with:

    python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('char.safetensors').read_bytes()).hexdigest())"
""",
        encoding="utf-8",
    )

    shutil.copy2(GEN / "project.yaml", OUT / "cpu-fixture" / "project.yaml")
    shutil.copy2(GEN / "loras" / "char.safetensors", OUT / "cpu-fixture" / "loras" / "char.safetensors")
    shutil.copy2(GEN / "loras" / "char.safetensors.json", OUT / "cpu-fixture" / "loras" / "char.safetensors.json")
    shutil.copy2(GEN / "fake_runner.py", OUT / "cpu-fixture" / "fake_runner.py")
    shutil.copy2(GEN / "runner.json", OUT / "cpu-fixture" / "runner.json")
    shutil.copy2(GEN / "runs" / "smoke" / "plan.jsonl", OUT / "cpu-fixture" / "runs" / "smoke" / "plan.jsonl")

    (OUT / "cpu-fixture" / "README.md").write_text(
        """# CPU fixture (not real GPU acceptance)

This folder uses a tiny 4-tensor fake safetensors file and fake_runner.py.
It is only for verifying the runner contract, attempt separation and resume on
a machine without a GPU.

For the real acceptance use the real/ templates, the real exported character
LoRA, and the real trainer Python configured in runner-main.json.
""",
        encoding="utf-8",
    )

    (OUT / "README.md").write_text(
        """# Tachiemaker task 6: main-PC transfer

Pinned KohakuMossTrainer commit: 78416a26f947ea075feb1c4d48db5f069d515c02

## Layout

| Path | Meaning |
| --- | --- |
| runner-main.json | Real-GPU runner config. Replace <TRAINER_PYTHON> and <MODELS>; Base/repack are pinned in base-pin.json |
| moss_runner.py | Real adapter for the pinned MossPipeline.from_pretrained / generate API |
| real/project.yaml.template | Real project; fill <BASE_REVISION> and <REAL_LORA_SHA256> |
| real/loras/ | Place the real char.safetensors and fill its .json provenance |
| cpu-fixture/ | CPU-only fake LoRA + fake runner. NEVER use for real GPU acceptance |

The CPU fixture and the real files are intentionally separate. The fixture's
loras/char.safetensors is a 4-tensor dummy, not the character LoRA.

## Real-GPU setup

1. Install Tachiemaker itself from the bundled wheel (see Install below).
2. Install the pinned trainer environment and set its Python in
   runner-main.json: "python": "<TRAINER_PYTHON>".
3. Set --model-dir in runner-main.json to the real
   <MODELS>/MOSS-Image-Base pipeline folder.
4. Fill real/project.yaml.template and save it as real/project.yaml.
5. Put the real char.safetensors in real/loras/ and fill
   char.safetensors.json from the template.
6. Run the plan and the two acceptance calls from the extracted root:

    $env:PYTHONPATH = "src"
    python -m tachiemaker.cli plan --project real/project.yaml --run-id main

    python -m tachiemaker.cli generate --project real/project.yaml --run-id main --variant-id idle__neutral --runner runner-main.json --strength 0

    python -m tachiemaker.cli generate --project real/project.yaml --run-id main --variant-id idle__neutral --runner runner-main.json --strength 1.0

The external trainer command runs with runner-main.json.python; Tachiemaker
itself can run in its own Python environment.

## Install

    python -m venv .venv
    .venv\Scripts\python -m pip install wheel\tachiemaker-0.0.1-py3-none-any.whl

Run plan/generate with .venv\Scripts\python from this extracted root. The wheel
contains the current Tachiemaker package; no source checkout is required.

## Base pin

base-pin.json records three separate identities:

- official Base: OpenMOSS-Team/MOSS-Image-Base @
  85975793d8b3d432f1b6e27f352abaa4c2a4c0d3
- Comfy-Org repack: Comfy-Org/MOSS-Image @
  2929efe3cdd506c0a430bcfca70a9a8d805cc095
- selected DiT file: diffusion_models/moss_image_base_int8_convrot.safetensors,
  sha256 f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f

The runner refuses if the imported trainer commit, official revision, selected
file name, or actual DiT SHA-256 differs.

## Acceptance

Same prompt/seed/832x1216:

- strength 0: loaded=false, effective_mode=not_loaded, applied layers 0
- active strength: loaded=true, requested merge; effective merge+bypass is
  valid on a quantized base and records bypassed_layers
- all planned target layers must be present in applied_layers;
  missing_layers must be empty. Partial coverage or unconfirmed application
  holds acceptance with the missing layer names.
- record official Base revision, Comfy-Org repack revision, selected DiT
  file/SHA-256 separately, runner/trainer commit
  78416a26f947ea075feb1c4d48db5f069d515c02, LoRA SHA-256, sources (loaded
  transformer/text encoder/VAE), effective mode, applied modules/layers, and
  generate settings.
- compare the two images for the character identity features.

The real unit acceptance is not run on this CPU machine. The CPU fixture tests
only the fixed input/result contract and resume behavior.
""",
        encoding="utf-8",
    )

    lines = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            lines.append(f"{sha(path)}  {path.relative_to(OUT).as_posix()}")
    (OUT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.rglob("*")):
            archive.write(path, path.relative_to(OUT.parent).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
