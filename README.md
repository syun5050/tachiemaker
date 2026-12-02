# Tachiemaker

## Overview

Tachiemaker is a local character standing-picture harness. It organizes
character art into reusable parts, builds a layered PSD and transparent PNG
set for YMM4, and prepares MOSS-Image-Base generation with a character LoRA.
It also includes dataset preparation, review, and export tooling.

The repository contains the Tachiemaker Python package, example projects,
tests, and transfer fixtures. Model weights and generated run outputs are not
included.

## Requirements

- Python 3.11 or newer
- Git (used for trainer checkout provenance)
- Windows (for the YMM4/PSD workflow) or Linux (for headless tooling)
- Optional: an NVIDIA CUDA GPU for real MOSS-Image-Base generation
- Optional: a pinned KohakuMossTrainer checkout for the real generation runner
- YMM4 and a PSD viewer for importing the exported layered project
- Model weights (such as the anime-seg ONNX model) are downloaded separately;
  they are not stored in this repository

### Background removal model

The background-removal model `isnetis.onnx` is not bundled with this
repository. Download it from the skytnt/anime-seg model repository:

- https://huggingface.co/skytnt/anime-seg
- Revision: 976cbb9ba61600e0993d1ee2a8a247ae05d183ee
- Direct file: https://huggingface.co/skytnt/anime-seg/resolve/976cbb9ba61600e0993d1ee2a8a247ae05d183ee/isnetis.onnx?download=true

Place the downloaded file at `models/anime-seg/isnetis.onnx`. The model
directory is ignored by Git. See THIRD_PARTY.md for the SHA-256, size, and
Apache-2.0 licence.

## Installation

Create a virtual environment and install the package in editable mode:

    python -m venv .venv
    .venv\Scripts\python -m pip install -e .

On Linux or macOS, activate the environment first:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e .

Install the development dependencies for the test suite:

    python -m pip install -e ".[dev]"

Model weights, local environments, caches, and generated run outputs are
ignored by Git. See .gitignore for the exact rules.

## Usage

<!-- The full usage guide is written in task 15. -->

### ComfyUI backend (MOSS-Image edit)

The app can send redraws to a ComfyUI server. The bundled workflows are in
`src/tachiemaker/backends/workflows/`:

| File | Use |
| --- | --- |
| `moss_edit_api.json` | Redraw (MOSS-Image SFT + edit LoRA) |
| `moss_base_api.json` | Base picture generation |
| `injection_table.json` | Where prompt, negative, seed, LoRA, strength, image, mask and batch go |

Set the server in the 基準絵 tab (backend `comfyui` and its URL), or in
`project.yaml`:

```yaml
backend:
  kind: comfyui
  url: "http://127.0.0.1:8188"
  # Optional: your own workflow and table, relative to the project folder.
  # edit_workflow: workflows/my_edit.json
  # injection_table: workflows/my_table.json
  timeout_s: 600
```

The models named in the workflow must be on the ComfyUI side. A style LoRA
is picked from the server's LoRA list; "none" runs the LoRA slot at strength 0.

#### Draw the mask big enough

MOSS redraws the **whole picture**. Tachiemaker then keeps only the part
inside your mask and leaves every pixel outside it exactly as in the base
picture. Anything the model draws outside the mask is thrown away.

So the mask must cover **where the part will be after the change**, not only
where it is now:

- Raising an arm: paint the old arm **and** the area the raised arm and hand
  will reach. Otherwise the new arm is cut off at the mask edge.
- Pulling a leg back: paint both the old leg and where the moved leg and foot
  will stand.
- If that area runs into another slot's area (for example a hand over the
  face), the overlap check stops export. Make the masks smaller, or merge the
  two slots into one.

## License

MIT No Attribution (MIT-0). See LICENSE.
