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

<!-- Usage documentation is intentionally blank for now. -->

## License

MIT No Attribution (MIT-0). See LICENSE.
