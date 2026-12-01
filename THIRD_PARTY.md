# Third-party notices

## skytnt/anime-seg (isnetis.onnx)

- Purpose: CPU background separation for the matte command (task 8).
- Repository: https://huggingface.co/skytnt/anime-seg
- Revision: 976cbb9ba61600e0993d1ee2a8a247ae05d183ee
- File: isnetis.onnx
- SHA-256: f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99
- Size: 176,069,933 bytes
- Licence: Apache-2.0 (the model card carries license:apache-2.0)
- Retrieved: 2026-11-28
- Download: https://huggingface.co/skytnt/anime-seg/resolve/976cbb9ba61600e0993d1ee2a8a247ae05d183ee/isnetis.onnx?download=true

The weights are not included in this repository. The matte command verifies
the SHA-256 before creating a CPU-only ONNX Runtime session.

## ONNX Runtime

- Purpose: CPU inference.
- Tested version: 1.32.0.
- Licence: MIT.
- Source: https://github.com/microsoft/onnxruntime

## Original sample assets

The portrait at examples/original/imports/full/idle__neutral.png and the
right-arm RGBA at examples/original/imports/parts/right_arm_up.png are original
assets of this repository, released under MIT-0 (the project licence). No
third-party character, photograph or artwork is included. The portrait can be
regenerated with examples/original/imports/full/make_original.py.
