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

## MOSS-Image-SFT (OpenMOSS)

- Purpose: the base model of the bundled ComfyUI workflows
  (src/tachiemaker/backends/workflows/moss_edit_api.json, moss_base_api.json).
- File name expected by the workflows: moss_image_sft_int8_convrot.safetensors
- Original model: https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT
- int8 file used by the workflows: https://huggingface.co/Comfy-Org/MOSS-Image
  (moss_image_sft_int8_convrot.safetensors, Apache-2.0)
- Licence: Apache-2.0
- The weights are not included in this repository. They are loaded by the
  user's own ComfyUI server.

## chinoll/Moss-Image-Edit (image-edit LoRA)

- Purpose: lets MOSS-Image redraw an input picture (used by moss_edit_api.json).
- Repository: https://huggingface.co/chinoll/Moss-Image-Edit
- File name expected by the workflow: moss_image_edit_lora_rank_64_bf16.safetensors
- Licence: the code is GPLv3. The repository does not state a licence for the
  weights.
- The weights are not included in this repository, and no code from that
  repository is copied here. Tachiemaker only sends the file name to the
  user's own ComfyUI server. Check the source's terms before using or
  redistributing the weights.

## Other models named in the bundled workflows

The workflows also name a text encoder (qwen3.5_9b_w4a8_gptq.safetensors), a
VAE (flux2-vae_small.safetensors) and an optional style LoRA slot. None of
these files is included in this repository; obtain them from their sources
and follow their terms.

## Ming-Image-0.2-Design-Layer (inclusionAI)

- Purpose: optional part split ("パーツに分ける") into 11 RGBA layers, run by
  the bundled ComfyUI workflow src/tachiemaker/backends/workflows/ming_layer_api.json
  (ComfyUI standard nodes only).
- Original model: https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer
  (revision 8cee63bf56703672f8a3a3b0a92fb34b9424d1ec at the time of checking)
- ComfyUI files used by the workflow: https://huggingface.co/Comfy-Org/Ming-Image
  (revision 6d403d8d73dcad7de33d60c856ceeb1e6a90e591 at the time of checking)
  - diffusion_models/ming_image_0.2_design_layer_int8_convrot.safetensors
  - text_encoders/ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors
  - vae/ming_image_vae_bf16.safetensors
- Licence: MIT (both repositories; the model cards carry license:mit).
- Retrieved/checked: 2026-12-04
- The weights are not included in this repository. They are loaded by the
  user's own ComfyUI server.

## Original sample assets

The portrait at examples/original/imports/full/idle__neutral.png and the
right-arm RGBA at examples/original/imports/parts/right_arm_up.png are original
assets of this repository, released under MIT-0 (the project licence). No
third-party character, photograph or artwork is included. The portrait can be
regenerated with examples/original/imports/full/make_original.py.
