"""CPU-only fake runner for task 6 validation.

It consumes the fixed kohakumoss/sample-v1 input and writes a real PNG plus a
result record. It never loads a model; the GPU runner on the main PC uses the
same input/result contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--runner-commit", required=True)
    parser.add_argument("--fail-variant", default=None)
    parser.add_argument("--fail-marker", default=None)
    parser.add_argument("--two-adapters", action="store_true")
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--missing-layer", action="store_true")
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = Path(args.log)
    log.write_text(
        f"fake runner commit={args.runner_commit}\n"
        f"variant={payload['variant_id']}\n"
        f"prompt={payload['prompt']}\n"
        f"seed={payload['seed']} size={payload['size']}\n",
        encoding="utf-8",
    )
    if args.fail_variant == payload["variant_id"]:
        marker = Path(args.fail_marker) if args.fail_marker else None
        if marker is not None and not marker.exists():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("failed once\n", encoding="utf-8")
            print("intentional failure", file=sys.stderr)
            return 2
    height, width = int(payload["size"][0]), int(payload["size"][1])
    image = Image.new("RGB", (width, height), (232, 226, 214))
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, width - 40, height - 40), outline=(40, 40, 40), width=3)
    draw.text((60, 60), payload["prompt"][:90], fill=(20, 20, 20))
    draw.text((60, 90), f"seed={payload['seed']} size={width}x{height}", fill=(20, 20, 20))
    image.save(out / "image.png")
    source = payload["adapters"][0]
    entries = [source] + ([dict(source, name=source["name"] + "-2")] if args.two_adapters else [])
    adapters = []
    for adapter in entries:
        strength = float(adapter["strength"])
        loaded = strength > 0
        requested = "none" if not loaded else "merge"
        if not loaded:
            effective = "not_loaded"
        elif args.quantized:
            effective = "merge+bypass"
        else:
            effective = "merge"
        applied = [] if not loaded else list(adapter["target_layers"])
        if args.missing_layer and applied:
            applied = applied[:-1]
        adapters.append({
            "name": adapter["name"],
            "path": adapter["path"], "sha256": adapter["sha256"], "strength": strength,
            "loaded": loaded, "requested_mode": requested, "effective_mode": effective,
            "applied_layers": applied,
            "applied_modules": [] if not loaded else [f"{layer}.test" for layer in applied],
            "bypassed_layers": 2 if loaded and args.quantized else 0,
            "missing_layers": [layer for layer in adapter["target_layers"] if layer not in applied],
            "keys": adapter["tensor_keys"], "shapes": adapter["tensor_shapes"],
        })
    result = {
        "schema": 1,
        "runner_commit": args.runner_commit,
        "trainer_commit": args.runner_commit,
        "trainer_commit_method": "cpu-fixture",
        "trainer_import_file": "cpu-fixture/kohakumoss/__init__.py",
        "trainer_checkout_root": "cpu-fixture",
        "trainer_worktree_clean": True,
        "official_base_revision": payload["model"]["revision"],
        "repack_revision": "2929efe3cdd506c0a430bcfca70a9a8d805cc095",
        "dit_file": "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "dit_sha256": "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f",
        "base_repo": payload["model"]["repo"],
        "base_revision": payload["model"]["revision"],
        "seed": payload["seed"],
        "size": payload["size"],
        "adapters": adapters,
        "settings": {
            "sampler": payload["inference"]["sampler"],
            "steps": payload["inference"]["steps"],
            "cfg": payload["inference"]["cfg"],
            "shift": payload["inference"]["shift"],
            "effective_modes": [a["effective_mode"] for a in adapters],
            "applied_layer_counts": [len(a["applied_layers"]) for a in adapters],
            "bypassed_layers": [a["bypassed_layers"] for a in adapters],
        },
        "image": "image.png",
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("fake runner wrote image.png and result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
