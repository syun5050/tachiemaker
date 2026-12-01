"""Main-PC adapter for KohakuMossTrainer commit
78416a26f947ea075feb1c4d48db5f069d515c02.

Pinned API:
  MossPipeline.from_pretrained(path, variant=..., dtype=..., device=...,
      adapters=[(file, strength), ...], adapter_mode=..., text_plan=..., vae_plan=...,
      memory=...)
  pipe.generate(prompts=..., negative_prompts=..., sizes=[(H, W)], seeds=...,
      steps=..., cfg=..., shift=..., batch=..., cfg_mode=..., progress=...)

Strength 0 does not load the adapter at all. Active strength passes exactly one
adapter and reports the effective mode/layers actually touched. Quantized bases
may turn a requested merge into "merge + bypass" inside the pinned loader; that
is recorded separately. Partial planned-layer coverage is reported in
missing_layers so Tachiemaker can hold acceptance.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image

from layer_match import target_matches


def _touched_layers(stack, model) -> list[str]:
    """Module paths whose weights/forwards the AdapterStack actually touched."""
    modules = {id(module): name for name, module in model.named_modules()}
    paths = set(getattr(stack, "earlier", {}).keys())
    for module, _ in getattr(stack, "forwards", {}).values():
        name = modules.get(id(module))
        if name:
            paths.add(name)
    for module, _, _ in getattr(stack, "originals", {}).values():
        name = modules.get(id(module))
        if name:
            paths.add(name)
    return sorted(paths)


def _effective_mode(stack) -> str:
    raw = str(getattr(stack, "effective_mode", "merge"))
    if raw.startswith("merge + bypass"):
        return "merge+bypass"
    if raw in ("merge", "bypass"):
        return raw
    return "bypass"


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


def _imported_checkout() -> dict:
    """Git HEAD and clean state of the editable checkout containing kohakumoss.__file__."""
    import kohakumoss

    source = Path(kohakumoss.__file__).resolve()
    package_dir = source.parent
    try:
        top = _git(["rev-parse", "--show-toplevel"], package_dir)
    except FileNotFoundError as exc:
        raise SystemExit(f"git is unavailable; cannot confirm trainer origin: {exc}") from exc
    if top.returncode != 0:
        raise SystemExit(
            "cannot find the Git checkout containing the imported kohakumoss file "
            f"({source}): {top.stderr.strip()}"
        )
    root = Path(top.stdout.strip()).resolve()
    try:
        source_rel = source.relative_to(root)
        package_rel = package_dir.relative_to(root)
    except ValueError as exc:
        raise SystemExit(f"imported source is outside its claimed checkout: {source}") from exc
    tracked = _git(["ls-files", "--error-unmatch", source_rel.as_posix()], root)
    if tracked.returncode != 0:
        raise SystemExit(
            f"imported kohakumoss source is not a tracked file in {root}: {source_rel}"
        )
    head = _git(["rev-parse", "HEAD"], root)
    if head.returncode != 0:
        raise SystemExit(f"cannot read the checkout HEAD: {head.stderr.strip()}")
    status = _git(["status", "--porcelain", "--", package_rel.as_posix()], root)
    if status.returncode != 0:
        raise SystemExit(f"cannot inspect the trainer worktree: {status.stderr.strip()}")
    if status.stdout.strip():
        raise SystemExit(
            "trainer package has uncommitted changes:\n" + status.stdout.strip()
        )
    return {
        "method": "git-head-from-import-file",
        "import_file": str(source),
        "checkout_root": str(root),
        "package_path": str(package_dir),
        "head": head.stdout.strip(),
        "worktree_clean": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--runner-commit", required=True)
    parser.add_argument("--model-dir", required=True, help="local MOSS-Image-Base pipeline folder")
    parser.add_argument("--base-pin", required=True, help="official/repack revisions and selected DiT SHA-256")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    base_pin = json.loads(Path(args.base_pin).read_text(encoding="utf-8"))
    if payload["model"]["revision"] != base_pin["official_revision"]:
        raise SystemExit(
            "official Base revision mismatch: input "
            f"{payload['model']['revision']} != pin {base_pin['official_revision']}"
        )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = payload["adapters"][0]
    strength = float(adapter["strength"])
    requested_mode = "none" if strength == 0 else "merge"
    adapters_arg = [] if strength == 0 else [(adapter["path"], strength)]
    height, width = int(payload["size"][0]), int(payload["size"][1])

    checkout = _imported_checkout()
    observed_commit = checkout["head"]
    if observed_commit != args.runner_commit:
        raise SystemExit(
            f"imported trainer commit mismatch: {observed_commit} != "
            f"{args.runner_commit} (checkout {checkout['checkout_root']})"
        )

    from kohakumoss.inference import MossPipeline

    pipe = MossPipeline.from_pretrained(
        args.model_dir,
        variant="base",
        dtype=torch.bfloat16,
        device="cuda",
        adapters=adapters_arg,
        adapter_mode="merge",
        text_plan={"memory": "auto"},
        vae_plan={"memory": "auto"},
        memory=None,
    )
    result = pipe.generate(
        prompts=[payload["prompt"]],
        negative_prompts=[payload["negative"]],
        sizes=[(height, width)],
        seeds=[payload["seed"]],
        steps=int(payload["inference"]["steps"]),
        cfg=float(payload["inference"]["cfg"]),
        shift=float(payload["inference"]["shift"]),
        batch=1,
        cfg_mode="packed",
        progress=False,
    )
    source = (getattr(pipe, "sources", {}) or {}).get("transformer")
    if not source:
        raise SystemExit("cannot confirm the selected DiT file from pipe.sources")
    dit_path = Path(source)
    if not dit_path.is_file():
        raise SystemExit(f"selected DiT file is missing: {dit_path}")
    actual_dit_sha = __import__("hashlib").sha256(dit_path.read_bytes()).hexdigest()
    if actual_dit_sha != base_pin["dit_sha256"]:
        raise SystemExit(
            f"selected DiT SHA-256 mismatch: {actual_dit_sha} != {base_pin['dit_sha256']}"
        )
    if Path(base_pin["dit_file"]).name != dit_path.name:
        raise SystemExit(
            f"selected DiT file mismatch: {dit_path.name} != {Path(base_pin['dit_file']).name}"
        )
    image = result.images[0]
    image.save(out_dir / "image.png")

    if strength == 0:
        adapter_record = {
            "name": adapter["name"], "path": adapter["path"],
            "sha256": adapter["sha256"], "strength": 0.0,
            "loaded": False, "requested_mode": "none", "effective_mode": "not_loaded",
            "applied_layers": [], "applied_modules": [], "bypassed_layers": 0,
            "missing_layers": [], "keys": adapter["tensor_keys"],
            "shapes": adapter["tensor_shapes"],
        }
        effective_modes = ["not_loaded"]
        bypassed = 0
        applied_modules: list[str] = []
    else:
        stacks = list(getattr(pipe, "adapters", []))
        effective = [_effective_mode(stack) for stack in stacks]
        touched: set[str] = set()
        bypassed = 0
        for stack in stacks:
            touched.update(_touched_layers(stack, pipe.backbone))
            bypassed += int(getattr(stack, "bypassed", 0))
        target_layers = list(adapter["target_layers"])
        matched = [
            layer for layer in target_layers
            if any(target_matches(layer, path) for path in touched)
        ]
        missing = [layer for layer in target_layers if layer not in matched]
        merged = any(mode in ("merge", "merge+bypass") for mode in effective)
        mode = "merge+bypass" if bypassed else ("merge" if merged else "bypass")
        adapter_record = {
            "name": adapter["name"], "path": adapter["path"],
            "sha256": adapter["sha256"], "strength": strength,
            "loaded": bool(stacks), "requested_mode": "merge",
            "effective_mode": mode, "applied_layers": matched,
            "applied_modules": sorted(touched), "bypassed_layers": bypassed,
            "missing_layers": missing, "keys": adapter["tensor_keys"],
            "shapes": adapter["tensor_shapes"],
        }
        effective_modes = effective
        applied_modules = sorted(touched)

    pipeline_settings = json.loads(json.dumps(result.settings, default=str, ensure_ascii=False))
    record = {
        "schema": 1,
        "runner_commit": args.runner_commit,
        "trainer_commit": observed_commit,
        "trainer_commit_method": checkout["method"],
        "trainer_import_file": checkout["import_file"],
        "trainer_checkout_root": checkout["checkout_root"],
        "trainer_worktree_clean": checkout["worktree_clean"],
        "official_base_revision": base_pin["official_revision"],
        "repack_revision": base_pin["repack_revision"],
        "dit_file": base_pin["dit_file"],
        "dit_sha256": actual_dit_sha,
        "base_repo": payload["model"]["repo"],
        "base_revision": payload["model"]["revision"],
        "seed": payload["seed"],
        "size": [height, width],
        "adapters": [adapter_record],
        "settings": {
            "pipeline": pipeline_settings,
            "trainer_commit_source": checkout,
            "model_dir": str(Path(args.model_dir).resolve()),
            "sources": dict(getattr(pipe, "sources", {}) or {}),
            "official_base_revision": base_pin["official_revision"],
            "repack_repo": base_pin.get("repack_repo", ""),
            "repack_revision": base_pin["repack_revision"],
            "dit_file": base_pin["dit_file"],
            "dit_sha256": actual_dit_sha,
            "dtype": "bfloat16",
            "precision": "bfloat16",
            "adapter_mode_requested": requested_mode,
            "effective_modes": effective_modes,
            "applied_layers": adapter_record["applied_layers"],
            "applied_modules": applied_modules,
            "bypassed_layers": bypassed,
            "missing_layers": adapter_record["missing_layers"],
            "trainer_python": sys.executable,
            "generate": {
                "prompts": [payload["prompt"]],
                "negative_prompts": [payload["negative"]],
                "sizes": [[height, width]],
                "seeds": [payload["seed"]],
                "steps": int(payload["inference"]["steps"]),
                "cfg": float(payload["inference"]["cfg"]),
                "shift": float(payload["inference"]["shift"]),
                "batch": 1,
                "cfg_mode": "packed",
            },
        },
        "image": "image.png",
    }
    (out_dir / "result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
