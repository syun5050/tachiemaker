"""Part making on disk (tasks 6 and 11): base picture, redraw jobs, adoption.

Folder layout (design.md "プロジェクトフォルダ"):
    base/base.png  base/base_rgba.png  base/base.json
    jobs/<job_id>/  job.json  mask.png  cand-<i>.png   (raw backend output)
    slots/<slot>/<variant>/  mask.png candidate.png full.png layer.png meta.json

A redraw always starts from the base picture. Nothing is written unless the
backend call succeeded, so a failure never damages existing work (R3.5).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import compose, mingparts
from .backends.base import (
    BackendError, EditBackend, EditRequest, check_edit_request, check_lora,
)
from .project import Project, load_state, save_project, save_state


class PartsError(ValueError):
    pass


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _save_png(img: Image.Image, path: Path) -> None:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    _atomic_bytes(path, buf.getvalue())


def _save_json(path: Path, data: Any) -> None:
    _atomic_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: str | Path) -> str:
    return _sha256(Path(path))


def base_rgba_sha(folder: str | Path) -> str:
    """SHA-256 of the picture every redraw and split is made from (base_rgba.png)."""
    path = Path(folder) / "base" / "base_rgba.png"
    if not path.is_file():
        raise PartsError("基準絵がありません。先に取り込んでください")
    return _sha256(path)


# -- base picture ---------------------------------------------------------------
def import_base(folder: str | Path, src: str | Path, project: Project) -> dict[str, Any]:
    """Copy a PNG/JPEG in unchanged (R1.1) and record size and SHA-256.

    ``base_rgba.png`` is the opaque RGBA version until a transparent one
    (from ``matte.py``) replaces it with ``set_base_rgba``.
    """
    folder, src = Path(folder), Path(src)
    if src.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise PartsError("基準絵は PNG か JPEG にしてください")
    with Image.open(src) as im:
        size = im.size
        rgba = im.convert("RGBA")
    if size != (project.canvas.width, project.canvas.height):
        raise PartsError(
            f"基準絵の寸法 {size[0]}x{size[1]} がプロジェクトのキャンバス "
            f"{project.canvas.width}x{project.canvas.height} と違います"
        )
    dest = folder / "base" / ("base" + src.suffix.lower())
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    _save_png(rgba, folder / "base" / "base_rgba.png")
    info = {"file": dest.name, "width": size[0], "height": size[1], "sha256": _sha256(dest)}
    _save_json(folder / "base" / "base.json", info)
    state = load_state(folder)
    if state.get("base_sha256") not in (None, info["sha256"]):
        # R1.4: every variant was built on the old base and must be remade
        state["stale_variants"] = sorted(
            f"{s.id}/{v.id}" for s in project.slots for v in s.variants if v.id != "default")
    state.pop("stale", None)
    state["base_sha256"] = info["sha256"]
    save_state(folder, state)
    return info


def set_base_rgba(folder: str | Path, rgba: Image.Image) -> None:
    _save_png(rgba.convert("RGBA"), Path(folder) / "base" / "base_rgba.png")


def load_base(folder: str | Path) -> np.ndarray:
    path = Path(folder) / "base" / "base_rgba.png"
    if not path.is_file():
        raise PartsError("基準絵がありません。先に取り込んでください")
    return compose.to_rgba(Image.open(path))


def stale_variants(folder: str | Path) -> list[str]:
    """Variants ("slot/variant") still built on a replaced base picture (R1.4)."""
    return list(load_state(folder).get("stale_variants", []))


def is_stale(folder: str | Path) -> bool:
    return bool(stale_variants(folder))


# -- redraw jobs -----------------------------------------------------------------
@dataclass
class JobResult:
    job_id: str
    candidates: list[Image.Image]  # raw backend output
    previews: list[Image.Image]  # pasted back onto the base


def _job_id(slot_id: str, seed: int) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{slot_id}-{seed}-{time.time_ns() % 100000}"


def run_edit(
    folder: str | Path,
    project: Project,
    backend: EditBackend,
    slot_id: str,
    mask: Image.Image,
    prompt: str,
    *,
    negative: str = "",
    lora: str | None = None,
    strength: float | None = None,
    seed: int = 0,
    n: int = 1,
    denoise: float = 1.0,
    estimator: Any = None,
    feather_px: float | None = None,
    mask_source: str = "painted",
) -> JobResult:
    """Redraw, then keep only the inside of the mask (outside = base, byte for byte).

    A backend that returns opaque pictures (ComfyUI/MOSS paints on white) gets
    its alpha from ``estimator`` (matte.py) when one is given, so a raised arm
    over the old background stays visible: ``α = α_base (1 - m) + α_V m``.
    Without an estimator the base alpha is kept inside the mask.
    """
    folder = Path(folder)
    project.slot(slot_id)
    base = load_base(folder)
    mask_l = mask.convert("L")
    if mask_l.size != (base.shape[1], base.shape[0]):
        raise PartsError(
            f"マスクの寸法 {mask_l.size[0]}x{mask_l.size[1]} が基準絵 "
            f"{base.shape[1]}x{base.shape[0]} と違います"
        )
    lora = lora if lora is not None else project.style.lora
    strength = project.style.strength if strength is None else strength
    req = EditRequest(
        base=compose.to_image(base), mask=mask_l, prompt=prompt, negative=negative,
        lora=lora, strength=strength, seed=seed, n=n, denoise=denoise,
    )
    check_edit_request(req)
    check_lora(backend, lora)
    sha0 = base_rgba_sha(folder)
    raw = backend.edit(req)  # raises BackendError; nothing is written before this returns
    if base_rgba_sha(folder) != sha0:
        raise PartsError("描き直しの間に基準絵が差し替えられたので、この候補は使いません。もう一度描き直してください")
    if not raw:
        raise BackendError("バックエンドが候補を返しませんでした")
    for c in raw:
        if c.size != mask_l.size:
            raise BackendError(f"候補の寸法 {c.size} が基準絵と違います")
    cands = [_with_alpha(c, base, estimator) for c in raw]
    info = backend.info()
    return _store_job(folder, project, base, slot_id, mask_l, cands, {
        "prompt": prompt, "negative": negative,
        "lora": lora, "strength": strength, "seed": seed, "n": n, "denoise": denoise,
        "seeds": [seed + i for i in range(len(cands))],
        "backend": info.kind, "model": info.model, "workflow": info.workflow,
        "backend_extra": dict(info.extra), "base_rgba_sha256": sha0,
    }, feather_px, mask_source)


def _store_job(
    folder: Path, project: Project, base: np.ndarray, slot_id: str, mask_l: Image.Image,
    cands: list[Image.Image], record: dict[str, Any], feather_px: float | None, mask_source: str,
) -> JobResult:
    """Write jobs/<job_id>/ (mask, candidates, job.json) and make the previews."""
    feather = project.feather_px if feather_px is None else feather_px
    job_id = _job_id(slot_id, int(record.get("seed") or 0))
    jdir = folder / "jobs" / job_id
    _save_png(mask_l, jdir / "mask.png")
    for i, c in enumerate(cands):
        _save_png(c, jdir / f"cand-{i}.png")
    _save_json(jdir / "job.json", {
        "job_id": job_id, "slot": slot_id, **record,
        "feather_px": feather, "mask_source": mask_source,
        "base_rgba_sha256": record.get("base_rgba_sha256") or base_rgba_sha(folder),
    })
    previews = [
        compose.to_image(compose.build_variant(base, compose.to_rgba(c), np.asarray(mask_l), feather))
        for c in cands
    ]
    return JobResult(job_id, cands, previews)


def import_candidate(
    folder: str | Path,
    project: Project,
    slot_id: str,
    image: Image.Image,
    mask: Image.Image,
    *,
    note: str = "",
    source: dict[str, Any] | None = None,
    feather_px: float | None = None,
    mask_source: str = "painted",
) -> JobResult:
    """R3.4: a same-size picture redrawn elsewhere becomes a candidate; only the mask inside is used."""
    folder = Path(folder)
    project.slot(slot_id)
    base = load_base(folder)
    mask_l = mask.convert("L")
    size = (base.shape[1], base.shape[0])
    if image.size != size or mask_l.size != size:
        raise PartsError(f"取り込む画像とマスクは基準絵と同じ {size[0]}x{size[1]} にしてください")
    if mask_l.getbbox() is None:
        raise PartsError("マスクが空です")
    src = dict(source or {})
    record = {
        "prompt": note, "negative": "", "lora": src.get("lora"), "strength": src.get("strength", 0.0),
        "seed": int(src.get("seed") or 0), "n": 1, "denoise": src.get("denoise", 1.0),
        "seeds": [int(src.get("seed") or 0)],
        "backend": "external", "model": src.get("model", ""), "workflow": src.get("workflow", ""),
        "backend_extra": {k: str(v) for k, v in src.items()
                          if k not in ("lora", "strength", "seed", "denoise", "model", "workflow")},
    }
    rgba = image.convert("RGBA")
    if image.mode != "RGBA":
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        arr[:, :, 3] = base[:, :, 3]  # no alpha given: keep the base silhouette
        rgba = Image.fromarray(arr, "RGBA")
    return _store_job(folder, project, base, slot_id, mask_l, [rgba], record, feather_px, mask_source)


def _with_alpha(cand: Image.Image, base: np.ndarray, estimator: Any) -> Image.Image:
    """RGBA candidate. An opaque one gets matte alpha, or the base alpha without a matte."""
    rgba = cand.convert("RGBA")
    if cand.mode == "RGBA" and rgba.getchannel("A").getextrema()[0] < 255:
        return rgba  # the backend already gave transparency
    if base[:, :, 3].min() == 255:
        return rgba  # opaque base: nothing to cut out
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    if estimator is not None:
        alpha, _ = estimator.estimate(np.ascontiguousarray(arr[:, :, :3]))
        a = np.asarray(alpha)
        if a.dtype != np.uint8:
            a = np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
        arr[:, :, 3] = a
    else:
        arr[:, :, 3] = base[:, :, 3]
    return Image.fromarray(arr, "RGBA")


# -- adoption -----------------------------------------------------------------
def variant_dir(folder: str | Path, slot_id: str, variant_id: str) -> Path:
    return Path(folder) / "slots" / slot_id / variant_id


def adopt(
    folder: str | Path,
    project: Project,
    slot_id: str,
    variant_id: str,
    label: str,
    job_id: str,
    index: int,
) -> dict[str, Any]:
    """Adopt candidate ``index`` of ``job_id`` as variant ``variant_id`` (R3.3)."""
    folder = Path(folder)
    jdir = folder / "jobs" / job_id
    job_path = jdir / "job.json"
    if not job_path.is_file():
        raise PartsError(f"ジョブがありません: {job_id}")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    if job["slot"] != slot_id:
        raise PartsError(f"ジョブのスロット {job['slot']} と採用先 {slot_id} が違います")
    made_on = job.get("base_rgba_sha256")
    current = base_rgba_sha(folder)
    if made_on is not None and made_on != current:
        raise PartsError("この候補は前の基準絵から作ったものなので採用できません。もう一度描き直してください")
    if made_on is None and job_path.stat().st_mtime < (folder / "base" / "base_rgba.png").stat().st_mtime:
        raise PartsError("この候補は基準絵を差し替える前のものなので採用できません。もう一度描き直してください")
    cand_path = jdir / f"cand-{index}.png"
    if not cand_path.is_file():
        raise PartsError(f"候補 {index} がありません")
    slot = project.slot(slot_id)
    try:
        slot.variant(variant_id)
    except KeyError:
        slot.add_variant(variant_id, label)
    if variant_id == "default":
        raise PartsError("既定バリエーションは差し替えられません")
    base = load_base(folder)
    mask = Image.open(jdir / "mask.png").convert("L")
    cand = Image.open(cand_path).convert("RGBA")
    # A Ming mask already holds the final weights (feather 0 in the job); others use the project value.
    feather = job.get("feather_px", 0) if job.get("mask_source") == "ming" else project.feather_px
    full = compose.build_variant(base, compose.to_rgba(cand), np.asarray(mask), feather)
    vdir = variant_dir(folder, slot_id, variant_id)
    _save_png(mask, vdir / "mask.png")
    _save_png(cand, vdir / "candidate.png")
    _save_png(compose.to_image(full), vdir / "full.png")
    meta = {k: job[k] for k in (
        "prompt", "negative", "lora", "strength", "seed", "backend", "model", "workflow",
        "denoise", "feather_px")}
    seeds = job.get("seeds") or []
    meta["feather_px"] = feather
    meta["mask_source"] = job.get("mask_source", "painted")
    meta.update({"job_id": job_id, "index": index, "variant": variant_id, "slot": slot_id,
                 "candidate_seed": seeds[index] if index < len(seeds) else job["seed"] + index})
    _save_json(vdir / "meta.json", meta)
    save_project(project, folder)
    state = load_state(folder)
    if f"{slot_id}/{variant_id}" in state.get("stale_variants", []):
        state["stale_variants"].remove(f"{slot_id}/{variant_id}")  # remade on the new base
        save_state(folder, state)
    return meta


# -- ranges and layers ---------------------------------------------------------------
def slot_masks(folder: str | Path, project: Project, slot_id: str) -> list[np.ndarray]:
    out = []
    for v in project.slot(slot_id).variants:
        if v.id == "default":
            continue
        p = variant_dir(folder, slot_id, v.id) / "mask.png"
        if not p.is_file():
            raise PartsError(f"{slot_id}/{v.id} のマスクがありません")
        out.append(compose.to_mask(Image.open(p)))
    return out


def slot_ranges(folder: str | Path, project: Project) -> dict[str, np.ndarray]:
    """``R_s`` per slot. With a current Ming split, the Ming shape of 目・眉・口・腕
    is part of the range even before any variant exists."""
    base = load_base(folder)
    shape = base.shape[:2]
    extra = mingparts.range_masks(folder, [s.id for s in project.slots], project.feather_px)
    return {
        s.id: compose.slot_range(slot_masks(folder, project, s.id) + ([extra[s.id]] if s.id in extra else []),
                                 shape)
        for s in project.slots
    }


def rebuild_layers(folder: str | Path, project: Project) -> dict[str, np.ndarray]:
    """Write ``layer.png`` for every variant. Stops on any range overlap (R2.3)."""
    folder = Path(folder)
    ranges = slot_ranges(folder, project)
    compose.require_no_overlap(ranges)
    base = load_base(folder)
    for s in project.slots:
        r = ranges[s.id]
        for v in s.variants:
            vdir = variant_dir(folder, s.id, v.id)
            if v.id == "default":
                layer = compose.default_layer(base, r)
            else:
                full = compose.to_rgba(Image.open(vdir / "full.png"))
                layer = compose.make_layer(full, r)
            _save_png(compose.to_image(layer), vdir / "layer.png")
    return ranges
