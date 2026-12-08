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

from . import compose, mingarms, mingparts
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
    """The base picture every step uses (RGBA). With the project's ``clean_specks`` (default
    on) the specks are taken out first (``clean_base``); base_rgba.png itself is never changed."""
    path = Path(folder) / "base" / "base_rgba.png"
    if not path.is_file():
        raise PartsError("基準絵がありません。先に取り込んでください")
    return _cleaned(path)[0].copy()


def old_backdrop(folder: str | Path, base: np.ndarray) -> np.ndarray | None:
    """The colour of the picture's old background (``compose.backdrop_colour`` of the original
    ``base/base.png`` where ``base`` is transparent), or None (white) when the original is not an
    opaque picture of the same size (it was transparent already)."""
    path = Path(folder) / "base" / "base.png"
    try:
        orig = compose.to_rgba(Image.open(path))
    except OSError:
        return None
    if orig.shape != base.shape or orig[:, :, 3].min() < 255:
        return None
    return compose.backdrop_colour(orig, base[:, :, 3])


def base_specks(folder: str | Path) -> int | None:
    """How many speck pixels ``load_base`` took out; None when cleaning is off."""
    path = Path(folder) / "base" / "base_rgba.png"
    if not path.is_file():
        raise PartsError("基準絵がありません。先に取り込んでください")
    return _cleaned(path)[1]


def speck_mask(folder: str | Path) -> np.ndarray:
    """Pixels ``load_base`` made transparent (bool; all False when cleaning is off)."""
    path = Path(folder) / "base" / "base_rgba.png"
    raw = compose.to_rgba(Image.open(path))
    return (raw[:, :, 3] > 0) & (_cleaned(path)[0][:, :, 3] == 0)


def clean_base(rgba: np.ndarray) -> tuple[np.ndarray, int]:
    """土台のゴミを消す: pixels with alpha ``SPECK_ALPHA`` or less, and islands (8 neighbours)
    away from the main body smaller than ``SPECK_ISLAND_PX`` (scaled to the picture), become
    transparent (the colour is kept). Returns ``(cleaned copy, pixels removed)``."""
    out = compose.to_rgba(rgba).copy()
    a = out[:, :, 3]
    if a.min() == 255:
        return out, 0  # opaque (not cut out yet): nothing to clean
    before = int((a > 0).sum())
    a[a <= mingparts.SPECK_ALPHA] = 0
    vis = a > 0
    if vis.any():
        lab, n = mingparts._regions(np.zeros(a.shape, np.int32), vis, eight=True)
        sizes = np.bincount(lab[vis], minlength=n)
        drop = sizes < mingparts.scaled_area(mingparts.SPECK_ISLAND_PX, a.shape[1])
        drop[int(sizes.argmax())] = False  # the main body always stays
        if drop.any():
            gone = vis.copy()
            gone[vis] = drop[lab[vis]]
            a[gone] = 0
    return out, before - int((a > 0).sum())


# The cleaned base by (file, its stamp, project.yaml stamp): labelling the islands takes a second.
_CLEAN_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, int | None]] = {}


def _clean_on(folder: Path) -> bool:
    from .project import load_project

    try:
        return bool(load_project(folder).clean_specks)
    except (OSError, ValueError):
        return True  # no (readable) project.yaml: the default


def _cleaned(path: Path) -> tuple[np.ndarray, int | None]:
    folder = path.parent.parent
    on = _clean_on(folder)
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size, on)
    hit = _CLEAN_CACHE.get(key)
    if hit is None:
        raw = compose.to_rgba(Image.open(path))
        hit = clean_base(raw) if on else (raw, None)
        _CLEAN_CACHE.clear()  # shortcut: one base kept; enough for one open project
        _CLEAN_CACHE[key] = hit
    return hit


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
    notes: list[str] = None  # type: ignore[assignment]  # per candidate ("" = nothing to say)
    note: str = ""  # about all candidates (every arm candidate failed the check)

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = [""] * len(self.previews)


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
    painted: np.ndarray | None = None,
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
    made = [_with_alpha(c, base, estimator) for c in raw]
    cands = [c for c, _ in made]
    info = backend.info()
    return _store_job(folder, project, base, slot_id, mask_l, cands, {
        "prompt": prompt, "negative": negative, "cand_alpha": [s for _, s in made],
        "lora": lora, "strength": strength, "seed": seed, "n": n, "denoise": denoise,
        "seeds": [seed + i for i in range(len(cands))],
        "backend": info.kind, "model": info.model, "workflow": info.workflow,
        "backend_extra": dict(info.extra), "base_rgba_sha256": sha0,
    }, feather_px, mask_source, painted)


def _store_job(
    folder: Path, project: Project, base: np.ndarray, slot_id: str, mask_l: Image.Image,
    cands: list[Image.Image], record: dict[str, Any], feather_px: float | None, mask_source: str,
    painted: np.ndarray | None = None,
) -> JobResult:
    """Write jobs/<job_id>/ (mask, candidates, job.json) and make the previews."""
    feather = project.feather_px if feather_px is None else feather_px
    job_id = _job_id(slot_id, int(record.get("seed") or 0))
    jdir = folder / "jobs" / job_id
    _save_png(mask_l, jdir / "mask.png")
    if painted is not None:  # 塗り足し on a Ming range: kept apart, it stays part of the range
        _save_png(Image.fromarray(np.where(painted > 0, 255, 0).astype(np.uint8), "L"), jdir / "painted.png")
    for i, c in enumerate(cands):
        _save_png(c, jdir / f"cand-{i}.png")
    mask_a = np.asarray(mask_l)
    used = [compose.to_rgba(c) for c in cands]
    notes = [""] * len(cands)
    note = ""
    check = None
    if is_on_top(slot_id):  # 腕: the white backdrop goes, and each candidate is checked for a new arm
        srcs = list(record.get("cand_alpha") or [])
        srcs += ["given"] * (len(used) - len(srcs))
        raws = used
        r = slot_ranges(folder, project, slot_id)[slot_id]  # the range it has once adopted
        used = [arm_candidate(c, base, mask_a, s, r)[0] for c, s in zip(used, srcs)]
        if r.any():
            px = [new_arm_pixels(base, c, mask_a, r) for c in used]
            ok = [arm_drawn(p, r) for p in px]
            traces = [arm_trace(c, mask_a, r, seg_kept_white(raw, c, base, mask_a))
                      for raw, c in zip(raws, used)]
            notes = ["、".join(n for n in ("" if k else NO_ARM_NOTE, TRACE_NOTE if t["warn"] else "") if n)
                     for k, t in zip(ok, traces)]
            note = ALL_NO_ARM_NOTE if not any(ok) else ""
            check = {"new_arm_px": px, "need_px": int(np.ceil(ARM_NEW_SHARE * r.sum())), "drawn": ok,
                     "trace": traces}
    _save_json(jdir / "job.json", {
        "job_id": job_id, "slot": slot_id, **record,
        "feather_px": feather, "mask_source": mask_source,
        "base_rgba_sha256": record.get("base_rgba_sha256") or base_rgba_sha(folder),
        **({"arm_check": check} if check else {}),
    })
    previews = [compose.to_image(compose.build_variant(base, c, mask_a, feather)) for c in used]
    return JobResult(job_id, cands, previews, notes, note)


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
    painted: np.ndarray | None = None,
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
        "cand_alpha": ["given" if image.mode == "RGBA" else "base"],
        "backend": "external", "model": src.get("model", ""), "workflow": src.get("workflow", ""),
        "backend_extra": {k: str(v) for k, v in src.items()
                          if k not in ("lora", "strength", "seed", "denoise", "model", "workflow")},
    }
    rgba = image.convert("RGBA")
    if image.mode != "RGBA":
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        arr[:, :, 3] = base[:, :, 3]  # no alpha given: keep the base silhouette
        rgba = Image.fromarray(arr, "RGBA")
    return _store_job(folder, project, base, slot_id, mask_l, [rgba], record, feather_px, mask_source, painted)


def _with_alpha(cand: Image.Image, base: np.ndarray, estimator: Any) -> tuple[Image.Image, str]:
    """RGBA candidate and where its alpha came from ("backend" / "opaque" / "anime-seg" / "base").
    An opaque one gets matte alpha (once per candidate), or the base alpha without a matte."""
    rgba = cand.convert("RGBA")
    if cand.mode == "RGBA" and rgba.getchannel("A").getextrema()[0] < 255:
        return rgba, "backend"  # the backend already gave transparency
    if base[:, :, 3].min() == 255:
        return rgba, "opaque"  # opaque base: nothing to cut out
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    if estimator is not None:
        alpha, _ = estimator.estimate(np.ascontiguousarray(arr[:, :, :3]))
        a = np.asarray(alpha)
        if a.dtype != np.uint8:
            a = np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
        arr[:, :, 3] = a
        src = "anime-seg"
    else:
        arr[:, :, 3] = base[:, :, 3]
        src = "base"
    return Image.fromarray(arr, "RGBA"), src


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
    # 腕の跡のチェックに使う元の腕の範囲（この差分を足す前に。足すとまだ無いマスクを探す）
    arm_range = slot_ranges(folder, project, slot_id)[slot_id] if is_on_top(slot_id) else None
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
    srcs = job.get("cand_alpha") or []
    alpha_rule: dict[str, Any] = {"source": srcs[index] if index < len(srcs) else "unknown"}
    used = compose.to_rgba(cand)
    if alpha_rule["source"] == "unknown" and np.array_equal(used[:, :, 3], base[:, :, 3]):
        alpha_rule["source"] = "base"  # an older job without the record: its alpha is the base's (no anime-seg)
    backdrop = trace = None
    if is_on_top(slot_id):  # 腕: the white backdrop MOSS painted where the old arm was goes
        raw = used
        used, cleared, backdrop = arm_candidate(used, base, np.asarray(mask), alpha_rule["source"], arm_range)
        alpha_rule.update({"white_backdrop": "cleared", "backdrop_min": ARM_BACKDROP_MIN,
                           "backdrop_chroma": ARM_BACKDROP_CHROMA, "cleared_px": cleared})
        if arm_range is not None and arm_range.any():
            trace = arm_trace(used, np.asarray(mask), arm_range,
                              seg_kept_white(raw, used, base, np.asarray(mask)))
    full = compose.build_variant(base, used, np.asarray(mask), feather)
    vdir = variant_dir(folder, slot_id, variant_id)
    _save_png(mask, vdir / "mask.png")
    _save_png(cand, vdir / "candidate.png")
    for name in ("cand_alpha.png", "backdrop.png"):
        if not is_on_top(slot_id) and (vdir / name).is_file():
            os.remove(vdir / name)
    if is_on_top(slot_id):
        _save_png(Image.fromarray(used[:, :, 3], "L"), vdir / "cand_alpha.png")
        _save_png(Image.fromarray(np.where(backdrop, 255, 0).astype(np.uint8), "L"), vdir / "backdrop.png")
    _save_png(compose.to_image(full), vdir / "full.png")
    painted_src = jdir / "painted.png"
    if painted_src.is_file():
        _save_png(Image.open(painted_src).convert("L"), vdir / "painted.png")
    elif (vdir / "painted.png").is_file():
        os.remove(vdir / "painted.png")  # the variant was remade without painting
    meta = {k: job[k] for k in (
        "prompt", "negative", "lora", "strength", "seed", "backend", "model", "workflow",
        "denoise", "feather_px")}
    seeds = job.get("seeds") or []
    meta["feather_px"] = feather
    meta["mask_source"] = job.get("mask_source", "painted")
    meta["alpha"] = alpha_rule  # which alpha rule ran (anime-seg / base, and the white backdrop for arms)
    if job.get("arm_check"):
        ac = job["arm_check"]
        meta["arm_check"] = {"new_arm_px": ac["new_arm_px"][index], "need_px": ac["need_px"],
                             "drawn": ac["drawn"][index]}
    if trace is not None:
        meta["arm_trace"] = {**trace, "note": TRACE_NOTE if trace["warn"] else ""}
    if meta["mask_source"] == "ming":
        meta["painted"] = painted_src.is_file()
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


def _variant_meta(folder: str | Path, slot_id: str, variant_id: str) -> dict[str, Any]:
    p = variant_dir(folder, slot_id, variant_id) / "meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except ValueError:
        return {}


def used_slots(project: Project, redrawing: str | None = None) -> list[str]:
    """Slots in use: with a variant besides 「基準絵のまま」, or being redrawn now (design 2.1)."""
    return [s.id for s in project.slots
            if s.id == redrawing or any(v.id != "default" for v in s.variants)]


def is_legacy_painted(folder: str | Path, project: Project, slot_id: str) -> bool:
    """A table slot whose variants were painted before Ming made its range (the old 足,
    or a 口 painted while its layer was empty) stays painted. 腕 never: there Ming and
    the old painted masks are combined, as before."""
    d = mingparts.SLOT_DEFS.get(slot_id)
    if d is None or d.how in ("arm", "paint"):
        return False
    return any(v.id != "default" and _variant_meta(folder, slot_id, v.id).get("mask_source", "painted") != "ming"
               for v in project.slot(slot_id).variants)


def ming_makes(folder: str | Path, project: Project, run: mingparts.MingRun | None, slot_id: str) -> bool:
    """True when this slot's range comes from the Ming split (no painting needed)."""
    return mingparts.makes_range(run, slot_id) and not is_legacy_painted(folder, project, slot_id)


def grows(project: Project, width: int) -> dict[str, int]:
    """Growth in pixels at this picture width for every table slot (``slot_grow_px`` overrides)."""
    return {d.id: mingparts.scaled_px(project.slot_grow_px.get(d.id, d.grow), width)
            for d in mingparts.SLOT_TABLE}


def painted_additions(folder: str | Path, project: Project, slot_id: str) -> list[np.ndarray]:
    """What was painted on top of a Ming range, per variant (塗り足し, R1.4).

    Variants made before this was recorded keep their whole mask (the old union)."""
    out = []
    for v in project.slot(slot_id).variants:
        if v.id == "default":
            continue
        vdir = variant_dir(folder, slot_id, v.id)
        meta = _variant_meta(folder, slot_id, v.id)
        if "painted" in meta:
            if meta["painted"] and (vdir / "painted.png").is_file():
                out.append(compose.to_mask(Image.open(vdir / "painted.png")))
            continue
        if meta.get("mask_source") == "ming" and slot_id in mingparts.FACE_SLOTS:
            continue  # old 目・眉・口: the Ming shape only, nothing was painted
        if (vdir / "mask.png").is_file():
            out.append(compose.to_mask(Image.open(vdir / "mask.png")))
    return out


def ming_weights(folder: str | Path, project: Project, run: mingparts.MingRun, base: np.ndarray,
                 used: list[str]) -> dict[str, np.ndarray]:
    ids = [s for s in used if ming_makes(folder, project, run, s)]
    return mingparts.ming_ranges(run, base[:, :, 3], grows(project, base.shape[1]), project.feather_px, ids, base)


def slot_ranges(folder: str | Path, project: Project, redrawing: str | None = None,
                painted: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """``R_s`` per slot.

    With a current Ming split, a used slot from the table gets its range from Ming
    (which never overlaps another Ming range) plus what was painted on top.
    Unused slots have no range. Other slots: the union of their variant masks, as
    before. ``redrawing`` / ``painted`` add the redraw being prepared."""
    base = load_base(folder)
    shape = base.shape[:2]
    run = mingparts.load_current(folder, project.ming.swap_eyes_brows)
    used = used_slots(project, redrawing)
    weights = ming_weights(folder, project, run, base, used) if run is not None else {}
    out = {}
    for s in project.slots:
        if run is not None and ming_makes(folder, project, run, s.id):
            masks = ([weights[s.id]] if s.id in weights else []) + painted_additions(folder, project, s.id)
        else:
            masks = slot_masks(folder, project, s.id)
        if s.id == redrawing and painted is not None:
            masks.append(painted)
        out[s.id] = compose.slot_range(masks, shape)
    return out


def redraw_mask(folder: str | Path, project: Project, slot_id: str,
                painted: np.ndarray | None) -> mingparts.RedrawMask:
    """The mask a redraw of ``slot_id`` uses.

    - A table slot with a Ming split: its Ming range (design 2), plus what was
      painted (塗り足し). Stops when that range would hit another used slot's.
    - 口 with an almost empty Ming layer, 小物, other slots, or no split: the
      painted mask, as before.
    """
    project.slot(slot_id)
    run = mingparts.load_current(folder, project.ming.swap_eyes_brows)
    if run is None or not ming_makes(folder, project, run, slot_id):
        if painted is None:
            if run is not None and slot_id == "mouth" and mingparts.mouth_is_empty(run):
                raise PartsError("口のレイヤーがほぼ空なので、今までどおり口の範囲を塗ってください")
            raise PartsError("マスクが塗られていません")
        note = ("口のレイヤーがほぼ空なので、塗ったマスクを使いました"
                if run is not None and slot_id == "mouth" and mingparts.mouth_is_empty(run) else "")
        return mingparts.RedrawMask(painted, "painted", note)
    base = load_base(folder)
    w = ming_weights(folder, project, run, base, used_slots(project, slot_id)).get(slot_id)
    m = np.zeros(base.shape[:2], np.uint8) if w is None else w
    if painted is not None:
        painted = np.where(painted > 0, 255, 0).astype(np.uint8)
        m = np.maximum(m, compose.inner_feather(painted, project.feather_px))
    if not m.any():
        raise PartsError(f"Ming のパーツ「{project.slot(slot_id).label}」が空なので、描き直す範囲を塗ってください")
    ranges = slot_ranges(folder, project, slot_id, painted)
    hits = [o for o in compose.find_overlaps(ranges) if slot_id in (o.slot_a, o.slot_b)]
    if hits:
        names = "・".join(project.slot(o.slot_b if o.slot_a == slot_id else o.slot_a).label for o in hits)
        raise PartsError(f"「{project.slot(slot_id).label}」の範囲が {names} の範囲とぶつかります"
                         f"（{sum(o.pixels for o in hits)} 画素）。塗り足した所を減らしてください")
    note = "Ming のパーツの形から範囲を作りました" + ("（塗った範囲も足しました）" if painted is not None else "")
    if slot_id in mingparts.ARM_SLOTS and slot_id in project.slot_pose:
        # ポーズを変える: MOSS may repaint the box (not the face or the front hair, nor a slot
        # above the arms); the PSD still cuts out the arm shape only (layer_extent)
        box = mingparts.pose_mask(run, base[:, :, 3], slot_id, project.feather_px, above_arm(ranges, slot_id))
        m = np.maximum(m, box)
        note += "（ポーズを変える: 顔と前髪を除いた箱の中を描き直します）"
    return mingparts.RedrawMask(m, "ming", note, painted)


CLIP_SHARE = 0.01  # a variant loses this share of its mask to the export range: warn
RANGE_CHANGED_MIN = 10  # a range with at least this many new pixels (and CLIP_SHARE of it) = remake
EDGE_STEP = 32  # a change of at least this (0..255, one channel) counts as "the redraw changed it"
EDGE_MIN = 8  # at least this many changed pixels on the mask rim / canvas edge, and EDGE_SHARE of the rim
EDGE_SHARE = 0.02


def _variant_files(folder: str | Path, project: Project):
    """``(slot_id, variant, mask bool, full rgba)`` of every made variant that has both files."""
    for s in project.slots:
        for v in s.variants:
            if v.id == "default":
                continue
            vdir = variant_dir(folder, s.id, v.id)
            try:
                yield s.id, v, compose.to_mask(Image.open(vdir / "mask.png")) > 0, compose.to_rgba(Image.open(vdir / "full.png"))
            except OSError:
                continue


# -- arms laid over the clothes ---------------------------------------------------------
# An arm variant is a layer ON TOP: the PSD cuts out only the arm shape (its range), and the
# variant layer also holds what the redraw changed around it (a raised arm in front of the
# topwear). These slots sit under the arms in the PSD, so an arm layer may cover them.
ARM_BELOW: tuple[str, ...] = ("topwear", "bottomwear", "legs", "back-hair", "clothes")
ARM_CHANGE_GROW = 3  # 腕のレイヤーの小さな穴をふさぐ幅（クロージング。幅 1024 の絵で。幅に比例）
ARM_NEW_SHARE = 0.2  # 新しい腕らしいかたまり: 元の腕の範囲の画素数のこの割合以上（絵の大きさに関係なく同じ割合）
ARM_BODY_NEAR_PX = 12  # 腕の下に体があったはずの所: 腕以外のパーツから幅 1024 でこの距離以内で、腕以外のパーツをこの半径で閉じた形の内側（元の腕の範囲を広げた幅 ARM_GROW_PX と同じ）
ARM_JOIN_SHARE = 0.2  # 体の上だけにある小さなかたまり（腰に置いた手など）: 元の腕の範囲の画素数のこの割合より小さいときだけ、新しい腕につなげる（大きいのは描き直された体・上着のすそ）
ARM_NEW_NEAR_PX = 3  # 新しい腕のかたまりのすぐ横（幅 1024 の絵で。幅に比例）の変わった所（袖の付け根など）も腕のレイヤーに入れる
ARM_SHIFT_PX = 2  # ずれに強い差: 基準絵をこの画素数（幅 1024 の絵で。幅に比例）までずらしてどれかと色が近ければ「変わっていない」
ARM_THIN_PX = 3  # 変わった所をこの半径（幅 1024 の絵で。幅に比例）でオープニングし、細い線は太い所にくっついた分だけ入れる
# 腕の候補の「背景らしい画素」: 明るく、色が薄い。MOSS は白背景で描き、元の腕の所にうっすら灰色の
# 跡を残すことがある（手順 0 で 2 枚とも 157〜199）。その跡も背景に入れる明るさまで下げる。
ARM_BACKDROP_MIN = 150  # 背景らしい明るさの下限（RGB のいちばん暗い値がこれ以上）
ARM_BACKDROP_CHROMA = 12  # 背景らしい色の薄さ（RGB の最大−最小がこれ以下）。MOSS の白は 0〜2、肌や爪の明るい所は 15 以上
ARM_WALL_PX = 2  # 塗りつぶしの前に壁（背景らしくない画素: 線・肌・服）を太らせる幅（幅 1024 の絵で。幅に比例）
SEG_FOREGROUND = 128  # anime-seg の透明度がこれ以上（0〜255）なら「前景」。新しく描かれた白い袖はこれで残す
ARM_EDGE_SOFT_PX = 2  # 白抜き: 消した背景のうち、残した画素からこの幅（幅 1024 の絵で。幅に比例）だけ中間の透明度に戻す
ARM_RIM_PX = 1  # 腕のレイヤーを服の途中で切ったふち（元の腕の範囲の外）を、この幅（幅 1024 の絵で。幅に比例）だけ半透明にする
ARM_SEAM_PX = 3  # つなぎ目: 元の腕の範囲のふちの外へ、この幅（幅 1024 の絵で。幅に比例）だけ描き直しの絵を少しずつ透明にしてはみ出させる
ARM_SPECK_PX = 64  # 白いカス: 腕のレイヤーの中の背景らしい画素のかたまりがこの面積（幅 1024 の絵で。幅の 2 乗に比例）以下で、
ARM_SPECK_OPEN = 0.75  # まわりの 1 画素の輪のこの割合以上が透明なら消す（白いボタン・ハイライトは色のある画素に囲まれているので残る）
ARM_TRACE_SHARE = 0.05  # 元の腕の範囲のこの割合以上が「不透明で背景らしい」なら、腕の跡が白く残っているかもしれない
NO_ARM_NOTE = "腕が描けていないかもしれません"
TRACE_NOTE = "腕の跡が白く残っているかもしれません"
ALL_NO_ARM_NOTE = "どの候補も腕が描けていないかもしれません。シードを変えてもう一度作りますか？"
# 腕のポーズ: the English instruction draft. {side} is the side of the PICTURE the arm is on
# (右腕 = the left side of the picture, split_arms).
ARM_POSES: dict[str, tuple[str, str]] = {
    "up": ("上げる", "Raise the arm on the {side} side of the image up beside her head, hand above the "
                    "shoulder. Keep the face, hair, clothes, the other arm and the white background unchanged."),
    "hip": ("腰に手", "Bend the arm on the {side} side of the image and put the hand on her hip, elbow "
                     "pointing outward. Keep the face, hair, clothes, the other arm and the white background "
                     "unchanged."),
    "down": ("下ろす", "Lower the arm on the {side} side of the image straight down along her body, hand "
                      "relaxed beside the thigh. Keep the face, hair, clothes, the other arm and the white "
                      "background unchanged."),
}


def arm_prompt(slot_id: str, pose: str) -> str:
    """The English draft for 腕のポーズ ``pose`` of ``slot_id`` (右腕 -> the left side of the picture)."""
    side = "left" if mingparts.ARM_SLOTS[slot_id] == "right" else "right"
    return ARM_POSES[pose][1].format(side=side)


def above_arm(ranges: dict[str, np.ndarray], slot_id: str) -> np.ndarray:
    """Pixels an arm layer must never cover: the ranges of the face variants (目・眉・口, with the
    肌の下地 of 顔（肌） under them) and of the other arm (two arm layers must not overlap). The head and
    the front hair are not cut: they are above the arms in the PSD and simply hide the arm."""
    out = np.zeros(next(iter(ranges.values())).shape, dtype=bool) if ranges else None
    for sid, r in ranges.items():
        if sid != slot_id and (sid in mingparts.FACE_SLOTS or sid in mingparts.ARM_SLOTS or sid == "face"):
            out |= r
    return out


def layer_extent(base: np.ndarray, full: np.ndarray, mask: np.ndarray, range_s: np.ndarray,
                 above: np.ndarray | None, body: np.ndarray | None = None) -> np.ndarray:
    """Where an arm variant's layer holds pixels (bool): ``new_arm`` (outside the old arm range:
    the new arm only; inside it: all but what the redraw drew away from the new arm and the body).
    The clothes next to the old arm that the redraw merely repainted stay out (the 体 layer shows
    the base there). ``body``: ``arm_body``; None = the whole range (no Ming split)."""
    outside, inside = new_arm(base, full, mask, range_s, above, body)
    return outside | inside


def _closed_changes(base: np.ndarray, full: np.ndarray, mask: np.ndarray,
                    above: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """``arm_changes`` with the small holes and gaps of the thick changes closed
    (``ARM_CHANGE_GROW``): a sleeve rim and its arm become one piece."""
    thick, thin = arm_changes(base, full, mask, above)
    g = mingparts.scaled_px(ARM_CHANGE_GROW, base.shape[1])
    if g > 0 and thick.any():
        inside = (mask > 0) if above is None else (mask > 0) & ~above
        thick = mingparts._erode(mingparts._dilate(thick, g), g) & inside
        thin &= ~thick
    return thick, thin


def arm_body(run: mingparts.MingRun | None, base: np.ndarray) -> np.ndarray | None:
    """The base pixels Ming gives to a part that is not the arms (bool), or None without a split."""
    if run is None:
        return None
    own = mingparts.owners(run, base[:, :, 3])
    return (own >= 0) & (own != mingparts.PART_INDEX["arms"]) & (base[:, :, 3] > 0)


def new_arm(base: np.ndarray, full: np.ndarray, mask: np.ndarray, range_s: np.ndarray,
            above: np.ndarray | None = None, body: np.ndarray | None = None,
            ) -> tuple[np.ndarray, np.ndarray]:
    """新しい腕: the one rule for what of an arm redraw goes into its layer, as
    ``(outside, inside)`` (bool; outside / inside the old arm range ``range_s``).

    Outside: (i) of the pieces of the thick changes outside ``range_s`` (joined without going
    through the old arm range), the ONE that holds the most pixels drawn over the base's
    background (base transparent, redraw opaque), or, with none, the one holding most of
    ``new_arm_blob``, and the small pieces (``ARM_JOIN_SHARE``) lying on the body only (no pixel
    over the background) that it reaches through the visible pixels of the range (a hand on the
    hip); (ii) the changed
    pixels within ``ARM_NEW_NEAR_PX`` of those (a sleeve root). A piece not reached that way
    (clothes next to the old arm, merely repainted) or a second piece over the background (a leg
    drawn beside the leg) is not the new arm.

    Inside (``body`` given, ``arm_body``): the range without what the redraw changed (1) away from
    the new arm (not joined to the outside piece through visible pixels of the range) and
    (2) away from the body (not within ``ARM_BODY_NEAR_PX`` of ``body`` inside ``body`` closed by
    the same radius: where the body should have been under the old arm). Those pixels were the
    old arm only; once it moved away they are background, whatever the redraw drew there.
    Unchanged pixels stay (``kept_under`` leaves those that are unchanged in every pose to the
    layer under the arms). ``body`` None: the whole range.

    shortcut: one outside piece only; a new arm the old range splits into two pieces outside it
    loses the smaller one outside (its part inside the range stays). Upgrade when a pose needs it."""
    w = base.shape[1]
    full = compose.to_rgba(full)
    thick, thin = _closed_changes(base, full, mask, above)
    extra = thick & ~range_s
    core = np.zeros(range_s.shape, bool)
    on_body_pieces = np.zeros(range_s.shape, bool)
    if extra.any():
        lab, n = mingparts._components(extra)
        over_bg = extra & (base[:, :, 3] == 0) & (full[:, :, 3] >= SEG_FOREGROUND)
        votes = np.bincount(lab[over_bg], minlength=n)
        if not votes.any():
            blob = new_arm_blob(base, full, mask, range_s) & extra
            votes = np.bincount(lab[blob], minlength=n)
        if votes.any():
            core = extra & (lab == votes.argmax())
        # pieces lying on the body only (none of it over the background): a hand on the hip may
        # join the arm through the old range; a leg drawn beside the leg (over the background) not
        sizes = np.bincount(lab[extra], minlength=n)
        on_body = (np.bincount(lab[over_bg], minlength=n) == 0) & (sizes < ARM_JOIN_SHARE * max(1, int(range_s.sum())))
        on_body_pieces = extra & on_body[np.maximum(lab, 0)] & (lab >= 0)
    changed = (shift_diff(full, base, mingparts.scaled_px(ARM_SHIFT_PX, w)) >= EDGE_STEP) & (mask > 0)
    joined = np.zeros(range_s.shape, bool)
    if core.any():
        # inside the range the new arm goes on through what the redraw shows there (changed or
        # not: a black sleeve redrawn over a black sleeve looks unchanged), e.g. a forearm and
        # a hand on the hip; the other pieces outside are not joined through it
        reached = _reach(core, core | on_body_pieces | (range_s & (full[:, :, 3] > 0)))
        joined = reached & range_s
        core = reached & extra
    outside = core
    if core.any():
        near = mingparts._dilate(core, max(1, mingparts.scaled_px(ARM_NEW_NEAR_PX, w)))
        outside = core | ((thick | thin) & ~range_s & near)
    if body is None:
        return outside, range_s.copy()
    g = mingparts.scaled_px(ARM_BODY_NEAR_PX, w)
    under_body = range_s & mingparts._dilate(body, g) & mingparts._erode(mingparts._dilate(body, g), g)
    drop = range_s & changed & ~joined & ~under_body
    return outside, range_s & ~drop


def arm_seam(full: np.ndarray, base: np.ndarray, ext: np.ndarray, range_s: np.ndarray,
             above: np.ndarray | None = None) -> np.ndarray:
    """つなぎ目 (uint8 alpha, 0 off the band): the ``ARM_SEAM_PX`` pixels (scaled) just outside
    ``range_s`` where the redraw meets the base. Step d out of k gets alpha 255 (k + 1 - d) / (k + 1),
    so the redraw fades into the base under it. Only where both ``full`` and ``base`` are opaque
    (never over the background: the body under it fills it), outside ``ext`` and ``above``."""
    full, base = compose.to_rgba(full), compose.to_rgba(base)
    out = np.zeros(range_s.shape, np.uint8)
    k = mingparts.scaled_px(ARM_SEAM_PX, full.shape[1])
    if k <= 0 or not range_s.any():
        return out
    ok = ~ext & (full[:, :, 3] == 255) & (base[:, :, 3] == 255)
    if above is not None:
        ok &= ~above
    front = range_s & (full[:, :, 3] == 255)
    done = front.copy()
    for d in range(1, k + 1):
        ring = mingparts._dilate(front, 1) & ok & ~done
        if not ring.any():
            break
        out[ring] = int(round(255.0 * (k + 1 - d) / (k + 1)))
        done |= ring
        front = ring
    return out


def arm_layer(full: np.ndarray, ext: np.ndarray, range_s: np.ndarray,
              seam: np.ndarray | None = None) -> np.ndarray:
    """An arm variant's layer: ``full`` inside ``ext``. Where ``ext`` cuts through what ``full``
    shows (a sleeve or the clothes the redraw changed), the ``ARM_RIM_PX`` pixels next to the
    cut fade (alpha x d / (k + 1) at step d), so the cut is not a stair. Inside ``range_s`` (the
    hole cut out of the base) it stays as it is: a see-through pixel there would show the hole.
    The 白いカス (``arm_specks``) go; ``seam`` (``arm_seam``) adds the faded band outside the range."""
    full = compose.to_rgba(full)
    layer = compose.make_layer(full, ext)
    k = mingparts.scaled_px(ARM_RIM_PX, full.shape[1])
    reached = ~ext & (full[:, :, 3] > 0)  # what the layer leaves out of the full picture
    if k > 0 and reached.any():
        a = layer[:, :, 3].astype(np.float64)
        room = ext & ~range_s
        for d in range(1, k + 1):
            ring = mingparts._dilate(reached, 1) & room & ~reached
            a[ring] *= d / (k + 1)
            reached |= ring
        layer[:, :, 3] = np.rint(a).astype(np.uint8)
    layer[arm_specks(layer)] = 0
    if seam is not None and seam.any():
        on = seam > 0
        layer[on] = full[on]
        layer[:, :, 3][on] = seam[on]
    return layer


def arm_specks(layer: np.ndarray) -> np.ndarray:
    """白いカス (bool): 8-neighbour pieces of ``backdrop_like`` pixels of an arm layer, at most
    ``ARM_SPECK_PX`` (scaled to the picture), whose 1-pixel ring is ``ARM_SPECK_OPEN`` or more
    transparent. A white button or highlight is ringed by coloured pixels and stays."""
    la = layer[:, :, 3]
    white = (la > 0) & backdrop_like(layer)
    out = np.zeros(la.shape, bool)
    if not white.any():
        return out
    lab, n = mingparts._regions(np.zeros(la.shape, np.int32), white, eight=True)
    sizes = np.bincount(lab[white], minlength=n)
    small = np.nonzero(sizes <= mingparts.scaled_area(ARM_SPECK_PX, la.shape[1]))[0]
    if not small.size:
        return out
    h, w = la.shape
    ys, xs = np.nonzero(white)
    ids = lab[ys, xs]
    order = np.argsort(ids, kind="stable")
    ys, xs, ids = ys[order], xs[order], ids[order]
    starts = np.searchsorted(ids, small)
    ends = np.searchsorted(ids, small, side="right")
    for i, s, e in zip(small, starts, ends):  # each piece is small: look at its box only
        py, px = ys[s:e], xs[s:e]
        y0, y1, x0, x1 = max(0, py.min() - 1), min(h, py.max() + 2), max(0, px.min() - 1), min(w, px.max() + 2)
        piece = lab[y0:y1, x0:x1] == i
        ring = (mingparts._dilate(piece, 1) | _diag(piece)) & ~piece
        if ring.any() and (la[y0:y1, x0:x1][ring] == 0).mean() >= ARM_SPECK_OPEN:
            out[y0:y1, x0:x1] |= piece
    return out


def _diag(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1, constant_values=False)
    return p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]


def _premultiplied(img: np.ndarray) -> np.ndarray:
    a = compose.to_rgba(img).astype(np.int32)
    out = a.copy()
    out[:, :, :3] = (a[:, :, :3] * a[:, :, 3:4] + 127) // 255  # transparent pixels: the same whatever their colour
    return out


def shift_diff(img: np.ndarray, ref: np.ndarray, px: int) -> np.ndarray:
    """ずれに強い差 (0..255): per pixel, the smallest difference (the largest of the RGBA
    channels, premultiplied) to any ``ref`` pixel at most ``px`` away (square)."""
    a, b = _premultiplied(img), _premultiplied(ref)
    h, w = a.shape[:2]
    d = max(0, int(px))
    pad = np.pad(b, ((d, d), (d, d), (0, 0)), mode="edge")
    best = np.full((h, w), 255, np.int32)
    for dy in range(2 * d + 1):
        for dx in range(2 * d + 1):
            best = np.minimum(best, np.abs(a - pad[dy:dy + h, dx:dx + w]).max(axis=2))
    return best


def arm_changes(base: np.ndarray, full: np.ndarray, mask: np.ndarray,
                above: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What an arm redraw changed inside ``mask`` (without ``above``), as ``(thick, thin)``:
    ``EDGE_STEP`` or more away from every base pixel within ``ARM_SHIFT_PX`` (a line or cloth
    moved by 1-2 px is not a change), split by an opening of radius ``ARM_THIN_PX``."""
    w = base.shape[1]
    changed = (shift_diff(full, base, mingparts.scaled_px(ARM_SHIFT_PX, w)) >= EDGE_STEP) & (mask > 0)
    if above is not None:
        changed &= ~above
    r = max(1, mingparts.scaled_px(ARM_THIN_PX, w))
    thick = mingparts._dilate(mingparts._erode(changed, r), r) & changed
    return thick, changed & ~thick


def _touching(pieces: np.ndarray, core: np.ndarray) -> np.ndarray:
    """The 4-neighbour pieces of ``pieces`` that touch ``core``."""
    if not pieces.any() or not core.any():
        return np.zeros(pieces.shape, bool)
    lab, n = mingparts._components(pieces)
    hit = np.zeros(n, bool)
    hit[np.unique(lab[pieces & mingparts._dilate(core, 1)])] = True
    out = pieces.copy()
    out[pieces] = hit[lab[pieces]]
    return out


def arm_changed(base: np.ndarray, full: np.ndarray, mask: np.ndarray,
                above: np.ndarray | None = None) -> np.ndarray:
    """「変わった所」 of an arm redraw (bool): the thick changes and the thin ones touching them."""
    thick, thin = arm_changes(base, full, mask, above)
    return thick | _touching(thin, thick)


def is_on_top(slot_id: str) -> bool:
    return slot_id in mingparts.ARM_SLOTS


def backdrop_like(rgb: np.ndarray) -> np.ndarray:
    """背景らしい画素 (bool): bright (``ARM_BACKDROP_MIN``) and colourless (``ARM_BACKDROP_CHROMA``).
    Skin, nails and other pale colours are not."""
    c = np.asarray(rgb)[:, :, :3].astype(np.int16)
    lo, hi = c.min(axis=2), c.max(axis=2)
    return (lo >= ARM_BACKDROP_MIN) & (hi - lo <= ARM_BACKDROP_CHROMA)


def arm_backdrop(cand: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The background of an arm candidate (bool, whole canvas): the wall (pixels that are not
    ``backdrop_like``: lines, skin, clothes) is grown by ``ARM_WALL_PX`` to close small gaps in
    the line art; a fill from the base's transparent pixels runs through the background-like
    pixels outside that grown wall, then grows back by the same width through background-like
    pixels only (the white right next to a line goes too, the wall is never crossed).

    shortcut: every background-like pixel over the base's transparent pixels is a seed, so a pure
    white highlight wider than the grown wall drawn there (a white glove, a nail highlight) goes
    too; skin and pale colours stay by ``ARM_BACKDROP_CHROMA``. Seed only from the outside of
    the mask when such pictures show up."""
    bd = backdrop_like(cand)
    g = mingparts.scaled_px(ARM_WALL_PX, base.shape[1])
    passable = bd & ~mingparts._dilate(~bd, g) if g > 0 else bd
    seeds = passable & (base[:, :, 3] == 0)
    if not seeds.any():
        return np.zeros(bd.shape, bool)
    reached = _reach(seeds, passable)
    for _ in range(g):
        reached = mingparts._dilate(reached, 1) & bd
    return reached


def _reach(seeds: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """The ``allowed`` pixels 4-neighbour joined to ``seeds`` (``seeds`` within ``allowed``).

    Grown step by step only in the box of the allowed pixels that are not seeds (outside it
    every allowed pixel is a seed already): much faster than labelling the whole canvas."""
    todo = allowed & ~seeds
    out = seeds.copy()
    if not todo.any():
        return out
    ys, xs = np.nonzero(todo)
    h, w = allowed.shape
    y0, y1 = max(0, ys.min() - 1), min(h, ys.max() + 2)
    x0, x1 = max(0, xs.min() - 1), min(w, xs.max() + 2)
    a = allowed[y0:y1, x0:x1]
    r = seeds[y0:y1, x0:x1].copy()
    while True:
        before = int(r.sum())
        for _ in range(16):
            g = r.copy()
            g[1:, :] |= r[:-1, :]
            g[:-1, :] |= r[1:, :]
            g[:, 1:] |= r[:, :-1]
            g[:, :-1] |= r[:, 1:]
            r = g & a
        if int(r.sum()) == before:
            break
    out[y0:y1, x0:x1] = r
    return out


def _clear_backdrop(cand: np.ndarray, base: np.ndarray, mask: np.ndarray,
                    seg: bool = False, range_s: np.ndarray | None = None) -> tuple[np.ndarray, int, np.ndarray]:
    """``seg``: the candidate's alpha comes from anime-seg (or was given), so it can be asked.
    ``range_s``: the old arm range (the 白抜き there is tied to what stays in it)."""
    out = compose.to_rgba(cand).copy()
    backdrop = arm_backdrop(out, base)
    inside = mask > 0
    new_area = inside & (base[:, :, 3] == 0)  # 元の絵で透明だった所（新しく腕が描かれる所）
    # 元の絵で透明だった所に新しく描かれた背景らしくない画素（上げた手の指先など）は、anime-seg が
    # 背景と判定しても見せる。ずれた小さな点は腕のレイヤーに入らない（layer_extent）
    drawn = new_area & ~backdrop_like(out)
    # 白い服（白い袖・白いシャツ・白い手袋）: anime-seg が前景と言う所は背景として消さない。新しく
    # 描かれた所も、元の腕の範囲（元の絵で不透明だった所）も同じ。元の腕の跡の白は anime-seg が
    # 背景と言うので、白の決まりで消える。anime-seg が無いときは白の決まりだけ
    keep = inside & (out[:, :, 3] >= SEG_FOREGROUND) if seg else np.zeros(drawn.shape, bool)
    out[:, :, 3][drawn] = 255
    clear = backdrop & inside & (out[:, :, 3] > 0) & ~keep
    out[:, :, 3][clear] = 0
    # 白抜きは、残した画素のすぐ横（ARM_EDGE_SOFT_PX）だけ。anime-seg がもともと透明にしていた背景の
    # 画素も同じ決まりで決める（どの絵も同じ式）
    gone = backdrop & inside & ~keep
    _soften_backdrop_edge(out, gone & new_area, inside, base.shape[1])
    if range_s is not None:
        # 元の絵で不透明だった所（腕が退いて背景になった所）も、腕のレイヤーに残る画素（元の腕の
        # 範囲の中で残した画素）のすぐ横だけ白抜きにする: 描き直しの薄い輪郭線が戻り、ふちが階段に
        # ならない。体のふちや、残した画素から離れた灰色の線（元の腕の跡）は戻さない
        anchors = inside & range_s & (out[:, :, 3] >= SEG_FOREGROUND)
        _soften_backdrop_edge(out, gone & ~new_area, inside, base.shape[1], anchors)
    return out, int((clear & (out[:, :, 3] == 0)).sum()), gone


def _soften_backdrop_edge(out: np.ndarray, clear: np.ndarray, inside: np.ndarray, width: int,
                          anchors: np.ndarray | None = None) -> int:
    """白抜き: the cleared pixels within ``ARM_EDGE_SOFT_PX`` of a kept pixel (the anti-aliasing
    of a line on the white backdrop) get back an alpha by how far they are from white,
    ``α = (255 - min(R, G, B)) / 255``, and the colour with the white taken out,
    ``F = 255 - (255 - C) / α``, so laid on white again they are the candidate's colour (within
    rounding). Changes ``out`` in place; returns how many cleared pixels got some alpha back."""
    s = mingparts.scaled_px(ARM_EDGE_SOFT_PX, width)
    kept = inside & (out[:, :, 3] >= SEG_FOREGROUND) if anchors is None else anchors  # what it is next to
    if s <= 0 or not kept.any() or not clear.any():
        return 0
    band = clear & mingparts._dilate(kept, s)
    c = out[:, :, :3][band].astype(np.float64)
    a = 255.0 - c.min(axis=1)  # 0..105: a backdrop pixel has min(R, G, B) >= ARM_BACKDROP_MIN
    a8 = np.rint(a).astype(np.uint8)
    on = a8 > 0
    f = np.zeros_like(c)
    f[on] = 255.0 - (255.0 - c[on]) * 255.0 / a8[on, None].astype(np.float64)
    rgb = out[:, :, :3][band]
    rgb[on] = np.rint(np.clip(f[on], 0, 255)).astype(np.uint8)
    out[:, :, :3][band] = rgb
    alpha = out[:, :, 3][band]
    alpha[on] = a8[on]
    out[:, :, 3][band] = alpha
    return int(on.sum())


def clear_white_backdrop(cand: np.ndarray, base: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """腕の候補の白い背景を透明にする: inside ``mask``, the ``arm_backdrop`` pixels become
    transparent and what was drawn over the base's background that is not background-like
    becomes opaque; the cleared pixels right next to what stays get a middle alpha (白抜き,
    ``_soften_backdrop_edge``). Outside the mask nothing changes. Returns ``(copy, pixels made
    fully transparent)``. The same rule for every picture. (Without anime-seg: ``arm_candidate``
    keeps the white drawn over the background only when it is given an anime-seg alpha.)"""
    out, n, _ = _clear_backdrop(cand, base, mask)
    return out, n


def arm_candidate(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, source: str,
                  range_s: np.ndarray | None = None) -> tuple[np.ndarray, int, np.ndarray]:
    """The arm candidate as it is pasted back: its anime-seg alpha (``source`` "anime-seg"/"backend"),
    or without the model ("base") opaque inside the mask, then ``clear_white_backdrop``
    (``range_s``: the old arm range, see ``_clear_backdrop``).
    Returns ``(rgba, pixels made transparent, the background judged inside the mask)``."""
    c = compose.to_rgba(cand).copy()
    if source == "base":  # no anime-seg: the white-backdrop rule alone decides inside the mask
        c[:, :, 3][mask > 0] = 255
    return _clear_backdrop(c, base, mask, seg=source != "base", range_s=range_s)


def seg_kept_white(raw: np.ndarray, used: np.ndarray, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The white anime-seg kept (bool): pixels the white-backdrop fill of the raw candidate reaches
    inside ``mask`` that are still opaque in ``used`` (after ``arm_candidate``)."""
    return arm_backdrop(compose.to_rgba(raw), base) & (mask > 0) & (compose.to_rgba(used)[:, :, 3] >= SEG_FOREGROUND)


def arm_trace(cand: np.ndarray, mask: np.ndarray, range_s: np.ndarray,
              seg_kept: np.ndarray | None = None) -> dict[str, Any]:
    """腕の跡のチェック: opaque, background-like pixels of the pasted candidate inside the old arm
    range that the white rule left. ``warn`` at ``ARM_TRACE_SHARE`` of the range or more.
    ``seg_kept`` (``seg_kept_white``): the white anime-seg called foreground (a white shirt) is not
    a trace; it is counted apart as ``seg_white_px``."""
    c = compose.to_rgba(cand)
    white = range_s & (mask > 0) & (c[:, :, 3] >= 128) & backdrop_like(c)
    kept = white & seg_kept if seg_kept is not None else np.zeros(white.shape, bool)
    px = int((white & ~kept).sum())
    share = px / max(1, int(range_s.sum()))
    return {"px": px, "share": round(share, 4), "warn": bool(share >= ARM_TRACE_SHARE),
            "seg_white_px": int(kept.sum())}


def new_arm_blob(base: np.ndarray, cand: np.ndarray, mask: np.ndarray, range_s: np.ndarray) -> np.ndarray:
    """The biggest 新しく描かれた腕らしいかたまり (bool): inside the redraw mask and away from the old
    arm range, opaque in ``cand`` (after ``clear_white_backdrop``) and changed by the same rule as
    the arm layer (``arm_changed``)."""
    cand = compose.to_rgba(cand)
    away = ~mingparts._dilate(range_s, mingparts.scaled_px(4, base.shape[1]))
    new = arm_changed(base, cand, mask) & (cand[:, :, 3] >= 128) & away
    if not new.any():
        return new
    lab, n = mingparts._components(new)
    return new & (lab == np.bincount(lab[new], minlength=n).argmax())


def new_arm_pixels(base: np.ndarray, cand: np.ndarray, mask: np.ndarray, range_s: np.ndarray) -> int:
    """Size of ``new_arm_blob``."""
    return int(new_arm_blob(base, cand, mask, range_s).sum())


def under_old_arm(base: np.ndarray, full: np.ndarray, range_s: np.ndarray) -> np.ndarray:
    """体の下 (bool, inside ``range_s``): the pixels of the old arm range that are not the new arm,
    by the same rule as ``new_arm``: the redraw did not change them (``shift_diff`` under
    ``EDGE_STEP``, as ``arm_changes``), e.g. the clothes next to the old arm that its range was
    grown over. Only opaque base pixels: they may then sit in two layers (the layer under the
    arms and 「基準絵のまま」) and still lay over each other byte for byte. The rest of the range
    is split by ``new_arm``."""
    same = shift_diff(full, base, mingparts.scaled_px(ARM_SHIFT_PX, base.shape[1])) < EDGE_STEP
    return range_s & same & (base[:, :, 3] == 255)


def kept_under(folder: str | Path, project: Project, ranges: dict[str, np.ndarray], base: np.ndarray,
               fulls: dict[tuple[str, str], np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Per arm slot with a pose: ``under_old_arm`` in EVERY made variant of it (bool). The hollowed
    base keeps these pixels (``layer_ranges``) and no pose layer holds them, so with any pose they
    show from the layer under the arms (「体」, ``sets.ming_stack``). 「基準絵のまま」 still holds
    them too (opaque: laid over each other byte for byte; with 「体」 off the old arm has no hole).
    Without a Ming split, or without a made variant: nothing."""
    out: dict[str, np.ndarray] = {}
    run = mingparts.load_current(folder, project.ming.swap_eyes_brows)
    if run is None:
        return out
    for s in project.slots:
        if not is_on_top(s.id) or not ranges[s.id].any():
            continue
        if mingarms.uses_ming(folder, project, run, s.id):
            continue  # the "ming" way cuts its own range (mingarms.arm_range)
        keep = None
        for v in s.variants:
            if v.id == "default":
                continue
            full = (fulls or {}).get((s.id, v.id))
            if full is None:
                p = variant_dir(folder, s.id, v.id) / "full.png"
                if not p.is_file():
                    continue
                full = compose.to_rgba(Image.open(p))
            k = under_old_arm(base, full, ranges[s.id])
            keep = k if keep is None else keep & k
        if keep is not None and keep.any():
            out[s.id] = keep
    return out


def arm_plans(folder: str | Path, project: Project, ranges: dict[str, np.ndarray],
              base: np.ndarray) -> dict[str, mingarms.ArmPlan]:
    """The arms made the "ming" way (``mingarms.plans``): their cut range and layers."""
    run = mingparts.load_current(folder, project.ming.swap_eyes_brows)
    return mingarms.plans(folder, project, run, base, ranges)


def layer_ranges(folder: str | Path, project: Project, ranges: dict[str, np.ndarray], base: np.ndarray,
                 fulls: dict[tuple[str, str], np.ndarray] | None = None,
                 plans: dict[str, mingarms.ArmPlan] | None = None) -> dict[str, np.ndarray]:
    """The ranges cut out of the base: ``ranges`` without ``kept_under`` (the hollowed base and the
    pose layers use these; 「基準絵のまま」 keeps the whole range). An arm made the "ming" way:
    its own range (``mingarms.arm_range``)."""
    keep = kept_under(folder, project, ranges, base, fulls)
    if plans is None:
        plans = arm_plans(folder, project, ranges, base)
    out = {sid: (r & ~keep[sid]) if sid in keep else r for sid, r in ranges.items()}
    for sid, plan in plans.items():
        out[sid] = plan.range
    return out


def arm_drawn(new_px: int, range_s: np.ndarray) -> bool:
    return new_px >= ARM_NEW_SHARE * max(1, int(range_s.sum()))


def variant_layers(folder: str | Path, project: Project, ranges: dict[str, np.ndarray],
                   base: np.ndarray, fulls: dict[tuple[str, str], np.ndarray] | None = None,
                   masks: dict[tuple[str, str], np.ndarray] | None = None,
                   only: dict[str, str] | None = None,
                   cut: dict[str, np.ndarray] | None = None,
                   ) -> tuple[dict[str, dict[str, np.ndarray]], dict[tuple[str, str], np.ndarray]]:
    """Every slot's layers ``{slot: {variant: rgba}}`` and the extents ``{(slot, variant): bool}``
    (``only``: just the chosen variant of each slot, 「基準絵のまま」 when missing).

    「基準絵のまま」 and every slot but the arms: the picture inside the range. An arm variant:
    ``layer_extent`` of its full picture (laid over the clothes).

    ``cut``: ``layer_ranges`` (made here when not given): the pose layers are cut by those, so the
    pixels the hollowed base keeps under an arm (``kept_under``) are in no pose layer."""
    layers: dict[str, dict[str, np.ndarray]] = {}
    extents: dict[tuple[str, str], np.ndarray] = {}
    plans = arm_plans(folder, project, ranges, base)
    if cut is None:
        cut = layer_ranges(folder, project, ranges, base, fulls, plans)
    body = None
    if any(is_on_top(s.id) for s in project.slots):
        body = arm_body(mingparts.load_current(folder, project.ming.swap_eyes_brows), base)
    for s in project.slots:
        r = cut[s.id]
        layers[s.id] = {}
        if s.id in plans:  # the "ming" way: Ming's arm layers as they are (mingarms)
            for v in s.variants:
                if only is not None and v.id != only.get(s.id, "default"):
                    continue
                img = plans[s.id].layers[v.id]
                layers[s.id][v.id] = img
                ext = img[:, :, 3] > 0
                extents[(s.id, v.id)] = (ext | r) if v.id == "default" else ext
            continue
        under = ranges[s.id] & ~r  # kept_under: stays in the base under the arm
        for v in s.variants:
            if only is not None and v.id != only.get(s.id, "default"):
                continue
            if v.id == "default":  # the whole range: kept_under too (opaque, the same bytes as under it)
                layers[s.id][v.id] = compose.default_layer(base, ranges[s.id])
                extents[(s.id, v.id)] = ranges[s.id]
                continue
            vdir = variant_dir(folder, s.id, v.id)
            full = (fulls or {}).get((s.id, v.id))
            if full is None:
                full = compose.to_rgba(Image.open(vdir / "full.png"))
            ext = r
            if is_on_top(s.id):
                mask = (masks or {}).get((s.id, v.id))
                if mask is None:
                    mask = compose.to_mask(Image.open(vdir / "mask.png"))
                above = above_arm(ranges, s.id)
                ext = layer_extent(base, full, mask, ranges[s.id], above, body) & ~under
                # the faded band starts at what the layer keeps of the range, never into the rest of it
                no_seam = ranges[s.id] & ~ext if above is None else above | (ranges[s.id] & ~ext)
                seam = arm_seam(full, base, ext, r & ext, no_seam)
                layers[s.id][v.id] = arm_layer(full, ext, r, seam)
                ext = ext | (seam > 0)  # the faded band lies over the body too
            else:
                layers[s.id][v.id] = compose.make_layer(full, ext)
            extents[(s.id, v.id)] = ext
    return layers, extents


def extent_overlaps(project: Project, extents: dict[tuple[str, str], np.ndarray]) -> list[compose.Overlap]:
    """Arm layers that would cover each other (右腕 and 左腕): every pair of their variants."""
    arms = [s for s in project.slots if is_on_top(s.id)]
    found: list[compose.Overlap] = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            for va in a.variants:
                for vb in b.variants:
                    for o in compose.find_overlaps({f"{a.id}/{va.id}": extents[(a.id, va.id)],
                                                    f"{b.id}/{vb.id}": extents[(b.id, vb.id)]}):
                        found.append(o)
    return found


def cut_variants(folder: str | Path, project: Project, ranges: dict[str, np.ndarray]) -> list[str]:
    """Variants whose mask has CLIP_SHARE or more outside the export range (the PSD layer cuts them).
    An arm is laid over the clothes: only what its redraw changed and its layer leaves out counts."""
    out = []
    base = load_base(folder)
    run = mingparts.load_current(folder, project.ming.swap_eyes_brows)
    body = arm_body(run, base)
    for sid, v, mask, full in _variant_files(folder, project):
        n = int(mask.sum())
        if mingarms.uses_ming(folder, project, run, sid):
            continue  # the "ming" way: the layer is Ming's arm, nothing is cut from a redraw
        if is_on_top(sid):
            ext = layer_extent(base, full, mask, ranges[sid], above_arm(ranges, sid), body)
            # over the body the layer under the arms shows the base (the clothes merely repainted
            # stay out on purpose, new_arm): only what was drawn over the background is lost
            drawn = (full[:, :, 3] > 0) & (base[:, :, 3] == 0)
            lost = int((arm_changed(base, full, mask) & ~ext & drawn).sum())
        else:
            lost = int((mask & ~ranges[sid]).sum())
        if n and lost >= CLIP_SHARE * n:
            out.append(f"{project.slot(sid).label} の差分 {v.label} は書き出しで切れます（{lost} 画素）")
    return out


def edge_variants(folder: str | Path, project: Project) -> list[str]:
    """Variants whose redraw changed pixels on the rim of its mask or on the canvas edge:
    the redraw may have been cut there."""
    base = load_base(folder)
    out = []
    for sid, v, mask, full in _variant_files(folder, project):
        if mask.shape != base.shape[:2]:
            continue
        pad = np.pad(mask, 1, constant_values=False)
        inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        rim = mask & ~inner  # next to a pixel outside the mask, or on the canvas edge
        n = int(rim.sum())
        changed = np.abs(full.astype(np.int16) - base.astype(np.int16)).max(axis=2) >= EDGE_STEP
        hit = int((rim & changed).sum())
        if n and hit >= max(EDGE_MIN, EDGE_SHARE * n):
            out.append(f"{project.slot(sid).label} の差分 {v.label} は切れているかもしれません"
                       "（範囲を広げるか、塗り足してください）")
    return out


def range_changed_variants(folder: str | Path, project: Project, ranges: dict[str, np.ndarray]) -> list[str]:
    """Variants ("slot/variant") whose slot range is now wider than the mask they were
    redrawn with: the redraw covers only part of the new range, so 作り直し推奨."""
    out = []
    for sid, v, mask, _ in _variant_files(folder, project):
        r = ranges[sid]
        new = int((r & ~mask).sum())
        if new >= max(RANGE_CHANGED_MIN, CLIP_SHARE * int(r.sum())):
            out.append(f"{sid}/{v.id}")
    return out


def rebuild_layers(folder: str | Path, project: Project) -> dict[str, np.ndarray]:
    """Write ``layer.png`` for every variant. Stops on any range overlap (R2.3).
    Returns the ranges the layers were cut by (``layer_ranges``: cut those out of the base)."""
    folder = Path(folder)
    ranges = slot_ranges(folder, project)
    compose.require_no_overlap(ranges)
    base = load_base(folder)
    cut = layer_ranges(folder, project, ranges, base)
    layers, extents = variant_layers(folder, project, ranges, base, cut=cut)
    over = extent_overlaps(project, extents)
    # shortcut: arm_plans runs twice here (layer_ranges and variant_layers); a few seconds per export
    if over:
        raise compose.OverlapError(over)
    for s in project.slots:
        for v in s.variants:
            _save_png(compose.to_image(layers[s.id][v.id]), variant_dir(folder, s.id, v.id) / "layer.png")
    return cut
