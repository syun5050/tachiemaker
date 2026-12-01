"""Task 9: register exchangeable parts on the common canvas.

Sources are either painted full-canvas RGBA files or full-body candidates with
a same-size grayscale mask. Arms use the shoulder anchor, ornaments the hair
marker, and faces a stored base mask plus two eye points. Every material,
effective mask, source hash, placement offset and face transform is saved in
review/parts.json so the same pixels can be reproduced.

Outputs are runs/<run_id>/review/parts.json, review/parts/<slot>/<option>.png,
review/masks/<...>.png and review/preview/parts_<bg>.png. The task-5 review
state is runs/<run_id>/review.state.json; it is separate from plan, import and
matte state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .dataset import atomic_write_text
from .export import PartAssets
from .jobs import (
    Job,
    JobInterrupted,
    OutputRef,
    PIPELINE_VERSION,
    PartsSnapshot,
    ProjectBusyError,
    ProjectLock,
    atomic_write_json,
    fingerprint,
    sha256_file,
    sha256_json,
    utc_now,
)
from .schema import NONE_OPTION, SLOT_ORDER, PartSet, load_partset, validate_id

REVIEW_STATE_NAME = "review.state.json"
REVIEW_VERSION = "review-v1"
REVIEW_DIR = "review"
PARTS_MANIFEST_NAME = "parts.json"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
BACKGROUNDS = {"white": (255, 255, 255), "black": (0, 0, 0)}
Point = tuple[int, int]


class ReviewError(ValueError):
    pass


class ReviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema: Literal[1] = 1
    partset: str
    references: "ReviewReferences"
    fixed: dict[str, "MaterialSpec"] = Field(default_factory=dict)
    options: list["MaterialSpec"]
    face: "FaceConfig | None" = None


class ReviewReferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canvas: Point
    ground: Point
    neck: Point
    shoulders: dict[str, Point]
    face: Point
    ornament: Point

    @model_validator(mode="after")
    def _check(self) -> "ReviewReferences":
        if self.canvas[0] <= 0 or self.canvas[1] <= 0:
            raise ValueError("キャンバス寸法が不正です")
        if set(self.shoulders) != {"left", "right"}:
            raise ValueError("肩の基準は left/right の両方が必要です")
        return self


class Anchor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Point
    canvas: Point


class MaterialSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: str | None = None
    option: str | None = None
    image: str | None = None
    source: str | None = None
    mask: str | None = None
    mask_correction: str | None = None
    anchor: Anchor | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "MaterialSpec":
        has_image = self.image is not None
        has_source = self.source is not None
        if has_image == has_source:
            raise ValueError("image か source のどちらか一方が必要です")
        if has_source:
            if self.mask is None or self.anchor is None:
                raise ValueError("source には mask と anchor が必要です")
        elif self.mask is not None or self.mask_correction is not None or self.anchor is not None:
            raise ValueError("external image には mask/anchor を指定できません")
        if self.mask_correction is not None and self.mask is None:
            raise ValueError("mask_correction には mask が必要です")
        return self

    @property
    def key(self) -> str:
        if self.slot is not None:
            return f"{self.slot}:{self.option}"
        return "fixed"


class FaceExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    mask: str
    mask_correction: str | None = None
    points: tuple[Point, Point]


class FaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base: str = "neutral"
    base_mask: str
    base_points: tuple[Point, Point]
    expressions: dict[str, FaceExpression] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "FaceConfig":
        a, b = self.base_points
        if a == b:
            raise ValueError("顔の対応点 2 点が同じです")
        return self


class MaterialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    slot: str | None = None
    option: str | None = None
    fixed: str | None = None
    kind: Literal["external", "extracted", "face_expression"]
    image: str
    sha256: str
    width: int
    height: int
    source: str | None = None
    source_sha256: str | None = None
    mask: str | None = None
    mask_sha256: str | None = None
    mask_base: str | None = None
    mask_correction: str | None = None
    anchor: Anchor | None = None
    offset: tuple[int, int] | None = None
    points: dict[str, Any] | None = None
    transform: list[float] | None = None
    note: str | None = None


class FaceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_option: str
    base_mask: str
    base_mask_sha256: str
    base_points: tuple[Point, Point]
    expressions: dict[str, dict[str, Any]]


class PartsManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema: int = 1
    set_id: str
    canvas: Point
    partset: str
    partset_sha256: str
    references: ReviewReferences
    options: dict[str, MaterialRecord]
    fixed: dict[str, MaterialRecord]
    face: FaceManifest | None = None
    snapshot: dict[str, Any] | None = None
    created_at: str
    fingerprint: str


@dataclass
class ReviewResult:
    manifest: PartsManifest
    manifest_path: Path
    state_path: Path
    reused: bool
    repaired_outputs: list[str]
    job_status: str = "completed"


class _Paths:
    def __init__(self, project: Path, config_path: Path):
        self.project = project
        self.config_path = config_path

    def resolve(self, value: str, what: str) -> Path:
        path = Path(value.replace("\\", "/"))
        if path.is_absolute() or any(p == ".." for p in path.parts):
            raise ReviewError(f"{what} はプロジェクトからの相対パスにしてください: {value}")
        resolved = (self.project / path).resolve()
        try:
            resolved.relative_to(self.project.resolve())
        except ValueError as exc:
            raise ReviewError(f"{what} がプロジェクトの外を指しています: {value}") from exc
        return resolved


def _load_rgba(path: Path, what: str) -> Image.Image:
    if not path.is_file():
        raise ReviewError(f"{what} がありません: {path}")
    try:
        with Image.open(path) as source:
            image = source.convert("RGBA")
            image.load()
            return image
    except (OSError, ValueError) as exc:
        raise ReviewError(f"{what} を読めません: {path}: {exc}") from exc


def _load_mask(path: Path, size: tuple[int, int], what: str) -> np.ndarray:
    if not path.is_file():
        raise ReviewError(f"{what} がありません: {path}")
    try:
        with Image.open(path) as source:
            mask = source.convert("L")
            if mask.size != size:
                raise ReviewError(
                    f"{what} の寸法 {mask.size} が元画像 {size} と違います: {path}"
                )
            return np.asarray(mask, dtype=np.uint8).copy()
    except ReviewError:
        raise
    except (OSError, ValueError) as exc:
        raise ReviewError(f"{what} を読めません: {path}: {exc}") from exc


def _effective_mask(
    base: np.ndarray, correction: np.ndarray | None, what: str
) -> np.ndarray:
    if correction is None:
        return base
    if correction.shape != base.shape:
        raise ReviewError(f"{what} のマスク寸法が揃っていません")
    return np.maximum(base, correction)


def _place_rgba(
    source: Image.Image,
    source_mask: np.ndarray,
    canvas_size: tuple[int, int],
    offset: tuple[int, int],
) -> Image.Image:
    src = np.asarray(source.convert("RGBA"), dtype=np.uint8).copy()
    alpha = (
        src[..., 3].astype(np.uint16) * source_mask.astype(np.uint16) // 255
    ).astype(np.uint8)
    src[..., 3] = alpha
    width, height = canvas_size
    out = np.zeros((height, width, 4), dtype=np.uint8)
    dx, dy = offset
    x0 = max(0, dx)
    y0 = max(0, dy)
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    copy_w = min(src.shape[1] - sx0, width - x0)
    copy_h = min(src.shape[0] - sy0, height - y0)
    if copy_w > 0 and copy_h > 0:
        out[y0 : y0 + copy_h, x0 : x0 + copy_w, :] = src[
            sy0 : sy0 + copy_h, sx0 : sx0 + copy_w, :
        ]
    return Image.fromarray(out, "RGBA")


def _place_mask(
    mask: np.ndarray, canvas_size: tuple[int, int], offset: tuple[int, int]
) -> Image.Image:
    width, height = canvas_size
    out = np.zeros((height, width), dtype=np.uint8)
    dx, dy = offset
    x0 = max(0, dx)
    y0 = max(0, dy)
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    copy_w = min(mask.shape[1] - sx0, width - x0)
    copy_h = min(mask.shape[0] - sy0, height - y0)
    if copy_w > 0 and copy_h > 0:
        out[y0 : y0 + copy_h, x0 : x0 + copy_w] = mask[
            sy0 : sy0 + copy_h, sx0 : sx0 + copy_w
        ]
    return Image.fromarray(out, "L")


def _save_png_atomic(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _transform_from_points(
    source: tuple[Point, Point], target: tuple[Point, Point]
) -> tuple[list[float], list[float]]:
    p1, p2 = (np.asarray(source[0], dtype=np.float64), np.asarray(source[1], dtype=np.float64))
    q1, q2 = (np.asarray(target[0], dtype=np.float64), np.asarray(target[1], dtype=np.float64))
    d = p2 - p1
    D = q2 - q1
    nd = float(np.hypot(*d))
    nD = float(np.hypot(*D))
    if nd == 0 or nD == 0:
        raise ReviewError("顔の対応点 2 点が同じです")
    scale = nD / nd
    angle = math.atan2(D[1], D[0]) - math.atan2(d[1], d[0])
    ca, sa = math.cos(angle), math.sin(angle)
    a = scale * ca
    b = -scale * sa
    d2 = scale * sa
    e = scale * ca
    tx = q1[0] - (a * p1[0] + b * p1[1])
    ty = q1[1] - (d2 * p1[0] + e * p1[1])
    det = a * e - b * d2
    if abs(det) < 1e-12:
        raise ReviewError("顔の対応点から変換を作れません")
    inv = [
        e / det,
        -b / det,
        (b * ty - e * tx) / det,
        -d2 / det,
        a / det,
        (d2 * tx - a * ty) / det,
    ]
    return [a, b, d2, e, tx, ty], inv


def _face_expression(
    base_face: Image.Image,
    base_mask: np.ndarray,
    source: Image.Image,
    features_mask: np.ndarray,
    source_points: tuple[Point, Point],
    base_points: tuple[Point, Point],
) -> tuple[Image.Image, list[float], list[float]]:
    forward, inv = _transform_from_points(source_points, base_points)
    size = base_face.size
    warped = source.convert("RGBA").transform(
        size, Image.Transform.AFFINE, inv, resample=Image.Resampling.BILINEAR
    )
    warped_mask = Image.fromarray(features_mask, "L").transform(
        size, Image.Transform.AFFINE, inv, resample=Image.Resampling.BILINEAR
    )
    src = np.asarray(warped, dtype=np.float64) / 255.0
    fm = np.asarray(warped_mask, dtype=np.float64) / 255.0
    base = np.asarray(base_face.convert("RGBA"), dtype=np.float64) / 255.0
    bm = base_mask.astype(np.float64) / 255.0
    base_alpha = base[:, :, 3]
    region = np.minimum(fm, bm) * base_alpha
    out = base.copy()
    for c in range(3):
        out[:, :, c] = base[:, :, c] * (1.0 - region) + src[:, :, c] * region
    out[:, :, 3] = base_alpha
    result = Image.fromarray(
        np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA"
    )
    return result, forward, inv


def _material_record(
    key: str,
    image: str,
    path: Path,
    kind: Literal["external", "extracted", "face_expression"],
    *,
    slot: str | None = None,
    option: str | None = None,
    fixed: str | None = None,
    source: str | None = None,
    source_sha256: str | None = None,
    mask: str | None = None,
    mask_sha256: str | None = None,
    mask_base: str | None = None,
    mask_correction: str | None = None,
    anchor: Anchor | None = None,
    offset: tuple[int, int] | None = None,
    points: dict[str, Any] | None = None,
    transform: list[float] | None = None,
    note: str | None = None,
) -> MaterialRecord:
    with Image.open(path) as opened:
        width, height = opened.size
    return MaterialRecord(
        key=key,
        slot=slot,
        option=option,
        fixed=fixed,
        kind=kind,
        image=image,
        sha256=sha256_file(path),
        width=width,
        height=height,
        source=source,
        source_sha256=source_sha256,
        mask=mask,
        mask_sha256=mask_sha256,
        mask_base=mask_base,
        mask_correction=mask_correction,
        anchor=anchor,
        offset=offset,
        points=points,
        transform=transform,
        note=note,
    )


def _preview_sheet(
    materials: dict[str, MaterialRecord],
    run_dir: Path,
    output: Path,
    background: tuple[int, int, int],
) -> None:
    if not materials:
        return
    thumb_w, thumb_h = 160, 240
    cols = min(4, len(materials))
    rows = (len(materials) + cols - 1) // cols
    gap = 12
    label_h = 24
    cell_h = thumb_h + label_h
    sheet = Image.new(
        "RGB",
        (cols * (thumb_w + gap) + gap, rows * (cell_h + gap) + gap),
        background,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    for index, record in enumerate(materials.values()):
        with Image.open(run_dir / record.image) as raw:
            asset = raw.convert("RGBA")
            asset.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = gap + (index % cols) * (thumb_w + gap)
        y = gap + (index // cols) * (cell_h + gap)
        base = Image.new("RGBA", (thumb_w, thumb_h), background + (255,))
        base.alpha_composite(asset, ((thumb_w - asset.width) // 2, (thumb_h - asset.height) // 2))
        sheet.paste(base.convert("RGB"), (x, y + label_h))
        draw.text((x + 4, y + 4), record.key, fill=(0, 0, 0) if background[0] > 128 else (255, 255, 255), font=font)
    _save_png_atomic(sheet, output)


def review_parts(
    project_dir: str | Path,
    run_id: str,
    config_path: str | Path,
    stop_after: str | None = None,
    command: str | None = None,
) -> ReviewResult:
    project_dir = Path(project_dir).resolve()
    validate_id(run_id, "run ID")
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ReviewError(f"review 設定がありません: {config_path}")
    try:
        config = ReviewConfig.model_validate_json(
            config_path.read_text(encoding="utf-8-sig")
        )
    except ValueError as exc:
        raise ReviewError(f"review 設定が不正です: {exc}") from exc
    paths = _Paths(project_dir, config_path)
    partset_path = paths.resolve(config.partset, "部位セット")
    partset = load_partset(partset_path)
    canvas = (partset.canvas.width, partset.canvas.height)
    if config.references.canvas != canvas:
        raise ReviewError(
            f"基準キャンバス {config.references.canvas} が部位セット {canvas} と違います"
        )
    run_dir = project_dir / "runs" / run_id
    review_dir = run_dir / REVIEW_DIR
    state_path = run_dir / REVIEW_STATE_NAME
    manifest_path = review_dir / PARTS_MANIFEST_NAME

    # Resolve and validate every path before creating a state or writing.
    option_keys: set[str] = set()
    image_options = {
        f"{slot.id}:{opt.id}"
        for slot in partset.slots
        for opt in slot.image_options()
    }
    face_options: set[str] = set()
    if config.face:
        face_options = {config.face.base, *config.face.expressions}
        if not face_options <= {
            opt.id for opt in partset.slot("face").options
        }:
            raise ReviewError(
                f"顔の選択肢が部位セットにありません: {sorted(face_options)}"
            )
    material_by_key: dict[str, MaterialSpec] = {}
    for spec in config.options:
        if spec.slot is None or spec.option is None:
            raise ReviewError("options には slot と option が必要です")
        if spec.slot not in SLOT_ORDER:
            raise ReviewError(f"未知の部位 ID です: {spec.slot}")
        try:
            partset.slot(spec.slot).option(spec.option)
        except KeyError as exc:
            raise ReviewError(f"未知の部位・選択肢です: {spec.slot}:{spec.option}") from exc
        key = f"{spec.slot}:{spec.option}"
        if key in material_by_key:
            raise ReviewError(f"同じ部位・選択肢が重複しています: {key}")
        material_by_key[key] = spec
        option_keys.add(key)
    missing = sorted(image_options - option_keys - {f"face:{e}" for e in face_options if e != config.face.base} if config.face else image_options - option_keys)
    if missing:
        raise ReviewError(f"画像を持つ選択肢が登録されていません: {missing}")
    fixed_ids = {f.id for f in partset.fixed}
    if set(config.fixed) != fixed_ids:
        raise ReviewError(
            f"固定レイヤーの登録が揃っていません: 設定 {sorted(config.fixed)} / 必要 {sorted(fixed_ids)}"
        )

    # Load and hash input materials once for the state fingerprint.
    material_hashes: dict[str, Any] = {}
    for key, spec in material_by_key.items():
        entry: dict[str, Any] = {"image": spec.image, "source": spec.source, "anchor": spec.anchor.model_dump() if spec.anchor else None}
        if spec.image:
            entry["sha256"] = sha256_file(paths.resolve(spec.image, "画像"))
        if spec.source:
            entry["source_sha256"] = sha256_file(paths.resolve(spec.source, "候補画像"))
            entry["mask_sha256"] = sha256_file(paths.resolve(spec.mask or "", "マスク"))
            if spec.mask_correction:
                entry["mask_correction_sha256"] = sha256_file(paths.resolve(spec.mask_correction, "マスク修正"))
        material_hashes[key] = entry
    fixed_hashes: dict[str, Any] = {}
    for key, spec in config.fixed.items():
        entry = {"image": spec.image, "source": spec.source}
        if spec.image:
            entry["sha256"] = sha256_file(paths.resolve(spec.image, "固定画像"))
        if spec.source:
            entry["source_sha256"] = sha256_file(paths.resolve(spec.source, "固定候補"))
            entry["mask_sha256"] = sha256_file(paths.resolve(spec.mask or "", "固定マスク"))
        fixed_hashes[key] = entry
    face_hash: dict[str, Any] | None = None
    if config.face:
        face_hash = {
            "base": config.face.base,
            "base_mask": sha256_file(paths.resolve(config.face.base_mask, "顔基準マスク")),
            "base_points": config.face.base_points,
            "expressions": {
                name: {
                    "source_sha256": sha256_file(paths.resolve(expr.source, "表情候補")),
                    "mask_sha256": sha256_file(paths.resolve(expr.mask, "表情マスク")),
                    "points": expr.points,
                }
                for name, expr in config.face.expressions.items()
            },
        }
    input_hash = fingerprint(
        PIPELINE_VERSION,
        REVIEW_VERSION,
        "review",
        sha256_file(partset_path),
        sha256_file(config_path),
        config.references.model_dump(mode="json"),
        material_hashes,
        fixed_hashes,
        face_hash,
    )
    settings_hash = sha256_json({"version": "review-v1", "run_id": run_id})

    with ProjectLock(project_dir):
        job = Job.open(
            state_path,
            job_id=f"review:{run_id}",
            kind="review",
            command=command or "review",
        )
        job.start()
        try:
            if job.stage_valid("review", input_hash):
                manifest = PartsManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8-sig")
                )
                job.finish()
                return ReviewResult(
                    manifest=manifest,
                    manifest_path=manifest_path,
                    state_path=state_path,
                    reused=True,
                    repaired_outputs=[],
                )
            repaired: list[str] = []
            if job.has_stage("review") and job.stage_input("review") == input_hash:
                repaired = job.invalid_outputs("review")
            job.begin_stage("review", input_hash, settings_hash)

            options: dict[str, MaterialRecord] = {}
            fixed: dict[str, MaterialRecord] = {}
            face_manifest: FaceManifest | None = None

            def process_material(spec: MaterialSpec, key: str, slot: str | None, option: str | None, fixed_id: str | None) -> MaterialRecord:
                if spec.image:
                    src_path = paths.resolve(spec.image, "画像")
                    image = _load_rgba(src_path, "画像")
                    if image.size != canvas:
                        raise ReviewError(f"{key} の画像寸法 {image.size} がキャンバス {canvas} と違います")
                    out_rel = (
                        f"{REVIEW_DIR}/parts/{slot}/{option}.png"
                        if slot is not None
                        else f"{REVIEW_DIR}/parts/fixed/{fixed_id}.png"
                    )
                    out_path = run_dir / out_rel
                    _save_png_atomic(image, out_path)
                    return _material_record(
                        key, out_rel, out_path, "external",
                        slot=slot, option=option, fixed=fixed_id,
                        source=spec.image, source_sha256=sha256_file(src_path),
                        note=spec.note,
                    )
                source_path = paths.resolve(spec.source or "", "候補画像")
                mask_path = paths.resolve(spec.mask or "", "マスク")
                source = _load_rgba(source_path, "候補画像")
                base_mask = _load_mask(mask_path, source.size, "マスク")
                correction = (
                    _load_mask(paths.resolve(spec.mask_correction, "マスク修正"), source.size, "マスク修正")
                    if spec.mask_correction
                    else None
                )
                effective = _effective_mask(base_mask, correction, key)
                assert spec.anchor is not None
                offset = (
                    spec.anchor.canvas[0] - spec.anchor.source[0],
                    spec.anchor.canvas[1] - spec.anchor.source[1],
                )
                placed = _place_rgba(source, effective, canvas, offset)
                out_rel = (
                    f"{REVIEW_DIR}/parts/{slot}/{option}.png"
                    if slot is not None
                    else f"{REVIEW_DIR}/parts/fixed/{fixed_id}.png"
                )
                out_path = run_dir / out_rel
                _save_png_atomic(placed, out_path)
                mask_rel = f"{REVIEW_DIR}/masks/{key.replace(':', '_')}.png"
                mask_out = run_dir / mask_rel
                _save_png_atomic(_place_mask(effective, canvas, offset), mask_out)
                return _material_record(
                    key, out_rel, out_path, "extracted",
                    slot=slot, option=option, fixed=fixed_id,
                    source=spec.source,
                    source_sha256=sha256_file(source_path),
                    mask=mask_rel, mask_sha256=sha256_file(mask_out),
                    mask_base=spec.mask, mask_correction=spec.mask_correction,
                    anchor=spec.anchor, offset=offset, note=spec.note,
                )

            if config.face:
                base_spec = material_by_key.get(f"face:{config.face.base}")
                if base_spec is None:
                    raise ReviewError(f"顔の基準素材が options にありません: {config.face.base}")
                base_record = process_material(
                    base_spec,
                    f"face:{config.face.base}",
                    "face",
                    config.face.base,
                    None,
                )
                options[f"face:{config.face.base}"] = base_record
                base_image = _load_rgba(
                    run_dir / base_record.image, "顔基準"
                )
                if base_image.size != canvas:
                    raise ReviewError("顔基準の寸法がキャンバスと違います")
                base_mask = _load_mask(
                    paths.resolve(config.face.base_mask, "顔基準マスク"),
                    canvas,
                    "顔基準マスク",
                )
                for name in sorted(face_options - {config.face.base}):
                    expr = config.face.expressions[name]
                    expr_source = _load_rgba(
                        paths.resolve(expr.source, "表情候補"), "表情候補"
                    )
                    expr_mask = _load_mask(
                        paths.resolve(expr.mask, "表情マスク"),
                        expr_source.size,
                        "表情マスク",
                    )
                    if expr.mask_correction:
                        expr_mask = _effective_mask(
                            expr_mask,
                            _load_mask(
                                paths.resolve(
                                    expr.mask_correction, "表情マスク修正"
                                ),
                                expr_source.size,
                                "表情マスク修正",
                            ),
                            name,
                        )
                    mask_rel = f"{REVIEW_DIR}/masks/face_{name}_features.png"
                    mask_path = run_dir / mask_rel
                    _save_png_atomic(Image.fromarray(expr_mask, "L"), mask_path)
                    result, forward, inv = _face_expression(
                        base_image,
                        base_mask,
                        expr_source,
                        expr_mask,
                        expr.points,
                        config.face.base_points,
                    )
                    out_rel = f"{REVIEW_DIR}/parts/face/{name}.png"
                    out_path = run_dir / out_rel
                    _save_png_atomic(result, out_path)
                    options[f"face:{name}"] = _material_record(
                        f"face:{name}",
                        out_rel,
                        out_path,
                        "face_expression",
                        slot="face",
                        option=name,
                        source=expr.source,
                        source_sha256=sha256_file(
                            paths.resolve(expr.source, "表情候補")
                        ),
                        mask=mask_rel,
                        mask_sha256=sha256_file(mask_path),
                        points={
                            "base": config.face.base_points,
                            "source": expr.points,
                            "base_mask": config.face.base_mask,
                        },
                        transform=forward,
                    )
                face_manifest = FaceManifest(
                    base_option=config.face.base,
                    base_mask=config.face.base_mask,
                    base_mask_sha256=sha256_file(
                        paths.resolve(config.face.base_mask, "顔基準マスク")
                    ),
                    base_points=config.face.base_points,
                    expressions={
                        name: {
                            "source": config.face.expressions[name].source,
                            "mask": options[f"face:{name}"].mask,
                            "mask_sha256": options[f"face:{name}"].mask_sha256,
                            "points": config.face.expressions[name].points,
                            "transform": options[f"face:{name}"].transform,
                        }
                        for name in sorted(face_options - {config.face.base})
                    },
                )

            for spec in config.options:
                key = f"{spec.slot}:{spec.option}"
                if config.face and key.startswith("face:"):
                    continue
                options[key] = process_material(spec, key, spec.slot, spec.option, None)
            for key, spec in config.fixed.items():
                fixed[key] = process_material(spec, key, None, None, key)

            # Save effective face base mask for replay and the manifest.
            if config.face:
                face_mask_rel = f"{REVIEW_DIR}/masks/face_base.png"
                face_mask_path = run_dir / face_mask_rel
                _save_png_atomic(
                    Image.fromarray(
                        _load_mask(
                            paths.resolve(config.face.base_mask, "顔基準マスク"),
                            canvas, "顔基準マスク",
                        ), "L"
                    ),
                    face_mask_path,
                )
                face_manifest = face_manifest.model_copy(
                    update={"base_mask": face_mask_rel, "base_mask_sha256": sha256_file(face_mask_path)}
                )

            preview_dir = review_dir / "preview"
            _preview_sheet(options, run_dir, preview_dir / "parts_white.png", (255, 255, 255))
            _preview_sheet(options, run_dir, preview_dir / "parts_black.png", (0, 0, 0))

            snapshot = PartsSnapshot.from_partset(
                partset,
                option_materials={k: v.sha256 for k, v in options.items()},
                fixed_materials={k: v.sha256 for k, v in fixed.items()},
            )
            fingerprint_value = fingerprint(
                PIPELINE_VERSION, "review-manifest", partset.set_id,
                sha256_file(partset_path), config.references.model_dump(mode="json"),
                {k: v.model_dump(mode="json") for k, v in sorted(options.items())},
                {k: v.model_dump(mode="json") for k, v in sorted(fixed.items())},
                face_manifest.model_dump(mode="json") if face_manifest else None,
            )
            manifest = PartsManifest(
                set_id=partset.set_id,
                canvas=canvas,
                partset=config.partset,
                partset_sha256=sha256_file(partset_path),
                references=config.references,
                options=options,
                fixed=fixed,
                face=face_manifest,
                snapshot=snapshot.model_dump(mode="json"),
                created_at=utc_now(),
                fingerprint=fingerprint_value,
            )
            atomic_write_json(manifest_path, manifest.model_dump(mode="json"))
            outputs: list[OutputRef] = [OutputRef.from_path(manifest_path, run_dir)]
            for record in list(options.values()) + list(fixed.values()):
                outputs.append(OutputRef.from_path(run_dir / record.image, run_dir))
                if record.mask:
                    outputs.append(OutputRef.from_path(run_dir / record.mask, run_dir))
            if config.face:
                outputs.append(OutputRef.from_path(face_mask_path, run_dir))
            for name in ("parts_white.png", "parts_black.png"):
                path = preview_dir / name
                if path.is_file():
                    outputs.append(OutputRef.from_path(path, run_dir))
            job.complete_stage("review", outputs)
            job.raise_if_stop(stop_after, "review")
            job.finish()
            return ReviewResult(
                manifest=manifest,
                manifest_path=manifest_path,
                state_path=state_path,
                reused=False,
                repaired_outputs=repaired,
            )
        except JobInterrupted:
            raise
        except Exception as exc:
            if job.has_stage("review") and job.stage_status("review") == "running":
                job.fail_stage("review", exc)
            else:
                job.begin_stage("review", input_hash, settings_hash)
                job.fail_stage("review", exc)
            raise


def load_reviewed_assets(manifest_path: str | Path, partset: PartSet) -> tuple[PartAssets, PartsManifest]:
    manifest_path = Path(manifest_path)
    manifest = PartsManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8-sig")
    )
    run_dir = manifest_path.parent.parent
    options: dict[tuple[str, str], Image.Image] = {}
    for key, record in manifest.options.items():
        slot, option = key.split(":", 1)
        if option == NONE_OPTION:
            continue
        with Image.open(run_dir / record.image) as source:
            options[(slot, option)] = source.convert("RGBA").copy()
    fixed = {}
    for key, record in manifest.fixed.items():
        with Image.open(run_dir / record.image) as source:
            fixed[key] = source.convert("RGBA").copy()
    return PartAssets(options=options, fixed=fixed), manifest


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.review",
        description="共通キャンバスに交換用パーツを登録します。",
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", default="review")
    parser.add_argument("--config", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    command = "python -m tachiemaker.cli review " + " ".join(argv)
    try:
        result = review_parts(
            args.project, args.run_id, args.config, command=command
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except ReviewError as exc:
        print(f"review できません: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"review できません: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(result.manifest_path.read_text(encoding="utf-8"), end="")
        return 0
    if result.reused:
        print("再利用: review")
    if result.repaired_outputs:
        print("前回の出力異常を検出: " + "、".join(result.repaired_outputs))
    print(f"set: {result.manifest.set_id} canvas: {result.manifest.canvas}")
    for key, record in result.manifest.options.items():
        print(f"{key:<24} {record.kind:<15} {record.image}  {record.sha256[:12]}")
    for key, record in result.manifest.fixed.items():
        print(f"fixed/{key:<18} {record.kind:<15} {record.image}  {record.sha256[:12]}")
    if result.manifest.face:
        print(f"face base: {result.manifest.face.base_option} points: {result.manifest.face.base_points}")
    print(f"parts.json: {result.manifest_path}")
    print(f"状態: {result.state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
