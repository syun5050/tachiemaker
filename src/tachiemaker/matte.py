"""Task 8: CPU background separation and alpha inspection.

The model is skytnt/anime-seg isnetis.onnx at a fixed revision. The file
SHA-256 is verified before a session is created. RGB and fully opaque inputs
are letterboxed into the model input shape without changing the aspect ratio;
the mask is cropped and resized back to the original pixel size. Inputs with
valid existing transparency keep their alpha exactly.

The batched job lives at runs/<run_id>/matte.state.json. Inputs are the task 7
import results (raw/ and parts/). The job records one JSONL row per input,
writes matte/ PNGs and white/black/compare previews, and treats an all
transparent input or an all opaque estimated result as a failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict

from .dataset import atomic_write_text
from .jobs import (
    Job,
    JobInterrupted,
    OutputRef,
    PIPELINE_VERSION,
    ProjectBusyError,
    ProjectLock,
    fingerprint,
    sha256_bytes,
    sha256_file,
    sha256_json,
    utc_now,
)
from .schema import validate_id

MODEL_REPO = "skytnt/anime-seg"
MODEL_REVISION = "976cbb9ba61600e0993d1ee2a8a247ae05d183ee"
MODEL_FILE = "isnetis.onnx"
MODEL_SHA256 = (
    "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99"
)
MODEL_LICENSE = "Apache-2.0"
MODEL_SIZE = 176069933
MODEL_DEFAULT = Path("models") / "anime-seg" / MODEL_FILE
MODEL_URL = (
    "https://huggingface.co/"
    f"{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}"
)

MATTE_STATE_NAME = "matte.state.json"
MATTE_JSONL_NAME = "matte.jsonl"
MATTE_DIR = "matte"
PREVIEW_DIR = "preview"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class MatteModelError(ValueError):
    def __init__(self, message: str):
        super().__init__(
            f"{message}\n"
            f"取得先: {MODEL_URL}\n"
            f"revision: {MODEL_REVISION}\n"
            f"SHA-256: {MODEL_SHA256}\n"
            f"ライセンス: {MODEL_LICENSE}"
        )


class ModelVerificationError(MatteModelError):
    pass


class MatteBatchError(ValueError):
    def __init__(self, failures: list[str]):
        self.failures = failures
        super().__init__(
            "matte に失敗した画像があります:\n"
            + "\n".join(f"- {failure}" for failure in failures)
        )


class MatteOutputCollision(ValueError):
    def __init__(self, collisions: list[str]):
        self.collisions = collisions
        super().__init__(
            "出力先が衝突しています:\n"
            + "\n".join(f"- {collision}" for collision in collisions)
        )


class ModelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    repo: str
    revision: str
    file: str
    sha256: str
    license: str
    input_size: tuple[int, int]


class MatteRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input: str
    output: str | None
    kind: Literal["full_body", "part"]
    width: int
    height: int
    source_sha256: str
    output_sha256: str | None
    alpha_mode: Literal["estimated", "preserved"]
    alpha_preserved: bool
    source_alpha_sha256: str | None
    output_alpha_sha256: str | None
    semi_transparent_pixels: int | None
    model: ModelRecord | None
    letterbox: dict[str, Any] | None
    edge_contact: bool
    warnings: list[str]
    previews: dict[str, str]
    status: Literal["ok", "failed"]
    error: str | None
    created_at: str


@dataclass
class MatteResult:
    records: list[MatteRecord]
    output_path: Path
    state_path: Path
    reused: bool
    repaired_outputs: list[str]
    job_status: str = "completed"


class AlphaEstimator(Protocol):
    model: ModelRecord

    def estimate(self, rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        ...


def _model_missing(path: Path) -> MatteModelError:
    return MatteModelError(f"背景分離モデルがありません: {path}")


def verify_model(path: str | Path) -> str:
    path = Path(path).resolve()
    if not path.is_file():
        raise _model_missing(path)
    actual = sha256_file(path)
    if actual != MODEL_SHA256:
        raise ModelVerificationError(
            f"背景分離モデルの SHA-256 が一致しません: {path}\n"
            f"期待: {MODEL_SHA256}\n実際: {actual}"
        )
    return actual


class OnnxAlphaEstimator:
    def __init__(self, model_path: str | Path):
        self.path = Path(model_path).resolve()
        self.sha256 = verify_model(self.path)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MatteModelError(
                "onnxruntime がありません。pip install onnxruntime を実行してください。"
            ) from exc
        try:
            self.session = ort.InferenceSession(
                str(self.path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise MatteModelError(
                f"背景分離モデルを読み込めません: {self.path}: {exc}"
            ) from exc
        inputs = self.session.get_inputs()
        if not inputs:
            raise MatteModelError("背景分離モデルに入力がありません。")
        meta = inputs[0]
        shape = list(meta.shape)
        if len(shape) != 4:
            raise MatteModelError(
                f"背景分離モデルの入力形状が 4 次元ではありません: {shape}"
            )
        height, width = shape[2], shape[3]
        if not isinstance(height, int) or not isinstance(width, int):
            raise MatteModelError(
                f"背景分離モデルの入力高さ・幅が固定ではありません: {shape}"
            )
        if height <= 0 or width <= 0:
            raise MatteModelError(
                f"背景分離モデルの入力形状が不正です: {shape}"
            )
        self.input_name = meta.name
        self.input_size = (width, height)
        self.model = ModelRecord(
            repo=MODEL_REPO,
            revision=MODEL_REVISION,
            file=MODEL_FILE,
            sha256=self.sha256,
            license=MODEL_LICENSE,
            input_size=self.input_size,
        )

    def estimate(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("推定入力は HxWx3 の RGB 配列にしてください")
        height, width = rgb.shape[:2]
        model_w, model_h = self.input_size
        scale = min(model_w / width, model_h / height)
        scaled_w = max(1, int(width * scale))
        scaled_h = max(1, int(height * scale))
        offset_x = (model_w - scaled_w) // 2
        offset_y = (model_h - scaled_h) // 2

        canvas = np.zeros((model_h, model_w, 3), dtype=np.float32)
        resized = Image.fromarray(rgb, mode="RGB").resize(
            (scaled_w, scaled_h), Image.Resampling.BILINEAR
        )
        canvas[
            offset_y : offset_y + scaled_h,
            offset_x : offset_x + scaled_w,
            :,
        ] = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.transpose(canvas, (2, 0, 1))[np.newaxis, ...]
        output = self.session.run(
            None, {self.input_name: tensor}
        )[0]
        mask = np.asarray(output, dtype=np.float32)
        while mask.ndim > 2 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim == 3:
            if mask.shape[0] == 1:
                mask = mask[0]
            elif mask.shape[-1] == 1:
                mask = mask[..., 0]
        if mask.ndim != 2:
            raise ValueError(
                f"背景分離モデルの出力形状を解釈できません: {output.shape}"
            )
        if mask.shape != (model_h, model_w):
            raise ValueError(
                "背景分離モデルの出力寸法が入力寸法と違います: "
                f"{mask.shape} != {(model_h, model_w)}"
            )
        crop = mask[
            offset_y : offset_y + scaled_h,
            offset_x : offset_x + scaled_w,
        ]
        restored = Image.fromarray(
            np.ascontiguousarray(crop, dtype=np.float32), mode="F"
        ).resize((width, height), Image.Resampling.BILINEAR)
        result = np.asarray(restored, dtype=np.float32)
        result = np.clip(result, 0.0, 1.0)
        letterbox = {
            "model_size": [model_w, model_h],
            "scaled_size": [scaled_w, scaled_h],
            "offset": [offset_x, offset_y],
            "scale": scale,
        }
        return result, letterbox


@dataclass(frozen=True)
class _Input:
    relative: str
    path: Path
    kind: Literal["full_body", "part"]
    output_relative: str
    width: int
    height: int
    source_sha256: str
    has_alpha: bool
    alpha: np.ndarray | None
    all_transparent: bool
    preserve: bool

    @property
    def needs_estimate(self) -> bool:
        return not self.all_transparent and not self.preserve


def _select_inputs(
    run_dir: Path, inputs: list[str] | None
) -> list[str]:
    selected: list[str] = []
    if inputs:
        for value in inputs:
            normalized = value.replace("\\", "/").strip()
            relative = Path(normalized)
            if relative.is_absolute() or any(
                part == ".." for part in relative.parts
            ):
                raise ValueError(
                    f"入力は run フォルダからの相対パスにしてください: {value}"
                )
            if not relative.parts or relative.parts[0] not in (
                "raw",
                "parts",
            ):
                raise ValueError(
                    f"入力は raw/ または parts/ の下にしてください: {value}"
                )
            if relative.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"未対応の画像形式です: {value}")
            resolved = (run_dir / relative).resolve()
            try:
                resolved.relative_to(run_dir.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"入力が run フォルダの外を指しています: {value}"
                ) from exc
            if not resolved.is_file():
                raise FileNotFoundError(f"入力画像がありません: {value}")
            selected.append(relative.as_posix())
    else:
        for base in ("raw", "parts"):
            root = run_dir / base
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if (
                    path.is_file()
                    and path.suffix.lower() in IMAGE_SUFFIXES
                ):
                    selected.append(
                        path.relative_to(run_dir).as_posix()
                    )
    unique = sorted(set(selected))
    if not unique:
        raise ValueError(
            f"matte する画像がありません: {run_dir}/raw または parts"
        )
    return unique


def _preflight(run_dir: Path, relative: str) -> _Input:
    path = run_dir / relative
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        # PNG tRNS is exposed through info["transparency"] even for RGB and
        # grayscale images that have no A band. Convert those to RGBA so the
        # transparent colour becomes real alpha and can be preserved.
        has_alpha = (
            "A" in image.getbands() or "transparency" in image.info
        )
        alpha = (
            np.asarray(image.convert("RGBA"), dtype=np.uint8)[..., 3]
            if has_alpha
            else None
        )
    all_transparent = alpha is not None and int(alpha.max()) == 0
    preserve = (
        alpha is not None
        and int(alpha.max()) > 0
        and int(alpha.min()) < 255
    )
    parts = Path(relative)
    if parts.parts[0] == "raw":
        kind: Literal["full_body", "part"] = "full_body"
        output_relative = (
            Path(MATTE_DIR) / Path(*parts.parts[1:])
        ).with_suffix(".png").as_posix()
    else:
        kind = "part"
        output_relative = (
            Path(MATTE_DIR) / parts
        ).with_suffix(".png").as_posix()
    return _Input(
        relative=relative,
        path=path,
        kind=kind,
        output_relative=output_relative,
        width=width,
        height=height,
        source_sha256=sha256_file(path),
        has_alpha=has_alpha,
        alpha=alpha,
        all_transparent=all_transparent,
        preserve=preserve,
    )


def _output_collisions(items: list[_Input]) -> list[str]:
    grouped: dict[str, list[str]] = {}
    display: dict[str, str] = {}
    for item in items:
        key = item.output_relative.casefold()
        display.setdefault(key, item.output_relative)
        grouped.setdefault(key, []).append(item.relative)
    return [
        f"{display[key]} <- " + ", ".join(sorted(inputs))
        for key, inputs in sorted(grouped.items())
        if len(inputs) > 1
    ]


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


def _checkerboard(
    size: tuple[int, int], cell: int = 16
) -> Image.Image:
    width, height = size
    board = Image.new("RGB", size, (238, 238, 238))
    draw = ImageDraw.Draw(board)
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if ((x // cell) + (y // cell)) % 2:
                draw.rectangle(
                    (x, y, x + cell - 1, y + cell - 1),
                    fill=(214, 214, 214),
                )
    return board


def _on_background(
    rgba: Image.Image, color: tuple[int, int, int]
) -> Image.Image:
    background = Image.new("RGBA", rgba.size, color + (255,))
    background.alpha_composite(rgba)
    return background.convert("RGB")


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _sheet_panel(
    image: Image.Image, label: str, width: int = 420
) -> Image.Image:
    scale = min(1.0, width / image.width)
    resized = image.resize(
        (max(1, int(image.width * scale)),
         max(1, int(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    font = _font(18)
    label_h = 28
    panel = Image.new(
        "RGB", (width, resized.height + label_h), (255, 255, 255)
    )
    panel.paste(resized, ((width - resized.width) // 2, label_h))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 4), label, fill=(30, 30, 30), font=font)
    draw.rectangle(
        (0, 0, width - 1, panel.height - 1), outline=(120, 120, 120)
    )
    return panel


def _make_previews(
    input_path: Path,
    output_rgba: Image.Image,
    output_relative: str,
    run_dir: Path,
) -> dict[str, str]:
    original = Image.open(input_path).convert("RGBA")
    original_background = (
        _checkerboard(original.size).convert("RGBA")
        if original.getextrema()[3][0] < 255
        else Image.new("RGBA", original.size, (255, 255, 255, 255))
    )
    original_display = original_background.copy()
    original_display.alpha_composite(original)
    original_rgb = original_display.convert("RGB")

    checker = _checkerboard(output_rgba.size)
    transparent = checker.convert("RGBA")
    transparent.alpha_composite(output_rgba)
    transparent_rgb = transparent.convert("RGB")
    white = _on_background(output_rgba, (255, 255, 255))
    black = _on_background(output_rgba, (0, 0, 0))

    preview_root = Path(MATTE_DIR) / PREVIEW_DIR
    stem = (
        Path(output_relative)
        .relative_to(MATTE_DIR)
        .with_suffix("")
        .as_posix()
        .replace("/", "__")
    )
    white_path = preview_root / f"{stem}__white.png"
    black_path = preview_root / f"{stem}__black.png"
    compare_path = preview_root / f"{stem}__compare.png"
    _save_png_atomic(white, run_dir / white_path)
    _save_png_atomic(black, run_dir / black_path)

    panels = [
        _sheet_panel(original_rgb, "original"),
        _sheet_panel(transparent_rgb, "RGBA (checker)"),
        _sheet_panel(white, "white background"),
        _sheet_panel(black, "black background"),
    ]
    gap = 12
    rows = 2
    cols = 2
    panel_w = max(panel.width for panel in panels)
    panel_h = max(panel.height for panel in panels)
    sheet = Image.new(
        "RGB",
        (
            cols * panel_w + (cols + 1) * gap,
            rows * panel_h + (rows + 1) * gap,
        ),
        (245, 245, 245),
    )
    for index, panel in enumerate(panels):
        x = gap + (index % cols) * (panel_w + gap)
        y = gap + (index // cols) * (panel_h + gap)
        sheet.paste(panel, (x, y))
    _save_png_atomic(sheet, run_dir / compare_path)
    return {
        "white": white_path.as_posix(),
        "black": black_path.as_posix(),
        "compare": compare_path.as_posix(),
    }


def _edge_labels(alpha: np.ndarray) -> list[str]:
    labels: list[str] = []
    if bool((alpha[0, :] > 0).any()):
        labels.append("上")
    if bool((alpha[-1, :] > 0).any()):
        labels.append("下")
    if bool((alpha[:, 0] > 0).any()):
        labels.append("左")
    if bool((alpha[:, -1] > 0).any()):
        labels.append("右")
    return labels


def _alpha_hash(alpha: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(alpha).tobytes())


def _record(
    item: _Input,
    output: str | None,
    output_sha256: str | None,
    alpha_mode: Literal["estimated", "preserved"],
    alpha_preserved: bool,
    source_alpha_sha256: str | None,
    output_alpha_sha256: str | None,
    semi_transparent_pixels: int | None,
    model: ModelRecord | None,
    letterbox: dict[str, Any] | None,
    warnings: list[str],
    previews: dict[str, str],
    status: Literal["ok", "failed"],
    error: str | None,
) -> MatteRecord:
    return MatteRecord(
        input=item.relative,
        output=output,
        kind=item.kind,
        width=item.width,
        height=item.height,
        source_sha256=item.source_sha256,
        output_sha256=output_sha256,
        alpha_mode=alpha_mode,
        alpha_preserved=alpha_preserved,
        source_alpha_sha256=source_alpha_sha256,
        output_alpha_sha256=output_alpha_sha256,
        semi_transparent_pixels=semi_transparent_pixels,
        model=model,
        letterbox=letterbox,
        edge_contact=bool(warnings),
        warnings=warnings,
        previews=previews,
        status=status,
        error=error,
        created_at=utc_now(),
    )


def _failed(
    item: _Input,
    error: str,
    alpha_mode: Literal["estimated", "preserved"],
    alpha: np.ndarray | None,
    model: ModelRecord | None = None,
    letterbox: dict[str, Any] | None = None,
) -> MatteRecord:
    output_alpha = None if alpha is None else _alpha_hash(alpha)
    semi = (
        None
        if alpha is None
        else int(((alpha > 0) & (alpha < 255)).sum())
    )
    source_alpha = (
        _alpha_hash(item.alpha) if item.alpha is not None else None
    )
    return _record(
        item=item,
        output=None,
        output_sha256=None,
        alpha_mode=alpha_mode,
        alpha_preserved=False,
        source_alpha_sha256=source_alpha,
        output_alpha_sha256=output_alpha,
        semi_transparent_pixels=semi,
        model=model,
        letterbox=letterbox,
        warnings=[],
        previews={},
        status="failed",
        error=error,
    )


def _process_item(
    item: _Input,
    estimator: AlphaEstimator | None,
    run_dir: Path,
) -> MatteRecord:
    if item.all_transparent:
        return _failed(
            item,
            "入力が全面透明です",
            "preserved",
            item.alpha,
        )

    if item.preserve:
        assert item.alpha is not None
        with Image.open(item.path) as source:
            rgba = source.convert("RGBA")
        output_alpha = np.asarray(rgba, dtype=np.uint8)[..., 3]
        if not np.array_equal(item.alpha, output_alpha):
            raise ValueError(
                f"既存アルファを保持できません: {item.relative}"
            )
        output_path = run_dir / item.output_relative
        _save_png_atomic(rgba, output_path)
        with Image.open(output_path) as saved:
            saved_alpha = np.asarray(
                saved.convert("RGBA"), dtype=np.uint8
            )[..., 3]
        if not np.array_equal(item.alpha, saved_alpha):
            raise ValueError(
                f"保存後のアルファが入力と一致しません: {item.relative}"
            )
        edge = _edge_labels(saved_alpha)
        warnings = (
            ["前景が画像の端に接しています: " + ", ".join(edge)]
            if edge
            else []
        )
        previews = _make_previews(
            item.path, rgba, item.output_relative, run_dir
        )
        return _record(
            item=item,
            output=item.output_relative,
            output_sha256=sha256_file(output_path),
            alpha_mode="preserved",
            alpha_preserved=True,
            source_alpha_sha256=_alpha_hash(item.alpha),
            output_alpha_sha256=_alpha_hash(saved_alpha),
            semi_transparent_pixels=int(
                ((saved_alpha > 0) & (saved_alpha < 255)).sum()
            ),
            model=None,
            letterbox=None,
            warnings=warnings,
            previews=previews,
            status="ok",
            error=None,
        )

    if estimator is None:
        raise ValueError("背景分離モデルが必要ですが読み込まれていません")
    with Image.open(item.path) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    mask, letterbox = estimator.estimate(rgb)
    alpha = np.clip(
        np.rint(np.asarray(mask, dtype=np.float64) * 255.0), 0, 255
    ).astype(np.uint8)
    if int(alpha.max()) == 0:
        return _failed(
            item,
            "背景分離後のアルファが全面透明です",
            "estimated",
            alpha,
            model=estimator.model,
            letterbox=letterbox,
        )
    if bool((alpha == 255).all()):
        return _failed(
            item,
            "背景分離後も全面不透明です",
            "estimated",
            alpha,
            model=estimator.model,
            letterbox=letterbox,
        )
    rgba = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha, mode="L"))
    output_path = run_dir / item.output_relative
    _save_png_atomic(rgba, output_path)
    with Image.open(output_path) as saved:
        saved_alpha = np.asarray(
            saved.convert("RGBA"), dtype=np.uint8
        )[..., 3]
    edge = _edge_labels(saved_alpha)
    warnings = (
        ["前景が画像の端に接しています: " + ", ".join(edge)]
        if edge
        else []
    )
    previews = _make_previews(
        item.path, rgba, item.output_relative, run_dir
    )
    return _record(
        item=item,
        output=item.output_relative,
        output_sha256=sha256_file(output_path),
        alpha_mode="estimated",
        alpha_preserved=False,
        source_alpha_sha256=None,
        output_alpha_sha256=_alpha_hash(saved_alpha),
        semi_transparent_pixels=int(
            ((saved_alpha > 0) & (saved_alpha < 255)).sum()
        ),
        model=estimator.model,
        letterbox=letterbox,
        warnings=warnings,
        previews=previews,
        status="ok",
        error=None,
    )


def _record_line(record: MatteRecord) -> str:
    return json.dumps(
        record.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _load_records(path: Path) -> list[MatteRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"matte 記録がありません: {path}")
    return [
        MatteRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def matte_images(
    project_dir: str | Path,
    run_id: str,
    inputs: list[str] | None = None,
    model_path: str | Path = MODEL_DEFAULT,
    estimator: AlphaEstimator | None = None,
    stop_after: str | None = None,
    command: str | None = None,
) -> MatteResult:
    project_dir = Path(project_dir).resolve()
    validate_id(run_id, "run ID")
    run_dir = project_dir / "runs" / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run フォルダがありません: {run_dir}")

    relative_inputs = _select_inputs(run_dir, inputs)
    items = [_preflight(run_dir, relative) for relative in relative_inputs]
    collisions = _output_collisions(items)
    if collisions:
        # Check before loading the model or writing any output, so an existing
        # transparent PNG at the destination is never overwritten.
        raise MatteOutputCollision(collisions)

    needs_estimate = any(item.needs_estimate for item in items)
    active_estimator = estimator
    if needs_estimate and active_estimator is None:
        active_estimator = OnnxAlphaEstimator(model_path)
    model_record = (
        active_estimator.model if needs_estimate and active_estimator else None
    )

    settings = {
        "alpha_policy": "preserve-existing-transparency",
        "preview": ["white", "black", "compare"],
        "letterbox": "aspect-preserving-black",
        "version": "matte-v1",
    }
    settings_hash = sha256_json(settings)
    input_hash = fingerprint(
        PIPELINE_VERSION,
        "matte",
        relative_inputs,
        [item.source_sha256 for item in items],
        model_record.model_dump(mode="json") if model_record else None,
        settings,
    )
    state_path = run_dir / MATTE_STATE_NAME
    output_path = run_dir / MATTE_JSONL_NAME

    with ProjectLock(project_dir):
        job = Job.open(
            state_path,
            job_id=f"matte:{run_id}",
            kind="matte",
            command=command or "matte",
        )
        job.start()
        try:
            if job.stage_valid("matte", input_hash):
                records = _load_records(output_path)
                job.finish()
                return MatteResult(
                    records=records,
                    output_path=output_path,
                    state_path=state_path,
                    reused=True,
                    repaired_outputs=[],
                )

            repaired: list[str] = []
            if (
                job.has_stage("matte")
                and job.stage_input("matte") == input_hash
            ):
                repaired = job.invalid_outputs("matte")

            job.begin_stage("matte", input_hash, settings_hash)
            records: list[MatteRecord] = []
            failures: list[str] = []
            for item in items:
                record = _process_item(
                    item,
                    active_estimator if item.needs_estimate else None,
                    run_dir,
                )
                records.append(record)
                if record.status == "failed":
                    failures.append(
                        f"{item.relative}: {record.error or '不明な失敗'}"
                    )
            atomic_write_text(
                output_path,
                "".join(_record_line(record) + "\n" for record in records),
            )
            if failures:
                raise MatteBatchError(failures)
            outputs = [OutputRef.from_path(output_path, run_dir)]
            for record in records:
                assert record.output is not None
                outputs.append(
                    OutputRef.from_path(run_dir / record.output, run_dir)
                )
                for preview in record.previews.values():
                    outputs.append(
                        OutputRef.from_path(run_dir / preview, run_dir)
                    )
            job.complete_stage("matte", outputs)
            job.raise_if_stop(stop_after, "matte")
            job.finish()
            return MatteResult(
                records=records,
                output_path=output_path,
                state_path=state_path,
                reused=False,
                repaired_outputs=repaired,
            )
        except MatteBatchError as exc:
            if (
                job.has_stage("matte")
                and job.stage_status("matte") == "running"
            ):
                job.fail_stage("matte", exc)
            else:
                job.begin_stage("matte", input_hash, settings_hash)
                job.fail_stage("matte", exc)
            raise
        except JobInterrupted:
            raise
        except Exception as exc:
            if (
                job.has_stage("matte")
                and job.stage_status("matte") == "running"
            ):
                job.fail_stage("matte", exc)
            else:
                job.begin_stage("matte", input_hash, settings_hash)
                job.fail_stage("matte", exc)
            raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.matte",
        description="CPU の背景分離とアルファ検品を行います。",
    )
    parser.add_argument("--project", required=True, help="制作フォルダ")
    parser.add_argument(
        "--run-id", default="plan", help="runs/<run_id>/ の取り込み結果"
    )
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        default=None,
        help="run フォルダからの相対入力（raw/... または parts/...）。"
        "省略時は raw と parts の全画像。",
    )
    parser.add_argument(
        "--model",
        default=str(MODEL_DEFAULT),
        help="isnetis.onnx のパス",
    )
    parser.add_argument(
        "--json", action="store_true", help="matte.jsonl だけを標準出力に出す"
    )
    args = parser.parse_args(argv)
    command = "python -m tachiemaker.cli matte " + " ".join(argv)
    try:
        result = matte_images(
            args.project,
            args.run_id,
            args.inputs,
            args.model,
            command=command,
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except MatteBatchError as exc:
        print("matte に失敗しました。", file=sys.stderr)
        for failure in exc.failures:
            print(f"- {failure}", file=sys.stderr)
        state_path = (
            Path(args.project) / "runs" / args.run_id / MATTE_STATE_NAME
        )
        print(f"状態: {state_path}", file=sys.stderr)
        return 1
    except MatteOutputCollision as exc:
        print("matte できません: 出力先が衝突しています。", file=sys.stderr)
        for collision in exc.collisions:
            print(f"- {collision}", file=sys.stderr)
        return 1
    except MatteModelError as exc:
        print(f"matte できません: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"matte できません: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(result.output_path.read_text(encoding="utf-8"), end="")
        return 0

    if result.reused:
        print("再利用: matte")
    if result.repaired_outputs:
        print(
            "前回の出力異常を検出: "
            + "、".join(result.repaired_outputs)
        )
    for record in result.records:
        if record.model is not None:
            print(
                f"モデル: {record.model.repo}@{record.model.revision} "
                f"SHA-256 {record.model.sha256}"
            )
            print(
                "入力形状: "
                f"{record.model.input_size[0]}x{record.model.input_size[1]}"
            )
            if record.letterbox:
                print(
                    "letterbox: "
                    f"{record.letterbox['scaled_size'][0]}x"
                    f"{record.letterbox['scaled_size'][1]} "
                    f"offset {record.letterbox['offset']}"
                )
            break
    print(
        f"{'kind':<9} {'input':<32} {'output':<40} "
        f"{'alpha':<9} {'size':<11} status"
    )
    print("-" * 120)
    for record in result.records:
        print(
            f"{record.kind:<9} {record.input:<32} "
            f"{(record.output or '-'):<40} {record.alpha_mode:<9} "
            f"{record.width}x{record.height:<4} {record.status}"
        )
        for warning in record.warnings:
            print(f"  警告: {warning}")
    print()
    print(f"処理: {len(result.records)} 件")
    print(f"matte.jsonl: {result.output_path}")
    print(f"状態: {result.state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
