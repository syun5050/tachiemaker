"""Everything the 4 UI tabs do, as plain functions (task 11).

``ui.py`` (Gradio) only wires widgets to these methods, so the whole flow can be
run and tested without a browser and without a GPU: the mock backend stands in
for ComfyUI. State lives in the project folder (R7.2); a new ``Workspace`` on the
same folder restores it.

Tabs:  基準絵 -> import_base / cut_background / base_preview / set_backend / set_style
       パーツ作成 -> redraw / adopt / overlap_view
       組み合わせ -> preview / run_check
       書き出し -> export
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import combos, compose, parts, sets
from .backends import BackendError, EditBackend, MockBackend, make_backend
from .backends.base import check_lora
from .project import (
    Project, load_project, load_state, new_project, save_project, save_state,
)

BACKGROUNDS = ("白", "黒", "市松")


def checkerboard(size: tuple[int, int], cell: int = 16) -> Image.Image:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    on = ((yy // cell) + (xx // cell)) % 2 == 0
    arr = np.where(on[:, :, None], np.uint8(204), np.uint8(255)) * np.ones((1, 1, 3), np.uint8)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def on_background(rgba: Image.Image, background: str) -> Image.Image:
    if background == "黒":
        bg = Image.new("RGB", rgba.size, (0, 0, 0))
    elif background == "市松":
        bg = checkerboard(rgba.size)
    else:
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg = bg.convert("RGBA")
    bg.alpha_composite(rgba.convert("RGBA"))
    return bg.convert("RGB")


def mask_from_editor(value: Any, size: tuple[int, int] | None = None) -> Image.Image:
    """Turn a Gradio ImageEditor value (or an image/array) into an "L" mask.

    Painted strokes live in the editor's layers (alpha > 0 means painted). A
    plain black/white image is taken as is (white = redraw).
    """
    if value is None:
        raise ValueError("マスクがありません。基準絵の上を塗ってください")
    if isinstance(value, dict):
        layers = value.get("layers") or []
        acc: np.ndarray | None = None
        for layer in layers:
            if layer is None:
                continue
            arr = np.asarray(layer if isinstance(layer, Image.Image) else Image.fromarray(np.asarray(layer)))
            if arr.ndim == 3 and arr.shape[2] == 4:
                a = arr[:, :, 3]
            elif arr.ndim == 3:
                a = arr.max(axis=2)
            else:
                a = arr
            acc = a if acc is None else np.maximum(acc, a)
        if acc is None:
            raise ValueError("マスクが塗られていません")
        mask = Image.fromarray(np.where(acc > 0, 255, 0).astype(np.uint8), "L")
    elif isinstance(value, Image.Image):
        mask = value.convert("L")
    else:
        mask = Image.fromarray(np.asarray(value)).convert("L")
    if size is not None and mask.size != size:
        raise ValueError(
            f"マスクの寸法 {mask.size[0]}x{mask.size[1]} が基準絵 {size[0]}x{size[1]} と違います"
        )
    if mask.getbbox() is None:
        raise ValueError("マスクが空です。描き直す範囲を塗ってください")
    return mask


class Workspace:
    def __init__(self, folder: str | Path, project: Project, backend: EditBackend | None = None):
        self.folder = Path(folder)
        self.project = project
        self.backend: EditBackend = backend or make_backend(project, self.folder)
        self.estimator: Any = None  # optional AlphaEstimator (matte.OnnxAlphaEstimator)

    # -- open / create -------------------------------------------------------------
    @classmethod
    def create(cls, folder: str | Path, name: str, width: int, height: int, **kw: Any) -> "Workspace":
        project = new_project(name, width, height)
        save_project(project, folder)
        return cls(folder, project, **kw)

    @classmethod
    def open(cls, folder: str | Path, **kw: Any) -> "Workspace":
        return cls(folder, load_project(folder), **kw)

    def save(self) -> None:
        save_project(self.project, self.folder)

    # -- 基準絵 ----------------------------------------------------------------
    def import_base(self, src: str | Path) -> dict[str, Any]:
        return parts.import_base(self.folder, src, self.project)

    def has_base(self) -> bool:
        return (self.folder / "base" / "base_rgba.png").is_file()

    def cut_background(self) -> str:
        """Make the transparent base (R1.3). Returns a message; keeps the opaque base on failure."""
        if self.estimator is None:
            return "背景分離モデルが未設定のため、不透明のまま使います"
        made = [f"{s.id}/{v.id}" for s in self.project.slots for v in s.variants if v.id != "default"]
        if made:
            raise parts.PartsError(
                "パーツを作った後は透過版を作り直せません（作ったパーツと基準絵がずれます）: "
                + ", ".join(made))
        base = parts.load_base(self.folder)
        alpha, _ = self.estimator.estimate(np.ascontiguousarray(base[:, :, :3]))
        a = np.asarray(alpha)
        if a.dtype != np.uint8:
            a = np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
        out = base.copy()
        out[:, :, 3] = a
        parts.set_base_rgba(self.folder, compose.to_image(out))
        clear = int((a == 0).sum())
        return f"透過版を作りました（透明 {clear} 画素、半透明 {int(((a > 0) & (a < 255)).sum())} 画素）"

    def base_preview(self, background: str = "白") -> Image.Image:
        return on_background(compose.to_image(parts.load_base(self.folder)), background)

    def set_backend(self, backend: EditBackend, kind: str | None = None, url: str | None = None) -> None:
        self.backend = backend
        if kind:
            self.project.backend.kind = kind  # type: ignore[assignment]
        if url:
            self.project.backend.url = url
        self.save()

    def switch_backend(self, kind: str, url: str | None = None) -> str:
        """Change backend from the UI. ComfyUI is checked first; on failure nothing changes (R3.5)."""
        if kind == "mock":
            self.set_backend(MockBackend(), kind="mock", url=url or None)
            return "バックエンド: モック"
        if kind != "comfyui":
            raise ValueError(f"不明なバックエンドです: {kind}")
        new_cfg = self.project.backend.model_copy(update={"kind": "comfyui", "url": url or self.project.backend.url})
        trial = self.project.model_copy(update={"backend": new_cfg})
        backend = make_backend(trial, self.folder)
        backend.ping()  # type: ignore[attr-defined]
        backend.preflight()  # type: ignore[attr-defined]  # missing nodes/models: refuse now, not at redraw
        loras = backend.list_loras()
        self.set_backend(backend, kind="comfyui", url=new_cfg.url)
        return f"バックエンド: ComfyUI（{new_cfg.url}）。LoRA {len(loras)} 本"

    def list_loras(self) -> list[str]:
        return self.backend.list_loras()

    def set_style(self, lora: str | None, strength: float) -> None:
        lora = lora or None
        check_lora(self.backend, lora)
        self.project.style.lora = lora
        self.project.style.strength = float(strength)
        self.save()

    # -- パーツ作成 -------------------------------------------------------------
    def add_slot(self, slot_id: str, label: str) -> None:
        self.project.add_slot(slot_id, label)
        self.save()

    def redraw(self, slot_id: str, mask: Image.Image, prompt: str, **kw: Any) -> parts.JobResult:
        kw.setdefault("estimator", self.estimator)
        return parts.run_edit(self.folder, self.project, self.backend, slot_id, mask, prompt, **kw)

    def adopt(self, slot_id: str, variant_id: str, label: str, job_id: str, index: int) -> dict[str, Any]:
        meta = parts.adopt(self.folder, self.project, slot_id, variant_id, label, job_id, index)
        return meta

    def overlap_view(self) -> tuple[Image.Image, list[str]]:
        """Base picture with overlapping pixels painted red, plus the messages."""
        base = parts.load_base(self.folder)
        h, w = base.shape[:2]
        ranges = parts.slot_ranges(self.folder, self.project)
        found = compose.find_overlaps(ranges)
        shown = on_background(compose.to_image(base), "白")
        arr = np.asarray(shown, dtype=np.uint8).copy()
        arr[compose.overlap_map(ranges, (h, w))] = (255, 0, 0)
        return Image.fromarray(arr, "RGB"), [o.describe() for o in found]

    # -- 組み合わせ ------------------------------------------------------------
    def default_selection(self) -> dict[str, str]:
        return {s.id: "default" for s in self.project.slots}

    def preview(self, selection: dict[str, str] | None = None, background: str = "白") -> Image.Image:
        selection = selection or self.default_selection()
        base = parts.load_base(self.folder)
        ranges = parts.slot_ranges(self.folder, self.project)
        compose.require_no_overlap(ranges)
        hollow = compose.hollow_base(base, ranges)
        layers = {}
        for s in self.project.slots:
            vid = selection.get(s.id, "default")
            s.variant(vid)  # raises KeyError for an unknown variant
            if vid == "default":
                layers[s.id] = compose.default_layer(base, ranges[s.id])
            else:
                full = compose.to_rgba(Image.open(parts.variant_dir(self.folder, s.id, vid) / "full.png"))
                layers[s.id] = compose.make_layer(full, ranges[s.id])
        out = compose.compose_combination(hollow, ranges, layers)
        return on_background(compose.to_image(out), background)

    def run_check(self) -> combos.ProjectCheck:
        return combos.check_project(self.folder, self.project)

    # -- 書き出し ------------------------------------------------------------
    def export(self) -> sets.ExportResult:
        return sets.export_project(self.folder, self.project)

    # -- misc ----------------------------------------------------------------
    def remember(self, **values: Any) -> None:
        state = load_state(self.folder)
        state.update(values)
        save_state(self.folder, state)
