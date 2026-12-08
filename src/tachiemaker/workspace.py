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

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import combos, compose, mingarms, mingparts, parts, sets
from .backends import BackendError, EditBackend, MockBackend, make_backend
from .backends.base import check_lora
from .project import (
    Project, load_project, load_state, new_project, save_project, save_state,
)

BACKGROUNDS = ("白", "黒", "市松")


class NeedsConfirm(parts.PartsError):
    """Replacing the base would put away results made from the old picture."""

    def __init__(self, made: list[str]):
        self.made = made
        super().__init__(
            "この基準絵から作った " + "・".join(made) + " があります。"
            "差し替えると、前の絵・透過版・パーツ分け・差分は replaced フォルダにしまい（消しません）、"
            "部位の差分は空に戻ります。よければ「差し替える」を押してください")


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
        mw, mh = mask.size
        if abs(mw * size[1] - mh * size[0]) <= 0.01 * size[0] * size[1]:
            mask = mask.resize(size, Image.Resampling.NEAREST)  # editor canvas at another scale
        else:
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
        self.last_mask_note = ""  # which mask the last redraw used (Ming or painted)
        self.matte_hint = ""  # where the matte model was looked for (shown when it is missing)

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
    def has_variants(self) -> bool:
        return any(v.id != "default" for s in self.project.slots for v in s.variants)

    def base_results(self) -> list[str]:
        """What was made from the current base picture (shown before replacing it)."""
        out: list[str] = []
        if self.has_base() and parts.load_base(self.folder)[:, :, 3].min() < 255:
            out.append("透過版")
        if (self.folder / mingparts.MING_DIR / mingparts.CURRENT_FILE).is_file():
            out.append("パーツ分け")
        n = sum(1 for s in self.project.slots for v in s.variants if v.id != "default")
        if n:
            out.append(f"差分 {n} 件")
        return out

    def import_base(self, src: str | Path, replace: bool = False) -> dict[str, Any]:
        """Import (or replace) the base picture.

        Replacing a base that already has a part split or variants needs
        ``replace=True`` (the UI asks first); otherwise ``NeedsConfirm`` lists them.
        The old base, its transparent version, the part split and the variants are
        then moved to ``replaced/<time>/`` (never deleted) and the slots start empty,
        so nothing made from the old picture is used again. The canvas follows the
        picture's size.
        """
        src = Path(src)
        with Image.open(src) as im:
            size = im.size
        old = (self.project.canvas.width, self.project.canvas.height)
        moved: list[str] = []
        archive = ""
        if self.has_base():
            if parts.sha256_of(src) == self.current_base_sha():
                info = json.loads((self.folder / "base" / "base.json").read_text(encoding="utf-8"))
                return {**info, "canvas_changed": False, "old_canvas": list(old), "same": True,
                        "moved": [], "archive": ""}
            made = [x for x in self.base_results() if x != "透過版"]
            if made and not replace:
                raise NeedsConfirm(made)
            moved = self.base_results()
            archive = str(self._put_away_results())
        changed = size != old
        if changed:
            self.project.canvas.width, self.project.canvas.height = size
            self.save()
        info = dict(parts.import_base(self.folder, src, self.project))
        info.update({"canvas_changed": changed, "old_canvas": list(old), "same": False,
                     "moved": moved, "archive": archive})
        return info

    def current_base_sha(self) -> str | None:
        p = self.folder / "base" / "base.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8")).get("sha256")
        except ValueError:
            return None

    def _put_away_results(self) -> Path:
        """Move base/, ming/ and every variant folder to replaced/<time>/; reset the slots."""
        import os
        import time as _time

        root = self.folder / "replaced"
        dest = root / (_time.strftime("%Y%m%d-%H%M%S") + f"-{_time.time_ns() % 100000:05d}")
        dest.mkdir(parents=True)
        for name in ("base", mingparts.MING_DIR):
            if (self.folder / name).exists():
                os.replace(self.folder / name, dest / name)
        for s in self.project.slots:
            for v in s.variants:
                vdir = parts.variant_dir(self.folder, s.id, v.id)
                if v.id != "default" and vdir.exists():
                    (dest / "slots" / s.id).mkdir(parents=True, exist_ok=True)
                    os.replace(vdir, dest / "slots" / s.id / v.id)
            s.variants = [v for v in s.variants if v.id == "default"]
        (dest / "project.yaml").write_text(
            (self.folder / "project.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        self.save()
        state = load_state(self.folder)
        state.pop("stale_variants", None)
        state.pop("base_sha256", None)  # a new picture, not a "changed base" (R1.4 is for kept parts)
        save_state(self.folder, state)
        return dest

    def canvas_size(self) -> tuple[int, int]:
        return (self.project.canvas.width, self.project.canvas.height)

    def has_base(self) -> bool:
        return (self.folder / "base" / "base_rgba.png").is_file()

    def cut_background(self) -> str:
        """Make the transparent base (R1.3). Returns a message; keeps the opaque base on failure."""
        if self.estimator is None:
            raise parts.PartsError(
                "背景分離モデルが見つからないので透過できません。"
                f"{self.matte_hint or 'models/anime-seg/isnetis.onnx'} を置いてから起動し直してください")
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
        # ふちに混ざった元の背景の色（白など）は、ここでは引かない: PSD を書き出すときに halo.dehalo が
        # 1 回だけ引く（alpha 255 の画素も、すぐ内側の色とくらべて直す）。ここでも引くと二重になる
        parts.set_base_rgba(self.folder, compose.to_image(out))
        clear = int((a == 0).sum())
        share = 100.0 * clear / a.size
        return (f"背景を透過しました（背景 {share:.0f}% を透明に、半透明 {int(((a > 0) & (a < 255)).sum())} 画素）。"
                "右の絵は市松模様の上に出しています")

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

    def redraw(self, slot_id: str, mask: Image.Image | None, prompt: str, **kw: Any) -> parts.JobResult:
        """Redraw one slot. With a Ming split, 目・眉・口・腕 take their mask from Ming
        (``mask`` may then be None); otherwise the painted mask, as before."""
        kw.setdefault("estimator", self.estimator)
        rm = self.redraw_mask(slot_id, mask)
        kw.setdefault("feather_px", 0 if rm.source == "ming" else None)
        res = parts.run_edit(self.folder, self.project, self.backend, slot_id,
                             Image.fromarray(rm.mask, "L"), prompt, mask_source=rm.source,
                             painted=rm.painted, **kw)
        self.last_mask_note = rm.note
        return res

    def redraw_mask(self, slot_id: str, mask: Image.Image | None) -> mingparts.RedrawMask:
        painted = None if mask is None else np.asarray(mask.convert("L"), dtype=np.uint8)
        return parts.redraw_mask(self.folder, self.project, slot_id, painted)

    def import_candidate(self, slot_id: str, image: Image.Image, mask: Image.Image | None,
                         note: str = "", source: dict[str, Any] | None = None) -> parts.JobResult:
        """R3.4: a picture redrawn elsewhere, used only inside the (Ming or painted) mask."""
        rm = self.redraw_mask(slot_id, mask)
        res = parts.import_candidate(
            self.folder, self.project, slot_id, image, Image.fromarray(rm.mask, "L"), note=note,
            source=source, feather_px=0 if rm.source == "ming" else None, mask_source=rm.source,
            painted=rm.painted)
        self.last_mask_note = rm.note
        return res

    # -- Ming parts ------------------------------------------------------------
    def ming(self) -> mingparts.MingRun | None:
        """The current Ming split, or None (no split / the base changed)."""
        return mingparts.load_current(self.folder, self.project.ming.swap_eyes_brows)

    def ming_handles(self, slot_id: str) -> bool:
        """True when Ming makes this slot's range (painting is optional)."""
        return parts.ming_makes(self.folder, self.project, self.ming(), slot_id)

    def set_ming_options(self, lora: str | None, strength: float, face_pass: bool | None,
                         swap: str | None = None, preset: str | None = None) -> None:
        """Settings of "パーツに分ける" (saved in project.yaml, ``ming``). ``swap``: 目と眉の入れ替え;
        ``preset``: which Ming setup (``mingparts.PRESETS``)."""
        cfg = self.project.ming
        cfg.lora = lora or None
        cfg.lora_strength = float(strength)
        cfg.face_pass = None if face_pass is None else bool(face_pass)
        if swap is not None:
            cfg.swap_eyes_brows = swap  # type: ignore[assignment]  # range check below
        if preset is not None:
            cfg.preset = preset  # type: ignore[assignment]  # range check below
        self.project.ming = type(cfg).model_validate(cfg.model_dump())  # range check before saving
        self.save()

    def set_part_layout(self, layout: str | None) -> None:
        """パーツのまとめ方 of the PSD: "simple" / "detailed" (saved in project.yaml)."""
        if layout and layout != self.project.ming.part_layout:
            cfg = self.project.ming.model_dump()
            cfg["part_layout"] = layout
            self.project.ming = type(self.project.ming).model_validate(cfg)
            self.save()

    def split_parts(self, prompt: str | None = None, seed: int = 42) -> tuple[Image.Image, str]:
        """「パーツに分ける」: 11 Ming layers from the transparent base, stored in ming/.

        Needs the ComfyUI engine with the Ming nodes and models. Otherwise nothing
        changes and the message says why (everything works the old way).
        Adds the slots 目・眉・口 when missing.
        """
        base = parts.load_base(self.folder)
        if base[:, :, 3].min() == 255:
            raise parts.PartsError("パーツに分けられません: 先に「背景を透過する」を押して、透過した基準絵を作ってください")
        cfg = self.project.ming
        preset = mingparts.preset_of(cfg.preset)
        # the project's own Ming LoRA, else the preset's (BF16: Tachie LoRA 1.0)
        lora_name, strength = (cfg.lora, cfg.lora_strength) if cfg.lora else (preset.lora, preset.lora_strength)
        lora = lora_name if lora_name and strength != 0 else None
        prompt = prompt if prompt and prompt.strip() else mingparts.default_prompt(None, preset.id)
        if not prompt.strip():
            raise BackendError(f"パーツに分けられません: {preset.layer_count} レイヤーの指示文がまだ入っていません"
                               "（パーツ分けの設定の「Ming への指示文」に入れてください）")
        try:
            comfy, client = self._ming_client(preset, lora, strength)
        except BackendError as exc:
            raise BackendError(f"パーツに分けられません: {exc}") from exc
        sent_sha = parts.base_rgba_sha(self.folder)
        layers, seconds = client.decompose(compose.to_image(base), prompt, seed, tag=sent_sha[:12],
                                           layers=preset.layer_count, lora=lora, lora_strength=strength,
                                           flatten=preset.flatten)
        meta = {
            "seconds": round(seconds, 1), "prompt": prompt, "seed": int(seed), "preset": preset.id,
            "backdrop": "white" if preset.flatten else "rgb",
            "workflow": client.path.name, "workflow_sha256": client.workflow_sha256,
            "models": client.models(lora, strength), "url": comfy.url,
            "ming_size": list(client.work_size(base.shape[1], base.shape[0])),
            "lora": lora, "lora_strength": strength if lora else 0.0,
        }
        face, note = None, ""
        if self.face_pass_on():
            face, note = self._face_pass(client, layers, base, seed, lora, strength)
        return self.store_split(layers, meta, sent_sha, face, note)

    def _ming_client(self, preset: mingparts.Preset, lora: str | None, strength: float) -> tuple[Any, Any]:
        """``(comfy, MingLayerClient)`` for this preset, checked (server, LoRA, nodes, models).
        Ming only runs on ComfyUI; with the mock redraw engine selected, Ming still goes to the
        ComfyUI URL in the settings (the redraw engine is not changed). Raises BackendError."""
        from .backends.comfyui import ComfyUIBackend, bundled_path
        from .backends.ming import MingLayerClient

        comfy = self.backend if isinstance(self.backend, ComfyUIBackend) else None
        if comfy is None:
            comfy = ComfyUIBackend(self.project.backend.url, timeout_s=self.project.backend.timeout_s)
        client = MingLayerClient(comfy, bundled_path(preset.workflow))
        comfy.ping()
        if lora and lora not in comfy.list_loras():
            raise BackendError(f"{lora} が見つかりません（ComfyUI の models/loras にありません）")
        client.preflight(lora, strength)
        return comfy, client

    def arm_ming_note(self, slot_id: str) -> str:
        """「この腕はまだ Ming で分けていません（約 8 分半）」 with the variants that need it, or ""."""
        run = self.ming()
        if (run is None or slot_id not in mingparts.ARM_SLOTS or "arms" not in run.order
                or self.project.ming.arm_source != "ming"):
            return ""
        todo = mingarms.missing(self.folder, self.project, slot_id)
        if not todo:
            return ""
        names = "・".join(self.project.slot(slot_id).variant(v).label for v in todo)
        return f"{mingarms.NOT_YET_NOTE}: {names}（今は差から推定するやり方で作ります）"

    def split_arm_poses(self, slot_id: str) -> str:
        """「この腕のポーズを Ming で分ける」: every made variant of the arm without a current Ming
        split is split the way the base was (its run's preset, LoRA, instruction and seed), from
        the picture before the white was cleared (``mingarms.ming_input``). Each result goes into
        the variant's own folder. Uses the GPU (``mingarms.GPU_NOTE``)."""
        run = self.ming()
        if run is None:
            raise parts.PartsError("先に「パーツに分ける」をしてください")
        if slot_id not in mingparts.ARM_SLOTS:
            raise parts.PartsError("腕の部位を選んでください")
        todo = mingarms.missing(self.folder, self.project, slot_id)
        if not todo:
            return "この腕のポーズは、もう全部 Ming で分けてあります"
        preset = mingparts.preset_of(run.preset)
        lora = run.meta.get("lora") or None
        strength = float(run.meta.get("lora_strength") or 0.0)
        prompt, seed = run.meta.get("prompt") or mingparts.default_prompt(None, preset.id), int(run.meta.get("seed", 42))
        comfy, client = self._ming_client(preset, lora, strength)
        q = comfy._json("GET", "/queue")
        if isinstance(q, dict) and (q.get("queue_running") or q.get("queue_pending")):
            raise BackendError("ComfyUI がほかの仕事をしています。終わってからもう一度押してください")
        base = parts.load_base(self.folder)
        done = []
        for vid in todo:
            vdir = mingarms.variant_dir(self.folder, slot_id, vid)
            sent = mingarms.ming_input(base, vdir)
            layers, seconds = client.decompose(compose.to_image(sent), prompt, seed,
                                               tag=mingarms.sha256_file(vdir / "full.png")[:12],
                                               layers=preset.layer_count, lora=lora, lora_strength=strength,
                                               flatten=preset.flatten)
            mingarms.save_variant_run(self.folder, slot_id, vid, layers, {
                "seconds": round(seconds, 1), "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "seed": seed, "preset": preset.id, "lora": lora, "lora_strength": strength if lora else 0.0,
                "workflow": client.path.name, "workflow_sha256": client.workflow_sha256, "base_run": run.run_id,
                "input": "candidate.png pasted on the base before the white backdrop was cleared",
                "ming_size": list(client.work_size(base.shape[1], base.shape[0])),
            }, sent)
            done.append(f"{self.project.slot(slot_id).variant(vid).label} {seconds:.0f} 秒")
        return "Ming で分けました: " + "、".join(done)

    def face_pass_on(self) -> bool:
        """顔パスをするか: the project's ``ming.face_pass``, or the preset's default when unset."""
        cfg = self.project.ming
        return cfg.face_pass if cfg.face_pass is not None else mingparts.preset_of(cfg.preset).face_pass

    def _face_pass(self, client: Any, layers: list[Image.Image], base: np.ndarray, seed: int,
                   lora: str | None, strength: float = 0.0) -> tuple[mingparts.FacePass | None, str]:
        """The face pass (design 4): the face cut out, enlarged, split again into 6 layers.

        A failure here (ComfyUI stopped, the run removed …) must not throw away the 5 minute
        first pass: it returns ``(None, reason)`` and the first pass is stored alone."""
        cfg = self.project.ming
        canvas = (self.project.canvas.width, self.project.canvas.height)
        box = mingparts.face_box(mingparts.canvas_layers_of(layers, canvas, cfg.preset))
        if box is None:
            return None, "顔のパーツが見つからないので、顔パスはしませんでした"
        x0, y0, x1, y1 = box.as_tuple()
        crop = compose.to_image(base[y0:y1, x0:x1])
        size = mingparts.face_work_size(box)
        try:
            face_layers, seconds = client.decompose(
                crop, mingparts.FACE_PROMPT, seed, tag="face", layers=mingparts.FACE_LAYER_COUNT, size=size,
                lora=lora, lora_strength=strength, flatten=cfg.face_pass_backdrop == "white")
        except BackendError as exc:
            return None, f"顔パスは失敗したので、1 回目の結果だけ保存します（{exc}）"
        return mingparts.FacePass(box, size, face_layers, seconds, cfg.face_pass_backdrop), ""

    def store_split(self, layers: list[Image.Image], meta: dict[str, Any],
                    sent_base_sha256: str | None = None, face: "mingparts.FacePass | None" = None,
                    face_note: str = "") -> tuple[Image.Image, str]:
        """Save the Ming layers (Ming order of the project's preset, unless ``meta`` names one)
        as the current split and set up the slots of the preset (design 1). ``face`` is the
        face pass, merged in."""
        meta = {"preset": self.project.ming.preset, **meta}
        run = mingparts.save_run(self.folder, layers, meta,
                                 (self.project.canvas.width, self.project.canvas.height), sent_base_sha256, face)
        seconds = float(meta.get("seconds") or 0.0)
        added, notes = self.setup_ming_slots()
        mouth = "。口のレイヤーはほぼ空なので、口は今までどおり塗ったマスクを使います" \
            if run.meta.get("mouth_almost_empty") else ""
        fp = run.meta.get("face_pass")
        face_msg = (f"。顔パス: {fp['seconds']} 秒、口 {fp['mouth_pixels']} 画素"
                    + (f"（顎の肌 {fp['mouth_skin_removed']} 画素を除きました）" if fp.get("mouth_skin_removed") else "")
                    if fp else (f"。{face_note}" if face_note else ""))
        swapped = f"。{mingparts.SWAP_NOTE}" if (self.ming() and self.ming().swapped) else ""
        msg = (f"パーツに分けました（{seconds:.1f} 秒、{mingparts.preset_of(run.preset).layer_count} レイヤー、"
               "背景は使いません）"
               + (f"。部位を追加: {'・'.join(added)}" if added else "")
               + "".join(f"。{n}" for n in notes) + face_msg + mouth + swapped)
        return Image.open(run.sheet_path()).convert("RGB"), msg

    def setup_ming_slots(self) -> tuple[list[str], list[str]]:
        """Make the slot list follow the Ming parts of the current split's preset: add missing
        table slots, drop empty table slots of parts this split does not have, keep every slot
        that has variants, drop the old empty 表情, and put the slots in table order (others
        after them). Returns ``(added labels, notes)``."""
        p = self.project
        run = self.ming()
        table = mingparts.slot_table(run.preset if run is not None else p.ming.preset)
        has = {s.id: any(v.id != "default" for v in s.variants) for s in p.slots}
        added: list[str] = []
        notes: list[str] = []
        listed = {d.id for d in table}
        if "face" in has and not has["face"]:
            p.slots = [s for s in p.slots if s.id != "face"]
            notes.append("表情は目・眉・口に分かれたので、空の「表情」を外しました")
        if "legs" in has:
            legs = p.slot("legs")
            if has["legs"] and parts.is_legacy_painted(self.folder, p, "legs"):
                if legs.label == "足" and all(s.label != mingparts.LEGACY_LEGS_LABEL for s in p.slots):
                    legs.label = mingparts.LEGACY_LEGS_LABEL
                    notes.append("差分のある「足」は「足（旧）」として塗る方式のまま残しました")
            elif not has["legs"] and legs.label == "足" and all(s.label != "脚" for s in p.slots):
                legs.label = "脚"
        # an empty table slot of a part this split does not have (10 レイヤー版: 上着・スカート・脚) goes
        p.slots = [s for s in p.slots if not (s.id in mingparts.SLOT_DEFS and s.id not in listed and not has[s.id])]
        for d in table:
            if any(s.id == d.id for s in p.slots):
                continue
            try:
                slot = p.add_slot(d.id, d.label)
            except ValueError as exc:  # e.g. a custom slot already uses the label
                notes.append(f"{d.label} を追加できません（{exc}）")
                continue
            if d.id in mingparts.FACE_SLOTS:
                slot.variants[0].label = mingparts.NEW_SLOT_DEFAULT_LABEL
            added.append(d.label)
        order = {d.id: i for i, d in enumerate(mingparts.SLOT_TABLE)}
        p.slots = sorted(p.slots, key=lambda s: order.get(s.id, len(order)))  # stable for the rest
        self.save()
        return added, notes

    # -- 範囲の表示と広さ (R1.3, R4.1) ------------------------------------------------------
    def is_used(self, slot_id: str) -> bool:
        return slot_id in parts.used_slots(self.project)

    def slot_grow(self, slot_id: str) -> int | None:
        """The 「範囲の広さ」 of a Ming slot (px on a 1024 px wide picture), None for painted slots."""
        if not self.ming_handles(slot_id):
            return None
        return int(self.project.slot_grow_px.get(slot_id, mingparts.SLOT_DEFS[slot_id].grow))

    def set_slot_grow(self, slot_id: str, px: int) -> None:
        if not self.ming_handles(slot_id):
            raise parts.PartsError("この部位は塗って範囲を作るので、広さは変えられません")
        grow = dict(self.project.slot_grow_px)
        grow[slot_id] = int(px)
        self.project.slot_grow_px = grow  # validated on save
        self.save()

    ARM_HINT = ("腕の形を変える（上げる・腰に当てる）ときは「ポーズを変える」をオンにするか、"
                "腕の行き先を塗り足してください")

    def is_arm(self, slot_id: str) -> bool:
        return slot_id in mingparts.ARM_SLOTS and self.ming_handles(slot_id)

    def slot_pose(self, slot_id: str) -> bool:
        return slot_id in self.project.slot_pose

    def set_slot_pose(self, slot_id: str, on: bool) -> None:
        """「ポーズを変える（範囲を広げる）」 of an arm: the redraw may repaint the movable box (not the
        face or the front hair); the PSD still cuts out the arm shape only, and the new arm is
        laid over the clothes."""
        if not self.is_arm(slot_id):
            raise parts.PartsError("「ポーズを変える」は Ming で分けた腕だけで使えます")
        pose = set(self.project.slot_pose)
        (pose.add if on else pose.discard)(slot_id)
        self.project.slot_pose = sorted(pose)
        self.save()

    def rebuild_advice(self) -> list[str]:
        """Variants ("slot/variant") whose range changed since they were redrawn: 作り直し推奨.
        Nothing is removed; an empty list without a base picture."""
        if not self.has_base():
            return []
        try:
            return parts.range_changed_variants(self.folder, self.project,
                                                parts.slot_ranges(self.folder, self.project))
        except (parts.PartsError, OSError, ValueError):
            return []

    def range_view(self, slot_id: str) -> tuple[Image.Image, str]:
        """The base picture with ``slot_id``'s range (as a redraw would use it now) in red."""
        base = parts.load_base(self.folder)
        shown = np.asarray(on_background(compose.to_image(base), "白"), dtype=np.float64)
        if not self.ming_handles(slot_id):
            r = parts.slot_ranges(self.folder, self.project)[slot_id]
            note = ("この部位は範囲を塗って作ります（「塗り足す」で塗ってください）" if not r.any()
                    else "この部位の範囲（今までの差分で塗った所）")
            w = r.astype(np.float64)
        else:
            weights = parts.ming_weights(self.folder, self.project, self.ming(), base,
                                         parts.used_slots(self.project, slot_id))
            m = weights.get(slot_id)
            add = parts.painted_additions(self.folder, self.project, slot_id)
            w = np.zeros(base.shape[:2]) if m is None else m.astype(np.float64) / 255.0
            for a in add:
                w = np.maximum(w, (a > 0).astype(np.float64))
            n = int((w > 0).sum())
            note = (f"Ming のパーツから作った範囲: {n} 画素" + ("（塗り足しを含む）" if add else "")
                    if n else "Ming のパーツが空なので、範囲を塗ってください")
            if n and self.is_arm(slot_id) and self.slot_pose(slot_id):
                try:  # ポーズを変える: show what the redraw may repaint (the box without the face)
                    rm = parts.redraw_mask(self.folder, self.project, slot_id, None)
                    w = np.maximum(w, rm.mask.astype(np.float64) / 255.0)
                    note += (f"。ポーズを変える: 描き直してよい所 {int((w > 0).sum())} 画素"
                             "（顔・前髪は除く。PSD では腕の形の所だけ抜き、新しい腕は服の上に重ねます）")
                except parts.PartsError as exc:
                    note += f"。{exc}"
        run = self.ming()
        if run is not None and run.swapped and slot_id in ("eyes", "eyebrows"):
            note += f"。{mingparts.SWAP_NOTE}"
        if self.is_arm(slot_id):
            note += f"。{self.ARM_HINT}"
        red = np.array([255.0, 0.0, 0.0])
        a = (w * 0.55)[:, :, None]
        out = shown * (1.0 - a) + red * a
        return Image.fromarray(np.rint(out).astype(np.uint8), "RGB"), note

    # -- 手直し (R3.3, R3.4) ----------------------------------------------------------
    def _need_split(self) -> mingparts.MingRun:
        run = self.ming()
        if run is None:
            raise parts.PartsError("先に「パーツに分ける」をしてください")
        return run

    def part_overlay(self) -> Image.Image:
        """色分け表示: which part every pixel went to (after the fixes)."""
        return mingparts.owner_overlay(self._need_split(), parts.load_base(self.folder))

    def fix_parts(self, part_id: str, painted: Image.Image) -> str:
        """「この色の所を ○○ にする」: the painted pixels now belong to ``part_id``."""
        self._need_split()
        mask = np.asarray(painted.convert("L")) > 0
        counts = mingparts.save_fix(self.folder, part_id, mask)
        return (f"{int(mask.sum())} 画素を「{mingparts.fix_label(part_id)}」にしました"
                f"（手直し 合計 {sum(counts.values())} 画素）")

    def clear_fixes(self) -> str:
        self._need_split()
        mingparts.clear_fixes(self.folder)
        return "手直しを全部消しました"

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
        plans = parts.arm_plans(self.folder, self.project, ranges, base)
        cut = parts.layer_ranges(self.folder, self.project, ranges, base, plans=plans)
        hollow = compose.hollow_base(base, cut)
        if plans:  # 腕の下の描き足し, and Ming's arms laid over it as in the PSD (not cut in)
            where = mingarms.fill_where(plans, base.shape[:2])
            fill = mingarms.fill_layer(mingarms.fill(self.ming(), base, where), base.shape[:2])
            on = fill[:, :, 3] > 0
            hollow[on] = fill[on]
        for s in self.project.slots:
            s.variant(selection.get(s.id, "default"))  # raises KeyError for an unknown variant
        every, _ = parts.variant_layers(self.folder, self.project, ranges, base, only=selection, cut=cut)
        layers = {s.id: every[s.id][selection.get(s.id, "default")] for s in self.project.slots}
        on_top = [s.id for s in self.project.slots if parts.is_on_top(s.id)]
        laid = {sid: (np.zeros(r.shape, bool) if sid in plans else r) for sid, r in cut.items()}
        out = compose.compose_combination(hollow, laid, layers, on_top)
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
