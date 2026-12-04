"""Layered PSD writer for YMM4 and its read-back inspection.

Layout (design.md "YMM4 用の PSD と透過 PNG"):
- One top-level group per slot, named with the slot's Japanese label.
- Inside a group, one normal-blend pixel layer per image option. Only the
  default option is visible. ``none`` has no layer, so "なし" = all off.
- Fixed layers (bangs, back hair, ...) are top-level pixel layers.
- 8 bit RGB with per-layer transparency, plus a transparent merged image.
- No special layer-name prefixes or scripts.

Task 10 reuses ``build_psd`` / ``write_psd`` / ``inspect_psd``.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import Group, Layer, PixelLayer
from psd_tools.composite import composite as _psd_composite
from psd_tools.constants import BlendMode, ChannelID

from .schema import NONE_OPTION, SLOT_ORDER, PartSet

PSD_NAME_ENCODING = "cp932"  # legacy layer name; the Unicode name is also written
BACKGROUNDS: dict[str, tuple[int, int, int]] = {"white": (255, 255, 255), "black": (0, 0, 0)}
MAX_CHANNEL_DIFF = 1  # R6.4: up to 1/255 per RGB channel


@dataclass
class PartAssets:
    """Full-canvas straight-alpha RGBA images keyed by part ID."""

    options: dict[tuple[str, str], Image.Image] = field(default_factory=dict)
    fixed: dict[str, Image.Image] = field(default_factory=dict)

    def check(self, partset: PartSet) -> None:
        size = (partset.canvas.width, partset.canvas.height)
        problems: list[str] = []
        for slot in partset.slots:
            for opt in slot.image_options():
                img = self.options.get((slot.id, opt.id))
                problems += _image_problems(f"{slot.id}/{opt.id}", img, size)
            if (slot.id, NONE_OPTION) in self.options:
                problems.append(f"{slot.id}/{NONE_OPTION} に画像は置けません")
        for fx in partset.fixed:
            problems += _image_problems(f"fixed/{fx.id}", self.fixed.get(fx.id), size)
        known = {(s.id, o.id) for s in partset.slots for o in s.image_options()}
        extra = sorted(set(self.options) - known - {(s.id, NONE_OPTION) for s in partset.slots})
        extra_f = sorted(set(self.fixed) - {f.id for f in partset.fixed})
        if extra or extra_f:
            problems.append(f"部品表にない画像があります: {extra + extra_f}")
        if problems:
            raise ValueError("素材の不備: " + "; ".join(problems))


def _image_problems(name: str, img: Image.Image | None, size: tuple[int, int]) -> list[str]:
    if img is None:
        return [f"{name} の画像がありません"]
    out = []
    if img.mode != "RGBA":
        out.append(f"{name} が RGBA ではありません（{img.mode}）")
    if img.size != size:
        out.append(f"{name} の寸法 {img.size} がキャンバス {size} と違います")
    elif img.mode == "RGBA" and img.getchannel("A").getbbox() is None:
        out.append(f"{name} が完全に透明です")
    return out


# -- reference compositing ---------------------------------------------------
def visible_images(partset: PartSet, assets: PartAssets, selection: Mapping[str, str]) -> list[Image.Image]:
    """Images shown for ``selection``, bottom to top."""
    sel = partset.check_selection(dict(selection))
    out: list[Image.Image] = []
    for layer_id in partset.draw_order:
        if partset.is_slot(layer_id):
            if sel[layer_id] != NONE_OPTION:
                out.append(assets.options[(layer_id, sel[layer_id])])
        elif partset.fixed_layer(layer_id).visible:
            out.append(assets.fixed[layer_id])
    return out


def _compose_float(images: Iterable[Image.Image], size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Normal "over" blending in float; returns premultiplied color and alpha."""
    w, h = size
    color = np.zeros((h, w, 3), dtype=np.float64)
    alpha = np.zeros((h, w, 1), dtype=np.float64)
    for img in images:
        arr = np.asarray(img, dtype=np.float64) / 255.0
        a = arr[:, :, 3:4]
        color = arr[:, :, :3] * a + color * (1.0 - a)
        alpha = a + alpha * (1.0 - a)
    return color, alpha


def compose(partset: PartSet, assets: PartAssets, selection: Mapping[str, str]) -> Image.Image:
    """Straight-alpha 8-bit RGBA of one state, normal blending (the PNG reference)."""
    size = (partset.canvas.width, partset.canvas.height)
    color, alpha = _compose_float(visible_images(partset, assets, selection), size)
    straight = np.divide(color, alpha, out=np.zeros_like(color), where=alpha > 0)
    rgba = np.concatenate([straight, alpha], axis=2)
    return Image.fromarray(np.rint(rgba * 255.0).astype(np.uint8), "RGBA")


def flatten(img: Image.Image, background: tuple[int, int, int]) -> np.ndarray:
    """Straight RGBA over an opaque background, rounded once, as int16 RGB."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float64) / 255.0
    a = arr[:, :, 3:4]
    bg = np.asarray(background, dtype=np.float64) / 255.0
    return np.rint((arr[:, :, :3] * a + bg * (1.0 - a)) * 255.0).astype(np.int16)


def max_diff_on_backgrounds(a: Image.Image, b: Image.Image) -> dict[str, int]:
    return {name: int(np.abs(flatten(a, bg) - flatten(b, bg)).max()) for name, bg in BACKGROUNDS.items()}


# -- writing ---------------------------------------------------------------
def _set_name(layer: Layer, label: str) -> None:
    layer.name = label  # writes the Unicode name block ('luni')
    try:
        label.encode(PSD_NAME_ENCODING)
        layer._record.name = label  # legacy name for readers that skip 'luni'
    except UnicodeEncodeError:
        layer._record.name = "?"


def _pixel_layer(img: Image.Image, parent, label: str, visible: bool) -> PixelLayer:
    bbox = img.getchannel("A").getbbox()
    left, top = bbox[0], bbox[1]
    layer = PixelLayer.frompil(img.crop(bbox), parent, name="layer", top=top, left=left)
    _set_name(layer, label)
    layer.visible = visible
    return layer


def build_psd(partset: PartSet, assets: PartAssets) -> PSDImage:
    assets.check(partset)
    size = (partset.canvas.width, partset.canvas.height)
    psd = PSDImage.new("RGBA", size, color=(0, 0, 0, 0), depth=8)
    # Merged image: keep its transparency instead of a black backdrop.
    psd._background_color = None
    psd._merged_alpha = True
    for layer_id in partset.draw_order:  # bottom to top; each append goes on top
        if partset.is_slot(layer_id):
            slot = partset.slot(layer_id)
            group = Group.new(psd, name="group", open_folder=True)
            _set_name(group, slot.label)
            # Append in reverse so the first declared option is listed on top.
            for opt in reversed(slot.image_options()):
                _pixel_layer(assets.options[(slot.id, opt.id)], group, opt.label, opt.id == slot.default)
        else:
            fx = partset.fixed_layer(layer_id)
            _pixel_layer(assets.fixed[fx.id], psd, fx.label, fx.visible)
    return psd


def write_psd(path: str | Path, partset: PartSet, assets: PartAssets) -> Path:
    """Write atomically: a temp file in the same folder, then replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    psd = build_psd(partset, assets)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        psd.save(tmp, encoding=PSD_NAME_ENCODING)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


# -- read-back -------------------------------------------------------------
def _top_level(psd: PSDImage) -> list[Layer]:
    return list(psd)  # bottom to top


def render_psd_state(psd: PSDImage, partset: PartSet, selection: Mapping[str, str]) -> Image.Image:
    """Toggle layer visibility as a YMM4 user would, then composite the layers."""
    sel = partset.check_selection(dict(selection))
    by_label = {layer.name: layer for layer in _top_level(psd)}
    saved = [(layer, layer.visible) for layer in psd.descendants()]
    try:
        for slot in partset.slots:
            group = by_label[slot.label]
            want = None if sel[slot.id] == NONE_OPTION else slot.option(sel[slot.id]).label
            for child in group:
                child.visible = child.name == want
        # Float result, rounded once here. PSDImage.composite() truncates when
        # it converts to 8 bit, which alone can cost 1/255 on soft edges.
        color, _, alpha = _psd_composite(psd, force=True)
    finally:
        for layer, vis in saved:
            layer.visible = vis
    rgba = np.concatenate([np.where(alpha > 0, color, 0.0), alpha], axis=2)
    return Image.fromarray(np.rint(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _alpha(img: Image.Image) -> np.ndarray:
    return np.asarray(img.getchannel("A"))


def inspect_psd(path: str | Path, partset: PartSet, assets: PartAssets) -> list[Check]:
    """Read the saved PSD back and check structure, defaults, alpha and pixels."""
    checks: list[Check] = []
    psd = PSDImage.open(path)
    size = (partset.canvas.width, partset.canvas.height)

    # 1. header
    layer_count = psd._record.layer_and_mask_information.layer_info.layer_count
    ok = psd.color_mode == 3 and psd.depth == 8 and psd.size == size and psd.channels == 4 and layer_count < 0
    checks.append(Check("形式", ok, f"RGB={psd.color_mode == 3} depth={psd.depth} size={psd.size} "
                         f"channels={psd.channels} 統合画像の透過={'あり' if layer_count < 0 else 'なし'}"))

    # 2. hierarchy (top to bottom, as an editor lists it)
    expected_top: list[tuple[str, str, list[str]]] = []
    for layer_id in reversed(partset.draw_order):
        if partset.is_slot(layer_id):
            s = partset.slot(layer_id)
            expected_top.append(("group", s.label, [o.label for o in s.image_options()]))
        else:
            expected_top.append(("pixel", partset.fixed_layer(layer_id).label, []))
    actual_top = []
    for layer in reversed(_top_level(psd)):
        kids = [c.name for c in reversed(list(layer))] if layer.is_group() else []
        actual_top.append(("group" if layer.is_group() else layer.kind, layer.name, kids))
    nested = [c.name for g in psd if g.is_group() for c in g if c.is_group()]
    blend_ok = all(
        layer.blend_mode in (BlendMode.NORMAL, BlendMode.PASS_THROUGH) and layer.opacity == 255
        and not layer.clipping and not layer.has_mask()
        for layer in psd.descendants()
    )
    ok = actual_top == expected_top and not nested and blend_ok
    checks.append(Check("階層と描画順", ok, " > ".join(
        f"{n}[{'・'.join(k)}]" if t == "group" else n for t, n, k in actual_top)
        + ("" if blend_ok else "（通常合成・不透明度100%・マスクなし以外の層あり）")))

    # 3. initial visibility
    problems = []
    defaults = partset.default_selection()
    by_label = {layer.name: layer for layer in psd}
    for slot in partset.slots:
        g = by_label.get(slot.label)
        if g is None:
            problems.append(f"{slot.label} がない")
            continue
        if not g.visible:
            problems.append(f"{slot.label} グループが非表示")
        shown = [c.name for c in g if c.visible]
        want = [] if defaults[slot.id] == NONE_OPTION else [slot.option(defaults[slot.id]).label]
        if shown != want:
            problems.append(f"{slot.label}: 表示 {shown or 'なし'}、期待 {want or 'なし'}")
    for fx in partset.fixed:
        layer = by_label.get(fx.label)
        if layer is None or layer.visible != fx.visible:
            problems.append(f"{fx.label} の表示が {fx.visible} ではない")
    shown_desc = ", ".join(
        f"{s.label}={'なし' if defaults[s.id] == NONE_OPTION else s.option(defaults[s.id]).label}"
        for s in partset.slots)
    checks.append(Check("初期表示", not problems, "; ".join(problems) or shown_desc))

    # 4. transparency of every pixel layer
    problems = []
    partial_total = 0
    for layer in psd.descendants():
        if layer.is_group():
            continue
        ids = [c.id for c in layer._record.channel_info]
        if ChannelID.TRANSPARENCY_MASK not in ids:
            problems.append(f"{layer.name}: 透過チャンネルなし")
            continue
        l, t, r, b = layer.bbox
        if l < 0 or t < 0 or r > size[0] or b > size[1]:
            problems.append(f"{layer.name}: キャンバス外 {layer.bbox}")
        a = _alpha(layer.topil())
        partial_total += int(((a > 0) & (a < 255)).sum())
        if (a == 0).sum() == 0:
            problems.append(f"{layer.name}: 透明画素なし")
    corners = _alpha(psd.composite(force=True))[[0, 0, -1, -1], [0, -1, 0, -1]]
    if corners.any():
        problems.append("合成結果の四隅が透明ではない")
    checks.append(Check("透過", not problems,
                        "; ".join(problems) or f"全層に透過チャンネル、半透明画素 {partial_total} 個、四隅は透明"))

    # 5. stored merged image equals the default state
    merged = psd.topil()
    ref_default = compose(partset, assets, defaults)
    if merged is None:
        checks.append(Check("統合画像", False, "統合画像がない"))
    else:
        d = max_diff_on_backgrounds(merged.convert("RGBA"), ref_default)
        checks.append(Check("統合画像", max(d.values()) <= MAX_CHANNEL_DIFF, f"初期状態との最大差 {d}"))

    # 6. every state rendered from layers equals the reference composite
    worst = {name: 0 for name in BACKGROUNDS}
    bad: list[str] = []
    renders: dict[str, Image.Image] = {}
    combos = list(partset.combinations())
    for sel in combos:
        cid = partset.combo_id(sel)
        img = render_psd_state(psd, partset, sel)
        renders[cid] = img
        d = max_diff_on_backgrounds(img, compose(partset, assets, sel))
        for k, v in d.items():
            worst[k] = max(worst[k], v)
        if max(d.values()) > MAX_CHANNEL_DIFF:
            bad.append(f"{cid} {d}")
    checks.append(Check(f"全 {len(combos)} 状態の再現", not bad,
                        "; ".join(bad) or f"PSD の層から合成した画像と参照画像の最大差 {worst}（白・黒背景）"))

    # 7. switching one slot changes nothing outside the old/new images
    bad = []
    pairs = 0
    for sel in combos:
        for slot in partset.slots:
            for opt in slot.options:
                if opt.id <= sel[slot.id]:
                    continue  # each unordered pair once
                other = dict(sel, **{slot.id: opt.id})
                union = np.zeros((size[1], size[0]), dtype=bool)
                for oid in (sel[slot.id], opt.id):
                    if oid != NONE_OPTION:
                        union |= _alpha(assets.options[(slot.id, oid)]) > 0
                a, b = renders[partset.combo_id(sel)], renders[partset.combo_id(other)]
                pairs += 1
                for bg in BACKGROUNDS.values():
                    diff = np.abs(flatten(a, bg) - flatten(b, bg)).max(axis=2)
                    if diff[~union].any():
                        bad.append(f"{partset.combo_id(sel)} -> {slot.id}={opt.id}")
                        break
    checks.append(Check("1 部位だけの切り替え", not bad,
                        "; ".join(bad) or f"{pairs} 組の切り替えで、新旧の部位の外側の差は 0"))
    return checks


def combo_renders(path: str | Path, partset: PartSet) -> Iterable[tuple[str, dict[str, str], Image.Image]]:
    psd = PSDImage.open(path)
    for sel in partset.combinations():
        yield partset.combo_id(sel), sel, render_psd_state(psd, partset, sel)


# =============================================================================
# v1.0: any number of slots, "hollowed base + one visible layer per group"
# (task 7). The fixed-5-part API above stays for the legacy modules.
# =============================================================================
BASE_LAYER_LABEL = "土台"


@dataclass
class VariantSpec:
    id: str
    label: str
    image: Image.Image  # full-canvas RGBA, pixels only inside the slot range


@dataclass
class SlotSpec:
    id: str
    label: str
    variants: list[VariantSpec]  # first = default; listed top to bottom in the group
    default: str = "default"


@dataclass
class StackItem:
    """One top-level entry of a parts PSD: a fixed pixel layer or a slot's group."""

    kind: str  # "pixel" or "slot"
    label: str  # pixel: layer name; slot: the slot ID
    image: Image.Image | None = None  # pixel only


@dataclass
class ExportSpec:
    canvas: tuple[int, int]
    base: Image.Image  # base picture with all slot ranges cut out
    slots: list[SlotSpec]  # top to bottom, as the PSD lists them
    # None: "土台 + groups" (the usual PSD). Otherwise BOTTOM to top: part layers
    # (which together are exactly ``base``) with each slot's group placed among them.
    stack: list[StackItem] | None = None

    def top_level(self) -> list[tuple[str, str]]:
        """``(kind, name)`` of every top-level PSD entry, bottom to top."""
        if self.stack is None:
            return [("pixel", BASE_LAYER_LABEL)] + [("group", s.label) for s in reversed(self.slots)]
        by_id = {s.id: s for s in self.slots}
        return [("pixel", it.label) if it.kind == "pixel" else ("group", by_id[it.label].label)
                for it in self.stack]

    def check(self) -> None:
        problems: list[str] = []
        if self.stack is not None:
            ids = [it.label for it in self.stack if it.kind == "slot"]
            if sorted(ids) != sorted(s.id for s in self.slots) or len(ids) != len(set(ids)):
                problems.append("パーツの並びにスロットが過不足なく入っていません")
            for it in self.stack:
                if it.kind == "pixel" and (it.image is None or it.image.size != self.canvas
                                           or it.image.mode != "RGBA"):
                    problems.append(f"パーツ {it.label} が全キャンバスの RGBA ではありません")
        labels = [name for _, name in self.top_level()] if not problems else []
        if self.stack is None:
            labels = [BASE_LAYER_LABEL] + [s.label for s in self.slots]
        dup = sorted({x for x in labels if labels.count(x) > 1})
        if dup:
            problems.append(f"表示名が重複しています: {dup}")
        for s in self.slots:
            ids = [v.id for v in s.variants]
            if len(ids) != len(set(ids)):
                problems.append(f"{s.id} のバリエーション ID が重複しています")
            vl = [v.label for v in s.variants]
            if len(vl) != len(set(vl)):
                problems.append(f"{s.id} のバリエーション表示名が重複しています")
            if s.default not in ids:
                problems.append(f"{s.id} の既定 '{s.default}' がありません")
            for v in s.variants:
                if v.image.size != self.canvas or v.image.mode != "RGBA":
                    problems.append(f"{s.id}/{v.id} が全キャンバスの RGBA ではありません")
        if self.base.size != self.canvas or self.base.mode != "RGBA":
            problems.append("土台が全キャンバスの RGBA ではありません")
        if problems:
            raise ValueError("素材の不備: " + "; ".join(problems))

    def selections(self) -> Iterable[dict[str, str]]:
        import itertools

        pools = [[v.id for v in s.variants] for s in self.slots]
        for ids in itertools.product(*pools):
            yield {s.id: i for s, i in zip(self.slots, ids)}

    def combo_count(self) -> int:
        n = 1
        for s in self.slots:
            n *= len(s.variants)
        return n

    def default_selection(self) -> dict[str, str]:
        return {s.id: s.default for s in self.slots}


def _any_pixel_layer(img: Image.Image, parent, label: str, visible: bool) -> PixelLayer:
    """Like ``_pixel_layer`` but accepts a fully transparent image (1x1 stand-in)."""
    bbox = img.getchannel("A").getbbox() or (0, 0, 1, 1)
    layer = PixelLayer.frompil(img.crop(bbox), parent, name="layer", top=bbox[1], left=bbox[0])
    _set_name(layer, label)
    layer.visible = visible
    return layer


def build_spec_psd(spec: ExportSpec) -> PSDImage:
    spec.check()
    psd = PSDImage.new("RGBA", spec.canvas, color=(0, 0, 0, 0), depth=8)
    psd._background_color = None
    psd._merged_alpha = True
    def add_group(slot: SlotSpec) -> None:
        group = Group.new(psd, name="group", open_folder=True)
        _set_name(group, slot.label)
        for v in reversed(slot.variants):  # first variant listed on top
            _any_pixel_layer(v.image, group, v.label, v.id == slot.default)

    if spec.stack is not None:
        by_id = {s.id: s for s in spec.slots}
        for it in spec.stack:  # bottom to top; each append goes on top
            if it.kind == "pixel":
                _any_pixel_layer(it.image, psd, it.label, True)
            else:
                add_group(by_id[it.label])
        return psd
    _any_pixel_layer(spec.base, psd, BASE_LAYER_LABEL, True)  # bottom
    for slot in reversed(spec.slots):  # first slot ends up on top
        add_group(slot)
    return psd


def write_spec_psd(path: str | Path, spec: ExportSpec) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    psd = build_spec_psd(spec)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        psd.save(tmp, encoding=PSD_NAME_ENCODING)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def render_spec_state(psd: PSDImage, spec: ExportSpec, selection: Mapping[str, str]) -> Image.Image:
    """Toggle visibility like a YMM4 user, then composite the saved layers."""
    by_label = {layer.name: layer for layer in psd}
    saved = [(layer, layer.visible) for layer in psd.descendants()]
    try:
        for slot in spec.slots:
            want = next(v.label for v in slot.variants if v.id == selection[slot.id])
            group = by_label[slot.label]
            group.visible = True
            for child in group:
                child.visible = child.name == want
        color, _, alpha = _psd_composite(psd, force=True)
    finally:
        for layer, vis in saved:
            layer.visible = vis
    rgba = np.concatenate([np.where(alpha > 0, color, 0.0), alpha], axis=2)
    return Image.fromarray(np.rint(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA")


def reference_state(spec: ExportSpec, selection: Mapping[str, str]) -> Image.Image:
    """The expected picture: base plus the chosen layer of every slot, "over" blending."""
    def chosen(slot: SlotSpec) -> Image.Image:
        return next(v.image for v in slot.variants if v.id == selection[slot.id])

    if spec.stack is not None:
        by_id = {s.id: s for s in spec.slots}
        images = [it.image if it.kind == "pixel" else chosen(by_id[it.label]) for it in spec.stack]
    else:
        images = [spec.base] + [chosen(slot) for slot in reversed(spec.slots)]  # bottom to top
    color, alpha = _compose_float(images, spec.canvas)
    straight = np.divide(color, alpha, out=np.zeros_like(color), where=alpha > 0)
    rgba = np.concatenate([straight, alpha], axis=2)
    return Image.fromarray(np.rint(rgba * 255.0).astype(np.uint8), "RGBA")


@dataclass
class ReadbackResult:
    checks: list[Check]
    states: int
    max_diff: dict[str, int]
    failures: list[str]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def inspect_spec_psd(path: str | Path, spec: ExportSpec) -> ReadbackResult:
    """Structure, initial display, transparency and every combination vs the reference."""
    checks: list[Check] = []
    psd = PSDImage.open(path)
    size = spec.canvas
    layer_count = psd._record.layer_and_mask_information.layer_info.layer_count
    ok = psd.color_mode == 3 and psd.depth == 8 and psd.size == size and layer_count < 0
    checks.append(Check("形式", ok, f"RGB 8bit {psd.size} 統合画像の透過={'あり' if layer_count < 0 else 'なし'}"))

    by_label = {s.label: s for s in spec.slots}
    expected = [(name, [v.label for v in by_label[name].variants]) for kind, name in reversed(spec.top_level())
                if kind == "group"]
    actual = [(l.name, [c.name for c in reversed(list(l))])
              for l in reversed(list(psd)) if l.is_group()]
    top_actual = [("group" if l.is_group() else "pixel", l.name) for l in psd]  # bottom to top
    base_ok = top_actual == spec.top_level()
    nested = [c.name for g in psd if g.is_group() for c in g if c.is_group()]
    plain = all(
        l.blend_mode in (BlendMode.NORMAL, BlendMode.PASS_THROUGH) and l.opacity == 255
        and not l.clipping and not l.has_mask()
        for l in psd.descendants()
    )
    if spec.stack is None:
        layout = f"土台 + {[a for a, _ in actual]}"
    else:
        layout = "上から " + " > ".join(f"{n}/" if k == "group" else n for k, n in reversed(top_actual))
    checks.append(Check("階層", actual == expected and base_ok and not nested and plain, layout))

    problems = []
    groups = {l.name: l for l in psd if l.is_group()}
    for s in spec.slots:
        g = groups.get(s.label)
        if g is None:
            problems.append(f"{s.label} がない")
            continue
        shown = [c.name for c in g if c.visible]
        want = [next(v.label for v in s.variants if v.id == s.default)]
        if shown != want or not g.visible:
            problems.append(f"{s.label}: 表示 {shown}、期待 {want}")
    fixed = [name for kind, name in spec.top_level() if kind == "pixel"]
    for name in fixed:
        layer = next((l for l in psd if l.name == name and not l.is_group()), None)
        if layer is None or not layer.visible:
            problems.append(f"{name} が表示されていない")
    checks.append(Check("初期表示と 1 グループ 1 枚", not problems, "; ".join(problems) or "各グループ既定の 1 枚だけ表示"))

    problems = []
    for layer in psd.descendants():
        if layer.is_group():
            continue
        if ChannelID.TRANSPARENCY_MASK not in [c.id for c in layer._record.channel_info]:
            problems.append(f"{layer.name}: 透過チャンネルなし")
    checks.append(Check("透過", not problems, "; ".join(problems) or "全層に透過チャンネルあり"))

    worst = {name: 0 for name in BACKGROUNDS}
    failures: list[str] = []
    n = 0
    for sel in spec.selections():
        n += 1
        d = max_diff_on_backgrounds(render_spec_state(psd, spec, sel), reference_state(spec, sel))
        for k, v in d.items():
            worst[k] = max(worst[k], v)
        if max(d.values()) > MAX_CHANNEL_DIFF:
            failures.append("__".join(sel[s.id] for s in spec.slots) + f" {d}")
    checks.append(Check(f"全 {n} 組の読み戻し", not failures,
                        "; ".join(failures[:8]) or f"PSD から合成した画像と参照の最大差 {worst}（白・黒背景）"))
    return ReadbackResult(checks, n, worst, failures)
