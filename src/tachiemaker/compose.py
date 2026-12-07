"""Composition core (task 3, design.md "どう組み替えても違和感がない").

Three rules make every combination consistent:
1. A variant is always built from the base picture:
   ``V = base * (1 - m) + candidate * m`` with ``m = min(mask, blur(mask, r))``.
   Where the mask is 0, ``m`` is exactly 0 and V equals the base byte for byte.
2. Slot ranges ``R_s`` (union of the slot's masks) never overlap.
3. The PSD base is the base picture with every ``R_s`` cut out. A slot layer
   holds pixels only inside its own ``R_s``.

All images are full-canvas straight-alpha RGBA, ``uint8``. Masks are ``uint8``
arrays (0..255), ``H x W``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageFilter

Array = np.ndarray


# -- conversions -------------------------------------------------------------
def to_rgba(img: Image.Image | Array) -> Array:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"RGBA 画像が必要です: shape={arr.shape}")
    return arr.copy()


def to_mask(img: Image.Image | Array) -> Array:
    """Grayscale mask, white = redraw. Returns ``uint8`` ``H x W``."""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("L"), dtype=np.uint8).copy()
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"マスクは 2 次元の配列が必要です: shape={arr.shape}")
    return arr.astype(np.uint8, copy=True)


def to_image(arr: Array) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(arr), "RGBA")


def check_size(base: Array, mask: Array, what: str = "マスク") -> None:
    if mask.shape != base.shape[:2]:
        raise ValueError(
            f"{what}の寸法 {mask.shape[1]}x{mask.shape[0]} が基準絵 "
            f"{base.shape[1]}x{base.shape[0]} と違います"
        )


# -- feathering and paste-back ------------------------------------------------
def inner_feather(mask: Array, radius: float = 4.0) -> Array:
    """``m = min(mask, blur(mask, r))``: soft only on the inside of the mask.

    ``blur`` never goes below 0 outside, and ``min`` never exceeds ``mask``, so
    ``m`` is 0 wherever ``mask`` is 0 and ``m <= mask`` everywhere.
    """
    mask = to_mask(mask)
    if radius <= 0:
        return mask
    blurred = np.asarray(
        Image.fromarray(mask, "L").filter(ImageFilter.GaussianBlur(radius)), dtype=np.uint8
    )
    return np.minimum(mask, blurred)


def paste_back(base: Array, candidate: Array, m: Array) -> Array:
    """Blend ``candidate`` into ``base`` by weight ``m`` (0..255).

    ``candidate`` is straight RGBA, or RGB/RGBA given as a PIL image. An RGB
    candidate keeps the base alpha (no new silhouette). Pixels with ``m == 0``
    are copied from ``base`` unchanged, so the outside is byte-identical.
    Alpha follows ``α = α_base (1 - m) + α_V m``; color is blended weighted by
    alpha so transparent pixels do not tint their neighbours.
    """
    base = to_rgba(base)
    if isinstance(candidate, Image.Image):
        if candidate.mode != "RGBA":
            rgb = np.asarray(candidate.convert("RGB"), dtype=np.uint8)
            cand = np.concatenate([rgb, base[:, :, 3:4]], axis=2)
        else:
            cand = to_rgba(candidate)
    else:
        cand = to_rgba(candidate)
    if cand.shape != base.shape:
        raise ValueError(
            f"候補の寸法 {cand.shape[1]}x{cand.shape[0]} が基準絵 "
            f"{base.shape[1]}x{base.shape[0]} と違います"
        )
    m = np.asarray(m, dtype=np.uint8)
    check_size(base, m, "合成の重み")
    w = m.astype(np.float64)[:, :, None] / 255.0
    ab = base[:, :, 3:4].astype(np.float64) / 255.0
    ac = cand[:, :, 3:4].astype(np.float64) / 255.0
    a = ab * (1.0 - w) + ac * w
    num = (
        base[:, :, :3].astype(np.float64) * ab * (1.0 - w)
        + cand[:, :, :3].astype(np.float64) * ac * w
    )
    color = np.divide(num, a, out=np.zeros_like(num), where=a > 0)
    out = np.concatenate([color, a * 255.0], axis=2)
    out = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    inside = (m > 0)[:, :, None]
    out = np.where(inside, out, base)  # outside the mask: the base, untouched
    full = (m == 255)[:, :, None]
    return np.where(full, cand, out)


def build_variant(base: Array, candidate: Array, mask: Array, feather_px: float = 4.0) -> Array:
    """Full-body picture of one variant: base outside, candidate inside."""
    base = to_rgba(base)
    mask = to_mask(mask)
    check_size(base, mask)
    return paste_back(base, candidate, inner_feather(mask, feather_px))


# -- slot ranges and overlaps ------------------------------------------------
def slot_range(masks: Sequence[Array], shape: tuple[int, int]) -> Array:
    """``R_s``: every pixel any of the slot's masks touches. ``bool`` ``H x W``."""
    out = np.zeros(shape, dtype=bool)
    for mask in masks:
        mask = to_mask(mask)
        if mask.shape != shape:
            raise ValueError(f"マスクの寸法 {mask.shape[::-1]} が {shape[::-1]} と違います")
        out |= mask > 0
    return out


@dataclass(frozen=True)
class Overlap:
    slot_a: str
    slot_b: str
    pixels: int
    bbox: tuple[int, int, int, int]  # left, top, right, bottom (right/bottom exclusive)
    first: tuple[int, int]  # (x, y) of the first overlapping pixel in scan order

    def describe(self) -> str:
        return (
            f"{self.slot_a} と {self.slot_b} が {self.pixels} 画素重なっています"
            f"（範囲 {self.bbox}、最初の位置 x={self.first[0]}, y={self.first[1]}）"
        )


class OverlapError(ValueError):
    def __init__(self, overlaps: list[Overlap]):
        self.overlaps = overlaps
        super().__init__("スロット範囲が重なっています: " + "; ".join(o.describe() for o in overlaps))


def find_overlaps(ranges: Mapping[str, Array]) -> list[Overlap]:
    ids = list(ranges)
    found: list[Overlap] = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            both = ranges[a] & ranges[b]
            n = int(both.sum())
            if n:
                ys, xs = np.nonzero(both)
                found.append(Overlap(
                    a, b, n,
                    (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    (int(xs[0]), int(ys[0])),
                ))
    return found


def overlap_map(ranges: Mapping[str, Array], shape: tuple[int, int]) -> Array:
    """Boolean map of every pixel claimed by two or more slots (for red display)."""
    count = np.zeros(shape, dtype=np.int32)
    for r in ranges.values():
        count += r.astype(np.int32)
    return count > 1


def require_no_overlap(ranges: Mapping[str, Array]) -> None:
    found = find_overlaps(ranges)
    if found:
        raise OverlapError(found)


# -- layers and the hollowed base -----------------------------------------------
def make_layer(variant_full: Array, range_s: Array) -> Array:
    """Full-canvas RGBA holding the variant only inside ``R_s``; zero elsewhere."""
    variant_full = to_rgba(variant_full)
    if range_s.shape != variant_full.shape[:2]:
        raise ValueError("範囲の寸法が画像と違います")
    return np.where(range_s[:, :, None], variant_full, np.uint8(0)).astype(np.uint8)


def hollow_base(base: Array, ranges: Mapping[str, Array]) -> Array:
    """The base picture with every slot range cut out (fully transparent)."""
    base = to_rgba(base)
    cut = np.zeros(base.shape[:2], dtype=bool)
    for r in ranges.values():
        cut |= r
    return np.where(cut[:, :, None], np.uint8(0), base).astype(np.uint8)


def backdrop_colour(rgb: Array, alpha: Array) -> Array | None:
    """The colour of the picture's old background: the median RGB of the pixels the cut-out made
    fully transparent (None when there are none)."""
    gone = np.asarray(alpha) == 0
    if not gone.any():
        return None
    return np.median(np.asarray(rgb)[:, :, :3][gone].astype(np.float64), axis=0)


def unmix_backdrop(rgba: Array, bg: Array | None) -> Array:
    """色の白抜き of a cut-out: a see-through edge pixel (0 < alpha < 255) still holds the old
    background mixed in, ``C = α F + (1 - α) B``; it gets back ``F = B + (C - B) / α`` (clipped), so
    laid on the old background it is the same colour again (within rounding). Opaque and fully
    transparent pixels stay as they are."""
    out = to_rgba(rgba)
    if bg is None:
        return out
    a = out[:, :, 3]
    semi = (a > 0) & (a < 255)
    if not semi.any():
        return out
    c = out[:, :, :3][semi].astype(np.float64)
    al = a[semi].astype(np.float64)[:, None] / 255.0
    b = np.asarray(bg, np.float64)[None, :]
    out[:, :, :3][semi] = np.rint(np.clip(b + (c - b) / al, 0, 255)).astype(np.uint8)
    return out


def default_layer(base: Array, range_s: Array) -> Array:
    """The default variant ("基準絵のまま"): the base inside ``R_s``."""
    return make_layer(base, range_s)


def over(dst: Array, src: Array) -> Array:
    """``src`` laid over ``dst`` ("normal" blending, straight RGBA, like the PSD)."""
    sa = src[:, :, 3:4].astype(np.float64) / 255.0
    da = dst[:, :, 3:4].astype(np.float64) / 255.0
    a = sa + da * (1.0 - sa)
    num = src[:, :, :3].astype(np.float64) * sa + dst[:, :, :3].astype(np.float64) * da * (1.0 - sa)
    color = np.divide(num, a, out=np.zeros_like(num), where=a > 0)
    out = np.rint(np.clip(np.concatenate([color, a * 255.0], axis=2), 0, 255)).astype(np.uint8)
    return np.where((src[:, :, 3] > 0)[:, :, None], out, dst).astype(np.uint8)


def compose_combination(
    hollow: Array,
    ranges: Mapping[str, Array],
    layers: Mapping[str, Array],
    on_top: Sequence[str] = (),
) -> Array:
    """One combination: hollowed base plus one layer per slot.

    Ranges never overlap, so each slot simply owns its pixels; the result is
    exact (no rounding) and independent of slot order.

    ``on_top`` slots (the arms) may also hold pixels outside their range (a raised arm
    in front of the clothes). They go last: inside their range they replace, outside
    they are laid over what is there, as in the PSD.
    """
    require_no_overlap(ranges)
    out = to_rgba(hollow)
    for slot_id, layer in layers.items():
        if slot_id not in ranges:
            raise KeyError(f"範囲のないスロット: {slot_id}")
        if slot_id in on_top:
            continue
        r = ranges[slot_id]
        out = np.where(r[:, :, None], layer, out).astype(np.uint8)
    for slot_id in on_top:
        if slot_id not in layers:
            continue
        r, layer = ranges[slot_id], to_rgba(layers[slot_id])
        out = np.where(r[:, :, None], layer, out).astype(np.uint8)
        outside = np.where(r[:, :, None], np.uint8(0), layer).astype(np.uint8)
        out = over(out, outside)
    return out


def alpha_blend_formula(alpha_base: Array, alpha_v: Array, m: Array) -> Array:
    """Reference for the alpha rule ``α = α_base (1 - m) + α_V m`` (float, 0..1)."""
    w = np.asarray(m, dtype=np.float64) / 255.0
    return alpha_base * (1.0 - w) + alpha_v * w


def outside_identical(variant: Array, base: Array, mask: Array) -> bool:
    """True when ``variant`` equals ``base`` byte for byte wherever ``mask == 0``."""
    outside = to_mask(mask) == 0
    return bool(np.array_equal(to_rgba(variant)[outside], to_rgba(base)[outside]))
