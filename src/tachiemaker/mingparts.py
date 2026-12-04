"""Parts from Ming-Image 0.2 Design-Layer (11 layers), stored in the project.

Ming decides only the SHAPES. Every colour in the PSD still comes from the base
picture, so the old guarantee holds: outside a mask the result equals the base
byte for byte.

Ming's layer order is top to bottom (layer 1 = front hair, 11 = background).
The background layer is kept on disk but not used.

What the shapes are used for:
- 目・眉・口: the visible part of each layer is the redraw mask (and the slot
  range), so the face shading around them is never redrawn. The three masks
  never overlap. A nearly empty mouth layer falls back to the painted mask.
- 右腕・左腕: the arm layer, split at the body centre and grown a little, so a
  redraw does not clip the arm. Around the hands and fingers the Ming alpha
  itself is the weight (not grown, not feathered).
- PSD: the base picture with the slot ranges cut out is divided between the 10
  parts (each pixel goes to the part that shows most there), back hair at the
  bottom and front hair on top.

Folder:  ming/current.json  ->  ming/<run_id>/
           run.json  raw/NN-<part>.png (as Ming returned it)
           canvas/<part>.png (resized to the canvas)  sheet.png
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import compose

MING_DIR = "ming"
CURRENT_FILE = "current.json"
RUN_FILE = "run.json"
LAYER_COUNT = 11


@dataclass(frozen=True)
class Part:
    id: str
    label: str  # Japanese name used in the PSD
    ming_name: str  # the name in the Ming prompt
    description: str  # generic description for the default prompt


# Ming order: top to bottom (layer 1 first).
PARTS: tuple[Part, ...] = (
    Part("front-hair", "前髪", "Front Hair", "The bangs and front hair over the forehead and around the face."),
    Part("eyes", "目", "Eyes", "Both eyes with irises, highlights, pupils and upper eyelids."),
    Part("eyebrows", "眉", "Eyebrows", "Both eyebrows above the eyes."),
    Part("mouth", "口", "Mouth", "The mouth."),
    Part("head", "頭", "Head (Source Base)", "The skin of the face, ears and neck."),
    Part("topwear", "上着", "Topwear", "The upper-body clothing."),
    Part("arms", "腕", "Arms and Hands", "Both arms with sleeves and hands."),
    Part("bottomwear", "スカート", "Bottomwear", "The skirt or trousers."),
    Part("legs", "脚", "Legs and Footwear (Both)", "Both legs and the shoes."),
    Part("back-hair", "後ろ髪", "Back Hair", "The hair behind the head and body."),
    Part("background", "背景", "Background", "Plain solid white backdrop."),
)
KEPT: tuple[Part, ...] = PARTS[:-1]  # the background layer is dropped
PART_INDEX = {p.id: i for i, p in enumerate(PARTS)}

# Slots whose masks come from Ming, and the slots added by "パーツに分ける".
FACE_SLOTS: dict[str, str] = {"eyes": "eyes", "eyebrows": "eyebrows", "mouth": "mouth"}
ARM_SLOTS: dict[str, str] = {"right-arm": "right", "left-arm": "left"}  # right arm = left side of the picture
NEW_SLOTS: tuple[tuple[str, str], ...] = (("eyes", "目"), ("eyebrows", "眉"), ("mouth", "口"))
NEW_SLOT_DEFAULT_LABEL = "通常"
# Where a slot's folder goes in the PSD: just above this part. Others go on top.
SLOT_PART: dict[str, str] = {
    "eyes": "eyes", "eyebrows": "eyebrows", "mouth": "mouth",
    "right-arm": "arms", "left-arm": "arms", "face": "head", "legs": "legs",
}

ALPHA_MIN = 8.0 / 255.0  # below this a Ming pixel counts as empty
FULL_AT = 0.5  # visible share at which a face mask is fully white
MOUTH_MIN_PIXELS = 24  # fewer visible mouth pixels than this = "almost empty"
BROW_SPAN = 2.5  # brow range height = this x the brow height
BROW_GROW_X = 3
BROW_FEATHER_PX = 2
OWN_MIN = 0.1  # a pixel needs this visible share to belong to a part directly
ARM_GROW_PX = 12
HAND_COLOR_DIST = 48.0  # RGB distance from the face skin that counts as a hand
HAND_ZONE_EXTRA = 2


class MingError(ValueError):
    pass


def default_prompt(descriptions: Mapping[str, str] | None = None) -> str:
    """The Ming prompt: 11 layers in Ming order. ``descriptions`` overrides per part."""
    descriptions = descriptions or {}
    lines = [f"Decompose this image into {LAYER_COUNT} layers with the following specifications:", "",
             f"Number of layers: {LAYER_COUNT}"]
    for i, p in enumerate(PARTS, start=1):
        lines.append(f"Layer {i}: {p.ming_name}. {descriptions.get(p.id, p.description)}")
    return "\n".join(lines)


# -- files ----------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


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


def base_rgba_path(folder: str | Path) -> Path:
    return Path(folder) / "base" / "base_rgba.png"


@dataclass
class MingRun:
    run_id: str
    folder: Path  # ming/<run_id>
    meta: dict[str, Any]
    layers: dict[str, np.ndarray]  # part id -> canvas-size straight RGBA uint8
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return next(iter(self.layers.values())).shape[:2]

    def sheet_path(self) -> Path:
        return self.folder / "sheet.png"


def save_run(
    folder: str | Path,
    layers: Sequence[Image.Image],
    meta: Mapping[str, Any],
    canvas: tuple[int, int],
    sent_base_sha256: str | None = None,
) -> MingRun:
    """Store Ming's 11 layers (Ming order) and make them the current split.

    ``sent_base_sha256`` is the base picture that was sent to Ming. When the base
    changed meanwhile (re-imported during the ~5 minute run), nothing is saved:
    the layers belong to the old picture.

    Written into a temporary folder first and renamed at the end, then
    ``current.json`` is replaced. An older split stays on disk untouched.
    """
    folder = Path(folder)
    if len(layers) != LAYER_COUNT:
        raise MingError(f"Ming のレイヤーが {len(layers)} 枚です（{LAYER_COUNT} 枚必要）")
    base_path = base_rgba_path(folder)
    if not base_path.is_file():
        raise MingError("基準絵がありません")
    if sent_base_sha256 is not None and _sha256_file(base_path) != sent_base_sha256:
        raise MingError("パーツ分けの間に基準絵が差し替えられたので、結果は保存しませんでした。"
                        "もう一度「パーツに分ける」を押してください")
    w, h = canvas
    root = folder / MING_DIR
    root.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 100000:05d}"
    tmp = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=root))
    canvas_layers: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for i, (part, img) in enumerate(zip(PARTS, layers), start=1):
        if img.mode != "RGBA":
            raise MingError(f"Ming のレイヤー {i}（{part.label}）に透明度がありません（{img.mode}）")
        _atomic_bytes(tmp / "raw" / f"{i:02d}-{part.id}.png", _png(img))
        resized = img if img.size == (w, h) else img.resize((w, h), Image.Resampling.BILINEAR)
        arr = compose.to_rgba(resized)
        canvas_layers[part.id] = arr
        _atomic_bytes(tmp / "canvas" / f"{part.id}.png", _png(compose.to_image(arr)))
        counts[part.id] = int((arr[:, :, 3] >= 128).sum())
    record = dict(meta)
    record.update({
        "run_id": run_id, "canvas": [w, h], "ming_size": list(layers[0].size),
        "base_rgba_sha256": sent_base_sha256 or _sha256_file(base_path),
        "parts": [{"index": i, "id": p.id, "label": p.label, "ming_name": p.ming_name,
                   "used": p.id != "background", "opaque_pixels": counts[p.id]}
                  for i, p in enumerate(PARTS, start=1)],
    })
    run = MingRun(run_id, root / run_id, record, canvas_layers)
    record["mouth_almost_empty"] = mouth_is_empty(run)
    record["alignment_iou"] = alignment_iou(run, compose.to_rgba(Image.open(base_path)))
    _atomic_bytes(tmp / RUN_FILE, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _atomic_bytes(tmp / "sheet.png", _png(contact_sheet(run, record.get("seconds"))))
    os.replace(tmp, root / run_id)
    _atomic_bytes(root / CURRENT_FILE, (json.dumps({"run": run_id}) + "\n").encode("utf-8"))
    return run


def load_current(folder: str | Path) -> MingRun | None:
    """The current split, or None (no split, or the base picture changed since)."""
    folder = Path(folder)
    cur = folder / MING_DIR / CURRENT_FILE
    base_path = base_rgba_path(folder)
    if not cur.is_file() or not base_path.is_file():
        return None
    try:
        run_id = json.loads(cur.read_text(encoding="utf-8"))["run"]
        rdir = folder / MING_DIR / run_id
        meta = json.loads((rdir / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if meta.get("base_rgba_sha256") != _sha256_file(base_path):
        return None  # built on another base picture: ignore it (old behaviour)
    layers = {}
    for p in PARTS:
        path = rdir / "canvas" / f"{p.id}.png"
        if not path.is_file():
            return None
        layers[p.id] = compose.to_rgba(Image.open(path))
    return MingRun(run_id, rdir, meta, layers)


# -- shapes ----------------------------------------------------------------------
def _alpha(run: MingRun, part_id: str) -> np.ndarray:
    return run.layers[part_id][:, :, 3].astype(np.float64) / 255.0


def visible_shares(run: MingRun) -> np.ndarray:
    """``c_k = A_k * prod_{j above k} (1 - A_j)`` for every part, Ming order. ``(K, H, W)``."""
    if "visible" not in run._cache:
        out = np.zeros((len(PARTS), *run.shape), dtype=np.float64)
        through = np.ones(run.shape, dtype=np.float64)
        for i, p in enumerate(PARTS):
            a = _alpha(run, p.id)
            out[i] = a * through
            through = through * (1.0 - a)
        run._cache["visible"] = out
    return run._cache["visible"]


def mouth_is_empty(run: MingRun) -> bool:
    c = visible_shares(run)[PART_INDEX["mouth"]]
    return int((c >= FULL_AT).sum()) < MOUTH_MIN_PIXELS


def alignment_iou(run: MingRun, base: np.ndarray) -> float:
    """How well Ming's kept layers cover the base silhouette (1.0 = same shape)."""
    c = visible_shares(run)
    ming = c[:len(KEPT)].sum(axis=0) >= 0.5
    sil = base[:, :, 3] >= 128
    union = int((ming | sil).sum())
    return round(int((ming & sil).sum()) / union, 4) if union else 0.0


def face_masks(run: MingRun) -> dict[str, np.ndarray]:
    """Masks for 目・眉・口 from the VISIBLE share of each layer (hair over the brows is left alone).

    White where the share is at least ``FULL_AT``, soft below, 0 under ``ALPHA_MIN``.
    A pixel shared by two of them goes to the one that shows more, so they never
    overlap. A nearly empty mouth is left out.
    """
    if "face" not in run._cache:
        c = visible_shares(run)
        ids = list(FACE_SLOTS.values())
        stack = np.stack([c[PART_INDEX[i]] for i in ids])
        winner = stack.argmax(axis=0)
        out: dict[str, np.ndarray] = {}
        empty_mouth = mouth_is_empty(run)
        for k, (slot_id, part_id) in enumerate(FACE_SLOTS.items()):
            if part_id == "mouth" and empty_mouth:
                continue
            share = stack[k]
            w = np.clip(share / FULL_AT, 0.0, 1.0)
            w[(share < ALPHA_MIN) | (winner != k)] = 0.0
            out[slot_id] = np.rint(w * 255.0).astype(np.uint8)
        brows = brow_mask(run, [m for k, m in out.items() if k != "eyebrows"])
        if brows is not None:
            out["eyebrows"] = brows
        run._cache["face"] = out
    return run._cache["face"]


def brow_mask(run: MingRun, others: Sequence[np.ndarray]) -> np.ndarray | None:
    """眉: the WHOLE Ming brow shape (also where the front hair covers it), grown
    up and down so the range is about ``BROW_SPAN`` times the brow height, and a
    little sideways. A raised or tilted brow (困り眉) then fits inside. Pixels of
    the other face masks (目・口) are left out, so the ranges never overlap.
    Feathered inside by ``BROW_FEATHER_PX``; the result is the final weight."""
    core = _alpha(run, "eyebrows") >= ALPHA_MIN
    if not core.any():
        return None
    h, w = run.shape
    cx = body_center_x(run)
    cols = np.arange(w, dtype=np.float64)[None, :] + 0.5
    grown = np.zeros((h, w), dtype=bool)
    for side in (np.broadcast_to(cols < cx, (h, w)), np.broadcast_to(cols >= cx, (h, w))):
        part = core & side
        if not part.any():
            continue
        ys = np.nonzero(part)[0]
        height = int(ys.max() - ys.min() + 1)
        grow_y = int(np.ceil(height * (BROW_SPAN - 1.0) / 2.0))
        g = part.copy()
        for _ in range(grow_y):  # up and down
            g[1:, :] |= g[:-1, :].copy()
            g[:-1, :] |= g[1:, :].copy()
        for _ in range(BROW_GROW_X):  # sideways
            g[:, 1:] |= g[:, :-1].copy()
            g[:, :-1] |= g[:, 1:].copy()
        grown |= g
    for m in others:
        grown &= ~(m > 0)
    if not grown.any():
        return None
    return compose.inner_feather(np.where(grown, 255, 0).astype(np.uint8), BROW_FEATHER_PX)


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Grow a bool mask by ``px`` pixels (square steps, no SciPy)."""
    out = mask.copy()
    for _ in range(max(0, px)):
        g = out.copy()
        g[1:, :] |= out[:-1, :]
        g[:-1, :] |= out[1:, :]
        g[:, 1:] |= out[:, :-1]
        g[:, :-1] |= out[:, 1:]
        out = g
    return out


def body_center_x(run: MingRun) -> float:
    a = _alpha(run, "head") >= 0.5
    if not a.any():
        a = np.zeros(run.shape, dtype=bool)
        for p in KEPT:
            a |= _alpha(run, p.id) >= 0.5
    if not a.any():
        return run.shape[1] / 2.0
    return float(np.nonzero(a)[1].mean())


def hand_pixels(run: MingRun) -> np.ndarray:
    """Arm-layer pixels coloured like the face skin (Ming's own colours)."""
    head = run.layers["head"].astype(np.float64)
    skin_area = head[:, :, 3] >= 0.9 * 255
    arm = run.layers["arms"].astype(np.float64)
    core = arm[:, :, 3] >= FULL_AT * 255
    if not skin_area.any() or not core.any():
        return np.zeros(run.shape, dtype=bool)
    skin = head[:, :, :3][skin_area].mean(axis=0)
    dist = np.sqrt(((arm[:, :, :3] - skin) ** 2).sum(axis=2))
    return core & (dist <= HAND_COLOR_DIST)


def arm_masks(run: MingRun, feather_px: float) -> dict[str, np.ndarray]:
    """右腕・左腕 masks: the arm layer grown by ``ARM_GROW_PX``, feathered inside;
    around the hands the Ming alpha as it is. Final weights (use with feather 0)."""
    key = ("arms", float(feather_px))
    if key not in run._cache:
        a = _alpha(run, "arms")
        h, w = run.shape
        cx = body_center_x(run)
        cols = np.arange(w, dtype=np.float64)[None, :] + 0.5
        sides = {"right": np.broadcast_to(cols < cx, (h, w)), "left": np.broadcast_to(cols >= cx, (h, w))}
        hands = hand_pixels(run)
        soft = np.where(a >= ALPHA_MIN, np.rint(a * 255.0), 0.0).astype(np.uint8)
        out: dict[str, np.ndarray] = {}
        for slot_id, side_name in ARM_SLOTS.items():
            side = sides[side_name]
            core = (a >= FULL_AT) & side
            if not core.any():
                continue
            grown = _dilate(core, ARM_GROW_PX) & side
            body = compose.inner_feather(np.where(grown, 255, 0).astype(np.uint8), feather_px)
            zone = _dilate(hands & side, ARM_GROW_PX + HAND_ZONE_EXTRA) & side
            out[slot_id] = np.where(zone, soft, body).astype(np.uint8)
        run._cache[key] = out
    return run._cache[key]


def shape_masks(run: MingRun, feather_px: float) -> dict[str, np.ndarray]:
    """Every Ming-made mask by slot ID (part of each slot's range even with no variants)."""
    return {**face_masks(run), **arm_masks(run, feather_px)}


def range_masks(folder: str | Path, slot_ids: Sequence[str], feather_px: float) -> dict[str, np.ndarray]:
    """Extra range masks for the project's slots; empty without a current split."""
    run = load_current(folder)
    if run is None:
        return {}
    masks = shape_masks(run, feather_px)
    return {s: masks[s] for s in slot_ids if s in masks}


def handles(run: MingRun | None, slot_id: str) -> bool:
    """True when this slot's redraw mask comes from Ming."""
    if run is None:
        return False
    if slot_id in FACE_SLOTS:
        return slot_id in face_masks(run)
    return slot_id in ARM_SLOTS


@dataclass(frozen=True)
class RedrawMask:
    mask: np.ndarray  # uint8
    source: str  # "ming" (final weights, feather 0) or "painted" (old way, project feather)
    note: str


def redraw_mask(run: MingRun | None, slot_id: str, painted: np.ndarray | None, feather_px: float) -> RedrawMask:
    """The mask a redraw of ``slot_id`` uses.

    - 目・眉・口: the Ming shape (the painted mask is not used).
    - 口 with an almost empty Ming layer, other slots, or no split: the painted mask.
    - 右腕・左腕: the grown Ming arm, plus the painted mask (for a new arm position).
    """
    if run is not None and slot_id in FACE_SLOTS:
        masks = face_masks(run)
        if slot_id in masks:
            return RedrawMask(masks[slot_id], "ming", "Ming のレイヤーの形をマスクに使いました")
        if painted is None:
            raise MingError("口のレイヤーがほぼ空なので、今までどおり口の範囲を塗ってください")
        return RedrawMask(painted, "painted", "口のレイヤーがほぼ空なので、塗ったマスクを使いました")
    if run is not None and slot_id in ARM_SLOTS:
        masks = arm_masks(run, feather_px)
        if slot_id in masks:
            m = masks[slot_id]
            if painted is not None:
                m = np.maximum(m, compose.inner_feather(painted, feather_px))
            return RedrawMask(m, "ming", "Ming の腕の形を広げてマスクに使いました"
                              + ("（塗った範囲も足しました）" if painted is not None else ""))
    if painted is None:
        raise MingError("マスクが塗られていません")
    return RedrawMask(painted, "painted", "")


# -- PSD parts -------------------------------------------------------------------
def owners(run: MingRun, base_alpha: np.ndarray) -> np.ndarray:
    """Part index (into ``KEPT``) owning each pixel, -1 where the base is transparent.

    A pixel goes to the part with the largest visible share. A visible base pixel
    where no kept part shows at least ``OWN_MIN`` takes the nearest owner (grown
    step by step); anything still left is -2 ("その他").
    """
    c = visible_shares(run)[:len(KEPT)]
    own = c.argmax(axis=0).astype(np.int32)
    seen = base_alpha > 0
    # Faint edge pixels (matte halo) where Ming shows almost nothing would go to a
    # random part by noise; they take the nearest real owner instead.
    own[c.max(axis=0) < OWN_MIN] = -2
    own[~seen] = -1
    todo = own == -2
    for _ in range(256):
        if not todo.any():
            break
        grown = own.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.full_like(own, -1)
            ys = slice(max(dy, 0), own.shape[0] + min(dy, 0))
            yd = slice(max(-dy, 0), own.shape[0] + min(-dy, 0))
            xs = slice(max(dx, 0), own.shape[1] + min(dx, 0))
            xd = slice(max(-dx, 0), own.shape[1] + min(-dx, 0))
            shifted[ys, xs] = own[yd, xd]
            take = (grown == -2) & (shifted >= 0)
            grown[take] = shifted[take]
        if np.array_equal(grown, own):
            break
        own = grown
        todo = own == -2
    return own


def part_layers(run: MingRun, hollow: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    """Split the hollowed base into part layers, BOTTOM to top: ``(part_id, label, rgba)``.

    The layers never overlap and together are exactly ``hollow``. A first
    ``("other", "その他", ...)`` appears only when some pixel has no owner.
    """
    hollow = compose.to_rgba(hollow)
    own = owners(run, hollow[:, :, 3])
    out: list[tuple[str, str, np.ndarray]] = []
    for k in reversed(range(len(KEPT))):
        p = KEPT[k]
        out.append((p.id, p.label, np.where((own == k)[:, :, None], hollow, np.uint8(0)).astype(np.uint8)))
    rest = own == -2
    if rest.any():  # at the very bottom, so the front hair stays on top
        out.insert(0, ("other", "その他", np.where(rest[:, :, None], hollow, np.uint8(0)).astype(np.uint8)))
    return out


# -- sheet -----------------------------------------------------------------------
def _font(size: int):
    for name in ("C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc",
                 "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(run: MingRun, seconds: float | None = None, cell_w: int = 240) -> Image.Image:
    """11 layers on a checkerboard, 6 per row, with Japanese names."""
    h, w = run.shape
    cell_h = round(cell_w * h / w)
    cols, pad, label_h, title_h = 6, 10, 26, 40
    rows = (len(PARTS) + cols - 1) // cols
    sheet = Image.new("RGB", (pad + cols * (cell_w + pad), title_h + rows * (cell_h + label_h + pad) + pad),
                      (246, 246, 248))
    draw = ImageDraw.Draw(sheet)
    title = f"Ming-Image 0.2 Design-Layer  {run.meta.get('ming_size', [w, h])[0]}x{run.meta.get('ming_size', [w, h])[1]}"
    if seconds is not None:
        title += f"  {seconds:.1f} 秒"
    draw.text((pad, 8), title, fill=(30, 30, 30), font=_font(20))
    yy, xx = np.mgrid[0:cell_h, 0:cell_w]
    checker = np.where((((yy // 10) + (xx // 10)) % 2 == 0)[:, :, None], 225, 250).astype(np.uint8)
    checker = Image.fromarray(np.repeat(checker, 3, axis=2), "RGB").convert("RGBA")
    for i, p in enumerate(PARTS):
        r, col = divmod(i, cols)
        x = pad + col * (cell_w + pad)
        y = title_h + r * (cell_h + label_h + pad)
        tile = checker.copy()
        tile.alpha_composite(compose.to_image(run.layers[p.id]).resize((cell_w, cell_h), Image.Resampling.LANCZOS))
        sheet.paste(tile.convert("RGB"), (x, y))
        draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline=(200, 200, 205))
        note = "（使わない）" if p.id == "background" else ""
        draw.text((x + 2, y + cell_h + 3), f"{i + 1} {p.label}{note}", fill=(40, 40, 40), font=_font(16))
    return sheet
