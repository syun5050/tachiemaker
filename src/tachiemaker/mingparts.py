"""Parts from Ming-Image 0.2 Design-Layer (10 or 11 layers, ``PRESETS``), stored in the project.

Ming decides only the SHAPES. Every colour in the PSD still comes from the base
picture, so the old guarantee holds: outside a mask the result equals the base
byte for byte.

Ming's layer order is top to bottom (layer 1 = the front-most part, the last =
background); each preset has its own (``Preset.order``, kept in run.json as
``preset``). The background layer is kept on disk but not used.

What the shapes are used for:
- Slots: ``slot_table`` lists one slot per part of the preset (arms split in two). A USED slot
  (with a variant) gets its range from its part's shape, grown a little; grown
  pixels never enter another used slot's shape, and two grown parts split a
  contested pixel by distance (``resolve_ranges``). Unused slots have no range.
- 目・眉・口: the visible part of each layer is the redraw mask (and the slot
  range), so the face shading around them is never redrawn. The three masks
  never overlap. A nearly empty mouth layer falls back to the painted mask.
- 右腕・左腕: the arm layer, split at the body centre and grown a little, so a
  redraw does not clip the arm. Around the hands and fingers the Ming alpha
  itself is the weight (not grown, not feathered).
- PSD: the base picture with the slot ranges cut out is divided between the
  parts (each pixel goes to the part that shows most there; small islands go to the
  part around them; every visible pixel has a part, there is no 「その他」), back hair
  at the bottom and front hair on top. ``layout_layers`` then merges the fixed layers
  (パーツのまとめ方: シンプル / 細かく).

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


@dataclass(frozen=True)
class Part:
    id: str
    label: str  # Japanese name used in the PSD
    ming_name: str  # the name in the Ming prompt
    description: str  # generic description for the default prompt


# Every part any preset knows. The arrays (visible_shares, owners) use THIS order; each
# preset has its own Ming order (``Preset.parts``). A part a run does not have is empty.
# The first 10 are the old 11-layer parts in their old order, so old indices stay the same.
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
    Part("clothes", "服", "Clothing and Legs", "All clothing, legs and shoes."),  # 10 レイヤー版の L8
    Part("ornament", "飾り", "Accessories", "Hair ornaments, ribbons and collars."),  # 10 レイヤー版の L1
    Part("background", "背景", "Background", "Plain solid white backdrop."),
)
KEPT: tuple[Part, ...] = PARTS[:-1]  # the background layer is dropped
PART_INDEX = {p.id: i for i, p in enumerate(PARTS)}
PART_BY_ID = {p.id: p for p in PARTS}


@dataclass(frozen=True)
class Preset:
    """One Ming setup: the model's workflow, its layers in Ming order and the default LoRA."""

    id: str
    workflow: str  # bundled workflow file (backends/workflows)
    order: tuple[str, ...]  # part ids, Ming order (layer 1 = front-most), background last
    lora: str | None  # used when the project sets no Ming LoRA of its own
    lora_strength: float
    prompt: str  # "" = default_prompt() made from the parts (int8-11)
    flatten: bool  # True: sent on white; False: the picture's RGB as it is (as in the BF16 test)
    face_pass: bool  # default of ming.face_pass (the face pass, design 4) with this preset
    note: str  # shown next to 「パーツに分ける」

    @property
    def parts(self) -> tuple[Part, ...]:
        return tuple(PART_BY_ID[p] for p in self.order)

    @property
    def layer_count(self) -> int:
        return len(self.order)


# The 10-layer instruction of the BF16 test (lora-test v3 run_v3.py P10: the LoRA author's
# bundled workflow text, word for word).
BF16_PROMPT = (
    "Decompose this image into 10 layers with the following specifications:\nNumber of layers: 10\n"
    "Layer 1: Hair ribbons/ornaments, choker, halo, and foreground accessories only, without hair strands.\n"
    "Layer 2: Front Hair and side locks above the collar only, without any shirt, collar, or clothing.\n"
    "Layer 3: Eyebrows positioned cleanly above the eyes.\n"
    "Layer 4: Both eyes including irises, pupils, sclera, highlights, and eyelashes.\n"
    "Layer 5: The character's mouth and expression.\n"
    "Layer 6: Head (Source Base): complete solid face skin and outline without eyes, eyebrows, or mouth, "
    "fully filled with smooth skin color and no transparent holes or cutouts.\n"
    "Layer 7: Both arms, sleeves, and hands reconstructed completely underneath any overlapping hair strands, "
    "with no hair attached.\n"
    "Layer 8: Main torso clothing, topwear, skirt/shorts, and both complete legs with socks and shoes/footwear "
    "reconstructed cleanly underneath foreground hair and arms.\n"
    "Layer 9: Back hair only, positioned behind the head, torso, arms, and legs, without sleeves or legs.\n"
    "Layer 10: The remaining background (transparent canvas).")
PRESETS: dict[str, Preset] = {
    "bf16-10": Preset(
        "bf16-10", "ming_layer_bf16_api.json",
        ("ornament", "front-hair", "eyebrows", "eyes", "mouth", "head", "arms", "clothes", "back-hair",
         "background"),
        "ming_tachie_lora_comfyui.safetensors", 1.0, BF16_PROMPT, False,
        # 顔パスの既定はオフ: on both test pictures the 6-layer face pass made the BF16 face worse (the
        # face skin went to 後ろ髪 and 目・眉 were swapped on one; a straight box edge on the other)
        False,
        "BF16 版 + Tachie LoRA（10 レイヤー）。VRAM 約 23 GB、1 回 約 8 分半かかります"),
    "int8-11": Preset(
        "int8-11", "ming_layer_api.json",
        ("front-hair", "eyes", "eyebrows", "mouth", "head", "topwear", "arms", "bottomwear", "legs",
         "back-hair", "background"),
        None, 0.0, "", True, True,
        "int8 版（11 レイヤー）。1 回 約 4 分です"),
}
DEFAULT_PRESET = "bf16-10"
OLD_PRESET = "int8-11"  # a split saved before presets existed


def preset_of(preset_id: str | None) -> Preset:
    return PRESETS.get(preset_id or OLD_PRESET, PRESETS[OLD_PRESET])

FACE_SLOTS: dict[str, str] = {"eyes": "eyes", "eyebrows": "eyebrows", "mouth": "mouth"}
ARM_SLOTS: dict[str, str] = {"right-arm": "right", "left-arm": "left"}  # right arm = left side of the picture


@dataclass(frozen=True)
class SlotDef:
    id: str
    label: str
    part: str | None  # the Ming part; None = painted (小物)
    how: str  # grow / eyes / eyebrows / mouth / head / arm / paint
    grow: int  # default growth in pixels on a 1024 px wide picture


# The slots "パーツに分ける" sets up, in Ming order (= the order of the slot list).
SLOT_TABLE: tuple[SlotDef, ...] = (
    SlotDef("front-hair", "前髪", "front-hair", "grow", 6),
    SlotDef("eyes", "目", "eyes", "eyes", 6),  # the eye shape's ellipse, padded by this (eye_ellipses)
    SlotDef("eyebrows", "眉", "eyebrows", "eyebrows", 0),  # 0 = the brow range as it is (BROW_UP / BROW_DOWN)
    SlotDef("mouth", "口", "mouth", "mouth", 4),
    SlotDef("head", "顔（肌）", "head", "head", 0),
    SlotDef("topwear", "上着", "topwear", "grow", 8),
    SlotDef("right-arm", "右腕", "arms", "arm", 12),
    SlotDef("left-arm", "左腕", "arms", "arm", 12),
    SlotDef("clothes", "服", "clothes", "grow", 8),
    SlotDef("bottomwear", "スカート", "bottomwear", "grow", 8),
    SlotDef("legs", "脚", "legs", "grow", 8),
    SlotDef("back-hair", "後ろ髪", "back-hair", "grow", 8),
    SlotDef("accessory", "小物", None, "paint", 0),
)
SLOT_DEFS: dict[str, SlotDef] = {d.id: d for d in SLOT_TABLE}


def slot_table(preset_id: str | None) -> tuple[SlotDef, ...]:
    """The slots 「パーツに分ける」 sets up for this preset: those whose part it has (and 小物)."""
    order = preset_of(preset_id).order
    return tuple(d for d in SLOT_TABLE if d.part is None or d.part in order)


NEW_SLOT_DEFAULT_LABEL = "通常"  # default variant label of 目・眉・口
LEGACY_LEGS_LABEL = "足（旧）"  # the old painted 足 slot when it already has variants
GROW_REF_WIDTH = 1024  # slot growth values are for a picture this wide
MOUTH_DOWN = 2.5  # the mouth range grows this many times further downwards (an open mouth)
# Where a slot's folder goes in the PSD: just above this part. Others go under the front hair.
SLOT_PART: dict[str, str] = {**{d.id: d.id if d.how == "arm" else d.part for d in SLOT_TABLE if d.part},
                             "face": "head"}  # the arms sit on their own arm layer (part_layers)

ALPHA_MIN = 8.0 / 255.0  # below this a Ming pixel counts as empty
FULL_AT = 0.5  # visible share at which a face mask is fully white
MOUTH_MIN_PIXELS = 24  # fewer visible mouth pixels than this = "almost empty"
BROW_UP = 1.0  # the brow range grows up by this x the brow height (a raised 困り眉 fits)
BROW_DOWN = 0.3  # ... and down by this x the brow height (less: the eye is just below)
BROW_EYE_GAP = 2  # the brow range stops this many pixels short of the eye range
FRONT_HAIR_OVER = 0.5  # a pixel where the front hair shows this much is never an eye
BROW_GROW_X = 3
SWAP_MODES: tuple[str, ...] = ("auto", "on", "off")  # 目と眉の入れ替え
SWAP_NOTE = "Ming の目と眉が逆だったので入れ替えました"
BROW_FEATHER_PX = 2
OWN_MIN = 0.1  # a pixel needs this visible share to belong to a part directly
ARM_GROW_PX = 12
HAND_COLOR_DIST = 48.0  # RGB distance from the face skin that counts as a hand
HAND_ZONE_EXTRA = 2
# -- 点々の掃除（どの絵にも同じ決まり。面積は幅 GROW_REF_WIDTH の絵での値で、幅の 2 乗に比例して増減） --
SPECK_ALPHA = 8  # 土台で透明度がこれ以下（0〜255）の画素は、見えないゴミなので透明にする
SPECK_ISLAND_PX = 64  # 土台で本体から離れた島（8 連結）がこれより小さいと、透明にする
MOTTLE_ISLAND_PX = 150  # パーツの島（4 連結）がこれより小さいと、いちばん長く接するとなりのパーツに付け替える
MOTTLE_ROUNDS = 3  # 付け替えで新しい小島ができることがあるので、変化がなくなるまで最大この回数くり返す
MOTTLE_KEEP: tuple[str, ...] = ("eyes", "eyebrows", "mouth")  # 小さいのが普通なので、島を付け替えないパーツ
FRAGMENT_SHARE = 0.05  # パーツの島が、そのパーツのいちばん大きい島（本体）のこの割合より小さいと、面積が大きくても付け替える
THIN_PX = 3  # 太さがこれ以下（幅 1024 の絵で。幅に比例）の細い線で、本体の太い所とつながらないものは付け替える
SMALL_PART_SHARE = 0.01  # 「細かく」: キャラ全体のこの割合より小さい固定パーツは、となりのパーツにまとめる
LAYOUTS: tuple[str, ...] = ("simple", "detailed")  # パーツのまとめ方: シンプル / 細かく
BODY_ID, BODY_LABEL = "body", "体"  # 「シンプル」で腕より下の固定パーツをまとめた 1 枚
# PSD の並び（下から）。腕のフォルダより下か上かだけが見た目に効く（固定パーツどうしは重ならない）。
BELOW_ARMS: tuple[str, ...] = ("back-hair", "legs", "bottomwear", "clothes", "topwear")
# 「シンプル」でも「体」にまとめず 1 枚のまま残す、腕より下の固定パーツ（体の前に垂れる横の髪も後ろ髪に入る）
OWN_LAYER_BELOW: tuple[str, ...] = ("back-hair",)
# 腕のフォルダのすぐ下に置く固定パーツ。飾り（髪飾り）は、上げた手が前に来られるように腕より下（ユーザーが決めた）。
# 固定パーツどうしは重ならないので、ほかの見た目は変わらない
UNDER_ARMS_TOP: tuple[str, ...] = ("ornament",)
ABOVE_ARMS: tuple[str, ...] = ("head", "mouth", "eyebrows", "eyes", "front-hair")
# 「シンプル」で「髪」1 枚にまとめるパーツ（固定パーツどうしは重ならないので見た目は変わらない）
HAIR_PARTS: tuple[str, ...] = ("back-hair", "front-hair")
# 「髪」は腕のフォルダより上（今までの前髪の場所、いちばん上）に置く。ユーザーが決めた
# （腕より下だと、ゆかりで腕が髪のふちにかぶる画素が 180、上だと後ろ髪が腕にかぶる画素が 40）
HAIR_ID, HAIR_LABEL = "hair", "髪"
ORNAMENT_LABEL = "髪飾り"  # 「シンプル」の飾り（10 レイヤー版の L1: 髪飾り・チョーカーなど）。腕のフォルダのすぐ下の 1 枚


def scaled_area(px: float, width: int) -> int:
    """An area given for a ``GROW_REF_WIDTH`` wide picture, at this picture's width (at least 1)."""
    return max(1, int(round(float(px) * (width / GROW_REF_WIDTH) ** 2)))


class MingError(ValueError):
    pass


def default_prompt(descriptions: Mapping[str, str] | None = None, preset_id: str | None = None) -> str:
    """The Ming prompt of a preset. int8-11: 11 layers in Ming order made from the parts
    (``descriptions`` overrides per part). A preset with its own text returns that text
    (empty while the text is missing)."""
    preset = preset_of(preset_id or OLD_PRESET)
    if preset.id != OLD_PRESET:
        return preset.prompt
    descriptions = descriptions or {}
    n = preset.layer_count
    lines = [f"Decompose this image into {n} layers with the following specifications:", "",
             f"Number of layers: {n}"]
    for i, p in enumerate(preset.parts, start=1):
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
    layers: dict[str, np.ndarray]  # part id -> canvas-size straight RGBA uint8 (every part of PARTS)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)
    # 手直し (R3.3): fix part id -> bool "this pixel is this part", oldest first (later wins)
    fixes: dict[str, np.ndarray] = field(default_factory=dict)
    swapped: bool = False  # 目 and 眉 were exchanged on load (the saved files are not changed)
    preset: str = OLD_PRESET  # which Ming setup made the layers (their Ming order)

    def __post_init__(self) -> None:
        if self.layers:  # a part this preset does not have is an empty layer
            h, w = next(iter(self.layers.values())).shape[:2]
            for p in PARTS:
                if p.id not in self.layers:
                    self.layers[p.id] = np.zeros((h, w, 4), np.uint8)

    @property
    def shape(self) -> tuple[int, int]:
        return next(iter(self.layers.values())).shape[:2]

    @property
    def order(self) -> tuple[str, ...]:
        """The parts of this run in Ming order (front-most first)."""
        return preset_of(self.preset).order

    def sheet_path(self) -> Path:
        return self.folder / "sheet.png"


# -- face pass (design 4) ---------------------------------------------------------------
FACE_PARTS: tuple[str, ...] = ("front-hair", "eyes", "eyebrows", "mouth", "head", "background")
FACE_LAYER_COUNT = len(FACE_PARTS)
FACE_PROMPT = (  # the instruction that worked best in the GPU test (face-pass/prompt_1.txt)
    "Decompose this image into 6 layers with the following specifications:\n\n"
    "Number of layers: 6\n"
    "Layer 1: Front Hair. All hair in front of the face, including side locks.\n"
    "Layer 2: Eyes. Both eyes with irises, highlights, pupils and upper eyelids.\n"
    "Layer 3: Eyebrows. Both eyebrows above the eyes.\n"
    "Layer 4: Mouth. The mouth and lips.\n"
    "Layer 5: Face skin (Source Base). Only the skin of the face, ears and neck. No hair.\n"
    "Layer 6: Background. Plain solid white backdrop.")
FACE_BOX_GROW = 0.20  # the box is the face parts' bounding box grown by this share on every side
FACE_LONG_SIDE = 1024  # the crop is enlarged until its long side is about this
FACE_EDGE_PX = 8  # the second pass fades in over this many pixels from the box edge
FACE_SKIN_DIST = 40.0  # a 2nd-pass mouth pixel this close (RGB) to the face skin is skin, not mouth
FACE_MIN_PIXELS = 24  # a 2nd-pass part with fewer solid pixels than this is not used
# The parts a second pass replaces inside the box. 口 only when the first pass's mouth is almost empty.
FACE_REPLACED: tuple[str, ...] = ("eyes", "eyebrows", "head")


@dataclass(frozen=True)
class FaceBox:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0


@dataclass
class FacePass:
    box: FaceBox
    size: tuple[int, int]  # what the crop was sent at (multiples of 16)
    layers: list[Image.Image]  # 6 RGBA layers (``FACE_PARTS`` order) as Ming returned them
    seconds: float = 0.0
    backdrop: str = "rgb"
    prompt: str = FACE_PROMPT


def canvas_layers_of(layers: Sequence[Image.Image], canvas: tuple[int, int],
                     preset_id: str | None = None) -> dict[str, np.ndarray]:
    """Ming's layers (the preset's Ming order) at the canvas size, straight RGBA, by part ID."""
    w, h = canvas
    out = {}
    for part, img in zip(preset_of(preset_id).parts, layers):
        resized = img if img.size == (w, h) else img.resize((w, h), Image.Resampling.BILINEAR)
        out[part.id] = compose.to_rgba(resized)
    return out


def face_box(layers: Mapping[str, np.ndarray]) -> FaceBox | None:
    """The face box: bounding box of 頭・目・眉・口 (raw alpha >= ``ALPHA_MIN``, also where the
    front hair covers a brow) grown by ``FACE_BOX_GROW`` on every side, cut at the picture edge."""
    h, w = next(iter(layers.values())).shape[:2]
    hit = np.zeros((h, w), bool)
    for pid in ("head", "eyes", "eyebrows", "mouth"):
        hit |= layers[pid][:, :, 3].astype(np.float64) / 255.0 >= ALPHA_MIN
    if not hit.any():
        return None
    ys, xs = np.nonzero(hit)
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    gx, gy = int(round((bx1 - bx0) * FACE_BOX_GROW)), int(round((by1 - by0) * FACE_BOX_GROW))
    return FaceBox(max(0, bx0 - gx), max(0, by0 - gy), min(w, bx1 + gx), min(h, by1 + gy))


def face_work_size(box: FaceBox) -> tuple[int, int]:
    """The size the crop is sent at: same shape, long side about ``FACE_LONG_SIDE``, multiples of 16."""
    bw, bh = box.size
    scale = FACE_LONG_SIDE / max(bw, bh)
    return (max(16, int(round(bw * scale / 16)) * 16), max(16, int(round(bh * scale / 16)) * 16))


def _box_weight(shape: tuple[int, int], box: FaceBox) -> np.ndarray:
    """1 inside the box, fading over ``FACE_EDGE_PX`` at the box edges; no fade on a side
    that lies on the picture edge (nothing beyond it to blend with)."""
    h, w = shape
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5
    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5
    wt = ((ys > box.y0) & (ys < box.y1) & (xs > box.x0) & (xs < box.x1)).astype(np.float64)
    big = 1e9
    dist = np.minimum.reduce([
        np.broadcast_to(xs - box.x0 if box.x0 > 0 else big, (h, w)),
        np.broadcast_to(box.x1 - xs if box.x1 < w else big, (h, w)),
        np.broadcast_to(ys - box.y0 if box.y0 > 0 else big, (h, w)),
        np.broadcast_to(box.y1 - ys if box.y1 < h else big, (h, w)),
    ])
    return wt * np.clip(dist / FACE_EDGE_PX, 0.0, 1.0)


def _blend(old: np.ndarray, new: np.ndarray, wt: np.ndarray) -> np.ndarray:
    """``new`` over ``old`` by weight ``wt`` (alpha mixed; the colour of the stronger side)."""
    a_old = old[:, :, 3].astype(np.float64) * (1.0 - wt)
    a_new = new[:, :, 3].astype(np.float64) * wt
    out = np.where((a_new > a_old)[:, :, None], new, old).copy()
    out[:, :, 3] = np.rint(np.clip(a_old + a_new, 0, 255)).astype(np.uint8)
    return out


def merge_face_pass(layers: Mapping[str, np.ndarray], face: FacePass, preset_id: str | None = None
                    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The first pass's canvas layers with the face pass merged in (design 4.4).

    Inside the box 目・眉・頭 are the second pass's; 口 too when the first pass's mouth is
    almost empty (minus the pixels coloured like the face skin: the chin). The front hair
    is the union of both passes. Outside the box nothing changes. A second-pass part that
    came back (nearly) empty is not used. Returns ``(layers, record for run.json)``."""
    h, w = next(iter(layers.values())).shape[:2]
    bw, bh = face.box.size
    if len(face.layers) != FACE_LAYER_COUNT:
        raise MingError(f"顔パスのレイヤーが {len(face.layers)} 枚です（{FACE_LAYER_COUNT} 枚必要）")
    second: dict[str, np.ndarray] = {}
    for part_id, img in zip(FACE_PARTS, face.layers):
        if img.mode != "RGBA":
            raise MingError(f"顔パスのレイヤー（{part_id}）に透明度がありません（{img.mode}）")
        arr = compose.to_rgba(img if img.size == (bw, bh) else img.resize((bw, bh), Image.Resampling.BILINEAR))
        full = np.zeros((h, w, 4), np.uint8)
        full[face.box.y0:face.box.y1, face.box.x0:face.box.x1] = arr
        second[part_id] = full
    wt = _box_weight((h, w), face.box)
    out = {k: v.copy() for k, v in layers.items()}
    first_empty = int((visible_shares(MingRun("", Path("."), {}, dict(layers), preset=preset_id or OLD_PRESET))
                       [PART_INDEX["mouth"]] >= FULL_AT).sum()) < MOUTH_MIN_PIXELS
    replaced: list[str] = []
    kept: list[str] = []
    removed = 0
    skin = second["head"]
    solid = skin[:, :, 3] >= 0.9 * 255
    for part_id in (*FACE_REPLACED, "mouth"):
        new = second[part_id]
        if part_id == "mouth":
            if not first_empty:
                continue
            if solid.any():
                skin_rgb = np.median(skin[:, :, :3][solid].astype(np.float64), axis=0)
                dist = np.sqrt(((new[:, :, :3].astype(np.float64) - skin_rgb) ** 2).sum(axis=2))
                chin = (new[:, :, 3] > 0) & (dist <= FACE_SKIN_DIST)
                removed = int((chin & (new[:, :, 3].astype(np.float64) / 255.0 >= ALPHA_MIN)).sum())
                new = new.copy()
                new[chin, 3] = 0
        if int((new[:, :, 3] >= 128).sum()) < FACE_MIN_PIXELS:
            kept.append(part_id)
            continue
        out[part_id] = _blend(layers[part_id], new, wt)
        replaced.append(part_id)
    # front hair = the union: alpha the larger of the two, the colour of whichever is stronger
    fh_old, fh_new = layers["front-hair"], second["front-hair"]
    a_new = np.rint(fh_new[:, :, 3].astype(np.float64) * wt).astype(np.uint8)
    fh = np.where((a_new > fh_old[:, :, 3])[:, :, None], fh_new, fh_old).copy()
    fh[:, :, 3] = np.maximum(fh_old[:, :, 3], a_new)
    out["front-hair"] = fh
    return out, {
        "box": list(face.box.as_tuple()), "size": list(face.size), "backdrop": face.backdrop,
        "replaced": replaced, "kept": kept, "mouth_first_pass_empty": first_empty,
        "mouth_skin_removed": removed,
    }


def save_run(
    folder: str | Path,
    layers: Sequence[Image.Image],
    meta: Mapping[str, Any],
    canvas: tuple[int, int],
    sent_base_sha256: str | None = None,
    face: "FacePass | None" = None,
) -> MingRun:
    """Store Ming's layers (the preset's Ming order, ``meta["preset"]``, default the old
    11-layer one) and make them the current split.

    ``sent_base_sha256`` is the base picture that was sent to Ming. When the base
    changed meanwhile (re-imported during the ~5 minute run), nothing is saved:
    the layers belong to the old picture.

    ``face`` is the face pass (design 4): its 6 layers are kept as Ming returned them
    in ``face/raw/``, the first pass's canvas layers in ``face/pass1/``, and
    ``canvas/`` (what everything reads) holds the merged result. ``raw/`` is always
    the first pass as Ming returned it.

    Written into a temporary folder first and renamed at the end, then
    ``current.json`` is replaced. An older split stays on disk untouched.
    """
    folder = Path(folder)
    preset = preset_of(meta.get("preset"))
    if len(layers) != preset.layer_count:
        raise MingError(f"Ming のレイヤーが {len(layers)} 枚です（{preset.layer_count} 枚必要）")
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
    for i, (part, img) in enumerate(zip(preset.parts, layers), start=1):
        if img.mode != "RGBA":
            raise MingError(f"Ming のレイヤー {i}（{part.label}）に透明度がありません（{img.mode}）")
        _atomic_bytes(tmp / "raw" / f"{i:02d}-{part.id}.png", _png(img))
    canvas_layers = canvas_layers_of(layers, canvas, preset.id)
    face_info: dict[str, Any] | None = None
    if face is not None:
        for part_id, img in zip(FACE_PARTS, face.layers):
            _atomic_bytes(tmp / "face" / "raw" / f"{part_id}.png", _png(img))
            _atomic_bytes(tmp / "face" / "pass1" / f"{part_id}.png",
                          _png(compose.to_image(canvas_layers[part_id])))
        _atomic_bytes(tmp / "face" / "box.json",
                      (json.dumps({"box": list(face.box.as_tuple()), "size": list(face.size)}) + "\n").encode())
        canvas_layers, face_info = merge_face_pass(canvas_layers, face, preset.id)
    counts: dict[str, int] = {}
    for part in preset.parts:
        arr = canvas_layers[part.id]
        _atomic_bytes(tmp / "canvas" / f"{part.id}.png", _png(compose.to_image(arr)))
        counts[part.id] = int((arr[:, :, 3] >= 128).sum())
    record = dict(meta)
    record.update({
        "run_id": run_id, "canvas": [w, h], "ming_size": list(layers[0].size),
        "base_rgba_sha256": sent_base_sha256 or _sha256_file(base_path), "preset": preset.id,
        "parts": [{"index": i, "id": p.id, "label": p.label, "ming_name": p.ming_name,
                   "used": p.id != "background", "opaque_pixels": counts[p.id]}
                  for i, p in enumerate(preset.parts, start=1)],
    })
    run = MingRun(run_id, root / run_id, record, canvas_layers, preset=preset.id)
    run.fixes = load_fixes(folder, record["base_rgba_sha256"], (h, w))
    record["mouth_almost_empty"] = mouth_is_empty(run)
    if face_info is not None:
        face_info["mouth_pixels"] = int((visible_shares(run)[PART_INDEX["mouth"]] >= FULL_AT).sum())
        face_info["seconds"] = round(float(face.seconds), 1)
        record["face_pass"] = face_info
    record["alignment_iou"] = alignment_iou(run, compose.to_rgba(Image.open(base_path)))
    _atomic_bytes(tmp / RUN_FILE, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _atomic_bytes(tmp / "sheet.png", _png(contact_sheet(run, record.get("seconds"))))
    os.replace(tmp, root / run_id)
    _atomic_bytes(root / CURRENT_FILE, (json.dumps({"run": run_id}) + "\n").encode("utf-8"))
    return run


def eyes_above_brows(layers: Mapping[str, np.ndarray]) -> bool:
    """True when Ming's 目 layer sits higher than its 眉 layer: the two are mixed up.

    Each side of the face votes (the alpha-weighted centre row of the 眉 layer is lower
    than that of the 目 layer); a tie goes by the summed row difference. A side where
    one of the layers is empty does not vote."""
    run = MingRun("", Path("."), {}, dict(layers))
    cx = body_center_x(run)
    cols = np.arange(run.shape[1], dtype=np.float64)[None, :] + 0.5
    rows = np.arange(run.shape[0], dtype=np.float64)[:, None]
    votes: list[float] = []
    for side in (cols < cx, cols >= cx):
        centres = []
        for pid in ("eyes", "eyebrows"):
            a = _alpha(run, pid) * side
            a[a < ALPHA_MIN] = 0.0
            total = float(a.sum())
            if total <= 0:
                break
            centres.append(float((a * rows).sum()) / total)
        else:
            votes.append(centres[1] - centres[0])  # > 0: the brows are lower than the eyes
    swapped = sum(v > 0 for v in votes)
    return swapped > len(votes) - swapped or (swapped * 2 == len(votes) and sum(votes) > 0)


def load_current(folder: str | Path, swap: str = "auto") -> MingRun | None:
    """The current split, or None (no split, or the base picture changed since).

    ``swap`` ("auto" / "on" / "off", the project's 目と眉の入れ替え): whether 目 and 眉 are
    exchanged in memory (``run.swapped``). The files in ming/ are never changed."""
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
    sha = _sha256_file(base_path)
    if meta.get("base_rgba_sha256") != sha:
        return None  # built on another base picture: ignore it (old behaviour)
    fix_file = folder / MING_DIR / FIX_FILE
    fix_stamp = (fix_file.stat().st_mtime_ns, fix_file.stat().st_size) if fix_file.is_file() else None
    run_stat = (rdir / RUN_FILE).stat()
    if swap not in SWAP_MODES:
        swap = "auto"
    key = (str(rdir.resolve()), sha, fix_stamp, run_stat.st_mtime_ns, run_stat.st_size, swap)
    hit = _RUN_CACHE.get(key)
    if hit is not None:
        return hit
    layers = {}
    preset = preset_of(meta.get("preset"))
    for p in preset.parts:
        path = rdir / "canvas" / f"{p.id}.png"
        if not path.is_file():
            return None
        layers[p.id] = compose.to_rgba(Image.open(path))
    swapped = swap == "on" or (swap == "auto" and eyes_above_brows(layers))
    if swapped:  # in memory only
        layers["eyes"], layers["eyebrows"] = layers["eyebrows"], layers["eyes"]
    run = MingRun(run_id, rdir, meta, layers, swapped=swapped, preset=preset.id)
    run.fixes = load_fixes(folder, sha, run.shape)
    _RUN_CACHE.clear()  # shortcut: keeps only the last split; enough for one open project
    _RUN_CACHE[key] = run
    return run


# The last loaded split (the screen asks for it on every click; the 11 PNGs are slow).
# Keyed by run folder, base picture SHA-256 and the fixes file, so any change reloads it.
_RUN_CACHE: dict[tuple[Any, ...], MingRun] = {}


# -- 手直し (fixes, R3.3) -------------------------------------------------------------
FIX_FILE = "fixes.json"
FIX_DIR = "fixes"
# The parts a pixel can be fixed to: the kept parts, with the arm split in two.
FIX_PARTS: tuple[str, ...] = tuple(
    x for p in PARTS[:-1] for x in (("right-arm", "left-arm") if p.id == "arms" else (p.id,)))


def fix_parts(preset_id: str | None) -> tuple[str, ...]:
    """The parts this preset has, as fix parts (in ``FIX_PARTS`` order): the UI's list."""
    order = preset_of(preset_id).order
    return tuple(p for p in FIX_PARTS if ("arms" if p in ARM_SLOTS else p) in order)


def fix_label(part_id: str) -> str:
    return SLOT_DEFS[part_id].label if part_id in ARM_SLOTS else PARTS[PART_INDEX[part_id]].label


def _fix_kept_index(part_id: str) -> int:
    return PART_INDEX["arms" if part_id in ARM_SLOTS else part_id]


def load_fixes(folder: str | Path, base_sha: str, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """The fixes for this base picture, oldest first. Fixes made on another base are not used."""
    root = Path(folder) / MING_DIR
    try:
        rec = json.loads((root / FIX_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(rec, dict) or rec.get("base_rgba_sha256") != base_sha:
        return {}
    out: dict[str, np.ndarray] = {}
    for pid in rec.get("order", []):
        path = root / FIX_DIR / f"{pid}.png"
        if pid in FIX_PARTS and path.is_file():
            m = compose.to_mask(Image.open(path)) > 127
            if m.shape == shape and m.any():
                out[pid] = m
    return out


def save_fix(folder: str | Path, part_id: str, mask: np.ndarray) -> dict[str, int]:
    """「この所を ○○ にする」: add ``mask`` (bool) to ``part_id``'s fix and take those
    pixels out of every other fix. ``part_id`` becomes the latest. Returns pixels per part."""
    if part_id not in FIX_PARTS:
        raise MingError(f"手直しできないパーツです: {part_id}")
    folder = Path(folder)
    sha = _sha256_file(base_rgba_path(folder))
    base = compose.to_rgba(Image.open(base_rgba_path(folder)))
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != base.shape[:2]:
        raise MingError("手直しの範囲の大きさが基準絵と違います")
    fixes = load_fixes(folder, sha, mask.shape)
    for pid in list(fixes):
        fixes[pid] = fixes[pid] & ~mask
        if not fixes[pid].any():
            del fixes[pid]
    fixes[part_id] = fixes.pop(part_id, np.zeros(mask.shape, bool)) | mask
    _write_fixes(folder, sha, fixes)
    return {pid: int(m.sum()) for pid, m in fixes.items()}


def clear_fixes(folder: str | Path) -> None:
    folder = Path(folder)
    _write_fixes(folder, _sha256_file(base_rgba_path(folder)), {})


def _write_fixes(folder: Path, sha: str, fixes: Mapping[str, np.ndarray]) -> None:
    root = folder / MING_DIR
    for pid in FIX_PARTS:
        path = root / FIX_DIR / f"{pid}.png"
        if pid in fixes:
            _atomic_bytes(path, _png(Image.fromarray(np.where(fixes[pid], 255, 0).astype(np.uint8), "L")))
        elif path.is_file():
            os.remove(path)
    rec = {"base_rgba_sha256": sha, "order": list(fixes),
           "pixels": {pid: int(m.sum()) for pid, m in fixes.items()}}
    _atomic_bytes(root / FIX_FILE, (json.dumps(rec, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def fixed_pixels(run: MingRun | None) -> int:
    if run is None:
        return 0
    total = np.zeros(run.shape, bool)
    for m in run.fixes.values():
        total |= m
    return int(total.sum())


# -- shapes ----------------------------------------------------------------------
def _alpha(run: MingRun, part_id: str) -> np.ndarray:
    return run.layers[part_id][:, :, 3].astype(np.float64) / 255.0


def visible_shares(run: MingRun) -> np.ndarray:
    """``c_k = A_k * prod_{j above k} (1 - A_j)`` for every part, worked out in the run's
    Ming order and stored in ``PARTS`` order. ``(K, H, W)``; a part the run lacks is 0."""
    if "visible" not in run._cache:
        out = np.zeros((len(PARTS), *run.shape), dtype=np.float64)
        through = np.ones(run.shape, dtype=np.float64)
        for pid in run.order:
            a = _alpha(run, pid)
            out[PART_INDEX[pid]] = a * through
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


def eye_ellipses(run: MingRun, pad: int) -> np.ndarray:
    """目の範囲の下絵 (bool): for each side of the face, the ellipse through the bounding box
    of the whole Ming eye shape (white, lashes, lower lashes), padded by ``pad`` pixels, joined
    with the shape grown by ``pad``. Pixels where the front hair shows ``FRONT_HAIR_OVER`` or
    more are left out."""
    h, w = run.shape
    core = _alpha(run, "eyes") >= ALPHA_MIN
    cx = body_center_x(run)
    cols = np.arange(w, dtype=np.float64)[None, :] + 0.5
    yy, xx = np.mgrid[0:h, 0:w]
    out = np.zeros((h, w), dtype=bool)
    for side in (np.broadcast_to(cols < cx, (h, w)), np.broadcast_to(cols >= cx, (h, w))):
        part = core & side
        if not part.any():
            continue
        ys, xs = np.nonzero(part)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        a, b = (x1 - x0) / 2.0 + pad, (y1 - y0) / 2.0 + pad
        ell = ((xx + 0.5 - (x0 + x1) / 2.0) / a) ** 2 + ((yy + 0.5 - (y0 + y1) / 2.0) / b) ** 2 <= 1.0
        out |= ell | _dilate(part, pad)
    out &= visible_shares(run)[PART_INDEX["front-hair"]] < FRONT_HAIR_OVER
    return out


def face_masks(run: MingRun, eye_pad: int | None = None) -> dict[str, np.ndarray]:
    """Masks for 目・眉・口 from the VISIBLE share of each layer (hair over the brows is left alone).

    White where the share is at least ``FULL_AT``, soft below, 0 under ``ALPHA_MIN``.
    A pixel shared by two of them goes to the one that shows more, so they never
    overlap. A nearly empty mouth is left out.

    目 also gets the whole eye (``eye_ellipses``, padded by ``eye_pad``, default the table's
    growth), so lashes and the white of the eye are never left behind in another part. 眉 never
    reaches into it.
    """
    pad = scaled_px(SLOT_DEFS["eyes"].grow, run.shape[1]) if eye_pad is None else max(0, int(eye_pad))
    if ("face", pad) not in run._cache:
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
        if "eyes" in out:
            ell = eye_ellipses(run, pad) & ~(out.get("mouth", np.zeros(run.shape, np.uint8)) > 0)
            if ell.any():
                soft = compose.inner_feather(np.where(ell, 255, 0).astype(np.uint8), min(BROW_FEATHER_PX, pad))
                out["eyes"] = np.maximum(out["eyes"], soft)
        eyes = out.get("eyes")
        brows = brow_mask(run, [m for k, m in out.items() if k != "eyebrows"], eyes)
        if brows is not None:
            out["eyebrows"] = brows
        elif "eyebrows" in out:
            if eyes is not None:
                out["eyebrows"] = np.where(eyes > 0, 0, out["eyebrows"]).astype(np.uint8)
            if not out["eyebrows"].any():
                del out["eyebrows"]
        run._cache[("face", pad)] = out
    return run._cache[("face", pad)]


def brow_mask(run: MingRun, others: Sequence[np.ndarray], eyes: np.ndarray | None = None) -> np.ndarray | None:
    """眉: the Ming brow shape (also where the front hair covers it) without the eye
    range ``eyes``, grown up by ``BROW_UP`` and down by ``BROW_DOWN`` times the brow height and
    a little sideways. A raised or tilted brow (困り眉) then fits inside, and the growth
    stops ``BROW_EYE_GAP`` pixels short of the eyes. Pixels of the other face masks
    (目・口) are left out, so the ranges never overlap.
    Feathered inside by ``BROW_FEATHER_PX``; the result is the final weight."""
    core = _alpha(run, "eyebrows") >= ALPHA_MIN
    if eyes is not None:
        core &= ~(eyes > 0)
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
        up, down = part.copy(), part.copy()
        for _ in range(int(np.ceil(height * BROW_UP))):
            up[:-1, :] |= up[1:, :].copy()
        for _ in range(int(np.ceil(height * BROW_DOWN))):
            down[1:, :] |= down[:-1, :].copy()
        g = up | down
        for _ in range(BROW_GROW_X):  # sideways
            g[:, 1:] |= g[:, :-1].copy()
            g[:, :-1] |= g[:, 1:].copy()
        grown |= g
    grown &= visible_shares(run)[PART_INDEX["front-hair"]] < FRONT_HAIR_OVER  # growth never takes hair
    if eyes is not None:
        grown &= ~_dilate(eyes > 0, BROW_EYE_GAP)
    grown |= core  # the brow itself stays, also under the hair and next to the eye
    for m in others:
        grown &= ~(m > 0)
    if not grown.any():
        return None
    soft = compose.inner_feather(np.where(grown, 255, 0).astype(np.uint8), BROW_FEATHER_PX)
    return np.where(core & grown, 255, soft).astype(np.uint8)  # the brow itself is never thinned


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


# 色で見る「腕ではない」画素（依頼 12, R5）: Ming が同じ物を腕レイヤーと服のレイヤーの両方に入れたとき、
# 絵の色を出しているのは服のほう。服のレイヤー（濃さ COLOUR_LAYER_ALPHA 以上）の色が絵の色と parts.EDGE_STEP 未満の差で、
# 腕レイヤーの色は EDGE_STEP 以上違う画素は、腕ではない（ずんだもんの手の横の緑の服で 4,338 画素。ゆかりの黒い袖では 0）
COLOUR_LAYER_ALPHA = 128
# 上の画素の塊（8 連結）がこの面積（幅 1024 の絵で。幅の 2 乗に比例）より小さいと、色のたまたまの一致として無視する
COLOUR_PIECE_PX = MOTTLE_ISLAND_PX


def colour_not_arm(run: MingRun, picture: np.ndarray) -> np.ndarray:
    """R5 (bool): pixels whose colour Ming's clothes layer gives (``BELOW_ARMS`` without the hair,
    ``COLOUR_LAYER_ALPHA`` or more) and its arm layer does not; pieces smaller than
    ``COLOUR_PIECE_PX`` (scaled) left out. Only the arm-owned ones of it matter to the callers."""
    from .parts import EDGE_STEP  # parts imports this module

    key = ("colour_not_arm", hashlib.sha1(np.ascontiguousarray(picture)).hexdigest())
    if key in run._cache:
        return run._cache[key]
    rgb = picture[:, :, :3].astype(np.int16)
    arm = np.abs(run.layers["arms"][:, :, :3].astype(np.int16) - rgb).max(axis=2) >= EDGE_STEP
    same = np.zeros(run.shape, bool)
    for pid in BELOW_ARMS:
        if pid in HAIR_PARTS or pid not in run.order:
            continue
        lay = run.layers[pid]
        same |= (lay[:, :, 3] >= COLOUR_LAYER_ALPHA) & (np.abs(lay[:, :, :3].astype(np.int16) - rgb).max(axis=2) < EDGE_STEP)
    out = same & arm & (picture[:, :, 3] > 0)
    # the arm's own soft rim (Ming's arm under 0.5) shows the clothes through it: that is R1's, not this
    out &= run.layers["arms"][:, :, 3] >= COLOUR_LAYER_ALPHA
    if out.any():
        lab, n = _regions(np.zeros(out.shape, np.int32), out, eight=True)
        small = np.bincount(lab[out], minlength=n) < scaled_area(COLOUR_PIECE_PX, run.shape[1])
        out[out] = ~small[lab[out]]
    run._cache[key] = out
    return out


def scaled_px(px: float, width: int) -> int:
    """A growth given for a ``GROW_REF_WIDTH`` wide picture, at this picture's width."""
    return int(round(float(px) * width / GROW_REF_WIDTH))


def arm_masks(run: MingRun, feather_px: float, grow_px: int | None = None) -> dict[str, np.ndarray]:
    """右腕・左腕 masks: the arm layer grown by ``grow_px`` (default ``ARM_GROW_PX``
    scaled to the picture width), feathered inside; around the hands the Ming alpha
    as it is. Final weights (use with feather 0)."""
    g = scaled_px(ARM_GROW_PX, run.shape[1]) if grow_px is None else int(grow_px)
    key = ("arms", float(feather_px), g)
    if key not in run._cache:
        a = _alpha(run, "arms")
        sides = arm_sides(run)  # the arm pieces, or the body centre line
        hands = hand_pixels(run)
        soft = np.where(a >= ALPHA_MIN, np.rint(a * 255.0), 0.0).astype(np.uint8)
        out: dict[str, np.ndarray] = {}
        for slot_id, side_name in ARM_SLOTS.items():
            side = sides[side_name]
            core = (a >= FULL_AT) & side
            if not core.any():
                continue
            grown = _dilate(core, g) & side
            body = compose.inner_feather(np.where(grown, 255, 0).astype(np.uint8), feather_px)
            zone = _dilate(hands & side, g + HAND_ZONE_EXTRA) & side
            out[slot_id] = np.where(zone, soft, body).astype(np.uint8)
        run._cache[key] = out
    return run._cache[key]


def makes_range(run: MingRun | None, slot_id: str) -> bool:
    """True when Ming can make this slot's range (no painting needed)."""
    d = SLOT_DEFS.get(slot_id)
    if run is None or d is None or d.how == "paint":
        return False
    return not (d.how == "mouth" and mouth_is_empty(run))


def _grown_weight(core: np.ndarray, g: int, feather_px: float, down: int = 0) -> np.ndarray:
    """``core`` grown by ``g`` (and ``down`` more rows downwards), feathered inside by at most ``g``."""
    grown = _dilate(core, g)
    for _ in range(max(0, down)):
        grown[1:, :] |= grown[:-1, :].copy()
    w = np.where(grown, 255, 0).astype(np.uint8)
    return compose.inner_feather(w, min(float(feather_px), float(g))) if g > 0 else w


def slot_shapes(run: MingRun, base_alpha: np.ndarray, face: Mapping[str, np.ndarray] | None = None
                ) -> dict[str, np.ndarray]:
    """形 of every Ming slot: the pixels its part owns (``owners``), bool.

    右腕・左腕 split the arm part; 顔（肌） leaves out the 目・眉・口 ranges ``face``
    (so a raised brow inside the skin stays the brow's)."""
    own = owners(run, base_alpha)
    out: dict[str, np.ndarray] = {}
    sides = arm_sides(run)
    face = face or {}
    for d in SLOT_TABLE:
        if d.part is None:
            continue
        shape = own == PART_INDEX[d.part]
        if d.how == "arm":
            shape &= sides[ARM_SLOTS[d.id]]
        if d.how == "head":
            for m in face.values():
                shape &= ~(m > 0)
        if d.id == "front-hair":  # 目・眉 win over the front hair (also the brow under it)
            for sid in ("eyes", "eyebrows"):
                if sid in face:
                    shape &= ~(face[sid] > 0)
        out[d.id] = shape
    # 目・眉: the Ming alpha shape, not the owner (the brow under the front hair stays a brow)
    if "eyes" in face:
        out["eyes"] = (face["eyes"] > 0) & ~out["mouth"]
    if "eyebrows" in face:
        core = _alpha(run, "eyebrows") >= ALPHA_MIN
        for pid, f in run.fixes.items():
            core[f] = pid == "eyebrows"
        out["eyebrows"] = core & (face["eyebrows"] > 0) & ~out["eyes"] & ~out["mouth"]
    if face:
        top = out["eyes"] | out["eyebrows"]
        for sid in out:
            if sid not in ("eyes", "eyebrows"):
                out[sid] &= ~top  # the shapes never overlap
    return out


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-neighbour connected pieces of a bool mask: ``(labels, count)``, labels 0..count-1, -1 off."""
    return _regions(np.zeros(mask.shape, np.int32), mask)


def _regions(values: np.ndarray, valid: np.ndarray, eight: bool = False) -> tuple[np.ndarray, int]:
    """Connected pieces of equal ``values`` among the ``valid`` pixels (4 neighbours, or 8 with
    ``eight``): ``(labels, count)``, labels 0..count-1, -1 off.

    numpy only: every pixel takes the smallest index among its equal neighbours, with
    pointer jumping so long thin arms do not need one step per pixel."""
    h, w = valid.shape
    big = h * w
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if eight:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    off = np.iinfo(np.int64).min
    pv = np.full((h + 2, w + 2), off, dtype=np.int64)
    pv[1:-1, 1:-1] = np.where(valid, values.astype(np.int64), off)
    links = [((pv[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx] == pv[1:-1, 1:-1]) & valid, dy, dx) for dy, dx in steps]
    lab = np.where(valid, np.arange(big, dtype=np.int64).reshape(h, w), big)
    pl = np.full((h + 2, w + 2), big, dtype=np.int64)
    while True:
        old = lab
        pl[1:-1, 1:-1] = lab
        m = lab
        for link, dy, dx in links:
            m = np.where(link, np.minimum(m, pl[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]), m)
        while True:  # pointer jumping: follow each label to its label until it stays
            nxt = np.where(valid, np.append(m.ravel(), big)[m], big)
            if np.array_equal(nxt, m):
                break
            m = nxt
        lab = m
        if np.array_equal(lab, old):
            break
    roots, inv = np.unique(lab[valid], return_inverse=True)
    out = np.full((h, w), -1, dtype=np.int32)
    out[valid] = inv.reshape(-1)
    return out, len(roots)


ARM_SECOND_MIN = 0.15  # the second arm piece must be at least this share of the first


def split_arms(run: MingRun) -> tuple[np.ndarray, np.ndarray] | None:
    """``(right_core, left_core)`` from the arm pieces, or None (use the body centre line).

    The arm part (visible share >= 0.5) is cut into 4-neighbour pieces. The two
    biggest are the arms (right arm = left side of the picture); smaller pieces join
    the nearer one. One piece only (arms crossed in front), or a second piece under
    ``ARM_SECOND_MIN`` of the first, gives None."""
    if "split_arms" not in run._cache:
        arm = visible_shares(run)[PART_INDEX["arms"]] >= 0.5
        res = None
        if arm.any():
            lab, n = _components(arm)
            sizes = np.bincount(lab[arm], minlength=n)
            order = np.argsort(-sizes, kind="stable")
            if n >= 2 and sizes[order[1]] >= ARM_SECOND_MIN * sizes[order[0]]:
                ys, xs = np.nonzero(arm)
                cy = np.bincount(lab[arm], weights=ys, minlength=n) / sizes
                cxs = np.bincount(lab[arm], weights=xs, minlength=n) / sizes
                a, b = order[0], order[1]
                if cxs[a] > cxs[b]:
                    a, b = b, a  # a = right arm (left in the picture)
                right = np.zeros(arm.shape, bool)
                left = np.zeros(arm.shape, bool)
                for k in range(n):
                    da = (cy[k] - cy[a]) ** 2 + (cxs[k] - cxs[a]) ** 2
                    db = (cy[k] - cy[b]) ** 2 + (cxs[k] - cxs[b]) ** 2
                    (right if da <= db else left)[lab == k] = True
                res = (right, left)
        run._cache["split_arms"] = res
    return run._cache["split_arms"]


def arm_sides(run: MingRun) -> dict[str, np.ndarray]:
    """``{"right": bool, "left": bool}``: which pixels count as each arm's side.

    With two arm pieces (``split_arms``): near the arms, the nearer piece; further
    away, the column between them. Otherwise the body centre line."""
    if "arm_sides" in run._cache:
        return run._cache["arm_sides"]
    h, w = run.shape
    cols = np.arange(w, dtype=np.float64)[None, :] + 0.5
    pieces = split_arms(run)
    if pieces is None:
        cx = body_center_x(run)
        right = np.broadcast_to(cols < cx, (h, w)).copy()
    else:
        rc, lc = pieces
        cx = (np.nonzero(rc)[1].max() + 1 + np.nonzero(lc)[1].min()) / 2.0
        right = np.broadcast_to(cols < cx, (h, w)).copy()
        reach = scaled_px(ARM_GROW_PX * 4, w) + HAND_ZONE_EXTRA + 2  # beyond any arm growth
        dr = _distance(rc, _dilate(rc, reach))
        dl = _distance(lc, _dilate(lc, reach))
        near = np.isfinite(dr) | np.isfinite(dl)
        right[near] = dr[near] <= dl[near]
    for pid, m in run.fixes.items():  # 手直し to 右腕 / 左腕 decides the side too
        if pid in ARM_SLOTS:
            right[m] = pid == "right-arm"
    run._cache["arm_sides"] = {"right": right, "left": ~right}
    return run._cache["arm_sides"]


def pose_box(run: MingRun, slot_id: str) -> np.ndarray:
    """動かせる範囲 of an arm (bool): rows from the top of the canvas (a raised hand may go above
    the head) to the bottom of the skirt, columns from the picture edge to the body centre line,
    on this arm's side. The base picture may be transparent there (a raised arm comes out over
    the background)."""
    h, w = run.shape
    rows = np.zeros(h, dtype=bool)
    bottom = np.nonzero((_alpha(run, "bottomwear") >= 0.5).any(axis=1))[0]
    if not bottom.size:  # 10 レイヤー版: the skirt is inside 服 (down to the feet)
        bottom = np.nonzero((_alpha(run, "clothes") >= 0.5).any(axis=1))[0]
    y1 = int(bottom.max()) + 1 if bottom.size else h
    rows[:y1] = True
    return rows[:, None] & arm_sides(run)[ARM_SLOTS[slot_id]]


# 腕のポーズで描き直さないパーツ。飾り（髪飾り）は入れない: 上げた手は飾りより前に来てよく（服と同じ）、
# PSD でも腕のフォルダは髪飾りより上（UNDER_ARMS_TOP）
POSE_KEEP_PARTS: tuple[str, ...] = ("head", "eyes", "eyebrows", "mouth", "front-hair")  # never redrawn for a pose
POSE_HARD_KEEP: tuple[str, ...] = ("head", "eyes", "eyebrows", "mouth")  # 顔の肌・目・眉・口: 腕のポーズで絶対に描かせない
POSE_RIM_PX = 6  # 前髪の外側の輪郭から内側この幅（幅 1024 の絵で。幅に比例）は、上げた手が重なってよい


def pose_mask(run: MingRun, base_alpha: np.ndarray, slot_id: str, feather_px: float,
              keep_out: np.ndarray | None = None) -> np.ndarray:
    """What a pose redraw of an arm may repaint (uint8): the movable box (``pose_box``)
    without the face skin, 目・眉・口 and the front hair (their Ming owners, also where
    the front hair covers a brow) and without ``keep_out`` (the ranges of the slots that
    sit above the arms). The clothes, back hair and legs stay in: the new arm comes in
    front of them. This is only the paste-back mask; the PSD cuts out the arm shape alone."""
    own = owners(run, base_alpha)
    seen = base_alpha > 0
    hard = np.isin(own, [PART_INDEX[p] for p in POSE_HARD_KEEP])
    for pid in ("eyes", "eyebrows"):
        hard |= (visible_shares(run)[PART_INDEX[pid]] >= FULL_AT) & seen
    soft = np.isin(own, [PART_INDEX[p] for p in POSE_KEEP_PARTS]) & ~hard
    soft |= (visible_shares(run)[PART_INDEX["front-hair"]] >= FULL_AT) & seen
    # 上げた手が頭の横に来られるように: 元の絵で透明な所と、前髪の外側の輪郭の内側の細い帯は描き直してよい
    rim = scaled_px(POSE_RIM_PX, run.shape[1])
    soft &= ~_dilate(~seen, rim)
    keep = hard | soft
    if keep_out is not None:
        keep |= keep_out
    box = pose_box(run, slot_id) & ~keep
    return compose.inner_feather(np.where(box, 255, 0).astype(np.uint8), feather_px)


def slot_wants(run: MingRun, base_alpha: np.ndarray, grows: Mapping[str, int], feather_px: float,
               picture: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(wants, shapes)``: each Ming slot's range weights before other slots are
    taken into account (uint8), and its 形 (bool). ``grows`` are pixels at this width."""
    def g(sid: str) -> int:
        return max(0, int(grows.get(sid, scaled_px(SLOT_DEFS[sid].grow, run.shape[1]))))

    fm = face_masks(run, g("eyes"))  # the eye ellipse is padded by the 目 growth in there
    face: dict[str, np.ndarray] = {}
    seen = base_alpha > 0
    for sid in ("eyes", "eyebrows"):
        m = fm.get(sid)
        if run.fixes:  # 手直し also moves the alpha-shaped 目・眉
            m = np.zeros(run.shape, np.uint8) if m is None else m.copy()
            for pid, f in run.fixes.items():
                m[f] = 255 if pid == sid else 0
            m[~seen] = 0
            if not m.any():
                m = None
        if m is not None:
            face[sid] = m if sid == "eyes" or g(sid) == 0 else np.maximum(m, _grown_weight(m > 0, g(sid), feather_px))
    own_shapes = slot_shapes(run, base_alpha)
    own_all = owners(run, base_alpha)
    if makes_range(run, "mouth") and own_shapes["mouth"].any():
        gm = g("mouth")
        face["mouth"] = _grown_weight(own_shapes["mouth"], gm, feather_px,
                                      down=int(round(gm * MOUTH_DOWN)) - gm)
    shapes = slot_shapes(run, base_alpha, face)
    wants: dict[str, np.ndarray] = dict(face)
    for d in SLOT_TABLE:
        if d.id in wants or d.how in ("paint", "eyes", "eyebrows", "mouth"):
            continue
        if d.how == "arm":
            # cached per growth. ポーズを変える does not widen the range: the PSD cuts out the
            # arm shape only and the new arm is laid over the clothes (parts.layer_extent)
            m = arm_masks(run, feather_px, g(d.id)).get(d.id)
            if m is not None:
                # 腕の範囲には、owners で腕以外（上着・服・脚・髪など）と決まった画素を入れない: 腕を
                # 動かしても、その画素は体などのレイヤーの元の絵のまま見える
                m = m.copy()
                m[seen & (own_all != PART_INDEX["arms"]) & (own_all >= 0)] = 0
                if picture is not None:  # 依頼 12 R5: 服のレイヤーが色を出している画素も入れない
                    m[seen & colour_not_arm(run, picture)] = 0
                wants[d.id] = m
            continue
        if not shapes[d.id].any():
            continue
        w = _grown_weight(shapes[d.id], g(d.id), feather_px)
        if d.how == "head":
            for m in face.values():
                w[m > 0] = 0
        if d.id == "front-hair":  # 目・眉 win over the front hair
            for sid in ("eyes", "eyebrows"):
                if sid in face:
                    w[face[sid] > 0] = 0
        wants[d.id] = w
    return wants, shapes


def _distance(shape: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Steps (4-neighbour) from ``shape`` to each ``targets`` pixel; inf elsewhere / never reached."""
    dist = np.full(shape.shape, np.inf)
    if not shape.any():
        return dist
    cur = shape.copy()
    dist[cur] = 0
    d = 0
    while (targets & ~cur).any():
        d += 1
        nxt = _dilate(cur, 1)
        new = nxt & ~cur
        if not new.any():
            break
        dist[new] = d
        cur = nxt
    return dist


def resolve_ranges(wants: Mapping[str, np.ndarray], shapes: Mapping[str, np.ndarray],
                   used: Sequence[str]) -> dict[str, np.ndarray]:
    """The ranges of the USED Ming slots, which never overlap (design 2.4).

    A slot keeps its own 形; the grown part leaves out every other used slot's 形;
    a pixel two grown parts both want goes to the slot whose 形 is nearer, a tie to
    the slot earlier in Ming order (``SLOT_TABLE``)."""
    ids = [d.id for d in SLOT_TABLE if d.id in used and d.id in wants]
    if not ids:
        return {}
    shape0 = next(iter(wants.values())).shape
    empty = np.zeros(shape0, dtype=bool)
    extras: dict[str, np.ndarray] = {}
    for s in ids:
        others = empty.copy()
        for t in ids:
            if t != s:
                others |= shapes.get(t, empty)
        extras[s] = (wants[s] > 0) & ~shapes.get(s, empty) & ~others
    count = np.zeros(shape0, dtype=np.int32)
    for e in extras.values():
        count += e
    contested = count > 1
    if contested.any():
        best = np.full(shape0, np.inf)
        winner = np.full(shape0, -1, dtype=np.int32)
        for k, s in enumerate(ids):
            cand = extras[s] & contested
            if not cand.any():
                continue
            dist = _distance(shapes.get(s, empty), cand)
            take = cand & (dist < best)  # strictly nearer: on a tie the earlier slot stays
            best[take] = dist[take]
            winner[take] = k
        for k, s in enumerate(ids):
            extras[s] &= ~contested | (winner == k)
    return {s: np.where(shapes.get(s, empty) | extras[s], wants[s], 0).astype(np.uint8) for s in ids}


def ming_ranges(run: MingRun, base_alpha: np.ndarray, grows: Mapping[str, int], feather_px: float,
                used: Sequence[str], picture: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Range weights (uint8) of the used slots Ming makes (what the PSD cuts out). ``picture``:
    the base (RGBA), for ``colour_not_arm``."""
    used = [s for s in used if makes_range(run, s)]
    if not used:
        return {}
    wants, shapes = slot_wants(run, base_alpha, grows, feather_px, picture)
    return resolve_ranges(wants, shapes, used)


@dataclass(frozen=True)
class RedrawMask:
    mask: np.ndarray  # uint8
    source: str  # "ming" (final weights, feather 0) or "painted" (old way, project feather)
    note: str
    painted: np.ndarray | None = None  # the painted addition of a "ming" mask (kept with the variant)


# -- PSD parts -------------------------------------------------------------------
def owners(run: MingRun, base_alpha: np.ndarray) -> np.ndarray:
    """Part index (into ``KEPT``) owning each pixel, -1 where the base is transparent.

    A pixel goes to the part with the largest visible share. A visible base pixel
    where no kept part shows at least ``OWN_MIN`` takes the nearest owner (grown
    step by step). Small islands of a part are then given to the part around them
    (``_smooth_owners``); a pixel still without an owner takes the nearest one, even
    across a gap (``_nearest_owner``). The 手直し come last. Every visible pixel has a part.
    """
    key = ("owners", hashlib.sha1(np.ascontiguousarray(base_alpha)).hexdigest())
    if key not in run._cache:
        run._cache[key] = _owners(run, base_alpha)
    return run._cache[key].copy()


_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _shifted(arr: np.ndarray, dy: int, dx: int, fill: int) -> np.ndarray:
    """``out[y, x] = arr[y - dy, x - dx]`` (the neighbour on that side), ``fill`` off the edge."""
    out = np.full_like(arr, fill)
    h, w = arr.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        arr[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _owners(run: MingRun, base_alpha: np.ndarray) -> np.ndarray:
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
        for dy, dx in _STEPS:
            shifted = _shifted(own, dy, dx, -1)
            take = (grown == -2) & (shifted >= 0)
            grown[take] = shifted[take]
        if np.array_equal(grown, own):
            break
        own = grown
        todo = own == -2
    own = _smooth_owners(own, run.shape[1], arm_sides(run))
    own = _nearest_owner(own)
    for pid, m in run.fixes.items():  # 手直し last; a later fix wins; a transparent pixel stays -1
        own[m & seen] = _fix_kept_index(pid)
    return own


def _move_regions(own: np.ndarray, lab: np.ndarray, n: int, move: np.ndarray) -> np.ndarray:
    """Regions ``lab`` (0..n-1) flagged in ``move`` go to the other part they share the longest
    4-neighbour border with. A region with no other part around it stays."""
    k = len(KEPT)
    on = lab >= 0
    votes = np.zeros(n * k, np.int64)
    for dy, dx in _STEPS:
        nb = _shifted(own, dy, dx, -1)
        hit = on & (nb >= 0) & (nb != own)
        hit[hit] = move[lab[hit]]
        votes += np.bincount(lab[hit].astype(np.int64) * k + nb[hit], minlength=n * k)
    votes = votes.reshape(n, k)
    move = move & (votes.max(axis=1) > 0)
    if not move.any():
        return own
    best = votes.argmax(axis=1).astype(np.int32)
    where = on.copy()
    where[on] = move[lab[on]]
    new = own.copy()
    new[where] = best[lab[where]]
    return new


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    """Shrink a bool mask by ``px`` pixels (the same square steps as ``_dilate``; off the edge = outside)."""
    return ~_dilate(np.pad(~mask, 1, constant_values=True), px)[1:-1, 1:-1]


def _side_values(own: np.ndarray, sides: Mapping[str, np.ndarray] | None) -> np.ndarray:
    """``own`` with the arm part on the left-arm side given its own value (``len(KEPT)``), so each
    arm finds its own 本体."""
    vals = own.copy()
    if sides is not None and "arms" in PART_INDEX:
        vals[(own == PART_INDEX["arms"]) & sides["left"]] = len(KEPT)
    return vals


def _smooth_owners(own: np.ndarray, width: int, sides: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
    """まだらをならす: these 4-neighbour pieces of a part go to the neighbouring part they share
    the longest border with (an island with no part around it stays):

    - an island smaller than ``MOTTLE_ISLAND_PX`` (scaled to the picture);
    - an island smaller than ``FRAGMENT_SHARE`` of the part's biggest island (its 本体), however big;
    - a thin piece (``THIN_PX`` wide or less, scaled: gone after an opening) not touching the
      thick part of the same part.

    ``MOTTLE_KEEP`` (目・眉・口, often split left/right) stay. 右腕・左腕 (``sides``) each have their
    own 本体. Repeated until nothing changes, at most ``MOTTLE_ROUNDS`` times."""
    limit = scaled_area(MOTTLE_ISLAND_PX, width)
    r = max(1, int(round(THIN_PX * width / GROW_REF_WIDTH / 2.0)))  # opening radius: lines up to THIN_PX go
    keep = np.array([PART_INDEX[p] for p in MOTTLE_KEEP])
    for _ in range(MOTTLE_ROUNDS):
        before = own
        # islands: small, or small next to the part's 本体
        valid = own >= 0
        vals = _side_values(own, sides)
        lab, n = _regions(vals, valid)
        if n == 0:
            break
        sizes = np.bincount(lab[valid], minlength=n)
        part_of = np.zeros(n, np.int64)
        part_of[lab[valid]] = vals[valid]
        main = np.zeros(int(part_of.max()) + 1, np.int64)
        np.maximum.at(main, part_of, sizes)
        movable = ~np.isin(part_of, keep)
        small = movable & ((sizes < limit) | (sizes < FRAGMENT_SHARE * main[part_of]))
        if small.any():
            own = _move_regions(own, lab, n, small)
        # thin pieces away from the thick part of their part
        valid = own >= 0
        vals = _side_values(own, sides)
        thick = np.zeros(own.shape, bool)
        for v in np.unique(vals[valid]):
            if v in keep:
                continue
            p = vals == v
            thick |= _dilate(_erode(p, r), r) & p
        thin = valid & ~thick & ~np.isin(own, keep)
        if thin.any():
            tlab, tn = _regions(vals, thin)
            touch = np.zeros(tn, bool)
            tv = np.where(thick, vals, -1)
            for dy, dx in _STEPS:
                nb = _shifted(tv, dy, dx, -1)
                hit = thin & (nb == vals)
                touch[tlab[hit]] = True
            # a part that is all thin (no thick part at all) keeps its pieces
            has_thick = np.zeros(len(KEPT) + 1, bool)
            has_thick[np.unique(vals[thick])] = True
            tpart = np.zeros(tn, np.int64)
            tpart[tlab[thin]] = vals[thin]
            lone = ~touch & has_thick[tpart]
            if lone.any():
                own = _move_regions(own, tlab, tn, lone)
        if np.array_equal(own, before):
            break
    return own


def _nearest_owner(own: np.ndarray) -> np.ndarray:
    """Every pixel still without an owner (-2) takes the nearest owner (4-neighbour steps,
    also across transparent pixels, the same idea as ``_distance``)."""
    todo = own == -2
    if not todo.any():
        return own
    lab = np.where(own >= 0, own, -1)
    if not (lab >= 0).any():
        # shortcut: Ming showed no kept part anywhere; all goes to the bottom part (no data lost)
        out = own.copy()
        out[todo] = PART_INDEX[BELOW_ARMS[0]]
        return out
    while (todo & (lab < 0)).any():
        grown = lab.copy()
        for dy, dx in _STEPS:
            shifted = _shifted(lab, dy, dx, -1)
            take = (grown < 0) & (shifted >= 0)
            grown[take] = shifted[take]
        lab = grown
    out = own.copy()
    out[todo] = lab[todo]
    return out


def _off_arms(own: np.ndarray, where: np.ndarray) -> np.ndarray:
    """``where`` pixels owned by the arms go to the nearest owner under the arms (``BELOW_ARMS``),
    grown step by step through ``where`` (4 neighbours). A pixel none reaches that way takes the
    nearest such owner across the canvas (it stays an arm pixel only when there is none)."""
    arms = PART_INDEX["arms"]
    todo = where & (own == arms)
    if not todo.any():
        return own
    # 後ろ髪は「シンプル」で腕より上の「髪」に入るので使わない（腕のポーズの上に元の絵の画素が出てしまう）
    below = np.isin(own, [PART_INDEX[p] for p in BELOW_ARMS if p not in HAIR_PARTS])
    lab = np.where(below, own, -1)
    out = own.copy()
    for _ in range(own.shape[0] + own.shape[1]):
        grown = lab.copy()
        for dy, dx in _STEPS:
            shifted = _shifted(lab, dy, dx, -1)
            take = (grown < 0) & (shifted >= 0) & todo
            grown[take] = shifted[take]
        if np.array_equal(grown, lab):
            break
        lab = grown
    got = todo & (lab >= 0)
    out[got] = lab[got]
    rest = todo & ~got
    if rest.any():  # 依頼 12: not reached through ``where``: the nearest part under the arms anywhere
        far = np.where(below, own, -1)
        for _ in range(own.shape[0] + own.shape[1]):
            if (far[rest] >= 0).all():
                break
            grown = far.copy()
            for dy, dx in _STEPS:
                shifted = _shifted(far, dy, dx, -1)
                take = (grown < 0) & (shifted >= 0)
                grown[take] = shifted[take]
            if np.array_equal(grown, far):
                break
            far = grown
        got = rest & (far >= 0)
        out[got] = far[got]
    return out


def part_layers(run: MingRun, hollow: np.ndarray, not_arm: np.ndarray | None = None,
                ) -> list[tuple[str, str, np.ndarray]]:
    """Split the hollowed base into part layers, BOTTOM to top: ``(part_id, label, rgba)``.

    The layers never overlap and together are exactly ``hollow`` (every visible pixel
    has an owner, ``owners``). Order: ``BELOW_ARMS``, ``UNDER_ARMS_TOP``, 左腕・右腕, ``ABOVE_ARMS``. Parts
    this run does not have are left out. ``not_arm``: pixels that must not go to an arm part
    (what the hollowed base keeps inside an old arm range, ``parts.kept_under``): they go to
    the nearest part under the arms (``_off_arms``), so 「体」 shows them under any pose.
    """
    hollow = compose.to_rgba(hollow)
    own = owners(run, hollow[:, :, 3])
    if not_arm is not None:
        own = _off_arms(own, not_arm & (hollow[:, :, 3] > 0))
    out: list[tuple[str, str, np.ndarray]] = []

    def cut(where: np.ndarray) -> np.ndarray:
        return np.where(where[:, :, None], hollow, np.uint8(0)).astype(np.uint8)

    have = set(run.order)
    for pid in (*BELOW_ARMS, *UNDER_ARMS_TOP, "arms", *ABOVE_ARMS):
        if pid not in have:
            continue
        k = PART_INDEX[pid]
        if pid == "arms":  # one layer per arm (the split comes after owners)
            sides = arm_sides(run)
            for sid in ("left-arm", "right-arm"):
                out.append((sid, SLOT_DEFS[sid].label, cut((own == k) & sides[ARM_SLOTS[sid]])))
            continue
        out.append((pid, PART_BY_ID[pid].label, cut(own == k)))
    return out


def _touch(a: np.ndarray, b: np.ndarray) -> int:
    """How many 4-neighbour pixel pairs join masks ``a`` and ``b`` (the border they share)."""
    n = int((a[1:, :] & b[:-1, :]).sum() + (a[:-1, :] & b[1:, :]).sum())
    return n + int((a[:, 1:] & b[:, :-1]).sum() + (a[:, :-1] & b[:, 1:]).sum())


def layout_layers(pieces: Sequence[tuple[str, str, np.ndarray]], layout: str,
                  keep: Sequence[str] = ()) -> list[tuple[str, str, np.ndarray]]:
    """パーツのまとめ方 (``part_layers`` order, bottom to top, same pixels).

    Fixed layers never overlap, so merging them changes nothing on screen as long as a
    merged layer stays on its side of the arm folders. ``keep``: parts with a used slot
    (a folder of their own); they stay as they are. Empty layers are dropped.

    - "simple": every fixed part under the arms (``BELOW_ARMS``) but the hair becomes one 「体」;
      前髪 and 後ろ髪 (``HAIR_PARTS``, without a folder) become one 「髪」 over the arm folders;
      飾り is 「髪飾り」 just under the arm folders. The arms, 頭 and 目・眉・口 stay, but a tiny
      one (below) goes into its neighbour, keeping the neighbour's name (体・髪・髪飾り・頭 never).
    - "detailed": one layer per part; names of merged parts are joined (「スカート・脚」).

    Both: a fixed part under ``SMALL_PART_SHARE`` of the whole character goes into the part on
    the same side of the arms it shares the longest border with (シンプル never merges 頭・前髪 away).
    """
    if layout not in LAYOUTS:
        raise MingError(f"パーツのまとめ方が変です: {layout}")
    keep = set(keep)
    items = [[pid, label, img] for pid, label, img in pieces if (img[:, :, 3] > 0).any() or pid in keep]

    def find(pid: str) -> list | None:
        return next((it for it in items if it[0] == pid), None)

    def fixed() -> list[list]:
        return [it for it in items if it[0] not in keep and it[0] not in ARM_SLOTS]

    def side(pid: str) -> str:
        if pid == HAIR_ID:
            return "above"
        return "below" if pid in BELOW_ARMS or pid in UNDER_ARMS_TOP or pid == BODY_ID else "above"

    def px(it: list) -> int:
        return int((it[2][:, :, 3] > 0).sum())

    def merge(into: list, item: list, label: str) -> None:
        on = item[2][:, :, 3] > 0
        into[2] = np.where(on[:, :, None], item[2], into[2]).astype(np.uint8)
        into[1] = label
        items[:] = [it for it in items if it[0] != item[0]]

    if layout == "simple":
        below = [it for it in fixed() if it[0] in BELOW_ARMS and it[0] not in HAIR_PARTS]
        if below:
            body = below[0]  # the lowest: under the arm folders
            for it in below[1:]:
                merge(body, it, BODY_LABEL)
            body[0], body[1] = BODY_ID, BODY_LABEL
        # 髪: 前髪と後ろ髪（横の髪も入る）を 1 枚に。前髪にフォルダがあるときは前髪は別のまま
        hair = [it for it in fixed() if it[0] in HAIR_PARTS]
        if hair:
            top = hair[0]
            for it in hair[1:]:
                merge(top, it, HAIR_LABEL)
            top[0], top[1] = HAIR_ID, HAIR_LABEL
            items.remove(top)
            items.append(top)  # over the arm folders, where 前髪 was (on top)
        # 髪飾り: 頭にまとめず 1 枚で、腕のフォルダのすぐ下（part_layers の場所のまま。小さくてもとなりにまとめない）
        orn = find("ornament")
        if orn is not None and "ornament" not in keep:
            orn[1] = ORNAMENT_LABEL
    # A fixed part under SMALL_PART_SHARE of the character goes into the part on its side it
    # touches most (also a part with a folder: fixed layers never overlap). シンプル keeps 頭・前髪.
    stays = ({"head", "front-hair", BODY_ID, HAIR_ID, "ornament", *OWN_LAYER_BELOW}
             if layout == "simple" else set())
    total = sum(int((img[:, :, 3] > 0).sum()) for _, _, img in pieces)
    while True:
        small = sorted((it for it in fixed() if it[0] not in stays and px(it) < SMALL_PART_SHARE * total), key=px)
        for it in small:
            mine = it[2][:, :, 3] > 0
            mates = [(o, _touch(mine, o[2][:, :, 3] > 0)) for o in items
                     if o[0] != it[0] and o[0] not in ARM_SLOTS and side(o[0]) == side(it[0])]
            mates = [m for m in mates if m[1] > 0]
            if mates:
                best = max(mates, key=lambda m: m[1])[0]
                merge(best, it, best[1] if layout == "simple" else f"{best[1]}・{it[1]}")
                break  # sizes changed: look again
        else:
            return [tuple(it) for it in items]  # type: ignore[misc]


HEAD_LAYER_LABEL = SLOT_DEFS["head"].label  # 「頭」の固定レイヤーの PSD での名前（肌の下地も入る 1 枚）: 顔（肌）
UNDERLAY_REACH = 64  # skin colours are spread at most this far (pixels) from the target area
UNDERLAY_SKIN_DIST = 70.0  # a seed pixel must be this close (RGB) to the median of the lighter 頭 pixels around


def skin_underlay(run: MingRun, base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """肌の下地: full-canvas RGBA that fills ``target`` (the 目・眉・口 ranges) where the base is
    opaque (alpha 255) and the front hair does not own the pixel, with the colour of the skin
    around it. The colour of the 頭 pixels outside the target is spread inward one pixel ring
    at a time, each new pixel taking the mean of its known 4-neighbours (numpy only).
    Range pixels the front hair owns (a brow seen through the bangs), and any the skin does not
    reach, are then filled the same way from the front hair outside the range.

    A pixel neither reaches stays transparent. Under the default layers (the base
    itself) the underlay is never seen, so the picture with every default is the base."""
    base = compose.to_rgba(base)
    h, w = base.shape[:2]
    own = owners(run, base[:, :, 3])
    opaque = base[:, :, 3] == 255
    hair = own == PART_INDEX["front-hair"]
    whole = target & opaque
    target = whole & ~hair
    out = np.zeros((h, w, 4), np.uint8)
    if not whole.any():
        return out
    ys, xs = np.nonzero(whole)
    y0, y1 = max(0, ys.min() - UNDERLAY_REACH), min(h, ys.max() + 1 + UNDERLAY_REACH)
    x0, x1 = max(0, xs.min() - UNDERLAY_REACH), min(w, xs.max() + 1 + UNDERLAY_REACH)
    tgt = target[y0:y1, x0:x1]
    rgb = base[y0:y1, x0:x1, :3].astype(np.float64)
    part = out[y0:y1, x0:x1]
    if tgt.any():
        seed = (own[y0:y1, x0:x1] == PART_INDEX["head"]) & opaque[y0:y1, x0:x1] & ~tgt
        if not seed.any():  # no skin around: any opaque pixel that is not hair
            seed = opaque[y0:y1, x0:x1] & ~tgt & ~hair[y0:y1, x0:x1]
        if seed.any():  # skin colour only: not the dark outline pixels the 頭 part also holds
            luma = rgb @ np.array([0.299, 0.587, 0.114])
            light = seed & (luma >= np.median(luma[seed]))  # the lighter half: skin, not outlines or hair shade
            dist = np.sqrt(((rgb - np.median(rgb[light], axis=0)) ** 2).sum(axis=2))
            near = seed & (dist <= UNDERLAY_SKIN_DIST)
            seed = near if near.any() else seed
        color, filled = _spread_colour(rgb, seed, tgt)
        part[filled, :3] = np.rint(color[filled]).astype(np.uint8)
        part[filled, 3] = 255
    # The front hair inside the range (it covers a brow, ...): the range is cut out of the
    # base, so with the 目・眉・口 layers off it would be a hole. It is filled from the front
    # hair around it (outside the range), the same way; also any range pixel the skin did not reach.
    rest = whole[y0:y1, x0:x1] & (part[:, :, 3] == 0)
    if rest.any():
        seed = hair[y0:y1, x0:x1] & opaque[y0:y1, x0:x1] & ~whole[y0:y1, x0:x1]
        color, filled = _spread_colour(rgb, seed, rest)
        part[filled, :3] = np.rint(color[filled]).astype(np.uint8)
        part[filled, 3] = 255
    return out


def _spread_colour(rgb: np.ndarray, seed: np.ndarray, todo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spread the colour of ``seed`` into ``todo`` one pixel ring at a time (at most
    ``UNDERLAY_REACH`` rings), each new pixel taking the mean of its known 4-neighbours.
    Returns ``(colour, filled)``; ``filled`` is the part of ``todo`` that was reached."""
    known = seed.copy()
    color = np.where(known[:, :, None], rgb, 0.0)
    todo = todo.copy()
    if not known.any():
        return color, np.zeros(todo.shape, dtype=bool)
    for _ in range(UNDERLAY_REACH):
        if not (todo & ~known).any():
            break
        total = np.zeros_like(color)
        count = np.zeros(known.shape, dtype=np.float64)
        k = known.astype(np.float64)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ys_to = slice(max(dy, 0), known.shape[0] + min(dy, 0))
            ys_from = slice(max(-dy, 0), known.shape[0] + min(-dy, 0))
            xs_to = slice(max(dx, 0), known.shape[1] + min(dx, 0))
            xs_from = slice(max(-dx, 0), known.shape[1] + min(-dx, 0))
            total[ys_to, xs_to] += color[ys_from, xs_from] * k[ys_from, xs_from, None]
            count[ys_to, xs_to] += k[ys_from, xs_from]
        new = todo & ~known & (count > 0)
        if not new.any():
            break
        color[new] = total[new] / count[new][:, None]
        known |= new
    return color, todo & known


# -- 色分け表示 (R3.4) ------------------------------------------------------------------
PART_COLORS: dict[str, tuple[int, int, int]] = {
    "front-hair": (230, 25, 75), "eyes": (60, 180, 75), "eyebrows": (255, 225, 25), "mouth": (245, 130, 48),
    "head": (255, 190, 210), "topwear": (0, 130, 200), "right-arm": (145, 30, 180), "left-arm": (70, 240, 240),
    "bottomwear": (240, 50, 230), "legs": (128, 128, 0), "back-hair": (0, 0, 128),
    "clothes": (0, 128, 128), "ornament": (170, 110, 40),
}


def owner_map(run: MingRun, base_alpha: np.ndarray) -> np.ndarray:
    """Fix-part index (into ``FIX_PARTS``) of every pixel: arms split, -1 transparent."""
    own = owners(run, base_alpha)
    out = np.full(own.shape, -1, dtype=np.int32)
    sides = arm_sides(run)
    for i, pid in enumerate(FIX_PARTS):
        k = _fix_kept_index(pid)
        hit = own == k
        if pid in ARM_SLOTS:
            hit &= sides[ARM_SLOTS[pid]]
        out[hit] = i
    return out


def owner_overlay(run: MingRun, base: np.ndarray, share: float = 0.5) -> Image.Image:
    """The base picture on white with each part's colour laid over it at ``share``."""
    base = compose.to_rgba(base)
    a = base[:, :, 3:4].astype(np.float64) / 255.0
    flat = base[:, :, :3].astype(np.float64) * a + 255.0 * (1.0 - a)
    own = owner_map(run, base[:, :, 3])
    color = flat.copy()
    for i, pid in enumerate(FIX_PARTS):
        color[own == i] = PART_COLORS[pid]
    shown = own != -1
    out = np.where(shown[:, :, None], flat * (1.0 - share) + color * share, flat)
    return Image.fromarray(np.rint(out).astype(np.uint8), "RGB")


def overlay_legend(preset_id: str | None = None) -> str:
    """HTML legend of ``owner_overlay``'s colours (the parts of this preset; all without one)."""
    shown = fix_parts(preset_id) if preset_id else FIX_PARTS
    items = [f'<span style="display:inline-block;margin:2px 8px 2px 0">'
             f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;'
             f'background:rgb{PART_COLORS[pid]};vertical-align:middle"></span> {fix_label(pid)}</span>'
             for pid in shown]
    return "".join(items)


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
    """The run's layers (Ming order) on a checkerboard, 6 per row, with Japanese names."""
    h, w = run.shape
    cell_h = round(cell_w * h / w)
    cols, pad, label_h, title_h = 6, 10, 26, 40
    parts = preset_of(run.preset).parts
    rows = (len(parts) + cols - 1) // cols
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
    for i, p in enumerate(parts):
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
