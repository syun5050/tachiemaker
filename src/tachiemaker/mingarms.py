"""腕のポーズを Ming の腕レイヤーで作る（プロジェクトの ``ming.arm_source`` = "ming"、既定）.

今までのやり方（"diff", ``parts.new_arm`` など）は、元の絵と描き直した絵の差から新しい腕を推定する。
このやり方では推定をしない。「どこが腕か・どの色か」は Ming が決め、ツールは Ming のレイヤーを
重ねるだけ:

- 腕のポーズの候補を Ming にかける: 白を消す前の絵（MOSS の候補をそのまま基準絵に重ねた絵、
  ``ming_input``）を、元の絵の分け方と同じ設定・指示文・seed で分ける。結果は候補のフォルダの中に
  ファイルで置く（``ming_run.json`` と ``ming_<パーツ>.png``、サブフォルダは作らない）。
- ポーズのレイヤー = 候補の Ming の腕レイヤーの、その腕の側（``mingparts.arm_sides``）。
  形は Ming の腕の濃さ。内側（Ming の腕も候補の絵も ``INNER_ALPHA`` 以上）は描き直した絵の色で
  不透明、ふちは Ming の腕の色（白い背景が混ざらない）。
- 「基準絵のまま」 = 元の絵の Ming の腕レイヤーの、その腕の側。内側は元の絵の色。
- 抜く範囲（``ArmPlan.range``）: その腕の側の、Ming の腕のある所・持ち主が腕の所・腕と一緒に
  動いた服（``sleeve_gone``）。ただし腕より上の PSD レイヤーにある持ち主（顔・髪・飾り）と、
  ほかのスロットの範囲は抜かない。
- 抜いた所の体: 元の絵の Ming の、腕より下の服・脚のレイヤーで埋める（``fill``。腕の下に
  描き足された画素）。腕を両方オフにしても穴が出ず、ポーズを変えても元の腕の跡が出ない。

候補のどれかに Ming の結果が無い（または古い）腕は、今までどおり "diff" の経路を通る。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from . import compose, mingparts as mp

RUN_FILE = "ming_run.json"
ARM_SOURCES: tuple[str, ...] = ("ming", "diff")
INNER_ALPHA = 250  # 「内側」: Ming の腕と候補の絵の濃さ（0〜255）がどちらもこれ以上。ここは絵の色で不透明にする
GONE_ALPHA = 128  # 腕と一緒に動いた服: 元の絵の Ming の服がこの濃さ以上（0.5）で、どのポーズの候補でもこれ未満
SLEEVE_ISLAND_PX = 150  # 腕と一緒に動いた服のかたまりがこの面積（幅 1024 の絵で。幅の 2 乗に比例）より小さいと無視する
# 腕と一緒に動いた服のうち、この半径（幅 1024 の絵で。幅に比例）のオープニングで消える細い線は無視する。
# Ming は同じ設定でも、絵が少し変わると服のふちが 1〜数画素ずれるので（ゆかりで脚のふちに長い線が出た）
SLEEVE_THIN_PX = 4
# 腕と一緒に動いた服は、腕から下がっているもの: 元の絵の Ming の腕（濃さ 0.5 以上）からこの距離（幅 1024 の絵で。
# 幅に比例。腕の範囲を広げる幅 mingparts.ARM_GROW_PX と同じ）以内に触れていないかたまりは、服のふちのずれとして無視する
SLEEVE_NEAR_PX = mp.ARM_GROW_PX
# 腕の下を埋めるパーツ（PSD で腕のフォルダより下にあるもの。後ろ髪は「シンプル」で腕より上の「髪」に入るので使わない）
FILL_PARTS: tuple[str, ...] = tuple(p for p in mp.BELOW_ARMS if p not in mp.HAIR_PARTS)
# 抜く範囲に入れてよい持ち主（腕と、腕の下を埋めるパーツ）。顔・髪・飾りの画素はそのレイヤーに残す
CUT_OWNERS: tuple[str, ...] = ("arms", *FILL_PARTS)
# 依頼 12 R1: 腕に取るのは持ち主が腕の画素と、そこからこの距離（幅 1024 の絵で。幅に比例）以内の、Ming の腕が
# うっすら（ALPHA_MIN 以上）付いた画素（ふちの半透明）だけ。持ち主が服で腕がうっすらの画素は、腕から離れていれば取らない
ARM_RIM_PX = 3
# 依頼 12 R2: 腕のレイヤーの塊（8 連結）のうち、いちばん大きい塊（腕の本体）からこの距離（幅 1024 の絵で。幅に比例）
# 以内に無く（腕より上のパーツ、髪などを通ってつながるのは「つながっている」）、本体のこの割合より小さい塊は腕に入れない
ARM_LINK_PX = 2
ARM_PIECE_SHARE = 0.2
# 腕ではない画素（R5・R6）の間に残った、この距離（幅 1024 の絵で。幅に比例）の 2 倍より細い隙間（飾りの線・点）も腕ではない
NOT_ARM_CLOSE_PX = 3
# 依頼 13 K1: 腕と一緒に動いた服（sleeve_gone）の塊を元の場所から抜いてよいのは、その腕の候補ぜんぶで、「動いた先の服」
# （候補の絵で服が見えるのに、体にもポーズのレイヤーにも無い所。ポーズのレイヤーに入れる）が、その塊の面積のこの割合以上
# あるときだけ。足りない候補が 1 つでもあれば、その塊は体に残す（消えるより、元の場所に残る方がまし）
MOVED_SHARE = 0.5
# 依頼 13 K3: ポーズ 1 つ（もう一方の腕は基準絵のまま）で、描き直した絵（full.png）では見える（濃さ 0.5 以上）のに PSD で
# 透明になる画素がこの数（幅 1024 の絵で。幅の 2 乗に比例）を超えたら警告する（書き出しは止めない）
LOST_WARN_PX = 500
TIME_NOTE = "約 8 分半"  # BF16 版 1 回の時間の目安（手順 0b で 504.8 秒）
NOT_YET_NOTE = f"この腕はまだ Ming で分けていません（{TIME_NOTE}）"
GPU_NOTE = f"GPU（VRAM 約 23 GB）を使います。候補 1 つにつき {TIME_NOTE}かかります"


def _amin() -> int:
    return int(round(mp.ALPHA_MIN * 255.0))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def variant_dir(folder: str | Path, slot_id: str, variant_id: str) -> Path:
    return Path(folder) / "slots" / slot_id / variant_id


def layer_file(part_id: str) -> str:
    return f"ming_{part_id}.png"


# -- what goes to Ming ------------------------------------------------------------
def ming_input(base: np.ndarray, vdir: Path) -> np.ndarray:
    """白を消す前の絵: the MOSS candidate (``candidate.png``) as it is, opaque inside the redraw
    mask, pasted on the base with the variant's feather (as ``parts.adopt`` does, but before the
    white backdrop is cleared). Ming gets its RGB."""
    cand = compose.to_rgba(Image.open(vdir / "candidate.png")).copy()
    cand[:, :, 3] = 255
    mask = compose.to_mask(Image.open(vdir / "mask.png"))
    meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
    return compose.build_variant(base, cand, mask, float(meta.get("feather_px", 0) or 0))


def save_variant_run(folder: str | Path, slot_id: str, variant_id: str, layers: list[Image.Image],
                     meta: Mapping[str, Any], sent: np.ndarray) -> dict[str, Any]:
    """Store a candidate's Ming split in its own folder (no sub-folder): one canvas-size PNG per
    part and ``ming_run.json`` with the SHA-256 of the base picture and of ``full.png`` (a change
    of either means the split must be made again, ``variant_state``)."""
    folder = Path(folder)
    vdir = variant_dir(folder, slot_id, variant_id)
    preset = mp.preset_of(meta.get("preset"))
    h, w = sent.shape[:2]
    canvas = mp.canvas_layers_of(layers, (w, h), preset.id)
    for pid, arr in canvas.items():
        mp._atomic_bytes(vdir / layer_file(pid), mp._png(compose.to_image(arr)))
    record = {
        **dict(meta), "preset": preset.id, "slot": slot_id, "variant": variant_id,
        "base_rgba_sha256": mp._sha256_file(mp.base_rgba_path(folder)),
        "full_sha256": sha256_file(vdir / "full.png"),
        "input_sha256": hashlib.sha256(np.ascontiguousarray(sent[:, :, :3])).hexdigest(),
        "canvas": [w, h], "layers": [layer_file(p) for p in preset.order],
    }
    mp._atomic_bytes(vdir / RUN_FILE, json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"))
    return record


# -- reading a candidate's split ------------------------------------------------------
def variant_state(folder: str | Path, slot_id: str, variant_id: str) -> str:
    """"ok", "none" (no split yet) or "stale" (the base picture or ``full.png`` changed since)."""
    folder = Path(folder)
    vdir = variant_dir(folder, slot_id, variant_id)
    p = vdir / RUN_FILE
    if not p.is_file():
        return "none"
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return "stale"
    if not (vdir / "full.png").is_file():
        return "stale"
    if meta.get("base_rgba_sha256") != mp._sha256_file(mp.base_rgba_path(folder)):
        return "stale"
    if meta.get("full_sha256") != sha256_file(vdir / "full.png"):
        return "stale"
    if not all((vdir / layer_file(p)).is_file() for p in mp.preset_of(meta.get("preset")).order):
        return "stale"
    return "ok"


_CACHE: dict[tuple[Any, ...], mp.MingRun] = {}


def load_variant_run(folder: str | Path, slot_id: str, variant_id: str) -> mp.MingRun | None:
    """The candidate's split as a ``MingRun`` (no 手直し: they were drawn on the base), or None."""
    if variant_state(folder, slot_id, variant_id) != "ok":
        return None
    vdir = variant_dir(folder, slot_id, variant_id)
    st = (vdir / RUN_FILE).stat()
    key = (str(vdir.resolve()), st.st_mtime_ns, st.st_size)
    if key in _CACHE:
        return _CACHE[key]
    meta = json.loads((vdir / RUN_FILE).read_text(encoding="utf-8"))
    preset = mp.preset_of(meta.get("preset"))
    layers = {p: compose.to_rgba(Image.open(vdir / layer_file(p))) for p in preset.order}
    run = mp.MingRun(f"{slot_id}/{variant_id}", vdir, meta, layers, preset=preset.id)
    if len(_CACHE) >= 8:  # shortcut: a few candidates of one open project; enough for two arms
        _CACHE.clear()
    _CACHE[key] = run
    return run


def made_variants(project: Any, slot_id: str) -> list[str]:
    return [v.id for v in project.slot(slot_id).variants if v.id != "default"]


def missing(folder: str | Path, project: Any, slot_id: str) -> list[str]:
    """Made variants of an arm slot without a current Ming split."""
    return [vid for vid in made_variants(project, slot_id) if variant_state(folder, slot_id, vid) != "ok"]


def uses_ming(folder: str | Path, project: Any, run: mp.MingRun | None, slot_id: str) -> bool:
    """True when this arm's layers come from Ming (this module), False for the "diff" way:
    ``arm_source`` "ming", a current split of the base, an arm slot with at least one made
    variant, and a current Ming split of every made variant."""
    if run is None or slot_id not in mp.ARM_SLOTS or getattr(project.ming, "arm_source", "ming") != "ming":
        return False
    if "arms" not in run.order:
        return False
    try:
        made = made_variants(project, slot_id)
    except KeyError:
        return False
    return bool(made) and not missing(folder, project, slot_id)


# -- the rule ---------------------------------------------------------------------------
@dataclass
class ArmPlan:
    slot_id: str
    range: np.ndarray  # bool: what is cut out of the base for this arm
    layers: dict[str, np.ndarray] = field(default_factory=dict)  # variant id -> RGBA (with "default")
    sleeve: np.ndarray | None = None  # bool: clothes that moved with the arm (``sleeve_gone``)
    left: np.ndarray | None = None  # bool: arm-owned pixels of this side the arm does not take (stay in the body)
    dropped: dict[str, list[int]] = field(default_factory=dict)  # R2: layer -> [pieces, pixels] left out
    kept: np.ndarray | None = None  # 依頼 13 K1: bool, sleeve pieces left in the body (a candidate has no moved-to for them)
    moved: dict[str, np.ndarray] = field(default_factory=dict)  # 依頼 13 K1: variant -> bool, moved-to clothes put in its layer
    lost: dict[str, int] = field(default_factory=dict)  # 依頼 13 K3: variant -> pixels of full.png the PSD does not show


def _side_alpha(run: mp.MingRun, side_name: str) -> np.ndarray:
    """The arm layer's alpha (uint8) on this arm's side; under ``ALPHA_MIN`` = 0."""
    a = run.layers["arms"][:, :, 3].copy()
    a[a < _amin()] = 0
    a[~mp.arm_sides(run)[side_name]] = 0
    return a


def _clothes_alpha(run: mp.MingRun) -> np.ndarray:
    out = np.zeros(run.shape, np.uint8)
    for pid in FILL_PARTS:
        if pid in run.order:
            out = np.maximum(out, run.layers[pid][:, :, 3])
    return out


def _grow_square(mask: np.ndarray, px: int) -> np.ndarray:
    """Grow a bool mask by ``px`` pixels in square steps (8 neighbours)."""
    out = mask.copy()
    for _ in range(max(0, px)):
        p = np.pad(out, 1, constant_values=False)
        g = out.copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                g |= p[dy:dy + out.shape[0], dx:dx + out.shape[1]]
        out = g
    return out


def sleeve_gone(run: mp.MingRun, cands: Mapping[str, mp.MingRun], side_name: str,
                folder: str | Path | None = None, slot_id: str | None = None,
                base: np.ndarray | None = None) -> np.ndarray:
    """腕と一緒に動いた服 (bool): on this arm's side, where the base's Ming clothes are
    ``GONE_ALPHA`` or more and the pose candidates say they are gone (clothes under it). Pieces
    smaller than ``SLEEVE_ISLAND_PX`` (scaled) are left out. No candidate: nothing.

    依頼 12 R3: with ``folder``/``slot_id``/``base`` a candidate does not count (「分からない」) where
    its new arm covers the pixel (arm ``GONE_ALPHA`` or more), outside its redraw mask, where
    another layer of its split (not the arm, not the background) is ``GONE_ALPHA`` or more, or
    where its picture has the base's colour (``parts.EDGE_STEP``). A pixel no candidate can tell
    about is not gone; one is gone when every candidate that can tell says so."""
    if not cands:
        return np.zeros(run.shape, bool)
    gone = (_clothes_alpha(run) >= GONE_ALPHA) & mp.arm_sides(run)[side_name]
    told = np.zeros(run.shape, bool)
    for vid, c in cands.items():
        says_gone = _clothes_alpha(c) < GONE_ALPHA
        if folder is None or base is None:
            gone &= says_gone
            told[:] = True
            continue
        unknown = _unknown(c, variant_dir(folder, slot_id, vid), base)
        gone &= says_gone | unknown
        told |= ~unknown
    gone &= told
    r = max(1, mp.scaled_px(SLEEVE_THIN_PX, run.shape[1]))
    # opening: thin lines (Ming's outline moved a little) have no core and go, also where they hang
    # from a real piece; the square growth gives a piece its corners back
    gone = _grow_square(mp._erode(gone, r), r) & gone
    if gone.any():  # what moves with the arm hangs from it: a piece away from the base's arm stays
        near = mp._dilate(_side_alpha(run, side_name) >= GONE_ALPHA, mp.scaled_px(SLEEVE_NEAR_PX, run.shape[1]))
        lab, n = mp._components(gone)
        hit = np.zeros(n, bool)
        hit[np.unique(lab[gone & near])] = True
        gone[gone] = hit[lab[gone]]
    if gone.any():
        lab, n = mp._components(gone)
        sizes = np.bincount(lab[gone], minlength=n)
        small = sizes < mp.scaled_area(SLEEVE_ISLAND_PX, run.shape[1])
        gone[gone] = ~small[lab[gone]]
    return gone


def _unknown(c: mp.MingRun, vdir: Path, base: np.ndarray) -> np.ndarray:
    """R3: where candidate ``c`` cannot tell whether the base's clothes are gone (bool)."""
    from .parts import EDGE_STEP  # parts imports this module

    full = compose.to_rgba(Image.open(vdir / "full.png"))
    mask = compose.to_mask(Image.open(vdir / "mask.png"))
    out = c.layers["arms"][:, :, 3] >= GONE_ALPHA  # hidden by the new arm, not gone
    out |= mask == 0  # not redrawn: the picture is the base there
    for pid in c.order:  # still there, as another part
        if pid not in ("arms", "background", *FILL_PARTS):
            out |= c.layers[pid][:, :, 3] >= GONE_ALPHA
    out |= np.abs(full.astype(np.int16) - base.astype(np.int16)).max(axis=2) < EDGE_STEP  # the same colour
    return out


def other_splits_not_arm(folder: str | Path, project: Any, base: np.ndarray) -> np.ndarray:
    """R6 (bool): pixels some pose candidate's Ming split (of either arm) sees unchanged (its
    picture within ``parts.EDGE_STEP`` of the base, RGBA) and gives to a part other than the arm
    (its owner, ``mp.owners``: e.g. an ornament Ming puts in front of the arm there): Ming itself is
    not sure they are the arm, so the arm does not take them, as it never takes the base's own
    ornament owners (R4). Pieces smaller than ``mp.COLOUR_PIECE_PX`` (scaled) left out."""
    from .parts import EDGE_STEP  # parts imports this module

    out = np.zeros(base.shape[:2], bool)
    arms = mp.PART_INDEX["arms"]
    for sid in mp.ARM_SLOTS:
        try:
            cands = _cands(folder, project, sid)
        except KeyError:
            continue
        for vid, c in cands.items():
            full = compose.to_rgba(Image.open(variant_dir(folder, sid, vid) / "full.png"))
            same = np.abs(full.astype(np.int16) - base.astype(np.int16)).max(axis=2) < EDGE_STEP
            own = mp.owners(c, full[:, :, 3])
            out |= same & (full[:, :, 3] > 0) & (own >= 0) & (own != arms)
    # 元の絵の Ming に、そこで腕の下の服・脚（FILL_PARTS）か飾りが GONE_ALPHA 以上ある画素だけ: 下に何も無い所
    # （肩の肌など）は腕のほかに何も無いので腕のまま（ゆかりの左肩を、右腕の候補の Ming が「服」と言った）
    under = np.zeros(base.shape[:2], bool)
    run = mp.load_current(folder, project.ming.swap_eyes_brows)
    if run is not None:
        for pid in (*FILL_PARTS, "ornament"):
            if pid in run.order:
                under |= run.layers[pid][:, :, 3] >= GONE_ALPHA
    out &= under
    if out.any():
        lab, n = mp._regions(np.zeros(out.shape, np.int32), out, eight=True)
        small = np.bincount(lab[out], minlength=n) < mp.scaled_area(mp.COLOUR_PIECE_PX, base.shape[1])
        out[out] = ~small[lab[out]]
    return out


def not_arm(folder: str | Path, project: Any, run: mp.MingRun, base: np.ndarray) -> np.ndarray:
    """Base pixels Ming gives to the arm that are not the arm (bool): R5 (``mp.colour_not_arm``)
    and R6 (``other_splits_not_arm``), closed by ``NOT_ARM_CLOSE_PX`` (the outlines and specks
    left between them belong to the same thing). They stay in the body (``sets.ming_stack``)."""
    out = mp.colour_not_arm(run, base) | other_splits_not_arm(folder, project, base)
    r = mp.scaled_px(NOT_ARM_CLOSE_PX, base.shape[1])
    if r > 0 and out.any():
        out |= mp._erode(mp._dilate(out, r), r) & (base[:, :, 3] > 0)
    # only where Ming shows its arm GONE_ALPHA or more: the arm's own soft rim shows what is under it
    # (another split gives it to the clothes), and R1 keeps it next to what stays the arm
    return out & (run.layers["arms"][:, :, 3] >= GONE_ALPHA)


def drop_pieces(mask: np.ndarray, bridge: np.ndarray) -> tuple[np.ndarray, int, int]:
    """R2: ``mask`` without its 8-neighbour pieces that are away from the biggest one (the arm's
    本体: not within ``ARM_LINK_PX``, scaled, also counting a path through ``bridge``, the pixels
    of the parts above the arm, e.g. a lock of hair over it) and smaller than ``ARM_PIECE_SHARE``
    of it. ``(kept, pieces dropped, pixels dropped)``."""
    if not mask.any():
        return mask, 0, 0
    lab, n = mp._regions(np.zeros(mask.shape, np.int32), mask, eight=True)
    if n < 2:
        return mask, 0, 0
    sizes = np.bincount(lab[mask], minlength=n)
    main = int(np.argmax(sizes))
    link = max(1, mp.scaled_px(ARM_LINK_PX, mask.shape[1]))
    joined = _grow_square(mask, link) | bridge
    jl, _ = mp._regions(np.zeros(mask.shape, np.int32), joined, eight=True)
    group = np.unique(jl[lab == main])
    attached = np.zeros(n, bool)
    attached[np.unique(lab[mask & np.isin(jl, group)])] = True
    drop = ~attached & (sizes < ARM_PIECE_SHARE * sizes[main])
    if not drop.any():
        return mask, 0, 0
    out = mask.copy()
    out[mask] = ~drop[lab[mask]]
    return out, int(drop.sum()), int(sizes[drop].sum())


def _coloured(a: np.ndarray, picture: np.ndarray, ming: np.ndarray, limit: np.ndarray | None = None) -> np.ndarray:
    """A layer with shape ``a`` (uint8): inside (``a`` and the picture's alpha both ``INNER_ALPHA``
    or more) the picture's colour, opaque; the rest the Ming layer's colour at alpha ``a`` (at most
    ``limit``)."""
    out = np.zeros(a.shape + (4,), np.uint8)
    on = a > 0
    inner = on & (a >= INNER_ALPHA) & (picture[:, :, 3] >= INNER_ALPHA)
    rim = on & ~inner
    out[inner, :3] = picture[inner, :3]
    out[inner, 3] = 255
    out[rim, :3] = ming[rim, :3]
    out[rim, 3] = a[rim] if limit is None else np.minimum(a[rim], limit[rim])
    return out


def _cands(folder: str | Path, project: Any, slot_id: str) -> dict[str, mp.MingRun]:
    out = {vid: load_variant_run(folder, slot_id, vid) for vid in made_variants(project, slot_id)}
    return {k: v for k, v in out.items() if v is not None}


# R2 の「つながっている」に使うパーツ: PSD で腕より上にある顔・髪（髪の房が腕を横切って腕を 2 つに分けても本体のまま）
BRIDGE_PARTS: tuple[str, ...] = (*mp.ABOVE_ARMS, *mp.HAIR_PARTS)


def _over_arm(own: np.ndarray) -> np.ndarray:
    return np.isin(own, [mp.PART_INDEX[p] for p in BRIDGE_PARTS if p in mp.PART_INDEX])


def _rim(core: np.ndarray, alpha: np.ndarray, width: int) -> np.ndarray:
    """R1: pixels with Ming's arm (``alpha`` > 0) within ``ARM_RIM_PX`` (scaled) of ``core``."""
    return (alpha > 0) & ~core & _grow_square(core, max(1, mp.scaled_px(ARM_RIM_PX, width)))


def arm_range(folder: str | Path, project: Any, run: mp.MingRun, base: np.ndarray, slot_id: str,
              others: np.ndarray, wrong: np.ndarray | None = None) -> ArmPlan:
    """The cut range of one arm on the "ming" way and its 「基準絵のまま」 layer. ``others``: the
    ranges of every other slot (bool), never cut here. ``wrong``: ``not_arm`` (made here when not
    given).

    依頼 12: the range is the arm-owned pixels without ``not_arm`` (R5, R6), Ming's faint arm right
    next to them (R1, ``ARM_RIM_PX``) and the clothes that moved with the arm (R3), without the
    pieces away from the arm's 本体 (R2). Ornament, face and hair owners are never taken (R4)."""
    side_name = mp.ARM_SLOTS[slot_id]
    w = base.shape[1]
    seen = base[:, :, 3] > 0
    a0 = _side_alpha(run, side_name)
    own = mp.owners(run, base[:, :, 3])
    sleeve = sleeve_gone(run, _cands(folder, project, slot_id), side_name, folder, slot_id, base)
    side = mp.arm_sides(run)[side_name]
    may = np.isin(own, [mp.PART_INDEX[p] for p in CUT_OWNERS if p in run.order])
    arm_own = (own == mp.PART_INDEX["arms"]) & side
    if wrong is None:
        wrong = not_arm(folder, project, run, base)
    # 腕の芯: 持ち主が腕か、Ming の腕が濃い（GONE_ALPHA 以上）画素。Ming の並びで腕より上のパーツ（int8 の上着など）が
    # 同じ所にあると持ち主はそちらになるので、濃さも見る。持ち主が顔・髪・飾りの画素は may で外れる（R4）
    core = (arm_own | ((a0 >= GONE_ALPHA) & side)) & may & ~wrong
    rng0 = seen & may & (core | _rim(core, a0, w) | sleeve) & ~others & ~(wrong & ~sleeve)
    rng, n_drop, px_drop = drop_pieces(rng0, seen & _over_arm(own))
    left = arm_own & (wrong | (rng0 & ~rng)) & ~rng  # R2/R5/R6: arm-owned pixels that stay in the body
    sleeve = sleeve & rng
    # 基準絵のまま: the base's Ming arm (inside: the base colour), plus the base where the range
    # has no Ming arm (the sleeve that moves with it, arm pixels Ming shows faintly)
    a = np.where(rng, a0, 0).astype(np.uint8)
    default = _coloured(a, base, run.layers["arms"], limit=base[:, :, 3])
    rest = rng & (a0 == 0)
    default[rest] = base[rest]
    return ArmPlan(slot_id, rng, {"default": default}, sleeve, left, {"default": [n_drop, px_drop]})


def pose_layers(folder: str | Path, project: Any, plan: ArmPlan, keep_out: np.ndarray) -> None:
    """The pose layers of ``plan``'s arm (into ``plan.layers``): each candidate's Ming arm on this
    arm's side, inside the candidate's colour, the rim Ming's, and only inside the redraw mask
    (``mask.png``: outside it the candidate is the base, so no new arm can be there; it also keeps a
    lock of hair Ming put in the arm layer away from the other arm). ``keep_out``: pixels a pose
    layer must never cover (the 目・眉・口 ranges and the other arm's range, as ``parts.above_arm``).

    依頼 12: the arm is where the candidate's split owns the arm or shows it ``GONE_ALPHA`` or more
    (a hand in front of the hair ornament: Ming puts the ornament above the arm), without
    ``mp.colour_not_arm`` of the candidate; its faint arm only next to that (R1); pieces away from
    the arm dropped (R2)."""
    side_name = mp.ARM_SLOTS[plan.slot_id]
    arms = mp.PART_INDEX["arms"]
    for vid, c in _cands(folder, project, plan.slot_id).items():
        vdir = variant_dir(folder, plan.slot_id, vid)
        full = compose.to_rgba(Image.open(vdir / "full.png"))
        w = full.shape[1]
        ac = _side_alpha(c, side_name)
        ac[keep_out] = 0
        ac[compose.to_mask(Image.open(vdir / "mask.png")) == 0] = 0
        own = mp.owners(c, full[:, :, 3])
        core = (ac > 0) & ((own == arms) | (ac >= GONE_ALPHA)) & ~mp.colour_not_arm(c, full)
        on = core | _rim(core, ac, w)
        on, n_drop, px_drop = drop_pieces(on, (full[:, :, 3] > 0) & _over_arm(own))
        ac[~on] = 0
        plan.layers[vid] = _coloured(ac, full, c.layers["arms"])
        plan.dropped[vid] = [n_drop, px_drop]


def body_seen(run: mp.MingRun, base: np.ndarray, plans: Mapping[str, ArmPlan]) -> np.ndarray:
    """Where the PSD's body shows something (bool): the base outside the arms' cut ranges, and the
    body filled under them (``fill``)."""
    cut = np.zeros(base.shape[:2], bool)
    for p in plans.values():
        cut |= p.range
    seen = (base[:, :, 3] > 0) & ~cut
    for img in fill(run, base, fill_where(plans, base.shape[:2])).values():
        seen |= img[:, :, 3] > 0
    return seen


def moved_to(folder: str | Path, plan: ArmPlan, vid: str, c: mp.MingRun, side: np.ndarray,
             keep_out: np.ndarray, body: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """依頼 13 K1: 「動いた先の服」 of candidate ``vid`` (bool): inside its redraw mask, on this arm's
    side, where its Ming clothes (``FILL_PARTS``) are ``GONE_ALPHA`` or more and own the pixel, and its
    picture (``full.png``) is ``parts.EDGE_STEP`` or more away from the base; thin lines and small
    islands go as in ``sleeve_gone``, and only pieces touching the pose arm (``SLEEVE_NEAR_PX``) count.
    R5・R2 do not apply (they are about clothes inside the arm's own range).

    ``(moved, layer pixels)``: the layer takes the moved clothes with their soft rim (``ARM_RIM_PX``),
    and every pixel of this arm's cut range the candidate's picture shows that neither ``body``
    (``body_seen``) nor the pose layer shows (what is cut from the body always shows somewhere)."""
    from .parts import EDGE_STEP  # parts imports this module

    vdir = variant_dir(folder, plan.slot_id, vid)
    full = compose.to_rgba(Image.open(vdir / "full.png"))
    mask = compose.to_mask(Image.open(vdir / "mask.png")) > 0
    w = full.shape[1]
    pose = plan.layers[vid][:, :, 3] > 0
    room = mask & side & ~keep_out & ~pose
    own = mp.owners(c, full[:, :, 3])
    own_cl = np.isin(own, [mp.PART_INDEX[p] for p in FILL_PARTS if p in c.order])
    diff = np.abs(full.astype(np.int16) - base.astype(np.int16)).max(axis=2) >= EDGE_STEP
    m = room & (_clothes_alpha(c) >= GONE_ALPHA) & own_cl & diff
    r = max(1, mp.scaled_px(SLEEVE_THIN_PX, w))
    m = _grow_square(mp._erode(m, r), r) & m
    if m.any():
        near = mp._dilate(pose, mp.scaled_px(SLEEVE_NEAR_PX, w))
        lab, n = mp._components(m)
        hit = np.zeros(n, bool)
        hit[np.unique(lab[m & near])] = True
        m[m] = hit[lab[m]]
    if m.any():
        lab, n = mp._components(m)
        small = np.bincount(lab[m], minlength=n) < mp.scaled_area(SLEEVE_ISLAND_PX, w)
        m[m] = ~small[lab[m]]
    on = m | (room & (full[:, :, 3] > 0) & _grow_square(m, max(1, mp.scaled_px(ARM_RIM_PX, w))))
    on |= plan.range & ~pose & ~body & (full[:, :, 3] > 0) & ~keep_out  # 抜いた所は必ずどこかに出る
    return m, on


def _add_moved(folder: str | Path, plan: ArmPlan, vid: str, on: np.ndarray) -> None:
    """Put the moved-to clothes ``on`` into the pose layer as the candidate's picture shows them
    (``full.png``; its white rim is taken out at export, ``halo.dehalo``, as for the rest of the layer)."""
    from .parts import backdrop_like  # parts imports this module

    if not on.any():
        return
    full = compose.to_rgba(Image.open(variant_dir(folder, plan.slot_id, vid) / "full.png"))
    # the soft rim of the redraw has the white backdrop mixed in: those pixels are left out (依頼 11)
    on = on & ~((full[:, :, 3] < INNER_ALPHA) & backdrop_like(full))
    plan.layers[vid][on] = full[on]


def shown_lost(folder: str | Path, plan: ArmPlan, vid: str, seen: np.ndarray) -> int:
    """依頼 13 K3: pixels the candidate's picture shows (``GONE_ALPHA`` or more) that are in no layer of
    the PSD with this pose (``seen``: the body and the other arms at 「基準絵のまま」)."""
    full = compose.to_rgba(Image.open(variant_dir(folder, plan.slot_id, vid) / "full.png"))
    return int(((full[:, :, 3] >= GONE_ALPHA) & ~seen & ~(plan.layers[vid][:, :, 3] > 0)).sum())


def lost_notes(plans: Mapping[str, ArmPlan], project: Any, width: int) -> list[str]:
    """依頼 13 K3: warnings for ``shown_lost`` over ``LOST_WARN_PX`` (scaled)."""
    out = []
    limit = mp.scaled_area(LOST_WARN_PX, width)
    for sid, p in plans.items():
        for vid, n in p.lost.items():
            if n > limit:
                s = project.slot(sid)
                label = next((v.label for v in s.variants if v.id == vid), vid)
                out.append(f"{s.label}『{label}』で、描き直した絵にある {n:,} 画素が PSD に出ません")
    return out


def _keep_unmoved(plan: ArmPlan, moved: Mapping[str, np.ndarray], own: np.ndarray) -> None:
    """依頼 13 K1: a sleeve piece leaves its place only when every candidate has moved-to clothes of at
    least ``MOVED_SHARE`` of its area; else it stays in the body. ``own``: the base's owners. Its
    pixels Ming gives to another part stay as the base (out of the range and 「基準絵のまま」); those
    Ming gives to the arm still move with the arm (no trace of the old arm: the cuff, the fingers)
    and the body is filled under them (``fill``), as under the rest of the arm."""
    if plan.sleeve is None or not plan.sleeve.any():
        return
    lab, n = mp._components(plan.sleeve)
    sizes = np.bincount(lab[plan.sleeve], minlength=n)
    got = min((int(m.sum()) for m in moved.values()), default=0)
    stay = sizes > 0
    stay &= got < MOVED_SHARE * sizes
    if not stay.any():
        return
    piece = plan.sleeve.copy()
    piece[plan.sleeve] = stay[lab[plan.sleeve]]
    kept = piece & (own != mp.PART_INDEX["arms"])
    plan.kept = kept
    plan.range = plan.range & ~kept
    plan.sleeve = plan.sleeve & ~piece
    plan.layers["default"][kept] = 0  # the body shows the base there


_PLAN_CACHE: dict[tuple[Any, ...], dict[str, ArmPlan]] = {}


def _plan_key(folder: str | Path, project: Any, run: mp.MingRun, base: np.ndarray,
              ranges: Mapping[str, np.ndarray]) -> tuple[Any, ...]:
    files = []
    for sid in mp.ARM_SLOTS:
        try:
            vids = made_variants(project, sid)
        except KeyError:
            continue
        for vid in vids:
            vdir = variant_dir(folder, sid, vid)
            for name in (RUN_FILE, "full.png", "mask.png"):
                p = vdir / name
                files.append((sid, vid, name, p.stat().st_mtime_ns if p.is_file() else None))
    h = hashlib.sha1(np.ascontiguousarray(base))
    for k in sorted(ranges):
        h.update(k.encode())
        h.update(np.packbits(ranges[k]).tobytes())
    for k in sorted(run.fixes):  # 手直し change the owners
        h.update(k.encode())
        h.update(np.packbits(run.fixes[k]).tobytes())
    return (str(Path(folder).resolve()), run.run_id, getattr(project.ming, "arm_source", "ming"),
            getattr(project.ming, "swap_eyes_brows", None), h.hexdigest(), tuple(files))


def plans(folder: str | Path, project: Any, run: mp.MingRun | None, base: np.ndarray,
          ranges: Mapping[str, np.ndarray]) -> dict[str, ArmPlan]:
    """``ArmPlan`` of every arm slot on the "ming" way (``uses_ming``). ``ranges``: ``parts.slot_ranges``.
    Kept for the same inputs (one export asks many times; do not change the plans you get)."""
    if run is None:
        return {}
    key = _plan_key(folder, project, run, base, ranges)
    if key not in _PLAN_CACHE:
        if len(_PLAN_CACHE) >= 2:  # shortcut: one open project at a time; enough for an export
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = _plans(folder, project, run, base, ranges)
    return dict(_PLAN_CACHE[key])


def _plans(folder: str | Path, project: Any, run: mp.MingRun | None, base: np.ndarray,
           ranges: Mapping[str, np.ndarray]) -> dict[str, ArmPlan]:
    """``ArmPlan`` of every arm slot on the "ming" way (``uses_ming``). ``ranges``: ``parts.slot_ranges``."""
    out: dict[str, ArmPlan] = {}
    if run is None:
        return out
    ids = [sid for sid in mp.ARM_SLOTS if sid in ranges and uses_ming(folder, project, run, sid)]
    shape = base.shape[:2]
    wrong = not_arm(folder, project, run, base) if ids else None
    for sid in ids:  # the two arm sides never meet, so the ranges do not depend on each other
        others = np.zeros(shape, bool)
        for t, r in ranges.items():
            if t != sid and t not in ids:
                others |= r
        out[sid] = arm_range(folder, project, run, base, sid, others, wrong)
    final = {t: (out[t].range if t in out else r) for t, r in ranges.items()}
    keeps: dict[str, np.ndarray] = {}
    for sid in ids:
        keep = np.zeros(shape, bool)
        for t, r in final.items():
            if t != sid and (t in mp.FACE_SLOTS or t in mp.ARM_SLOTS or t == "face"):
                keep |= r
        pose_layers(folder, project, out[sid], keep)
        keeps[sid] = keep
    if not ids:
        return out
    # 依頼 13 K1: 腕と一緒に動いた服は、抜く・足すをセットに。まず今の体で「動いた先の服」を数え、足りない塊は体に残す
    sides = mp.arm_sides(run)
    cands = {sid: _cands(folder, project, sid) for sid in ids}
    body = body_seen(run, base, out)
    own = mp.owners(run, base[:, :, 3])
    for sid in ids:
        side = sides[mp.ARM_SLOTS[sid]]
        moved = {vid: moved_to(folder, out[sid], vid, c, side, keeps[sid], body, base)[0]
                 for vid, c in cands[sid].items()}
        _keep_unmoved(out[sid], moved, own)
    # それから、残した塊を入れた体で、動いた先の服をポーズのレイヤーに入れる
    body = body_seen(run, base, out)
    for sid in ids:
        side = sides[mp.ARM_SLOTS[sid]]
        for vid, c in cands[sid].items():
            core, on = moved_to(folder, out[sid], vid, c, side, keeps[sid], body, base)
            _add_moved(folder, out[sid], vid, on)
            out[sid].moved[vid] = core
    # 依頼 13 K3: ポーズ 1 つ（もう一方の腕は基準絵のまま）で、描き直した絵にあるのに PSD に出ない画素
    for sid in ids:
        seen = body.copy()
        for t, p in out.items():
            if t != sid:
                seen |= p.layers["default"][:, :, 3] > 0
        for t, r in final.items():  # the other slots' layers (目・眉・口 …) show the base inside their range
            if t not in out:
                seen |= r & (base[:, :, 3] > 0)
        for vid in cands[sid]:
            out[sid].lost[vid] = shown_lost(folder, out[sid], vid, seen)
    return out


def fill_where(plans: Mapping[str, ArmPlan], shape: tuple[int, int]) -> np.ndarray:
    """Where the body is filled (bool): the arms' cut ranges without the clothes that moved with
    the arm (those go with the arm: with it off they are gone too)."""
    out = np.zeros(shape, bool)
    for p in plans.values():
        out |= p.range if p.sleeve is None else p.range & ~p.sleeve
    return out


def fill(run: mp.MingRun, base: np.ndarray, where: np.ndarray) -> dict[str, np.ndarray]:
    """腕の下を埋める画素, per part (RGBA, only inside ``where``): the base's Ming layers of
    ``FILL_PARTS`` laid bottom to top (PSD order), each pixel given to the part that shows most
    there; alpha at most the base's (the picture's outline does not grow)."""
    out: dict[str, np.ndarray] = {}
    parts = [p for p in FILL_PARTS if p in run.order]
    if not parts or not where.any():
        return out
    stack = np.zeros(base.shape[:2] + (4,), np.uint8)
    for pid in parts:
        stack = compose.over(stack, run.layers[pid])
    alphas = np.stack([run.layers[p][:, :, 3] for p in parts])
    best = alphas.argmax(axis=0)
    on = where & (stack[:, :, 3] > 0)
    stack[:, :, 3] = np.minimum(stack[:, :, 3], base[:, :, 3])
    on &= stack[:, :, 3] > 0
    for k, pid in enumerate(parts):
        m = on & (best == k)
        if m.any():
            out[pid] = np.where(m[:, :, None], stack, np.uint8(0)).astype(np.uint8)
    return out


def fill_layer(pieces: Mapping[str, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """All of ``fill`` in one RGBA (the parts never overlap)."""
    out = np.zeros(shape + (4,), np.uint8)
    for img in pieces.values():
        on = img[:, :, 3] > 0
        out[on] = img[on]
    return out
