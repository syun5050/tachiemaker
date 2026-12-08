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


def sleeve_gone(run: mp.MingRun, cands: Mapping[str, mp.MingRun], side_name: str) -> np.ndarray:
    """腕と一緒に動いた服 (bool): on this arm's side, where the base's Ming clothes are
    ``GONE_ALPHA`` or more and EVERY pose candidate's Ming clothes are under it. Pieces smaller
    than ``SLEEVE_ISLAND_PX`` (scaled) are left out. No candidate: nothing."""
    if not cands:
        return np.zeros(run.shape, bool)
    gone = (_clothes_alpha(run) >= GONE_ALPHA) & mp.arm_sides(run)[side_name]
    for c in cands.values():
        gone &= _clothes_alpha(c) < GONE_ALPHA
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


def arm_range(folder: str | Path, project: Any, run: mp.MingRun, base: np.ndarray, slot_id: str,
              others: np.ndarray) -> ArmPlan:
    """The cut range of one arm on the "ming" way and its 「基準絵のまま」 layer. ``others``: the
    ranges of every other slot (bool), never cut here."""
    side_name = mp.ARM_SLOTS[slot_id]
    seen = base[:, :, 3] > 0
    a0 = _side_alpha(run, side_name)
    own = mp.owners(run, base[:, :, 3])
    sleeve = sleeve_gone(run, _cands(folder, project, slot_id), side_name)
    side = mp.arm_sides(run)[side_name]
    may = np.isin(own, [mp.PART_INDEX[p] for p in CUT_OWNERS if p in run.order])
    arm_own = (own == mp.PART_INDEX["arms"]) & side
    rng = seen & may & ((a0 > 0) | sleeve | arm_own) & ~others
    # 基準絵のまま: the base's Ming arm (inside: the base colour), plus the base where the range
    # has no Ming arm (the sleeve that moves with it, arm pixels Ming shows faintly)
    a = np.where(rng, a0, 0).astype(np.uint8)
    default = _coloured(a, base, run.layers["arms"], limit=base[:, :, 3])
    rest = rng & (a0 == 0)
    default[rest] = base[rest]
    return ArmPlan(slot_id, rng, {"default": default}, sleeve)


def pose_layers(folder: str | Path, project: Any, plan: ArmPlan, keep_out: np.ndarray) -> None:
    """The pose layers of ``plan``'s arm (into ``plan.layers``): each candidate's Ming arm on this
    arm's side, inside the candidate's colour, the rim Ming's, and only inside the redraw mask
    (``mask.png``: outside it the candidate is the base, so no new arm can be there; it also keeps a
    lock of hair Ming put in the arm layer away from the other arm). ``keep_out``: pixels a pose
    layer must never cover (the 目・眉・口 ranges and the other arm's range, as ``parts.above_arm``)."""
    side_name = mp.ARM_SLOTS[plan.slot_id]
    for vid, c in _cands(folder, project, plan.slot_id).items():
        full = compose.to_rgba(Image.open(variant_dir(folder, plan.slot_id, vid) / "full.png"))
        ac = _side_alpha(c, side_name)
        ac[keep_out] = 0
        ac[compose.to_mask(Image.open(variant_dir(folder, plan.slot_id, vid) / "mask.png")) == 0] = 0
        plan.layers[vid] = _coloured(ac, full, c.layers["arms"])


def plans(folder: str | Path, project: Any, run: mp.MingRun | None, base: np.ndarray,
          ranges: Mapping[str, np.ndarray]) -> dict[str, ArmPlan]:
    """``ArmPlan`` of every arm slot on the "ming" way (``uses_ming``). ``ranges``: ``parts.slot_ranges``."""
    out: dict[str, ArmPlan] = {}
    if run is None:
        return out
    ids = [sid for sid in mp.ARM_SLOTS if sid in ranges and uses_ming(folder, project, run, sid)]
    shape = base.shape[:2]
    for sid in ids:  # the two arm sides never meet, so the ranges do not depend on each other
        others = np.zeros(shape, bool)
        for t, r in ranges.items():
            if t != sid and t not in ids:
                others |= r
        out[sid] = arm_range(folder, project, run, base, sid, others)
    final = {t: (out[t].range if t in out else r) for t, r in ranges.items()}
    for sid in ids:
        keep = np.zeros(shape, bool)
        for t, r in final.items():
            if t != sid and (t in mp.FACE_SLOTS or t in mp.ARM_SLOTS or t == "face"):
                keep |= r
        pose_layers(folder, project, out[sid], keep)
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
