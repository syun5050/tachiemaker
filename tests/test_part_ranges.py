"""fix/part-ranges: 目・眉 swap, whole-eye range, skin underlay, arm pose box, warnings (no GPU)."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from tachiemaker import compose, export, mingparts, parts, sets
from tachiemaker.workspace import Workspace

from test_ming_v1 import H, W, SKIN, _rect, as_int8, base_from, make_ws, ming_layers

EYES, BROWS = mingparts.PART_INDEX["eyes"], mingparts.PART_INDEX["eyebrows"]


def _ws_from(tmp_path, layers) -> Workspace:
    ws = as_int8(Workspace.create(tmp_path, "m", W, H))
    Image.fromarray(base_from(layers), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(a, "RGBA") for a in layers], {"seconds": 1.0})
    return ws


def _swapped_layers():
    layers = ming_layers(True)
    layers[EYES], layers[BROWS] = layers[BROWS], layers[EYES]  # Ming put the brows in 目 and the eyes in 眉
    return layers


def _use(ws, slot_id, vid="v1"):
    res = ws.redraw(slot_id, None, "x", seed=1)
    ws.adopt(slot_id, vid, "差分" + vid, res.job_id, 0)


def _hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "ming").rglob("*.png")}


def test_swapped_layers_give_an_eye_range_over_the_real_eyes_and_a_brow_range_above(tmp_path):
    ws = _ws_from(tmp_path, _swapped_layers())
    before = _hashes(tmp_path)
    run = ws.ming()
    assert run.swapped
    _use(ws, "eyes")
    _use(ws, "eyebrows")
    r = parts.slot_ranges(tmp_path, ws.project)
    assert r["eyes"][26:31, 38:44].all() and r["eyes"][26:31, 52:58].all()  # the real eyes
    assert r["eyebrows"][22, 39:43].any() and not r["eyebrows"][26:31, 38:44].any()  # the lines above
    assert not (r["eyes"] & r["eyebrows"]).any()
    assert compose.find_overlaps(r) == [] and ws.run_check().ok
    assert _hashes(tmp_path) == before  # the saved Ming files are not rewritten


def test_swap_setting_auto_on_off(tmp_path):
    ws = _ws_from(tmp_path, _swapped_layers())
    assert ws.ming().swapped  # auto
    ws.project.ming.swap_eyes_brows = "off"
    run = ws.ming()
    assert not run.swapped
    assert mingparts.face_masks(run)["eyes"][26:31, 38:44].max() == 0  # the upper lines are "eyes" then
    ws.project.ming.swap_eyes_brows = "on"
    assert ws.ming().swapped
    (tmp_path / "n").mkdir()
    normal = make_ws(tmp_path / "n", mouth=True)
    assert not normal.ming().swapped  # auto leaves a right order alone
    normal.project.ming.swap_eyes_brows = "on"
    assert normal.ming().swapped
    normal.project.ming.swap_eyes_brows = "off"
    assert not normal.ming().swapped


def test_a_small_eye_layer_gets_the_whole_ellipse(tmp_path):
    layers = ming_layers(True)
    layers[EYES][:] = 0
    _rect(layers[EYES], 26, 31, 38, 40, (20, 20, 20))  # lashes at both ends, nothing between
    _rect(layers[EYES], 26, 31, 46, 48, (20, 20, 20))
    ws = _ws_from(tmp_path, layers)
    m = mingparts.face_masks(ws.ming(), 2)["eyes"]
    assert (m[27:30, 40:46] >= 200).all()  # the gap between the lashes is inside (soft only at the edge)
    assert m[40, 40] == 0


def test_brow_range_never_takes_eye_pixels_even_when_the_brow_layer_holds_an_eye(tmp_path):
    layers = ming_layers(True)
    _rect(layers[BROWS], 26, 31, 38, 44, (200, 140, 20))  # an eye inside the 眉 layer
    ws = _ws_from(tmp_path, layers)
    m = mingparts.face_masks(ws.ming())
    assert (m["eyes"][26:31, 38:44] == 255).all()
    assert not ((m["eyebrows"] > 0) & (m["eyes"] > 0)).any()
    assert not (m["eyebrows"][26:31, 38:44] > 0).any()
    assert (m["eyebrows"] > 0).any()


def _stack_picture(spec, hide: str | None = None) -> np.ndarray:
    """Straight RGBA of the PSD stack with every slot at its default; ``hide``'s group is switched off."""
    by_id = {s.id: s for s in spec.slots}
    images = []
    for it in spec.stack:
        if it.kind == "pixel":
            images.append(it.image)
        elif it.label != hide:
            images.append(next(v.image for v in by_id[it.label].variants if v.id == by_id[it.label].default))
    color, alpha = export._compose_float(images, spec.canvas)
    straight = np.divide(color, alpha, out=np.zeros_like(color), where=alpha > 0)
    return np.rint(np.concatenate([straight, alpha], axis=2) * 255).astype(np.uint8)


def test_eye_folder_off_leaves_skin_and_all_default_is_the_base(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "eyes")
    _use(ws, "eyebrows")
    spec = sets.build_export_spec(tmp_path, ws.project)
    names = [it.label for it in spec.stack]
    assert "頭" not in names and "肌（下地）" not in names  # one 顔（肌） layer holds the skin and its underlay
    assert names.count(mingparts.HEAD_LAYER_LABEL) == 1
    base = parts.load_base(tmp_path)
    shown = _stack_picture(spec)
    base = sets.dehaloed_base(tmp_path, ws.project, parts.load_base(tmp_path))  # request 10: the PSD uses the base with the white rim taken out (halo)
    seen = base[:, :, 3] > 0
    assert np.array_equal(shown[seen], base[seen]) and np.array_equal(shown[:, :, 3], base[:, :, 3])
    off = _stack_picture(spec, hide="eyes")
    eye = parts.slot_ranges(tmp_path, ws.project)["eyes"] & (base[:, :, 3] == 255)
    assert eye[26:31, 38:44].all()
    assert not (np.abs(off[26:31, 38:44, :3].astype(int) - np.array((200, 140, 20))).sum(axis=2) < 30).any()
    assert (off[26:31, 38:44, :3] == SKIN).all() and (off[26:31, 38:44, 3] == 255).all()


def test_arm_pose_redraws_the_box_without_the_face_but_cuts_out_the_arm_only(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "topwear")
    _use(ws, "right-arm")
    off = parts.slot_ranges(tmp_path, ws.project)["right-arm"]
    assert not off[60, 4]
    ws.set_slot_pose("right-arm", True)
    on = parts.slot_ranges(tmp_path, ws.project)
    assert np.array_equal(on["right-arm"], off)  # the PSD still cuts out the arm shape only
    m = ws.redraw_mask("right-arm", None).mask > 0  # what MOSS may repaint
    run = ws.ming()
    head_top = int(np.nonzero((run.layers["head"][:, :, 3] >= 128).any(axis=1))[0].min())
    skirt_bottom = int(np.nonzero((run.layers["bottomwear"][:, :, 3] >= 128).any(axis=1))[0].max())
    assert m[60, 4] and m[head_top + 1, 4] and m[skirt_bottom, 4]
    assert not m[skirt_bottom + 2, 4]
    assert m[head_top - 1, 4] and m[0, 4]  # a raised hand may go above the head, up to the canvas top
    assert not m[60, 80]  # the other arm's side
    assert m[50, 32] and m[75, 32]  # the topwear and the skirt may be repainted (the arm comes in front)
    assert not m[12, 32] and not m[30, 36] and not m[20, 40]  # never the front hair, the face skin, the brow
    assert (off & ~m).sum() == 0  # the box holds the old range
    ws.set_slot_pose("right-arm", False)
    assert np.array_equal(parts.slot_ranges(tmp_path, ws.project)["right-arm"], off)


def _part_pixels(spec) -> dict[str, int]:
    return {it.label: int((np.asarray(it.image)[:, :, 3] >= 128).sum()) for it in spec.stack if it.kind == "pixel"}


def test_pose_arms_keep_topwear_skirt_and_front_hair_in_the_psd_and_sit_above_the_topwear(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.set_part_layout("detailed")  # one layer per part, so 上着 and スカート can be counted
    base = parts.load_base(tmp_path)
    own = mingparts.owners(ws.ming(), base[:, :, 3])
    whole = {p.label: int(((own == mingparts.PART_INDEX[p.id]) & (base[:, :, 3] >= 128)).sum())
             for p in mingparts.KEPT if p.id in ("topwear", "bottomwear", "front-hair")}
    for sid in ("right-arm", "left-arm"):
        ws.set_slot_pose(sid, True)
        _use(ws, sid)
    _use(ws, "eyebrows")
    ranges = parts.slot_ranges(tmp_path, ws.project)
    spec = sets.build_export_spec(tmp_path, ws.project)
    got = _part_pixels(spec)
    arms = ranges["right-arm"] | ranges["left-arm"]
    for label, n in whole.items():
        pid = next(p.id for p in mingparts.KEPT if p.label == label)
        taken = int(((own == mingparts.PART_INDEX[pid]) & arms).sum())  # only the arm shape may take pixels
        hair_brow = int(((own == mingparts.PART_INDEX[pid]) & ranges["eyebrows"]).sum())
        assert n > 0 and got[label] >= n - taken - hair_brow and got[label] > 0.8 * n, label
    names = [(it.kind, it.label) for it in spec.stack]
    head = next(n for n in names if n[0] == "pixel" and n[1].startswith(mingparts.HEAD_LAYER_LABEL))  # tiny parts may be merged in
    for sid in ("right-arm", "left-arm"):  # the arm folders: above the topwear, below the head
        assert names.index(("pixel", "上着")) < names.index(("slot", sid)) < names.index(head)
    layer = np.asarray(next(v.image for s in spec.slots if s.id == "right-arm" for v in s.variants if v.id == "v1"))
    assert layer[50, 32, 3] > 0 and not ranges["right-arm"][50, 32]  # the new arm is laid over the topwear
    assert layer[12, 32, 3] == 0 and layer[30, 36, 3] == 0  # never over the front hair or the face
    shown = _stack_picture(spec)  # every slot at 「基準絵のまま」: the base, pixel for pixel
    base = sets.dehaloed_base(tmp_path, ws.project, parts.load_base(tmp_path))  # request 10: the PSD uses the base with the white rim taken out (halo)
    seen = base[:, :, 3] > 0
    assert np.array_equal(shown[seen], base[seen]) and np.array_equal(shown[:, :, 3], base[:, :, 3])
    check = ws.run_check()
    assert check.ok, [(i.name, i.detail) for i in check.failed()]
    assert not any("書き出しで切れます" in i.detail for i in check.items)


def test_arm_layers_never_cover_each_other(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    for sid in ("right-arm", "left-arm"):
        ws.set_slot_pose(sid, True)
        _use(ws, sid)
    ranges = parts.slot_ranges(tmp_path, ws.project)
    _, extents = parts.variant_layers(tmp_path, ws.project, ranges, parts.load_base(tmp_path))
    assert not (extents[("right-arm", "v1")] & extents[("left-arm", "v1")]).any()
    assert parts.extent_overlaps(ws.project, extents) == []
    vdir = parts.variant_dir(tmp_path, "left-arm", "v1")  # a left arm drawn over the right arm's place
    full = compose.to_rgba(Image.open(vdir / "full.png"))
    mask = compose.to_mask(Image.open(vdir / "mask.png"))
    mask[44:80, 20:28] = 255
    full[44:80, 20:28, :3] = 255 - full[44:80, 20:28, :3]
    Image.fromarray(mask, "L").save(vdir / "mask.png")
    Image.fromarray(full, "RGBA").save(vdir / "full.png")
    _, extents = parts.variant_layers(tmp_path, ws.project, ranges, parts.load_base(tmp_path))
    assert not (extents[("left-arm", "v1")] & ranges["right-arm"]).any()  # the other arm's range stays its own


def test_brows_off_leaves_no_hole_in_the_front_hair(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "eyebrows")
    base = parts.load_base(tmp_path)
    run = ws.ming()
    brow = parts.slot_ranges(tmp_path, ws.project)["eyebrows"]
    own = mingparts.owners(run, base[:, :, 3])
    under = brow & (own == mingparts.PART_INDEX["front-hair"])
    assert under[20, 40]  # the brow seen through the bangs is in the brow range
    spec = sets.build_export_spec(tmp_path, ws.project)
    off = _stack_picture(spec, hide="eyebrows")
    hair = (run.layers["front-hair"][:, :, 3] >= 128) & (base[:, :, 3] == 255)
    assert (off[hair, 3] == 255).all()  # no transparent pixel on the front hair
    assert (np.abs(off[under][:, :3].astype(int) - np.array((20, 60, 60))).max(axis=1) <= 10).all()  # hair colour
    assert (off[brow & (base[:, :, 3] == 255), 3] == 255).all()
    shown = _stack_picture(spec)  # brows on (「基準絵のまま」): the base
    base = sets.dehaloed_base(tmp_path, ws.project, parts.load_base(tmp_path))  # request 10: the PSD uses the base with the white rim taken out (halo)
    seen = base[:, :, 3] > 0
    assert np.array_equal(shown[seen], base[seen]) and np.array_equal(shown[:, :, 3], base[:, :, 3])


def test_a_variant_cut_by_the_export_range_is_warned_about(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.project.slot_grow_px = {"topwear": 128}
    ws.save()
    _use(ws, "topwear")
    _use(ws, "bottomwear")  # the skirt is used now: topwear backs off
    item = next(i for i in ws.run_check().items if i.name == "書き出しで切れる差分")
    assert item.ok and item.detail.startswith("注意") and "上着" in item.detail


def test_a_redraw_changed_at_the_mask_rim_is_warned_about(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "topwear")
    vdir = parts.variant_dir(tmp_path, "topwear", "v1")
    mask = compose.to_mask(Image.open(vdir / "mask.png")) > 0
    base = parts.load_base(tmp_path)
    full = base.copy()
    inner = mask.copy()
    inner[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    rim = mask & ~inner
    full[rim, :3] = 255 - base[rim, :3]
    Image.fromarray(full, "RGBA").save(vdir / "full.png")
    assert any("上着" in w for w in parts.edge_variants(tmp_path, ws.project))
    Image.fromarray(base, "RGBA").save(vdir / "full.png")  # nothing changed on the rim
    assert not parts.edge_variants(tmp_path, ws.project)


def test_variants_made_with_a_narrower_range_are_marked_for_remaking(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.project.slot_grow_px = {"topwear": 0}
    ws.save()
    _use(ws, "topwear")
    assert ws.rebuild_advice() == []
    vdir = parts.variant_dir(tmp_path, "topwear", "v1")
    before = (vdir / "mask.png").read_bytes()
    ws.project.slot_grow_px = {"topwear": 128}
    assert ws.rebuild_advice() == ["topwear/v1"]
    assert (vdir / "mask.png").read_bytes() == before  # marked, not removed or rewritten
    item = next(i for i in ws.run_check().items if i.name == "作り直し推奨")
    assert "topwear/v1" in item.detail
