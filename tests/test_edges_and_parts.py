"""fix/edges-and-parts: a newly drawn white sleeve stays, the white of the old arm still goes,
line edges on the white backdrop get a middle alpha (白抜き), an arm layer cut through the clothes
fades over 1 px, one 顔（肌） layer with no hole when 目・眉・口 are off, and 後ろ髪 apart from
「体」 in シンプル. No GPU."""

from __future__ import annotations

import numpy as np
from psd_tools import PSDImage

from tachiemaker import export, mingparts, parts, sets

from test_ming_v1 import make_ws
from test_part_ranges import _stack_picture, _use

W, H = 1024, 200  # the distances are given for a 1024 px wide picture (mingparts.scaled_px)
BG = (253, 253, 253)
LINE = (30, 20, 20)


def _on_white(img):
    a = img[:, :, 3:4].astype(np.float64) / 255.0
    return np.rint(img[:, :, :3] * a + 255.0 * (1.0 - a)).astype(int)


def _sleeve_scene(gap: int):
    """A raised arm drawn over the base's transparent pixels: a white puffy sleeve outlined by a
    line with a ``gap`` px opening on top (wider than the grown wall when gap > 2 x ARM_WALL_PX),
    and the old arm range (base opaque) painted white by MOSS (腕の跡)."""
    base = np.zeros((H, W, 4), np.uint8)
    base[100:200, 400:700] = (40, 40, 160, 255)  # the body
    base[100:200, 400:480] = (200, 170, 150, 255)  # the old arm (its range)
    cand = np.zeros((H, W, 4), np.uint8)
    cand[:, :, :3] = BG
    cand[100:200, 400:700, :3] = base[100:200, 400:700, :3]
    cand[100:200, 400:480, :3] = (251, 251, 251)  # 腕の跡: white where the old arm was
    y0, y1, x0, x1 = 20, 90, 100, 220
    cand[y0, x0:x1, :3] = cand[y1 - 1, x0:x1, :3] = LINE
    cand[y0:y1, x0, :3] = cand[y0:y1, x1 - 1, :3] = LINE
    cand[y0 + 1:y1 - 1, x0 + 1:x1 - 1, :3] = (250, 250, 250)  # the white sleeve
    cand[y0, 150:150 + gap, :3] = BG  # the opening in the sleeve's line
    seg = np.zeros((H, W), np.uint8)  # anime-seg: the sleeve and the body are the character
    seg[y0:y1, x0:x1] = 255
    seg[100:200, 400:700] = 255
    seg[100:200, 400:480] = 0  # the white MOSS left where the old arm was: anime-seg calls it background
    cand[:, :, 3] = seg
    mask = np.zeros((H, W), np.uint8)
    mask[0:200, 50:650] = 255
    r = np.zeros((H, W), bool)
    r[100:200, 400:480] = True
    return base, cand, mask, r


def test_new_white_sleeve_stays_even_through_a_gap_wider_than_the_wall():
    gap = 2 * mingparts.scaled_px(parts.ARM_WALL_PX, W) + 4
    base, cand, mask, r = _sleeve_scene(gap)
    assert parts.arm_backdrop(cand, base)[30:80, 110:210].all()  # the white rule alone reaches the sleeve
    out, n, bd = parts.arm_candidate(cand, base, mask, "anime-seg")
    assert (out[21:89, 101:219, 3] == 255).all()  # the white sleeve stays
    assert not bd[21:89, 101:219].any()
    assert (out[100:200, 400:480, 3] == 0).all()  # the white of the old arm still goes (腕の跡)
    assert (out[0:10, 60:640, 3] == 0).all()  # the backdrop goes
    assert (out[100:200, 480:650, 3] == 255).all()  # the body stays


def test_without_anime_seg_the_white_rule_alone_decides():
    gap = 2 * mingparts.scaled_px(parts.ARM_WALL_PX, W) + 4
    base, cand, mask, _ = _sleeve_scene(gap)
    out, _, _ = parts.arm_candidate(cand, base, mask, "base")  # no model: as before
    assert (out[30:80, 110:210, 3] == 0).all()  # the sleeve white is taken for the backdrop (known limit)
    assert (out[100:200, 400:480, 3] == 0).all()


def test_line_edge_on_the_white_backdrop_gets_a_middle_alpha_and_the_same_colour_on_white():
    base, cand, mask, _ = _sleeve_scene(0)
    cand[19, 100:220, :3] = (200, 198, 198)  # the anti-aliasing just above the top line
    cand[18, 100:220, :3] = (240, 240, 240)
    old, _ = parts.clear_white_backdrop(cand, base, mask)
    out, _, _ = parts.arm_candidate(cand, base, mask, "anime-seg")
    a = out[18:20, 101:219, 3]
    assert ((a > 0) & (a < 255)).all()  # the line edge: in between, not a stair
    assert (out[19, 101:219, 3] > out[18, 101:219, 3]).all()  # nearer white = more transparent
    assert (np.abs(_on_white(out)[18:20, 101:219] - cand[18:20, 101:219, :3].astype(int)) <= 1).all()
    assert (old[18:20, 101:219, 3] > 0).all()  # the same without anime-seg
    s = mingparts.scaled_px(parts.ARM_EDGE_SOFT_PX, W)
    assert (out[0:20 - s, 60:640, 3] == 0).all()  # further out: still all transparent
    assert (out[100:200, 400:480, 3] == 0).all()  # not on the old arm range (no grey trace comes back)


def test_arm_layer_cut_through_the_clothes_fades_but_its_range_and_its_outline_stay():
    full = np.zeros((H, W, 4), np.uint8)
    full[50:150, 300:700] = (90, 60, 60, 255)  # clothes + the new arm, all opaque
    ext = np.zeros((H, W), bool)
    ext[50:150, 300:500] = True  # the layer stops in the middle of the clothes at x = 500
    r = np.zeros((H, W), bool)
    r[50:150, 300:400] = True
    r[60:140, 400:500] = False
    r[60:140, 495:500] = True  # a bit of the range reaches the cut
    layer = parts.arm_layer(full, ext, r)
    k = mingparts.scaled_px(parts.ARM_RIM_PX, W)
    assert k >= 1 and (layer[50:60, 500 - k:500, 3] < 255).all() and (layer[50:60, 500 - k:500, 3] > 0).all()
    assert (layer[60:140, 495:500, 3] == 255).all()  # inside the range: opaque as before
    assert (layer[50:150, 300:500 - k, 3] == 255).all()  # the outline (nothing cut) and the inside stay
    assert (layer[:, 500:, 3] == 0).all() and (layer[~ext] == 0).all()


def test_face_skin_is_one_layer_and_no_hole_with_every_face_folder_off(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    for sid in ("eyes", "eyebrows", "mouth"):
        _use(ws, sid)
    base = sets.dehaloed_base(tmp_path, ws.project, parts.load_base(tmp_path))  # request 10: the PSD uses the base with the white rim taken out (halo)
    seen = base[:, :, 3] > 0
    for layout in mingparts.LAYOUTS:
        ws.set_part_layout(layout)
        spec = sets.build_export_spec(tmp_path, ws.project)
        names = [it.label for it in spec.stack if it.kind == "pixel"]
        assert names.count(mingparts.HEAD_LAYER_LABEL) == 1 and "頭" not in names and "肌（下地）" not in names
        shown = _stack_picture(spec)  # every default: the cleaned base, byte for byte
        assert np.array_equal(shown[seen], base[seen]) and np.array_equal(shown[:, :, 3], base[:, :, 3])
        by_id = {s.id: s for s in spec.slots}
        images = [it.image for it in spec.stack if it.kind == "pixel"] + [
            next(v.image for v in by_id[it.label].variants if v.id == "default")
            for it in spec.stack if it.kind == "slot" and it.label not in mingparts.FACE_SLOTS]
        color, alpha = export._compose_float(images, spec.canvas)
        off = (alpha[:, :, 0] * 255).round()
        hole = (base[:, :, 3] == 255) & (off < 255)
        assert not hole.any(), int(hole.sum())  # 目・眉・口 all off: no hole
    assert ws.run_check().ok


def test_simple_keeps_back_hair_apart_from_the_body(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "eyes")
    assert ws.project.ming.part_layout == "simple"
    top = [l.name for l in PSDImage.open(ws.export().set_dir / "character.psd")]
    assert top[0] == "体" and "後ろ髪" not in top  # 後ろ髪 is in 「髪」 (fix/shoulder-edges)
    spec = sets.build_export_spec(tmp_path, ws.project)
    hair = next(np.asarray(it.image) for it in spec.stack if it.label == mingparts.HAIR_LABEL)
    body = next(np.asarray(it.image) for it in spec.stack if it.label == "体")
    own = mingparts.owners(ws.ming(), parts.load_base(tmp_path)[:, :, 3])
    bh = own == mingparts.PART_INDEX["back-hair"]
    assert (hair[:, :, 3] > 0).sum() > 0 and not ((body[:, :, 3] > 0) & bh).any()
    assert not ((hair[:, :, 3] > 0) & (body[:, :, 3] > 0)).any()
    base = sets.dehaloed_base(tmp_path, ws.project, parts.load_base(tmp_path))  # request 10: the PSD uses the base with the white rim taken out (halo)
    shown = _stack_picture(spec)
    seen = base[:, :, 3] > 0
    assert np.array_equal(shown[seen], base[seen]) and np.array_equal(shown[:, :, 3], base[:, :, 3])
    assert ws.run_check().ok
