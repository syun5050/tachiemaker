"""fix/shoulder-edges: the 白抜き also on the old arm range (next to what stays in it, no lone grey
trace), the white anime-seg calls foreground stays on the old arm range too (and is no 腕の跡), the
seam where the redraw meets the base fades over the body only, white specks go, 「基準絵のまま」
is unchanged, and シンプル has one 「髪」 and one 「髪飾り」. No GPU."""

from __future__ import annotations

import numpy as np

from tachiemaker import compose, halo, mingparts, parts, sets

from test_ming_v1 import make_ws
from test_part_ranges import _stack_picture, _use

W, H = 1024, 200  # distances are for a 1024 px wide picture (mingparts.scaled_px)
BG = (253, 253, 253)


def _shoulder_scene():
    """The old arm range (base opaque, x 400..480) where MOSS drew the shoulder again a little
    higher, with a faint grey outline (min 165, background-like) on top; the rest of the old arm
    became white backdrop with a lone grey trace line; the body is at x >= 480."""
    base = np.zeros((H, W, 4), np.uint8)
    base[60:200, 400:700] = (40, 40, 160, 255)  # body
    base[60:200, 400:480] = (200, 170, 150, 255)  # the old arm
    cand = np.zeros((H, W, 4), np.uint8)
    cand[:, :, :3] = BG
    cand[60:200, 480:700, :3] = base[60:200, 480:700, :3]
    cand[70:120, 400:470, :3] = (230, 190, 180)  # the shoulder MOSS kept (in the range)
    cand[69, 400:470, :3] = (165, 161, 162)  # its faint outline, background-like
    cand[150, 405:440, :3] = (176, 176, 176)  # a lone grey trace of the old arm, away from what stays
    cand[60:200, 478:480, :3] = (190, 190, 190)  # grey trace right next to the body (outside the range)
    seg = np.zeros((H, W), np.uint8)
    seg[70:120, 400:470] = 255
    seg[60:200, 480:700] = 255
    cand[:, :, 3] = seg
    mask = np.zeros((H, W), np.uint8)
    mask[0:200, 300:560] = 255
    r = np.zeros((H, W), bool)
    r[60:200, 400:480] = True
    return base, cand, mask, r


def test_old_range_outline_gets_a_middle_alpha_next_to_what_stays_but_no_lone_trace():
    base, cand, mask, r = _shoulder_scene()
    out, _, _ = parts.arm_candidate(cand, base, mask, "anime-seg", r)
    line = out[69, 402:468, 3]
    assert ((line > 0) & (line < 255)).all()  # the outline is back, in between
    a = line[:, None].astype(np.float64) / 255.0
    on_white = np.rint(out[69, 402:468, :3].astype(np.float64) * a + 255 * (1 - a))
    assert (np.abs(on_white - cand[69, 402:468, :3]) <= 1).all()  # laid on white: the candidate's colour
    assert (out[150, 405:440, 3] == 0).all()  # the lone grey trace stays gone
    assert (out[60:200, 478:480, 3] == 0).all()  # next to the body (not in the arm layer): not back
    before, _, _ = parts.arm_candidate(cand, base, mask, "anime-seg")  # without the range: as before
    assert (before[69, 402:468, 3] == 0).all()
    assert parts.arm_trace(out, mask, r)["px"] == parts.arm_trace(before, mask, r)["px"]  # no more trace


def test_white_anime_seg_calls_foreground_stays_on_the_old_range_and_is_no_trace():
    base, cand, mask, r = _shoulder_scene()
    cand[130:190, 410:470, :3] = (251, 251, 251)  # a white shirt MOSS drew on the old arm range ...
    cand[130:190, 410:470, 3] = 240  # ... anime-seg: foreground
    cand[60:68, 400:478, :3] = (251, 251, 251)  # white where the old arm was, anime-seg: background
    out, _, _ = parts.arm_candidate(cand, base, mask, "anime-seg", r)
    assert (out[132:188, 412:468, 3] == 240).all()  # the shirt stays (anime-seg's alpha)
    assert (out[60:66, 400:478, 3] == 0).all()  # the trace goes
    kept = parts.seg_kept_white(cand, out, base, mask)
    tr = parts.arm_trace(out, mask, r, kept)
    assert tr["seg_white_px"] >= 56 * 56 and not tr["warn"]  # counted apart, no 腕の跡 note
    assert parts.arm_trace(out, mask, r)["warn"]  # without the split it would warn
    no_seg, _, _ = parts.arm_candidate(cand, base, mask, "base", r)
    assert (no_seg[132:188, 412:468, 3] == 0).all()  # no anime-seg: the white rule alone (as before)


def test_seam_fades_over_opaque_body_only_and_not_over_the_above_slots():
    full = np.zeros((H, W, 4), np.uint8)
    full[40:160, 300:700] = (90, 60, 60, 255)
    base = np.zeros((H, W, 4), np.uint8)
    base[40:160, 300:600] = (10, 10, 10, 255)  # x >= 600: background in the base
    r = np.zeros((H, W), bool)
    r[40:160, 300:500] = True
    ext = r.copy()
    above = np.zeros((H, W), bool)
    above[40:60, 500:520] = True  # e.g. a face range
    seam = parts.arm_seam(full, base, ext, r, above)
    k = mingparts.scaled_px(parts.ARM_SEAM_PX, W)
    row = seam[100, 500:500 + k + 2].astype(int)
    assert (row[:k] > 0).all() and (np.diff(row[:k]) < 0).all() and (row[k:] == 0).all()  # fades out
    assert not seam[above].any() and not seam[r].any()
    on = seam > 0
    assert (base[on][:, 3] == 255).all() and (full[on][:, 3] == 255).all()  # only over opaque pixels
    layer = parts.arm_layer(full, ext, r, seam)
    assert np.array_equal(layer[on][:, 3], seam[on]) and np.array_equal(layer[r], full[r])


def test_white_speck_goes_but_white_ringed_by_colour_stays():
    layer = np.zeros((H, W, 4), np.uint8)
    layer[50:150, 100:300] = (90, 60, 60, 255)
    layer[90:93, 190:193] = (252, 252, 252, 255)  # a white button on the sleeve
    layer[20:23, 400:403] = (252, 252, 252, 255)  # a white speck in the air
    layer[48:50, 150:153] = (250, 250, 250, 255)  # a white bit on the sleeve's rim (half open)
    sp = parts.arm_specks(layer)
    assert sp[20:23, 400:403].all() and not sp[90:93, 190:193].any() and not sp[48:50, 150:153].any()
    out = parts.arm_layer(layer, layer[:, :, 3] > 0, np.zeros((H, W), bool))
    assert (out[20:23, 400:403, 3] == 0).all() and (out[90:93, 190:193, 3] == 255).all()


def test_plain_arms_unchanged_and_simple_has_one_hair_and_ornament_layer(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    for slot in ("right-arm", "left-arm"):
        res = ws.redraw(slot, None, "pose", seed=1)
        ws.adopt(slot, "pose", "ポーズ", res.job_id, 0)
    _use(ws, "eyes")
    base = parts.load_base(tmp_path)
    ranges = parts.slot_ranges(tmp_path, ws.project)
    layers, ext = parts.variant_layers(tmp_path, ws.project, ranges, base)
    for slot in ("right-arm", "left-arm"):
        assert np.array_equal(layers[slot]["default"], compose.default_layer(base, ranges[slot]))
        assert (ext[(slot, "pose")] | ~(layers[slot]["pose"][:, :, 3] > 0)).all()  # the layer stays in its extent
    assert ws.run_check().ok
    spec = sets.build_export_spec(tmp_path, ws.project)
    names = [it.label for it in spec.stack if it.kind == "pixel"]
    assert names.count(mingparts.HAIR_LABEL) == 1 and "前髪" not in names and "後ろ髪" not in names
    # every default (both arms 「基準絵のまま」): the base with the white rim taken out (halo, 依頼文 10),
    # byte for byte; away from the outer rim the base itself
    want = halo.dehalo(base, base[:, :, 3] == 0, parts.old_backdrop(tmp_path, base),
                       mingparts.owners(ws.ming(), base[:, :, 3]))
    seen = want[:, :, 3] > 0
    shown = _stack_picture(spec)
    assert np.array_equal(shown[seen], want[seen]) and np.array_equal(shown[:, :, 3], want[:, :, 3])
    rim = mingparts._dilate(base[:, :, 3] == 0, max(1, mingparts.scaled_px(halo.HALO_RIM_PX, base.shape[1])) * halo.HALO_PASSES)
    assert np.array_equal(shown[~rim & seen], base[~rim & seen])


def test_layout_hair_and_ornament_rules():
    h, w = 100, 100
    img = {k: np.zeros((h, w, 4), np.uint8) for k in ("back-hair", "clothes", "head", "ornament", "front-hair")}
    img["back-hair"][0:100, 0:10, 3] = 255
    img["clothes"][50:100, 10:90, 3] = 255
    img["head"][10:50, 30:70, 3] = 255
    img["ornament"][0:2, 40:45, 3] = 255  # 10 px: far under SMALL_PART_SHARE, still its own layer
    img["front-hair"][0:10, 10:90, 3] = 255
    img["front-hair"][0:2, 40:45, 3] = 0
    pieces = [(p, mingparts.PART_BY_ID[p].label, img[p]) for p in ("back-hair", "clothes", "ornament", "head", "front-hair")]
    out = mingparts.layout_layers(pieces, "simple")
    names = [label for _, label, _ in out]
    # 髪飾り is under the arm folders now (10b): just above the layers under the arms, 髪 on top
    assert names[-1] == mingparts.HAIR_LABEL and names.count(mingparts.HAIR_LABEL) == 1
    assert names.index(mingparts.ORNAMENT_LABEL) < names.index("頭")
    a = sum((im[:, :, 3] > 0).astype(int) for _, _, im in out)
    assert a.max() == 1 and (a == sum((im[:, :, 3] > 0).astype(int) for _, _, im in pieces)).all()
    kept = [label for _, label, _ in mingparts.layout_layers(pieces, "simple", keep={"front-hair"})]
    assert "前髪" in kept and mingparts.HAIR_LABEL in kept  # a 前髪 folder: 髪 is the back hair only
    no_orn = [p for p in pieces if p[0] != "ornament"]
    assert mingparts.ORNAMENT_LABEL not in [label for _, label, _ in mingparts.layout_layers(no_orn, "simple")]
    detailed = [label for _, label, _ in mingparts.layout_layers(pieces, "detailed")]
    assert any(n.startswith("前髪") for n in detailed) and "後ろ髪" in detailed  # 細かく: as before
    assert mingparts.HAIR_LABEL not in detailed


def test_unmix_backdrop_takes_the_old_white_out_of_the_edge_only():
    rgb = np.full((10, 10, 3), 254, np.uint8)  # the old white background
    rgb[2:8, 2:8] = (60, 40, 120)
    alpha = np.zeros((10, 10), np.uint8)
    alpha[2:8, 2:8] = 255
    alpha[1, 2:8] = 102  # the edge: 40 % hair, 60 % white mixed in
    rgb[1, 2:8] = np.rint(0.4 * np.array([60, 40, 120]) + 0.6 * 254)
    bg = compose.backdrop_colour(rgb, alpha)
    assert list(bg) == [254, 254, 254]
    rgba = np.dstack([rgb, alpha])
    out = compose.unmix_backdrop(rgba, bg)
    assert np.array_equal(out[alpha == 255], rgba[alpha == 255]) and np.array_equal(out[alpha == 0], rgba[alpha == 0])
    assert (np.abs(out[1, 2:8, :3].astype(int) - [60, 40, 120]) <= 2).all()  # the hair colour, not whitish
    assert np.array_equal(out[:, :, 3], alpha)
