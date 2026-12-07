"""fix/arm-raise-specks: white backdrop of arm redraws, new-arm check, specks in arm layers,
fragments and thin lines in the part owners (no GPU)."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from tachiemaker import compose, mingparts, parts

from test_ming_v1 import make_ws

WHITE = (255, 255, 255)


# -- 1. white backdrop -------------------------------------------------------------
def _scene():
    base = np.zeros((60, 80, 4), np.uint8)
    base[10:50, 20:60] = (40, 40, 160, 255)  # the body (opaque, blue)
    base[20:30, 30:40] = (250, 250, 250, 255)  # white clothes on the body
    cand = base.copy()
    cand[:, :, 3] = 255  # MOSS paints on white, anime-seg kept everything
    cand[base[:, :, 3] == 0, :3] = WHITE
    cand[10:50, 20:26, :3] = WHITE  # the old arm went away: white touching the outside
    cand[20:30, 30:40, :3] = (252, 252, 252)  # the white clothes (inside the body, away from the outside)
    cand[35:45, 40:50, :3] = WHITE  # white ringed by line art
    cand[34, 39:51, :3] = cand[45, 39:51, :3] = 0
    cand[34:46, 39, :3] = cand[34:46, 50, :3] = 0
    mask = np.zeros((60, 80), np.uint8)
    mask[5:55, 15:65] = 255
    return base, cand, mask


def test_white_backdrop_goes_but_line_art_and_white_clothes_stop_it():
    base, cand, mask = _scene()
    out, n = parts.clear_white_backdrop(cand, base, mask)
    assert (out[10:50, 20:26, 3] == 0).all()  # where the old arm was: transparent
    assert (out[20:30, 30:40, 3] == 255).all()  # white clothes not joined to the outside stay
    assert (out[36:44, 41:49, 3] == 255).all()  # line art stops the fill
    assert (out[:, :, :3] == cand[:, :, :3]).all()  # only alpha changes
    assert ((mask == 0) <= (out[:, :, 3] == cand[:, :, 3])).all()  # outside the mask: untouched
    assert n == int(((cand[:, :, 3] > 0) & (out[:, :, 3] == 0)).sum())
    full = compose.build_variant(base, out, mask, 0)
    assert compose.outside_identical(full, base, mask)


def test_without_the_matte_model_the_white_rule_alone_decides_inside_the_mask():
    base, cand, mask = _scene()
    cand[:, :, 3] = base[:, :, 3]  # no anime-seg: the candidate got the base alpha
    cand[2:10, 60:70, :3] = (200, 150, 120)  # a raised hand over the old background
    out, _, _ = parts.arm_candidate(cand, base, mask, "base")
    assert (out[5:10, 60:65, 3] == 255).all()  # the hand shows (inside the mask)
    assert (out[2:5, 60:70, 3] == 0).all()  # outside the mask the base alpha stays
    assert (out[10:50, 20:26, 3] == 0).all()


def test_new_arm_check_by_share_of_the_old_arm():
    base, cand, mask = _scene()
    r = np.zeros((60, 80), bool)
    r[10:50, 20:26] = True  # old arm range: 240 px, 20% = 48 px
    cand[34:46, 39:51] = base[34:46, 39:51]  # no line-art ring here: only the arm went away
    cand[34:46, 39:51, 3] = 255
    fixed, _ = parts.clear_white_backdrop(cand, base, mask)
    assert not parts.arm_drawn(parts.new_arm_pixels(base, fixed, mask, r), r)
    fixed[5:15, 50:60] = (200, 150, 120, 255)  # 100 px of new arm over the old background
    fixed[5:10, 50:60, 3] = 255
    base2 = base.copy()
    base2[5:10, 50:60, 3] = 0
    assert parts.arm_drawn(parts.new_arm_pixels(base2, fixed, mask, r), r)


# -- 2. arm redraws in the app: candidates checked, the rule recorded ------------------------
def test_arm_redraw_checks_each_candidate_and_adopt_records_the_rule(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    res = ws.redraw("right-arm", None, "raise", seed=1, n=3)
    assert len(res.previews) == 3 and len(res.notes) == 3
    job = json.loads((tmp_path / "jobs" / res.job_id / "job.json").read_text(encoding="utf-8"))
    assert job["seeds"] == [1, 2, 3] and len(job["arm_check"]["drawn"]) == 3
    for ok, note in zip(job["arm_check"]["drawn"], res.notes):
        assert note == ("" if ok else parts.NO_ARM_NOTE)
    assert res.note == ("" if any(job["arm_check"]["drawn"]) else parts.ALL_NO_ARM_NOTE)
    meta = ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    assert meta["alpha"]["white_backdrop"] == "cleared" and meta["alpha"]["source"] in ("base", "anime-seg", "opaque", "backend")
    vdir = parts.variant_dir(tmp_path, "right-arm", "up")
    assert (vdir / "cand_alpha.png").is_file()
    base = parts.load_base(tmp_path)
    full = compose.to_rgba(Image.open(vdir / "full.png"))
    assert compose.outside_identical(full, base, compose.to_mask(Image.open(vdir / "mask.png")))
    eyes = ws.redraw("eyes", None, "smile", seed=1)
    assert eyes.notes == [""] and eyes.note == ""  # no arm check for the face
    m = ws.adopt("eyes", "smile", "笑い", eyes.job_id, 0)
    assert "white_backdrop" not in m["alpha"]
    assert not (parts.variant_dir(tmp_path, "eyes", "smile") / "cand_alpha.png").exists()
    # every variant at its default: the PSD composite equals the (cleaned) base
    assert ws.run_check().ok


# -- 4. arm layers keep the arm, not far specks -------------------------------------------------
def test_layer_extent_drops_small_far_changes_but_keeps_joined_and_big_ones():
    h, w = 100, 100
    base = np.zeros((h, w, 4), np.uint8)
    base[:, :, 3] = 255
    r = np.zeros((h, w), bool)
    r[40:60, 10:20] = True  # old arm: 200 px, 20% = 40 px
    full = base.copy()
    full[48:53, 20:30, 0] = 200  # a thick piece tied to the arm range only (repainted clothes): out (10b)
    full[90, 90, 0] = 200  # a far speck
    full[5:15, 60:70, 0] = 200  # a big new piece (100 px): the new arm
    full[15:19, 60:63, 0] = 200  # a thin bit right next to it (a sleeve root): in
    full[80, 50, 0] = 200  # another far speck
    full[58, 20:40, 0] = 200  # a thin line joined to the arm range only: not an arm
    mask = np.full((h, w), 255, np.uint8)
    ext = parts.layer_extent(base, full, mask, r, None)
    assert ext[10, 65] and ext[16, 61] and r.sum() + 100 <= ext.sum()
    assert not ext[50, 25] and not ext[80, 50] and not ext[90, 90] and not ext[58, 30]
    ext_all = r | (np.abs(full.astype(int) - base).max(axis=2) >= parts.EDGE_STEP)
    assert ext.sum() < ext_all.sum()


# -- 3. fragments and thin lines ---------------------------------------------------------------
def _run(layers):
    return mingparts.MingRun("t", None, {}, layers)  # type: ignore[arg-type]


def _layers(h, w):
    return {p.id: np.zeros((h, w, 4), np.uint8) for p in mingparts.PARTS}


def test_big_fragment_far_from_the_part_body_goes_to_its_neighbour():
    h, w = 400, 1024
    layers = _layers(h, w)
    layers["topwear"][:, :] = (0, 0, 90, 255)
    layers["head"][0:200, 0:400] = (90, 0, 0, 255)  # the head's 本体: 80000 px
    layers["head"][300:330, 600:630] = (90, 0, 0, 255)  # 900 px fragment (> 150 px, < 5%)
    layers["topwear"][0:200, 0:400, 3] = 0
    layers["topwear"][300:330, 600:630, 3] = 0
    layers["eyes"][300:302, 900:950] = (0, 90, 0, 255)  # eyes: kept even if small and far
    layers["topwear"][300:302, 900:950, 3] = 0
    own = mingparts.owners(_run(layers), np.full((h, w), 255, np.uint8))
    assert (own[300:330, 600:630] == mingparts.PART_INDEX["topwear"]).all()
    assert (own[0:200, 0:400] == mingparts.PART_INDEX["head"]).all()
    assert (own[300:302, 900:950] == mingparts.PART_INDEX["eyes"]).all()


def test_thin_line_not_joined_to_the_thick_part_goes_but_a_joined_one_stays():
    h, w = 400, 1024
    layers = _layers(h, w)
    layers["topwear"][:, :] = (0, 0, 90, 255)
    head = np.zeros((h, w), bool)
    head[0:100, 0:100] = True  # thick 本体
    head[100:300, 50:52] = True  # 2 px line joined to the 本体: stays
    head[0:300, 500:502] = True  # 2 px line alone, 600 px (big enough for the area rules)
    head[150:300, 498:500] = True
    layers["head"][head] = (90, 0, 0, 255)
    layers["topwear"][head, 3] = 0
    own = mingparts.owners(_run(layers), np.full((h, w), 255, np.uint8))
    hi = mingparts.PART_INDEX["head"]
    assert (own[0:100, 0:100] == hi).all()
    assert (own[0:300, 500:502] != hi).all()
    # the joined line: thin but touching the thick part
    assert (own[100:300, 50:52] == hi).all()
