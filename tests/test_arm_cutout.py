"""fix/arm-cutout: the background of arm candidates (bright and colourless, the wall grown to
close small line gaps) and what goes into an arm layer (changes robust to 1-2 px shifts,
thin lines only where they touch a thick change). No GPU."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from tachiemaker import compose, parts

from test_ming_v1 import make_ws

W, H = 1024, 160  # the distances are given for a 1024 px wide picture (mingparts.scaled_px)
BG = (253, 253, 253)


def _ring(img, y0, y1, x0, x1, colour):
    img[y0, x0:x1, :3] = img[y1 - 1, x0:x1, :3] = colour
    img[y0:y1, x0, :3] = img[y0:y1, x1 - 1, :3] = colour


def _on_white(img):
    a = img[:, :, 3:4].astype(np.float64) / 255.0
    return np.rint(img[:, :, :3] * a + 255.0 * (1.0 - a)).astype(int)


def _hand_scene():
    base = np.zeros((H, W, 4), np.uint8)
    base[40:160, 400:600] = (40, 40, 160, 255)  # the body
    cand = np.zeros((H, W, 4), np.uint8)
    cand[:, :, :3] = BG
    cand[:, :, 3] = 255
    cand[40:160, 400:600] = base[40:160, 400:600]
    # a raised hand drawn where the base is transparent: line art with a 2 px gap on top
    _ring(cand, 20, 80, 100, 200, (30, 20, 20))
    cand[21:79, 101:199, :3] = (250, 232, 222)  # skin
    cand[22:40, 130:170, :3] = (255, 240, 232)  # a bright fingertip (min 232, as bright as the white)
    cand[20, 148:150, :3] = BG  # the gap in the line, right above it
    cand[21:79, 101:199, 3] = 0  # anime-seg called the hand background
    mask = np.zeros((H, W), np.uint8)
    mask[0:160, 50:650] = 255
    return base, cand, mask


def test_bright_fingertip_joined_to_the_outside_through_a_line_gap_stays():
    base, cand, mask = _hand_scene()
    out, n = parts.clear_white_backdrop(cand, base, mask)
    assert (out[21:79, 101:199, 3] == 255).all()  # skin and the bright fingertip: opaque again
    old_rule = cand[:, :, :3].min(axis=2) >= 230
    assert old_rule[22:40, 130:170].all()  # the old rule took the fingertip for the white backdrop
    assert (out[0:15, 60:640, 3] == 0).all()  # the white backdrop goes
    assert (out[40:160, 400:600, 3] == 255).all()  # the body stays
    # where it stays or goes only alpha changes; the line's edge (白抜き) looks the same on white
    whole = (out[:, :, 3] == 0) | (out[:, :, 3] == 255)
    assert (out[:, :, :3][whole] == cand[:, :, :3][whole]).all()
    assert (np.abs(_on_white(out)[~whole] - cand[:, :, :3][~whole].astype(int)) <= 1).all()
    assert (out[:, :, :3][mask == 0] == cand[:, :, :3][mask == 0]).all()
    assert ((mask == 0) <= (out[:, :, 3] == cand[:, :, 3])).all()  # outside the mask: untouched
    full = compose.build_variant(base, out, mask, 0)
    assert compose.outside_identical(full, base, mask)


def test_white_ringed_by_a_faint_grey_outline_goes():
    base = np.zeros((H, W, 4), np.uint8)
    base[40:160, 400:700] = (40, 40, 160, 255)  # the body; the old arm was x 400..480
    cand = base.copy()
    cand[base[:, :, 3] == 0] = (*BG, 255)
    cand[40:160, 400:480, :3] = (251, 251, 251)  # MOSS painted white where the old arm was
    _ring(cand, 40, 160, 400, 481, (176, 176, 176))  # and left its outline faintly grey
    cand[60:100, 482:540, :3] = (250, 250, 250)  # white clothes on the body ...
    _ring(cand, 60, 100, 482, 540, (20, 20, 30))
    cand[79:81, 481:483, :3] = (251, 251, 251)  # ... joined to the old arm's white by a 2 px gap
    mask = np.zeros((H, W), np.uint8)
    mask[:, 300:560] = 255
    out, n = parts.clear_white_backdrop(cand, base, mask)
    assert (out[40:160, 400:481, 3] == 0).all()  # the white and its grey outline: transparent
    assert (out[40:160, 481:700, 3] == 255).sum() >= 119 * 220 - 4  # the body stays (the gap itself may go)
    assert (out[63:97, 486:536, 3] == 255).all()  # the white clothes behind the gap stay
    r = np.zeros((H, W), bool)
    r[40:160, 400:480] = True
    assert not parts.arm_trace(out, mask, r)["warn"]
    assert parts.arm_trace(cand, mask, r)["warn"]  # without the rule: 腕の跡 would be reported


def test_background_all_below_the_floor_clears_nothing():
    base, cand, mask = _hand_scene()
    cand[(base[:, :, 3] == 0) & (cand[:, :, :3] == BG).all(axis=2), :3] = (120, 120, 120)
    out, n = parts.clear_white_backdrop(cand, base, mask)
    assert n == 0 and not parts.arm_backdrop(cand, base).any()
    assert (out[40:160, 400:600, 3] == 255).all()


def test_line_moved_by_one_or_two_px_is_not_in_the_arm_layer():
    base = np.zeros((H, W, 4), np.uint8)
    base[:, :] = (200, 180, 220, 255)  # clothes
    for x in (600, 650, 700):
        base[:, x:x + 2, :3] = (20, 20, 30)  # outline lines
    r = np.zeros((H, W), bool)
    r[20:120, 100:200] = True  # old arm range
    full = base.copy()
    full[:, 595:720] = base[:, 594:719]  # the redraw moved the lines by 1 px ...
    full[:, 648:652] = base[:, 650:654]  # ... and one by 2 px
    full[30:110, 200:300, :3] = (60, 40, 40)  # a new forearm joined to the range
    full[0:160, 640, :3] = (90, 90, 90)  # a thin line that also touches the new forearm? no: far
    mask = np.full((H, W), 255, np.uint8)
    old = np.abs(full.astype(int) - base).max(axis=2) >= parts.EDGE_STEP
    assert old[:, 595:720].any()  # the old rule saw the moved lines as changed
    ext = parts.layer_extent(base, full, mask, r, None)
    assert not ext[:, 560:760].any()  # moved lines and a thin far line: not in the layer
    assert ext[30:110, 205:295].all() and ext[r].all()  # the new forearm and the old range are
    assert parts.arm_changed(base, full, mask)[30:110, 205:295].all()
    assert not parts.arm_changed(base, full, mask)[:, 560:760].any()  # cut_variants counts the same


def test_both_arms_adopt_record_the_backdrop_and_the_trace_check(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    for slot in ("right-arm", "left-arm"):
        res = ws.redraw(slot, None, "pose", seed=1, n=1)
        job = json.loads((tmp_path / "jobs" / res.job_id / "job.json").read_text(encoding="utf-8"))
        assert len(job["arm_check"]["trace"]) == 1 and "warn" in job["arm_check"]["trace"][0]
        meta = ws.adopt(slot, "p", "ポーズ", res.job_id, 0)
        assert meta["alpha"]["backdrop_min"] == parts.ARM_BACKDROP_MIN and "arm_trace" in meta
        vdir = parts.variant_dir(tmp_path, slot, "p")
        bd = np.asarray(Image.open(vdir / "backdrop.png"))
        mask = compose.to_mask(Image.open(vdir / "mask.png")) > 0
        assert set(np.unique(bd)) <= {0, 255} and not (bd[~mask] > 0).any()
        full = compose.to_rgba(Image.open(vdir / "full.png"))
        assert compose.outside_identical(full, parts.load_base(tmp_path), mask)
    assert ws.run_check().ok  # every variant at its default: the composite equals the cleaned base


def test_older_job_without_the_alpha_record_uses_the_base_rule(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    res = ws.redraw("left-arm", None, "hip", seed=1, n=1)
    jdir = tmp_path / "jobs" / res.job_id
    job = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
    job.pop("cand_alpha", None)
    (jdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    c = np.asarray(Image.open(jdir / "cand-0.png").convert("RGBA")).copy()
    c[:, :, 3] = parts.load_base(tmp_path)[:, :, 3]  # what the older code stored
    Image.fromarray(c, "RGBA").save(jdir / "cand-0.png")
    meta = ws.adopt("left-arm", "hip", "腰に手", res.job_id, 0)
    assert meta["alpha"]["source"] == "base"
