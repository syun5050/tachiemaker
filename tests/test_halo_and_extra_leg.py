"""fix/halo-and-extra-leg (依頼文 10 と 10b): the light rim of a picture cut from a white background
goes at export (thin coloured tips keep their alpha); in an arm pose, what the redraw drew where
only the old arm was is not in the arm layer, the body under the old arm is; clothes next to the
old arm that were merely repainted are not in it either; the raised hand comes in front of the
hair ornament (the ornament is redrawn, the arm folders are above 「髪飾り」). No GPU."""

from __future__ import annotations

import numpy as np

from tachiemaker import halo, mingparts, parts

W = 1024  # distances are for a 1024 px wide picture (mingparts.scaled_px)


# -- 10 A: 白い縁 ---------------------------------------------------------------------------------
def _disc(h, w, colour):
    img = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= (min(h, w) // 3) ** 2
    img[inside] = (*colour, 255)
    return img, inside


def test_white_rim_from_a_white_background_goes_but_the_inside_stays():
    h, w = 120, W
    img, inside = _disc(h, w, (60, 40, 120))
    rim = np.zeros((h, w), bool)
    rim[1:-1, 1:-1] = ~inside[1:-1, 1:-1] & (
        inside[:-2, 1:-1] | inside[2:, 1:-1] | inside[1:-1, :-2] | inside[1:-1, 2:])
    img[rim] = (250, 250, 250, 255)  # a white rim anime-seg kept opaque
    out = halo.dehalo(img, img[:, :, 3] == 0)
    assert (out[rim][:, 3] == 0).all()  # the white rim is gone
    assert np.array_equal(out[inside], img[inside])  # the inside does not change
    mixed = img.copy()
    mixed[rim] = (157, 147, 187, 200)  # half white, half the inside colour
    out2 = halo.dehalo(mixed, mixed[:, :, 3] == 0)
    assert (np.abs(out2[rim][:, :3].astype(int) - [60, 40, 120]) <= 8).all()  # the colour comes back
    assert (out2[rim][:, 3] <= 200).all()


def test_thin_coloured_tip_keeps_its_alpha():
    h, w = 120, W
    img, _ = _disc(h, w, (200, 120, 200))
    img[5:40, 512] = (120, 60, 160, 180)  # a 1 px hair tip, coloured and half see-through
    img[5:40, 600:602] = (250, 250, 250, 200)  # a 2 px white thin line: thin, so it stays too
    out = halo.dehalo(img, img[:, :, 3] == 0)
    assert np.array_equal(out[5:40, 512, 3], img[5:40, 512, 3])
    assert np.array_equal(out[5:40, 600:602, 3], img[5:40, 600:602, 3])
    thin = halo.thin_parts(img[:, :, 3], w)
    assert thin[5:18, 512].all() and not thin[60, 512]


# -- 10 B: range_s を 3 つに分ける -------------------------------------------------------------
def _arm_scene():
    """Body at x 400..700 (Ming: clothes), the old arm hanging at x 300..400 (Ming: arms), the base
    transparent elsewhere. The redraw raised the arm (x 100..300, rows 0..60, over the background),
    left the shoulder (x 300..400, rows 40..80) and drew a leg where only the old arm was."""
    h, w = 400, W
    base = np.zeros((h, w, 4), np.uint8)
    base[40:400, 400:700] = (40, 40, 160, 255)
    base[40:300, 300:400] = (200, 170, 150, 255)
    body = np.zeros((h, w), bool)
    body[40:400, 400:700] = True
    r = np.zeros((h, w), bool)
    r[40:300, 300:400] = True
    full = base.copy()
    full[40:300, 300:400] = 0  # the old arm moved away: background
    full[0:60, 100:300] = (250, 110, 80, 255)  # the raised arm, over the background
    full[40:80, 300:400] = (250, 110, 80, 255)  # its shoulder, inside the old range
    full[150:300, 310:340] = (20, 20, 20, 255)  # a leg drawn where only the old arm was
    mask = np.full((h, w), 255, np.uint8)
    return base, full, mask, r, body


def test_what_was_drawn_where_only_the_old_arm_was_is_not_in_the_arm_layer():
    base, full, mask, r, body = _arm_scene()
    ext = parts.layer_extent(base, full, mask, r, None, body)
    assert ext[20, 200] and ext[60, 350]  # the new arm and its shoulder
    assert not ext[200, 320]  # the leg drawn away from the body and the new arm
    outside, inside = parts.new_arm(base, full, mask, r, None, body)
    assert not (outside & r).any() and (inside <= r).all()
    assert parts.layer_extent(base, full, mask, r, None)[200, 320]  # without a split: the whole range, as before

def test_body_under_the_old_arm_is_in_the_arm_layer():
    """The old arm (20 px wide) hung in front of the torso: Ming gives the torso on both sides of
    it to the clothes. Where the redraw drew the torso again there, it is the body under the arm."""
    h, w = 400, W
    base = np.zeros((h, w, 4), np.uint8)
    base[40:400, 300:700] = (40, 40, 160, 255)
    r = np.zeros((h, w), bool)
    r[100:300, 480:500] = True
    base[r] = (250, 110, 80, 255)
    body = (base[:, :, 3] > 0) & ~r
    full = base.copy()
    full[100:300, 480:500] = (60, 60, 190, 255)  # the torso again
    full[0:30, 100:300] = (250, 110, 80, 255)  # the new arm, far away over the background
    mask = np.full((h, w), 255, np.uint8)
    outside, inside = parts.new_arm(base, full, mask, r, None, body)
    assert inside[200, 490] and inside.sum() == r.sum()
    assert outside[15, 200]


def test_clothes_next_to_the_old_arm_merely_repainted_are_not_in_the_arm_layer():
    base, full, mask, r, body = _arm_scene()
    full[100:250, 400:420] = (40, 140, 60, 255)  # MOSS repainted the clothes right next to the old arm
    ext = parts.layer_extent(base, full, mask, r, None, body)
    assert not ext[150, 410]  # tied to the old range only: the body layer shows the base there
    full[60:68, 400:410] = (250, 110, 80, 255)  # a sleeve root right next to the new arm's shoulder
    assert parts.layer_extent(base, full, mask, r, None, body)[64, 405]


def test_unchanged_pixels_of_the_old_range_are_left_to_the_layer_under_the_arms():
    base, full, mask, r, _ = _arm_scene()
    full[100:120, 380:400] = base[100:120, 380:400]  # MOSS left a bit of the base as it was
    keep = parts.under_old_arm(base, full, r)
    assert keep[110, 390] and not keep[200, 320] and not keep[60, 350]
    assert (keep <= (base[:, :, 3] == 255)).all()  # opaque only: two layers lay over byte for byte


# -- 10b D: 上げた手は髪飾りより前 ------------------------------------------------------------
def test_ornament_is_redrawn_for_a_pose_and_sits_under_the_arm_folders():
    assert "ornament" not in mingparts.POSE_KEEP_PARTS
    assert "ornament" in mingparts.UNDER_ARMS_TOP and "ornament" not in mingparts.ABOVE_ARMS
    h, w = 100, 100
    img = {k: np.zeros((h, w, 4), np.uint8) for k in ("clothes", "ornament", "right-arm", "head", "front-hair")}
    img["clothes"][50:100, 10:90, 3] = 255
    img["ornament"][0:5, 40:60, 3] = 255
    img["right-arm"][50:100, 0:10, 3] = 255
    img["head"][10:50, 30:70, 3] = 255
    img["front-hair"][5:10, 10:90, 3] = 255
    pieces = [(p, p, img[p]) for p in ("clothes", "ornament", "right-arm", "head", "front-hair")]
    for layout in ("simple", "detailed"):
        ids = [pid for pid, _, _ in mingparts.layout_layers(pieces, layout, keep={"right-arm"})]
        assert ids.index("ornament") < ids.index("right-arm") < ids.index("head")
