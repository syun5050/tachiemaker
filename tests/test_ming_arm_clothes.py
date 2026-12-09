"""fix/arm-clothes (依頼 12): clothes and ornaments Ming puts in (or faintly under) the arm layer stay
in the body. No GPU: a 10-layer (bf16-10) split and the candidate's split are made up here."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tachiemaker import compose, mingarms, mingparts, parts, sets
from tachiemaker.workspace import Workspace

from test_ming_v1 import H, W, SKIN, _rect

ORDER = mingparts.PRESETS["bf16-10"].order
SLEEVE = (20, 20, 90)
COAT = (90, 30, 30)
GREEN = (40, 160, 40)
PINK = (240, 120, 180)


def _layers(raised: bool = False, flap: str = "moved", **extra: bool) -> dict[str, np.ndarray]:
    """bf16-10 layers. Both arms hang (x 20..28 and 68..76, sleeve then a hand); the clothes run
    under them. ``raised``: the right arm is up beside the head (x 6..14) and Ming drew the clothes
    under the old arm. ``extra`` adds the cases this file tests (see the tests)."""
    L = {p: np.zeros((H, W, 4), np.uint8) for p in ORDER}
    _rect(L["front-hair"], 8, 22, 30, 66, (20, 60, 60))
    for x0 in (38, 52):
        _rect(L["eyes"], 26, 31, x0, x0 + 6, (200, 140, 20))
        _rect(L["eyebrows"], 19, 24, x0, x0 + 6, (30, 30, 30))
    _rect(L["mouth"], 36, 40, 44, 52, (200, 60, 60))
    _rect(L["head"], 10, 44, 34, 62, SKIN)
    _rect(L["clothes"], 44, 110, 20, 76, COAT)
    _rect(L["back-hair"], 6, 60, 26, 70, (10, 40, 40))
    _rect(L["background"], 0, H, 0, W, (255, 255, 255))
    for x0 in (20, 68):
        if raised and x0 == 20:
            _rect(L["arms"], 4, 44, 6, 14, SLEEVE)
            continue
        _rect(L["arms"], 44, 80, x0, x0 + 8, SLEEVE)
        _rect(L["arms"], 80, 86, x0, x0 + 8, SKIN)
    if extra.get("with_flap"):  # a flap of the clothes hanging from the right arm (x 14..20)
        if not raised:
            _rect(L["clothes"], 50, 92, 14, 20, COAT)  # joined to the clothes under the hand
        elif flap == "covered":  # the new arm lies over it in the candidate
            _rect(L["arms"], 50, 92, 14, 20, SLEEVE)
        elif flap == "ornament":  # the candidate's Ming keeps it, as another part
            _rect(L["ornament"], 50, 92, 14, 20, COAT)
    if extra.get("faint"):  # Ming's arm faintly over the clothes: next to the arm (x 28) and away (x 31..35)
        _rect(L["arms"], 60, 66, 28, 29, SLEEVE, 40)
        _rect(L["arms"], 60, 66, 31, 35, SLEEVE, 40)
        _rect(L["arms"], 80, 86, 29, 32, SKIN, 40)  # next to the hand (the "diff" way's hand zone)
    if extra.get("blob") and not raised:  # a lump Ming put in the arm layer, away from the arm
        _rect(L["arms"], 100, 105, 32, 37, SLEEVE)
    if extra.get("ornament"):  # a waist ornament next to the right arm, also in Ming's arm layer
        _rect(L["ornament"], 70, 76, 28, 32, PINK)
        if not raised:
            _rect(L["arms"], 70, 76, 28, 32, PINK)
    if extra.get("green"):  # green clothes over both arms: Ming's clothes give the colour, its arm does not
        _rect(L["clothes"], 60, 70, 20, 23, GREEN)
        _rect(L["clothes"], 60, 70, 70, 73, GREEN)
    if extra.get("strip"):  # a strip under the left hand in the base's arm layer; the candidate's Ming says ornament
        if raised:
            _rect(L["ornament"], 86, 92, 68, 74, PINK)
        else:
            _rect(L["arms"], 86, 92, 68, 74, PINK)
    return L


def _picture(L: dict[str, np.ndarray], green: bool = False) -> np.ndarray:
    """The layers composited (Ming order = top first), the background left out."""
    color = np.zeros((H, W, 3))
    alpha = np.zeros((H, W, 1))
    for pid in reversed(ORDER[:-1]):
        a = L[pid][:, :, 3:4] / 255.0
        color = L[pid][:, :, :3] / 255.0 * a + color * (1 - a)
        alpha = a + alpha * (1 - a)
    straight = np.divide(color, alpha, out=np.zeros_like(color), where=alpha > 0)
    out = np.rint(np.concatenate([straight, alpha], axis=2) * 255).astype(np.uint8)
    if green:  # the picture shows the green clothes in front of the arms
        out[60:70, 20:23, :3] = GREEN
        out[60:70, 70:73, :3] = GREEN
    return out


def _ws(tmp_path, **extra) -> Workspace:
    ws = Workspace.create(tmp_path, "arms", W, H)
    ws.project.ming.preset = "bf16-10"
    ws.save()
    L = _layers(**extra)
    Image.fromarray(_picture(L, extra.get("green", False)), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(L[p], "RGBA") for p in ORDER], {"seconds": 1.0, "seed": 42})
    ws.set_slot_pose("right-arm", True)
    res = ws.redraw("right-arm", None, "raise", seed=1)
    ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    return ws


def _candidate(tmp_path, flap: str = "moved", **extra) -> None:
    """The 「上げる」 candidate's picture, redraw mask (the left half) and made-up Ming split."""
    L = _layers(raised=True, flap=flap, **extra)
    base = parts.load_base(tmp_path)
    full = _picture(L, extra.get("green", False))
    if extra.get("with_flap") and flap == "same":  # the redraw left the flap's colour as it was
        full[50:92, 14:20] = base[50:92, 14:20]
    mask = np.zeros((H, W), np.uint8)
    mask[:, :48] = 255
    if extra.get("with_flap") and flap == "outside":
        mask[50:92, 12:20] = 0
    vdir = parts.variant_dir(tmp_path, "right-arm", "up")
    Image.fromarray(full, "RGBA").save(vdir / "full.png")
    Image.fromarray(mask, "L").save(vdir / "mask.png")
    mingarms.save_variant_run(tmp_path, "right-arm", "up", [Image.fromarray(L[p], "RGBA") for p in ORDER],
                              {"preset": "bf16-10", "seconds": 1.0}, mingarms.ming_input(base, vdir))


def _plan(tmp_path, ws) -> mingarms.ArmPlan:
    base = parts.load_base(tmp_path)
    plans = parts.arm_plans(tmp_path, ws.project, parts.slot_ranges(tmp_path, ws.project), base)
    assert "right-arm" in plans
    return plans["right-arm"]


def _part_layer(tmp_path, ws, label: str) -> np.ndarray:
    spec = sets.build_export_spec(tmp_path, ws.project)
    for it in spec.stack:
        if it.kind == "pixel" and it.label == label:
            return compose.to_rgba(it.image)
    return np.zeros((H, W, 4), np.uint8)


def test_faint_arm_over_the_clothes_is_not_the_arm_on_the_ming_way(tmp_path):
    ws = _ws(tmp_path, faint=True)
    _candidate(tmp_path, faint=True)
    plan = _plan(tmp_path, ws)
    assert not plan.range[60:66, 31:35].any()  # away from the arm: stays in the clothes
    assert plan.range[60:66, 28].all()  # right next to it: the arm's soft rim (ARM_RIM_PX)
    assert plan.range[50:60, 20:28].all()  # the arm itself


def test_faint_arm_over_the_clothes_is_not_the_arm_on_the_diff_way(tmp_path):
    ws = _ws(tmp_path, faint=True, ornament=True)
    ws.project.ming.arm_source = "diff"
    r = parts.slot_ranges(tmp_path, ws.project)["right-arm"]
    assert parts.arm_plans(tmp_path, ws.project, parts.slot_ranges(tmp_path, ws.project),
                           parts.load_base(tmp_path)) == {}
    assert not r[60:66, 31:35].any() and not r[80:86, 29:32].any()  # also in the hand zone
    assert not r[70:76, 28:32].any()  # the ornament (R4)
    assert r[50:60, 21:27].all()


def test_a_lump_away_from_the_arm_is_not_the_arm(tmp_path):
    ws = _ws(tmp_path, blob=True)
    _candidate(tmp_path, blob=True)
    plan = _plan(tmp_path, ws)
    assert not plan.range[100:105, 32:37].any()
    assert not (plan.layers["default"][100:104, 32:36, 3] > 0).any()
    assert plan.dropped["default"][0] >= 1 and plan.dropped["default"][1] >= 25
    assert plan.left[100:105, 32:37].all()  # it stays in the body


def test_ornament_pixels_never_go_to_the_arm(tmp_path):
    ws = _ws(tmp_path, ornament=True)
    _candidate(tmp_path, ornament=True)
    plan = _plan(tmp_path, ws)
    assert not plan.range[70:76, 28:32].any()
    assert not any((img[70:76, 28:32, 3] > 0).any() for img in plan.layers.values())


def test_clothes_that_really_went_away_with_no_moved_to_stay_in_the_body(tmp_path):
    """The candidate shows the flap gone but nowhere else: 依頼 13 K1 keeps it in its place (with a
    moved-to it goes with the arm: test_ming_arm_jacket)."""
    ws = _ws(tmp_path, with_flap=True)
    _candidate(tmp_path, "moved", with_flap=True)
    plan = _plan(tmp_path, ws)
    assert not plan.range[50:92, 14:20].any() and plan.kept[50:92, 14:20].all()


@pytest.mark.parametrize("case", ["covered", "outside", "ornament", "same"])
def test_clothes_a_candidate_cannot_tell_about_do_not_move_with_the_arm(tmp_path, case):
    """Hidden by the new arm, outside the redraw, kept as another part, or the same colour: not gone."""
    ws = _ws(tmp_path, with_flap=True)
    _candidate(tmp_path, case, with_flap=True)
    plan = _plan(tmp_path, ws)
    assert not plan.sleeve[50:92, 14:20].any()
    assert not plan.range[50:92, 14:20].any()


def test_clothes_whose_colour_ming_gives_stay_in_the_body(tmp_path):
    """R5: the "ming" way (右腕) and an arm with no pose (左腕, its own part layer)."""
    ws = _ws(tmp_path, green=True)
    _candidate(tmp_path, green=True)
    plan = _plan(tmp_path, ws)
    assert not plan.range[60:70, 20:23].any() and plan.left[60:70, 20:23].all()
    assert plan.range[60:70, 24:28].all()  # the rest of the arm
    left = _part_layer(tmp_path, ws, mingparts.SLOT_DEFS["left-arm"].label)
    assert not (left[60:70, 70:73, 3] > 0).any() and (left[60:70, 73:76, 3] > 0).all()
    body = _part_layer(tmp_path, ws, "体")
    assert (body[60:70, 70:73, :3] == GREEN).all() and (body[60:70, 70:73, 3] == 255).all()


def test_pixels_another_split_gives_to_another_part_stay_in_the_body(tmp_path):
    """R6: the candidate of the right arm sees the strip by the left arm unchanged and calls it an ornament."""
    ws = _ws(tmp_path, strip=True)
    _candidate(tmp_path, strip=True)
    assert mingarms.other_splits_not_arm(tmp_path, ws.project, parts.load_base(tmp_path))[86:92, 68:74].all()
    left = _part_layer(tmp_path, ws, mingparts.SLOT_DEFS["left-arm"].label)
    assert not (left[86:92, 68:74, 3] > 0).any() and (left[50:60, 69:75, 3] > 0).all()
    body = _part_layer(tmp_path, ws, "体")
    assert (body[86:92, 68:74, :3] == PINK).all() and (body[86:92, 68:74, 3] == 255).all()
