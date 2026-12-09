"""fix/arm-jacket (依頼 13): clothes that moved with an arm are cut out and added back as a pair, and
clothes cut from the body always show in some layer, for every pose of both arms. No GPU: the base's
and the candidates' Ming splits are made up here (bf16-10, as in test_ming_arm_clothes)."""

from __future__ import annotations

import itertools

import numpy as np
from PIL import Image

from tachiemaker import mingarms, mingparts, parts
from tachiemaker.combos import LOST_CHECK, check_project
from tachiemaker.workspace import Workspace

from test_ming_arm_clothes import COAT, ORDER, SLEEVE, SKIN, _layers, _part_layer, _picture
from test_ming_v1 import H, W, _rect


def _base_layers() -> dict[str, np.ndarray]:
    """Both arms hang; a flap of the clothes hangs from each (right x 14..20, left x 76..82)."""
    L = _layers(with_flap=True)
    _rect(L["clothes"], 50, 92, 76, 82, COAT)
    return L


def _right_layers(moved_to: bool, stray: bool = False) -> dict[str, np.ndarray]:
    """「上げる」: the right arm up (x 6..14), the flap gone from its place. ``moved_to``: the flap
    now hangs from the raised arm (x 14..22, rows 10..44). ``stray``: the redraw also drew clothes far
    from the arm (rows 100..110, x 2..10), which no layer can show."""
    L = _layers(raised=True, with_flap=True, flap="moved")
    _rect(L["clothes"], 50, 92, 76, 82, COAT)
    if moved_to:
        _rect(L["clothes"], 10, 44, 14, 22, COAT)
    if stray:
        _rect(L["clothes"], 100, 110, 2, 10, COAT)
    return L


def _left_layers() -> dict[str, np.ndarray]:
    """「腰に手」: the left arm out to the side (x 84..92, rows 30..70); its flap is gone (no moved-to)."""
    L = _layers(with_flap=True)
    L["arms"][:, 60:] = 0
    _rect(L["arms"], 30, 70, 84, 92, SLEEVE)
    _rect(L["arms"], 70, 76, 84, 92, SKIN)
    return L


def _store(tmp_path, slot: str, vid: str, L: dict[str, np.ndarray], right_half: bool) -> None:
    base = parts.load_base(tmp_path)
    vdir = parts.variant_dir(tmp_path, slot, vid)
    mask = np.zeros((H, W), np.uint8)
    if right_half:
        mask[:, 48:] = 255
    else:
        mask[:, :48] = 255
    full = _picture(L)
    full[mask == 0] = base[mask == 0]  # outside the redraw the picture is the base
    Image.fromarray(full, "RGBA").save(vdir / "full.png")
    Image.fromarray(mask, "L").save(vdir / "mask.png")
    mingarms.save_variant_run(tmp_path, slot, vid, [Image.fromarray(L[p], "RGBA") for p in ORDER],
                              {"preset": "bf16-10", "seconds": 1.0}, mingarms.ming_input(base, vdir))


def _ws(tmp_path, moved_to: bool = True, stray: bool = False, left: bool = False) -> Workspace:
    ws = Workspace.create(tmp_path, "arms", W, H)
    ws.project.ming.preset = "bf16-10"
    ws.save()
    L = _base_layers()
    Image.fromarray(_picture(L), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(L[p], "RGBA") for p in ORDER], {"seconds": 1.0, "seed": 42})
    ws.set_slot_pose("right-arm", True)
    res = ws.redraw("right-arm", None, "raise", seed=1)
    ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    _store(tmp_path, "right-arm", "up", _right_layers(moved_to, stray), right_half=False)
    if left:
        ws.set_slot_pose("left-arm", True)
        res = ws.redraw("left-arm", None, "hip", seed=1)
        ws.adopt("left-arm", "hip", "腰に手", res.job_id, 0)
        _store(tmp_path, "left-arm", "hip", _left_layers(), right_half=True)
    return ws


def _plans(tmp_path, ws) -> dict[str, mingarms.ArmPlan]:
    base = parts.load_base(tmp_path)
    return parts.arm_plans(tmp_path, ws.project, parts.slot_ranges(tmp_path, ws.project), base)


def test_clothes_that_moved_with_the_arm_are_cut_and_shown_where_they_moved(tmp_path):
    ws = _ws(tmp_path, moved_to=True)
    plan = _plans(tmp_path, ws)["right-arm"]
    assert plan.range[50:92, 14:20].all() and plan.sleeve[50:92, 14:20].all()  # cut from its place
    up = plan.layers["up"]
    assert (up[10:44, 14:22, 3] > 0).all() and (up[12:42, 15:21, :3] == COAT).all()  # and shown where it went
    assert plan.moved["up"][10:44, 14:22].any()
    assert not (up[50:92, 14:20, 3] > 0).any()  # not left at its old place


def test_clothes_without_a_moved_to_stay_in_the_body(tmp_path):
    ws = _ws(tmp_path, moved_to=False)
    plan = _plans(tmp_path, ws)["right-arm"]
    assert not plan.range[50:92, 14:20].any() and plan.kept[50:92, 14:20].all()
    assert not plan.sleeve.any()
    body = _part_layer(tmp_path, ws, "体")
    assert (body[50:92, 14:20, :3] == COAT).all() and (body[50:92, 14:20, 3] == 255).all()


def test_clothes_cut_from_the_body_show_in_every_combination(tmp_path):
    """Both arms posed, each a different way: the right flap moved, the left flap has no moved-to."""
    ws = _ws(tmp_path, moved_to=True, left=True)
    base = parts.load_base(tmp_path)
    run = mingparts.load_current(tmp_path, ws.project.ming.swap_eyes_brows)
    plans = _plans(tmp_path, ws)
    assert set(plans) == {"right-arm", "left-arm"}
    assert plans["left-arm"].kept[50:92, 76:82].all()  # the left flap stays in its place
    own = mingparts.owners(run, base[:, :, 3])
    cut = np.zeros((H, W), bool)
    for p in plans.values():
        cut |= p.range
    clothes = cut & (own != mingparts.PART_INDEX["arms"]) & (base[:, :, 3] > 0)
    clothes |= plans["right-arm"].sleeve
    assert clothes.any()
    body = mingarms.body_seen(run, base, plans)
    for rv, lv in itertools.product(plans["right-arm"].layers, plans["left-arm"].layers):
        shown = body | (plans["right-arm"].layers[rv][:, :, 3] > 0) | (plans["left-arm"].layers[lv][:, :, 3] > 0)
        if rv == "up":  # the moved flap is not at its old place with the arm up: it shows where it went
            assert (plans["right-arm"].layers["up"][10:44, 14:22, 3] > 0).all()
            need = clothes & ~plans["right-arm"].sleeve
        else:
            need = clothes
        assert not (need & ~shown).any(), (rv, lv)


def test_a_redraw_the_psd_cannot_show_gives_a_warning(tmp_path):
    ws = _ws(tmp_path, moved_to=True, stray=True)
    plan = _plans(tmp_path, ws)["right-arm"]
    assert plan.lost["up"] >= 80
    notes = mingarms.lost_notes({"right-arm": plan}, ws.project, W)
    assert notes and "上げる" in notes[0] and "PSD に出ません" in notes[0]
    item = next(i for i in check_project(tmp_path, ws.project).items if i.name == LOST_CHECK)
    assert item.ok and item.detail.startswith("注意") and "上げる" in item.detail
    assert any("PSD に出ません" in w for w in ws.export().warnings)  # the export is not stopped


def test_no_warning_when_every_pose_shows_its_redraw(tmp_path):
    ws = _ws(tmp_path, moved_to=True)
    assert mingarms.lost_notes(_plans(tmp_path, ws), ws.project, W) == []
