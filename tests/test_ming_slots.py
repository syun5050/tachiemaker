"""Slots that follow the Ming parts (polish-ming-slots tasks 3-6), no GPU."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from PIL import Image

from tachiemaker import compose, mingparts, parts
from tachiemaker.workspace import Workspace

from test_ming_v1 import H, W, as_int8, base_from, make_ws, ming_layers


def _paint(y0, y1, x0, x1) -> Image.Image:
    m = np.zeros((H, W), np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def _use(ws, slot_id, mask=None, vid="v1"):
    res = ws.redraw(slot_id, mask, "x", seed=1)
    ws.adopt(slot_id, vid, "差分" + vid, res.job_id, 0)
    return res


MING_IDS = [d.id for d in mingparts.slot_table("int8-11") if d.how != "paint"]


def test_split_sets_up_the_table_slots_in_order(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    assert [s.id for s in ws.project.slots] == [d.id for d in mingparts.slot_table("int8-11")]
    assert ws.project.slot("legs").label == "脚" and ws.project.slot("head").label == "顔（肌）"
    assert all(ws.ming_handles(s) for s in MING_IDS) and not ws.ming_handles("accessory")


def test_unused_slots_have_no_range(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ranges = parts.slot_ranges(tmp_path, ws.project)
    assert not any(r.any() for r in ranges.values())
    _use(ws, "eyes")
    ranges = parts.slot_ranges(tmp_path, ws.project)
    assert ranges["eyes"].any() and not ranges["eyebrows"].any() and not ranges["topwear"].any()


def test_every_ming_slot_used_ranges_never_overlap_and_outside_is_the_base(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    # 12 px here: the grown parts fight a lot (the tiny face keeps 0, or no skin would be left)
    ws.project.slot_grow_px = {s: 0 if s in ("eyes", "eyebrows", "mouth") else 128 for s in MING_IDS}
    ws.save()
    for sid in MING_IDS:
        _use(ws, sid)
    ranges = parts.slot_ranges(tmp_path, ws.project)
    assert all(ranges[s].any() for s in MING_IDS)
    assert compose.find_overlaps(ranges) == []
    base = parts.load_base(tmp_path)
    for sid in MING_IDS:
        vdir = parts.variant_dir(tmp_path, sid, "v1")
        full = compose.to_rgba(Image.open(vdir / "full.png"))
        assert compose.outside_identical(full, base, compose.to_mask(Image.open(vdir / "mask.png")))
    # all 2^10 combinations are slow; the PSD of a few used slots is checked in test_ming_flow_to_parts_psd


def test_grown_part_stays_out_of_other_used_shapes(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.project.slot_grow_px = {"topwear": 128, "bottomwear": 128}
    ws.save()
    _use(ws, "topwear")
    alone = parts.slot_ranges(tmp_path, ws.project)["topwear"]
    assert alone[72, 40]  # grows into the (unused) skirt
    _use(ws, "bottomwear")  # now the skirt is used: topwear backs off its shape
    ranges = parts.slot_ranges(tmp_path, ws.project)
    run = ws.ming()
    shapes = mingparts.slot_shapes(run, parts.load_base(tmp_path)[:, :, 3])
    assert not (ranges["topwear"] & shapes["bottomwear"]).any()
    assert not (ranges["bottomwear"] & shapes["topwear"]).any()
    assert ws.run_check().ok  # the adopted topwear variant is cut to its new range, no stop


def test_contested_pixels_go_to_the_nearer_shape_then_ming_order():
    a = np.zeros((1, 9), bool)
    b = np.zeros((1, 9), bool)
    a[0, 0] = True
    b[0, 6] = True
    want = np.full((1, 9), 255, np.uint8)
    out = mingparts.resolve_ranges({"topwear": want, "bottomwear": want},
                                   {"topwear": a, "bottomwear": b}, ["topwear", "bottomwear"])
    assert list(np.nonzero(out["topwear"][0])[0]) == [0, 1, 2, 3]  # 3 is a tie: topwear is in front
    assert list(np.nonzero(out["bottomwear"][0])[0]) == [4, 5, 6, 7, 8]
    assert not ((out["topwear"] > 0) & (out["bottomwear"] > 0)).any()


def test_growth_follows_picture_width_and_project_value():
    from tachiemaker.project import new_project

    p = new_project("x", 1024, 1024)
    assert parts.grows(p, 1024)["topwear"] == 8 and parts.grows(p, 512)["topwear"] == 4
    p.slot_grow_px = {"topwear": 20}
    assert parts.grows(p, 2048)["topwear"] == 40 and parts.grows(p, 1024)["legs"] == 8
    with pytest.raises(ValueError):
        new_project("x", 8, 8, slot_grow_px={"topwear": 999})


def test_painted_addition_is_kept_and_a_collision_stops(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    res = _use(ws, "right-arm", _paint(30, 40, 4, 12))  # a raised arm, beside the head
    assert (parts.variant_dir(tmp_path, "right-arm", "v1") / "painted.png").is_file()
    assert parts.slot_ranges(tmp_path, ws.project)["right-arm"][35, 6]
    assert res.job_id
    _use(ws, "back-hair")
    with pytest.raises(ValueError, match="左腕.*後ろ髪"):  # painting over the used back hair's shape
        ws.redraw("left-arm", _paint(30, 40, 26, 40), "x")


def test_old_project_yaml_opens_and_keeps_old_face_and_legs(tmp_path):
    ws = make_ws(tmp_path, split=False)
    assert [s.id for s in ws.project.slots] == ["right-arm", "left-arm", "face", "legs", "accessory"]
    _use(ws, "face", _paint(30, 40, 40, 56))
    _use(ws, "legs", _paint(90, 110, 40, 56))
    data = yaml.safe_load((tmp_path / "project.yaml").read_text("utf-8"))
    data.pop("slot_grow_px", None)  # written by the older version
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
    ws = Workspace.open(tmp_path)
    ws.store_split([Image.fromarray(a, "RGBA") for a in ming_layers(True)], {"seconds": 1.0})
    ids = [s.id for s in ws.project.slots]
    assert "face" in ids and ids.count("legs") == 1
    assert ws.project.slot("legs").label == mingparts.LEGACY_LEGS_LABEL
    assert not ws.ming_handles("legs") and not ws.ming_handles("face")
    before = compose.to_mask(Image.open(parts.variant_dir(tmp_path, "legs", "v1") / "mask.png")) > 0
    assert np.array_equal(parts.slot_ranges(tmp_path, ws.project)["legs"], before)
    assert ws.run_check().ok


def test_old_project_without_variants_switches_to_ming(tmp_path):
    ws = make_ws(tmp_path, split=False)
    ws.store_split([Image.fromarray(a, "RGBA") for a in ming_layers(True)], {})
    assert "face" not in [s.id for s in ws.project.slots]
    assert ws.project.slot("legs").label == "脚" and ws.ming_handles("legs")


def test_without_ming_the_five_old_slots_stay_painted(tmp_path):
    ws = make_ws(tmp_path, split=False)
    assert [s.label for s in ws.project.slots] == ["右腕", "左腕", "表情", "足", "小物"]
    assert not any(ws.ming_handles(s.id) for s in ws.project.slots)
    with pytest.raises(ValueError, match="マスク"):
        ws.redraw("legs", None, "x")
    _use(ws, "legs", _paint(90, 110, 40, 56))
    r = parts.slot_ranges(tmp_path, ws.project)
    assert r["legs"].sum() == 20 * 16 and not r["right-arm"].any()


def test_empty_part_needs_painting(tmp_path):
    layers = ming_layers(True)
    layers[mingparts.PART_INDEX["back-hair"]][:] = 0  # Ming found no back hair
    ws = as_int8(Workspace.create(tmp_path, "m", W, H))
    Image.fromarray(base_from(layers), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(a, "RGBA") for a in layers], {})
    with pytest.raises(ValueError, match="後ろ髪"):
        ws.redraw("back-hair", None, "x")


def test_brow_under_the_front_hair_stays_the_brows(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "front-hair")
    _use(ws, "eyebrows")
    _use(ws, "eyes")
    r = parts.slot_ranges(tmp_path, ws.project)
    assert r["eyebrows"][20:23, 39:43].all()  # rows 19..21 are under the front hair
    assert not r["front-hair"][20:23, 39:43].any()
    rows = np.nonzero(r["eyebrows"][:, 40])[0]
    assert rows.min() == 19  # the growth up does not take the front hair
    assert compose.find_overlaps(r) == [] and ws.run_check().ok


def test_saved_variant_files_are_not_rewritten_when_a_range_shrinks(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.project.slot_grow_px = {"topwear": 128}
    ws.save()
    _use(ws, "topwear")
    vdir = parts.variant_dir(tmp_path, "topwear", "v1")
    before = {n: (vdir / n).read_bytes() for n in ("mask.png", "full.png", "candidate.png")}
    _use(ws, "bottomwear")
    ws.export()
    assert {n: (vdir / n).read_bytes() for n in before} == before


# -- task 4: left and right arm -------------------------------------------------------
def _run_with_arms(*rects, size=(64, 96)) -> mingparts.MingRun:
    h, w = size
    layers = {p.id: np.zeros((h, w, 4), np.uint8) for p in mingparts.PARTS}
    layers["head"][4:20, 26:38] = (250, 220, 200, 255)
    for y0, y1, x0, x1 in rects:
        layers["arms"][y0:y1, x0:x1] = (20, 20, 90, 255)
    return mingparts.MingRun("t", None, {}, layers)  # type: ignore[arg-type]


def test_two_arm_pieces_are_right_and_left():
    run = _run_with_arms((20, 60, 4, 10), (30, 50, 50, 56))
    right, left = mingparts.split_arms(run)
    assert right[30, 6] and not right[35, 52] and left[35, 52] and not (right & left).any()
    sides = mingparts.arm_sides(run)
    assert sides["right"][40, 8] and sides["left"][40, 54]


def test_one_arm_piece_falls_back_to_the_centre_line():
    run = _run_with_arms((20, 60, 4, 10), (30, 50, 50, 56), (30, 34, 10, 50))  # arms joined in front
    assert mingparts.split_arms(run) is None
    sides = mingparts.arm_sides(run)
    cx = mingparts.body_center_x(run)
    assert sides["right"][32, int(cx) - 2] and sides["left"][32, int(cx) + 2]


def test_a_tiny_second_piece_also_falls_back():
    run = _run_with_arms((10, 60, 4, 14), (30, 32, 50, 52))  # 4 px vs 500 px: under 15 %
    assert mingparts.split_arms(run) is None


def test_small_pieces_join_the_nearer_arm():
    run = _run_with_arms((20, 60, 4, 10), (20, 60, 50, 56), (62, 64, 52, 54), (62, 64, 6, 8))
    right, left = mingparts.split_arms(run)
    assert left[63, 53] and right[63, 7]


def test_psd_has_right_and_left_arm_layers(tmp_path):
    from psd_tools import PSDImage

    ws = make_ws(tmp_path, mouth=True)
    _use(ws, "eyes")
    psd = PSDImage.open(ws.export().set_dir / "character.psd")
    names = [l.name for l in psd]
    assert "右腕" in names and "左腕" in names and "腕" not in names
    assert not psd[names.index("右腕")].is_group()
    _use(ws, "right-arm")  # now 右腕 is a folder; what is left of the arm part is 右腕（固定） or nothing
    psd = PSDImage.open(ws.export().set_dir / "character.psd")
    names = [l.name for l in psd]
    assert psd[names.index("右腕")].is_group() and not psd[names.index("左腕")].is_group()
    assert len(names) == len(set(names))
    assert names.index("体") < names.index("左腕") < names.index("顔（肌）")  # the arms are in front of the clothes (体)


# -- task 5: fixes and the colour view -------------------------------------------------------
def _box(y0, y1, x0, x1) -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_fix_changes_owners_ranges_and_psd(tmp_path):
    from psd_tools import PSDImage

    ws = make_ws(tmp_path, mouth=True)
    k_legs, k_skirt = mingparts.PART_INDEX["legs"], mingparts.PART_INDEX["bottomwear"]
    base = parts.load_base(tmp_path)
    assert (mingparts.owners(ws.ming(), base[:, :, 3])[88:92, 40:56] == k_legs).all()
    msg = ws.fix_parts("bottomwear", Image.fromarray(np.where(_box(86, 92, 38, 58), 255, 0).astype(np.uint8)))
    assert "スカート" in msg
    own = mingparts.owners(ws.ming(), base[:, :, 3])
    assert (own[86:92, 38:58] == k_skirt).all()
    _use(ws, "bottomwear")
    assert parts.slot_ranges(tmp_path, ws.project)["bottomwear"][86:92, 38:58].all()
    _use(ws, "legs")
    r = parts.slot_ranges(tmp_path, ws.project)
    assert not r["legs"][86:92, 38:58].any()
    assert ws.run_check().ok
    psd = PSDImage.open(ws.export().set_dir / "character.psd")
    assert [l.name for l in psd].count("脚") == 1


def test_fix_survives_a_new_split_but_not_another_base(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.fix_parts("head", Image.fromarray(np.where(_box(8, 12, 30, 40), 255, 0).astype(np.uint8)))
    ws.store_split([Image.fromarray(a, "RGBA") for a in ming_layers(True)], {"seconds": 2.0})  # split again
    run = ws.ming()
    assert "head" in run.fixes and mingparts.fixed_pixels(run) == 40
    sha = parts.base_rgba_sha(tmp_path)
    assert mingparts.load_fixes(tmp_path, sha, (H, W)) and not mingparts.load_fixes(tmp_path, "0" * 64, (H, W))
    b = base_from(ming_layers(True))
    b[:, :, :3] = 255 - b[:, :, :3]
    Image.fromarray(b, "RGBA").save(tmp_path / "b.png")
    ws.import_base(tmp_path / "b.png", replace=True)  # ming/ (with the fixes) is put away
    ws.store_split([Image.fromarray(a, "RGBA") for a in ming_layers(True)], {})
    assert ws.ming().fixes == {}


def test_later_fix_wins_and_transparent_pixels_stay_empty(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.fix_parts("topwear", Image.fromarray(np.where(_box(50, 60, 30, 40), 255, 0).astype(np.uint8)))
    ws.fix_parts("legs", Image.fromarray(np.where(_box(55, 60, 30, 40) | _box(0, 3, 0, 3), 255, 0)
                                         .astype(np.uint8)))
    base = parts.load_base(tmp_path)
    own = mingparts.owners(ws.ming(), base[:, :, 3])
    assert (own[55:60, 30:40] == mingparts.PART_INDEX["legs"]).all()
    assert (own[50:55, 30:40] == mingparts.PART_INDEX["topwear"]).all()
    assert base[1, 1, 3] == 0 and own[1, 1] == -1
    ws.clear_fixes()
    assert ws.ming().fixes == {}


def test_fix_moves_an_eye_pixel_and_sets_an_arm_side(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    ws.fix_parts("head", Image.fromarray(np.where(_box(26, 31, 38, 41), 255, 0).astype(np.uint8)))
    ws.fix_parts("left-arm", Image.fromarray(np.where(_box(60, 62, 20, 28), 255, 0).astype(np.uint8)))
    _use(ws, "eyes")
    r = parts.slot_ranges(tmp_path, ws.project)
    assert not r["eyes"][26:31, 38:41].any() and r["eyes"][26:31, 41:44].all()
    assert mingparts.arm_sides(ws.ming())["left"][60:62, 20:28].all()


def test_colour_view_marks_every_part(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    view = np.asarray(ws.part_overlay())
    assert view.shape == (H, W, 3)
    base = parts.load_base(tmp_path)
    assert tuple(view[1, 1]) == (255, 255, 255)  # transparent: white, no colour
    own = mingparts.owner_map(ws.ming(), base[:, :, 3])
    assert set(np.unique(own)) >= {mingparts.FIX_PARTS.index(p) for p in ("front-hair", "legs", "right-arm",
                                                                          "left-arm")}
    assert "後ろ髪" in mingparts.overlay_legend()
    with pytest.raises(ValueError, match="パーツに分ける"):
        make_ws(tmp_path / "n", split=False).part_overlay()


def _fn(app, name):
    return next(f.fn for f in app.fns.values() if f.name == name)


def _stroke(box: np.ndarray) -> dict:
    layer = np.zeros((H, W, 4), np.uint8)
    layer[box, 3] = 180
    return {"background": None, "layers": [Image.fromarray(layer, "RGBA")], "composite": None}


def test_screen_fix_brush_on_a_mock_split(tmp_path):
    pytest.importorskip("gradio")
    from tachiemaker import ui

    ws = make_ws(tmp_path, mouth=True)
    app = ui.build_app(ws)
    view, ed = _fn(app, "do_fix_refresh")()
    assert view.size == (W, H) and ed["value"]["background"] is not None
    new_view, _, msg = _fn(app, "do_fix")("bottomwear", _stroke(_box(86, 92, 38, 58)))
    assert "「スカート」にしました" in msg
    assert np.asarray(new_view)[88, 45].tolist() != np.asarray(view)[88, 45].tolist()
    assert (tmp_path / "ming" / "fixes" / "bottomwear.png").is_file()
    assert "スカート" in _fn(app, "fix_button_label")("bottomwear")["value"]
    _, _, msg = _fn(app, "do_fix_clear")()
    assert "消しました" in msg and ws.ming().fixes == {}


# -- task 6: the パーツ作成 tab ---------------------------------------------------------------
def test_screen_select_range_redraw_adopt_export_on_a_mock_split(tmp_path):
    pytest.importorskip("gradio")
    from tachiemaker import ui

    ws = make_ws(tmp_path, mouth=True)
    app = ui.build_app(ws)
    img, slider, box, note = _fn(app, "do_slot_select")("topwear")
    red = np.asarray(img)
    assert red[60, 40, 0] > red[60, 40, 2] + 80  # 上着 (dark blue) shows in red at once
    assert red[100, 45].tolist() == [250, 220, 200]  # 脚 is not in the range
    assert slider["visible"] is True and slider["value"] == 8 and box["open"] is False
    assert "画素" in note
    img2, msg = _fn(app, "do_grow")("topwear", 64)
    assert ws.project.slot_grow_px["topwear"] == 64 and "64" in msg
    assert not np.array_equal(np.asarray(img2), red)  # wider
    assert np.asarray(img2)[60, 28].tolist() != red[60, 28].tolist()  # just left of 上着 (x 30)
    _, slider, box, _ = _fn(app, "do_slot_select")("accessory")
    assert slider["visible"] is False and box["open"] is True  # painted slot: the paint box opens
    empty = {"background": None, "layers": [], "composite": None}
    shown, job, _, _, msg = _fn(app, "do_run")("topwear", empty, "赤い上着", 0, 2)
    assert len(shown) == 2 and "候補を 2 枚" in msg
    _, _, msg = _fn(app, "do_adopt")("topwear", "red", "赤", job, 1)
    assert "採用しました" in msg
    choices = _fn(app, "do_slot_marks")("topwear")["choices"]
    assert ("● 上着（topwear）", "topwear") in choices and ("前髪（front-hair）", "front-hair") in choices
    rows, msg = _fn(app, "do_check")()
    names = {r[0]: r for r in rows}
    assert names["パーツの手直し"][2] == "0 画素" and names["顔パス"][2] == "なし"
    assert "合格" in msg and "不合格" not in msg
    folder, files, _, msg = _fn(app, "do_export")()
    assert folder and "書き出しました" in msg
