"""fix/ming-arm-layers (依頼 11): an arm pose is the redrawn picture split again by Ming, its arm
layer used as it is (``mingarms``); no difference, no white clearing. No GPU: the candidate's
split is made up here (or comes from a fake Ming client)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from tachiemaker import compose, mingarms, mingparts, parts, sets

from test_ming_v1 import H, W, INT8, SKIN, _rect, as_int8, base_from
from tachiemaker.workspace import Workspace

SLEEVE = (20, 20, 90)
COAT = (90, 30, 30)


def _layers(raised: bool) -> list[np.ndarray]:
    """11 int8 layers. The topwear runs under the right arm (picture left, x 20..28) and has a
    flap at x 14..20 that hangs from that arm. ``raised``: the right arm is up beside the head
    (x 6..14, rows 4..44) and the flap went with it; Ming drew the topwear under the old arm."""
    L = {p.id: np.zeros((H, W, 4), np.uint8) for p in INT8}
    _rect(L["front-hair"], 8, 22, 30, 66, (20, 60, 60))
    for x0 in (38, 52):
        _rect(L["eyes"], 26, 31, x0, x0 + 6, (200, 140, 20))
        _rect(L["eyebrows"], 19, 24, x0, x0 + 6, (30, 30, 30))
    _rect(L["mouth"], 36, 40, 44, 52, (200, 60, 60))
    _rect(L["head"], 10, 44, 34, 62, SKIN)
    _rect(L["topwear"], 44, 70, 20, 76, COAT)  # also under both arms
    if not raised:
        _rect(L["topwear"], 50, 70, 14, 20, COAT)  # the flap hanging from the right arm
    for x0 in (20, 68):
        if raised and x0 == 20:
            _rect(L["arms"], 4, 44, 6, 14, SLEEVE)
            _rect(L["arms"], 3, 4, 6, 14, SLEEVE, 120)  # Ming's soft rim (its own colour)
            continue
        _rect(L["arms"], 44, 80, x0, x0 + 8, SLEEVE)
        _rect(L["arms"], 80, 86, x0, x0 + 8, SKIN)
        _rect(L["arms"], 86, 87, x0, x0 + 8, SKIN, 100)  # soft fingertips
    _rect(L["bottomwear"], 70, 86, 30, 66, (20, 20, 120))
    _rect(L["legs"], 86, 120, 38, 58, SKIN)
    _rect(L["back-hair"], 6, 60, 26, 70, (10, 40, 40))
    _rect(L["background"], 0, H, 0, W, (255, 255, 255))
    return [L[p.id] for p in INT8]


def _ws(tmp_path) -> Workspace:
    ws = as_int8(Workspace.create(tmp_path, "arms", W, H))
    Image.fromarray(base_from(_layers(False)), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(a, "RGBA") for a in _layers(False)], {"seconds": 1.0, "seed": 42})
    ws.set_slot_pose("right-arm", True)
    res = ws.redraw("right-arm", None, "raise", seed=1)
    ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    return ws


def _picture_of(raised_layers) -> np.ndarray:
    return base_from(raised_layers)


def _split_candidate(tmp_path, ws, full_white_rim: bool = True) -> np.ndarray:
    """Give the 「上げる」 candidate a made-up Ming split and a matching full.png. Returns the full picture."""
    layers = _layers(True)
    full = _picture_of(layers)
    if full_white_rim:
        full[3, 6:14] = (255, 255, 255, 255)  # MOSS's white backdrop right at the arm's rim
    vdir = parts.variant_dir(tmp_path, "right-arm", "up")
    Image.fromarray(full, "RGBA").save(vdir / "full.png")
    base = parts.load_base(tmp_path)
    mingarms.save_variant_run(tmp_path, "right-arm", "up", [Image.fromarray(a, "RGBA") for a in layers],
                              {"preset": "int8-11", "seconds": 1.0}, mingarms.ming_input(base, vdir))
    return full


def _plan(tmp_path, ws):
    base = parts.load_base(tmp_path)
    ranges = parts.slot_ranges(tmp_path, ws.project)
    plans = parts.arm_plans(tmp_path, ws.project, ranges, base)
    return base, ranges, plans


def _body(tmp_path, ws, base, plans):
    cut = parts.layer_ranges(tmp_path, ws.project, parts.slot_ranges(tmp_path, ws.project), base, plans=plans)
    hollow = compose.hollow_base(base, cut)
    where = mingarms.fill_where(plans, (H, W))
    fill = mingarms.fill_layer(mingarms.fill(ws.ming(), base, where), (H, W))
    on = fill[:, :, 3] > 0
    hollow[on] = fill[on]
    return hollow


def test_candidate_ming_arm_is_the_pose_layer_and_its_rim_has_no_white(tmp_path):
    ws = _ws(tmp_path)
    full = _split_candidate(tmp_path, ws)
    base, ranges, plans = _plan(tmp_path, ws)
    assert list(plans) == ["right-arm"]  # 左腕 has no pose: the "diff" way (nothing changes for it)
    layer = plans["right-arm"].layers["up"]
    cand = mingarms.load_variant_run(tmp_path, "right-arm", "up")
    shape = (cand.layers["arms"][:, :, 3] >= 8) & mingparts.arm_sides(cand)["right"]
    assert np.array_equal(layer[:, :, 3] > 0, shape)  # the shape is Ming's arm, nothing else
    assert np.array_equal(layer[10:44, 6:14], full[10:44, 6:14])  # inside: the redrawn picture's colour
    rim = layer[3, 6:14]
    assert (rim[:, 3] == 120).all() and (rim[:, :3] == SLEEVE).all()  # the rim: Ming's colour and alpha
    assert not parts.backdrop_like(layer[3:4, 6:14]).any()
    seen = parts.variant_layers(tmp_path, ws.project, ranges, base)[0]
    assert np.array_equal(seen["right-arm"]["up"], layer)


def test_both_arms_off_leave_no_hole_and_the_old_arm_is_gone(tmp_path):
    ws = _ws(tmp_path)
    _split_candidate(tmp_path, ws)
    base, _, plans = _plan(tmp_path, ws)
    body = _body(tmp_path, ws, base, plans)
    plan = plans["right-arm"]
    old = (ws.ming().layers["topwear"][:, :, 3] >= 128) & plan.range & ~plan.sleeve  # the flap goes with the arm
    # 依頼 12: here Ming's topwear lies over the arm and gives the picture's colour, and the candidate still
    # shows it (it did not move with the arm): it is not cut out of the body (R5, R6); the body still shows it
    assert not plan.range[50:70, 20:28].any()
    assert (body[old][:, 3] > 0).all()  # under the old arm: Ming's topwear, no hole
    assert (body[50:70, 20:28, :3] == COAT).all()  # not the old sleeve
    assert not (body[44:50, 20:28, 3] > 0).any() or (body[44:50, 20:28, :3] == COAT).all()


def test_clothes_gone_with_the_arm_but_shown_nowhere_stay_in_the_body(tmp_path):
    """The flap is in the base's topwear and in no pose's, and no pose shows it elsewhere: 依頼 13 K1
    keeps it in its place (the moved case: test_ming_arm_jacket)."""
    ws = _ws(tmp_path)
    _split_candidate(tmp_path, ws)
    base, _, plans = _plan(tmp_path, ws)
    plan = plans["right-arm"]
    assert plan.kept[50:70, 14:20].all() and not plan.sleeve.any()
    assert not plan.range[50:70, 14:20].any()
    body = _body(tmp_path, ws, base, plans)
    assert (body[50:70, 14:20] == base[50:70, 14:20]).all()  # the body shows it, with any pose and the arm off


def test_default_looks_like_the_base(tmp_path):
    ws = _ws(tmp_path)
    _split_candidate(tmp_path, ws)
    base, _, plans = _plan(tmp_path, ws)
    body = _body(tmp_path, ws, base, plans)
    shown = compose.over(body, plans["right-arm"].layers["default"])
    r = plans["right-arm"].range
    inner = r & (ws.ming().layers["arms"][:, :, 3] >= mingarms.INNER_ALPHA) & (base[:, :, 3] >= 250)
    assert inner.sum() > 100  # 依頼 12: the arm under the topwear is no longer in the range (128 px are left)
    assert np.array_equal(shown[inner], base[inner])  # inside the arm: the base byte for byte
    diff = np.abs(shown.astype(int) - base.astype(int)).max(axis=2)
    assert diff[~r].max() == 0 and diff[r].mean() < 8  # elsewhere untouched, the rim close


def test_without_a_ming_split_the_arm_takes_the_diff_way(tmp_path):
    ws = _ws(tmp_path)
    assert mingarms.missing(tmp_path, ws.project, "right-arm") == ["up"]
    assert mingarms.NOT_YET_NOTE in ws.arm_ming_note("right-arm")
    base, ranges, plans = _plan(tmp_path, ws)
    assert plans == {}
    layers, _ = parts.variant_layers(tmp_path, ws.project, ranges, base)
    assert np.array_equal(layers["right-arm"]["default"], compose.default_layer(base, ranges["right-arm"]))
    _split_candidate(tmp_path, ws)
    assert ws.arm_ming_note("right-arm") == ""
    ws.project.ming.arm_source = "diff"  # the project setting switches the old way back on
    assert parts.arm_plans(tmp_path, ws.project, ranges, base) == {}


def test_a_changed_full_picture_or_base_needs_a_new_split(tmp_path):
    ws = _ws(tmp_path)
    full = _split_candidate(tmp_path, ws)
    assert mingarms.variant_state(tmp_path, "right-arm", "up") == "ok"
    full[0, 0] = (1, 2, 3, 255)
    Image.fromarray(full, "RGBA").save(parts.variant_dir(tmp_path, "right-arm", "up") / "full.png")
    assert mingarms.variant_state(tmp_path, "right-arm", "up") == "stale"
    assert ws.arm_ming_note("right-arm")
    _split_candidate(tmp_path, ws)
    p = mingparts.base_rgba_path(tmp_path)
    img = np.asarray(Image.open(p)).copy()
    img[0, 0] = (9, 9, 9, 255)
    Image.fromarray(img, "RGBA").save(p)
    assert mingarms.variant_state(tmp_path, "right-arm", "up") == "stale"


def test_export_and_check_with_a_ming_arm(tmp_path):
    ws = _ws(tmp_path)
    _split_candidate(tmp_path, ws)
    check = ws.run_check()
    assert check.ok, [(i.name, i.detail) for i in check.items if not i.ok]
    spec = sets.build_export_spec(tmp_path, ws.project)
    names = [it.label for it in spec.stack if it.kind == "pixel"]
    assert "右腕（固定）" not in names  # nothing of the old arm is left outside its folder


class _FakeClient:
    path = Path("ming_layer_api.json")
    workflow_sha256 = "0" * 64

    def __init__(self):
        self.sent = []

    def decompose(self, img, prompt, seed, tag="", **kw):
        self.sent.append((np.asarray(img.convert("RGBA")).copy(), prompt, seed, kw))
        return [Image.fromarray(a, "RGBA") for a in _layers(True)], 2.0

    def work_size(self, w, h):
        return w, h


class _FakeComfy:
    def _json(self, method, path, payload=None):
        return {"queue_running": [], "queue_pending": []}


def test_the_button_splits_the_picture_before_the_white_was_cleared(tmp_path):
    ws = _ws(tmp_path)
    client = _FakeClient()
    ws._ming_client = lambda preset, lora, strength: (_FakeComfy(), client)
    msg = ws.split_arm_poses("right-arm")
    assert "上げる" in msg and len(client.sent) == 1
    sent, prompt, seed, kw = client.sent[0]
    run = ws.ming()
    assert seed == 42 and kw["layers"] == 11  # the base split's seed and layer count
    vdir = parts.variant_dir(tmp_path, "right-arm", "up")
    want = mingarms.ming_input(parts.load_base(tmp_path), vdir)
    assert np.array_equal(sent[:, :, :3], want[:, :, :3])
    cand = np.asarray(Image.open(vdir / "candidate.png").convert("RGBA"))
    mask = np.asarray(Image.open(vdir / "mask.png").convert("L"))
    assert np.array_equal(sent[mask == 255, :3], cand[mask == 255, :3])  # MOSS's picture as it is, white and all
    assert mingarms.variant_state(tmp_path, "right-arm", "up") == "ok"
    assert run.run_id and ws.split_arm_poses("right-arm").startswith("この腕のポーズは")
