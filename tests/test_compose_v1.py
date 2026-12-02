from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tachiemaker import compose as C

H, W = 48, 40


def _base(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    a[4:44, 6:34, :3] = rng.integers(0, 256, (40, 28, 3), dtype=np.uint8)
    a[4:44, 6:34, 3] = 255
    a[4:10, 6:12, 3] = rng.integers(1, 255, (6, 6), dtype=np.uint8)  # soft edge
    return a


def _rect(x0, y0, x1, y1) -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def _cand(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 256, (H, W, 4), dtype=np.uint8)
    c[:, :, 3] = rng.integers(0, 256, (H, W), dtype=np.uint8)
    return c


def test_inner_feather_never_leaves_mask():
    mask = _rect(10, 10, 30, 30)
    m = C.inner_feather(mask, 4)
    assert (m[mask == 0] == 0).all()
    assert (m <= mask).all()
    assert m[20, 20] >= 250 and 0 < m[10, 20] < 255


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("radius", [0, 2, 4, 9])
def test_outside_mask_is_byte_identical(seed, radius):
    base = _base(seed)
    mask = _rect(8 + seed, 12, 28, 30 + seed)
    soft = mask.copy()
    soft[14:18, 10:14] = 90  # a partly painted area
    for mk in (mask, soft):
        v = C.build_variant(base, _cand(seed + 50), mk, radius)
        outside = mk == 0
        assert v[outside].tobytes() == base[outside].tobytes()
        assert C.outside_identical(v, base, mk)


def test_rgb_candidate_keeps_base_alpha():
    base = _base()
    mask = _rect(8, 12, 28, 30)
    rgb = Image.fromarray(np.full((H, W, 3), 200, dtype=np.uint8), "RGB")
    v = C.build_variant(base, rgb, mask, 3)
    assert (v[:, :, 3] == base[:, :, 3]).all()


def test_alpha_rule():
    base = _base()
    cand = _cand(3)
    mask = _rect(8, 12, 28, 30)
    m = C.inner_feather(mask, 4)
    v = C.paste_back(base, cand, m)
    want = C.alpha_blend_formula(base[:, :, 3] / 255.0, cand[:, :, 3] / 255.0, m)
    got = v[:, :, 3] / 255.0
    assert np.abs(got - want).max() <= 1.0 / 255.0 + 1e-9


def test_size_mismatch_rejected():
    with pytest.raises(ValueError):
        C.build_variant(_base(), _cand(1), np.zeros((H + 1, W), dtype=np.uint8))


def test_overlap_detected_with_count_and_position():
    ra = C.slot_range([_rect(5, 5, 20, 20)], (H, W))
    rb = C.slot_range([_rect(18, 16, 30, 30)], (H, W))
    rc = C.slot_range([_rect(32, 32, 38, 40)], (H, W))
    found = C.find_overlaps({"a": ra, "b": rb, "c": rc})
    assert len(found) == 1
    o = found[0]
    assert (o.slot_a, o.slot_b) == ("a", "b")
    assert o.pixels == 2 * 4  # x 18..19, y 16..19
    assert o.bbox == (18, 16, 20, 20)
    assert o.first == (18, 16)
    om = C.overlap_map({"a": ra, "b": rb, "c": rc}, (H, W))
    assert int(om.sum()) == 8
    with pytest.raises(C.OverlapError) as ei:
        C.require_no_overlap({"a": ra, "b": rb})
    assert ei.value.overlaps[0].pixels == 8


def test_one_pixel_overlap_is_detected():
    a = np.zeros((H, W), dtype=bool)
    b = np.zeros((H, W), dtype=bool)
    a[3, 3] = b[3, 3] = True
    assert C.find_overlaps({"a": a, "b": b})[0].pixels == 1


def _setup():
    base = _base(7)
    masks = {
        "arm": [_rect(2, 4, 12, 24), _rect(2, 4, 16, 20)],
        "face": [_rect(16, 2, 30, 14)],
        "legs": [_rect(10, 30, 30, 46)],
    }
    ranges = {k: C.slot_range(v, (H, W)) for k, v in masks.items()}
    return base, masks, ranges


def test_hollow_base_plus_defaults_equals_base():
    base, _, ranges = _setup()
    hollow = C.hollow_base(base, ranges)
    layers = {k: C.default_layer(base, r) for k, r in ranges.items()}
    out = C.compose_combination(hollow, ranges, layers)
    cut = np.zeros((H, W), dtype=bool)
    for r in ranges.values():
        cut |= r
    # Outside every range the base is untouched; inside, defaults restore it.
    assert out.tobytes() == base.tobytes()
    assert (hollow[cut] == 0).all()
    assert hollow[~cut].tobytes() == base[~cut].tobytes()


def test_variants_in_any_combination_keep_outside_equal_to_base():
    base, masks, ranges = _setup()
    hollow = C.hollow_base(base, ranges)
    variants = {}
    for i, (slot, ms) in enumerate(masks.items()):
        variants[slot] = [
            C.make_layer(C.build_variant(base, _cand(10 * i + j), mk, 3), ranges[slot])
            for j, mk in enumerate(ms)
        ]
    cut = np.zeros((H, W), dtype=bool)
    for r in ranges.values():
        cut |= r
    for a in variants["arm"]:
        for f in variants["face"]:
            for g in variants["legs"]:
                out = C.compose_combination(hollow, ranges, {"arm": a, "face": f, "legs": g})
                assert out[~cut].tobytes() == base[~cut].tobytes()


def test_compose_refuses_overlapping_ranges():
    base = _base()
    ranges = {
        "a": C.slot_range([_rect(5, 5, 20, 20)], (H, W)),
        "b": C.slot_range([_rect(19, 19, 30, 30)], (H, W)),
    }
    with pytest.raises(C.OverlapError):
        C.compose_combination(C.hollow_base(base, ranges), ranges, {})


def test_layer_has_pixels_only_inside_range():
    base, masks, ranges = _setup()
    layer = C.make_layer(C.build_variant(base, _cand(2), masks["face"][0], 3), ranges["face"])
    assert (layer[~ranges["face"]] == 0).all()
