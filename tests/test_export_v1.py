from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage

from tachiemaker import combos, compose, export, parts, sets
from tachiemaker.backends import MockBackend
from tachiemaker.project import new_project, save_project

H, W = 128, 96


def _base_png(path):
    rng = np.random.default_rng(5)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    a[8:120, 10:86, :3] = rng.integers(0, 256, (112, 76, 3), dtype=np.uint8)
    a[8:120, 10:86, 3] = 255
    a[8:16, 10:30, 3] = rng.integers(1, 255, (8, 20), dtype=np.uint8)  # soft edge
    Image.fromarray(a, "RGBA").save(path)


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def _make(tmp_path, overlap=False):
    p = new_project("sample", W, H)
    # three slots, as in the sample set
    p.slots[:] = [s for s in p.slots if s.id in ("right-arm", "face", "legs")]
    save_project(p, tmp_path)
    src = tmp_path / "base_src.png"
    _base_png(src)
    parts.import_base(tmp_path, src, p)
    be = MockBackend()
    plan = {
        "right-arm": [("up", "上げる", _mask(4, 30, 24, 80)), ("mic", "マイク", _mask(4, 30, 30, 90))],
        "face": [("smile", "笑顔", _mask(30, 4, 66, 28)), ("surprise", "驚き", _mask(30, 4, 66, 30))],
        "legs": [("back", "片足を引く", _mask(20, 96, 76, 124))],
    }
    if overlap:
        plan["legs"] = [("back", "片足を引く", _mask(20, 26, 76, 124))]  # touches the face
    for sid, items in plan.items():
        for i, (vid, label, mask) in enumerate(items):
            res = parts.run_edit(tmp_path, p, be, sid, mask, label, seed=i, n=1)
            parts.adopt(tmp_path, p, sid, vid, label, res.job_id, 0)
    return p


def test_all_combinations_within_one_255(tmp_path):
    p = _make(tmp_path)
    report = combos.check_project(tmp_path, p)
    assert report.ok, [(i.name, i.detail) for i in report.failed()]
    assert report.combinations == 3 * 3 * 2
    result = sets.export_project(tmp_path, p)
    rec = result.record
    assert rec["combo_count"] == 18
    assert max(rec["max_rgb_diff"].values()) <= 1
    assert all(c["ok"] for c in rec["checks"])
    psd = PSDImage.open(result.set_dir / "character.psd")
    names = [l.name for l in psd]
    assert names[0] == "土台"
    assert {"右腕", "表情", "足"} <= set(names)
    for g in psd:
        if g.is_group():
            assert len([c for c in g if c.visible]) == 1  # exactly one shown per group
    m = json.loads((result.set_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in m["slots"]] == ["right-arm", "face", "legs"]
    assert m["slots"][0]["variants"][0]["id"] == "default"


def test_overlap_stops_export(tmp_path):
    p = _make(tmp_path, overlap=True)
    report = combos.check_project(tmp_path, p)
    assert not report.ok
    assert report.overlaps and report.overlaps[0].pixels > 0
    with pytest.raises(sets.ExportError) as ei:
        sets.export_project(tmp_path, p)
    assert "重なって" in str(ei.value)
    assert not (tmp_path / "exports").exists() or not any(
        (tmp_path / "exports").glob("set-*"))


def test_default_selection_psd_equals_base(tmp_path):
    p = _make(tmp_path)
    spec = sets.build_export_spec(tmp_path, p)
    ref = export.reference_state(spec, spec.default_selection())
    # the PSD is made from the cleaned base (土台のゴミ: faint pixels and specks are transparent)
    base = compose.to_image(parts.load_base(tmp_path))
    clean = compose.to_image(sets.dehaloed_base(tmp_path, p, parts.load_base(tmp_path)))  # request 10: white rim taken out (halo)
    assert max(export.max_diff_on_backgrounds(ref, clean).values()) <= 1
    raw = np.asarray(Image.open(tmp_path / "base" / "base_rgba.png").convert("RGBA"))
    gone = parts.speck_mask(tmp_path)
    assert parts.base_specks(tmp_path) == int(gone.sum())
    assert np.array_equal(np.asarray(base)[~gone], raw[~gone])  # nothing else changed


def test_export_is_reused(tmp_path):
    p = _make(tmp_path)
    a = sets.export_project(tmp_path, p)
    b = sets.export_project(tmp_path, p)
    assert not a.reused and b.reused and a.set_id == b.set_id


def test_transparent_layer_is_allowed(tmp_path):
    """A range that covers only transparent pixels still makes a valid PSD."""
    p = new_project("t", W, H)
    p.slots[:] = [p.slots[0]]
    save_project(p, tmp_path)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    a[40:100, 30:60] = (200, 50, 50, 255)
    Image.fromarray(a, "RGBA").save(tmp_path / "s.png")
    parts.import_base(tmp_path, tmp_path / "s.png", p)
    res = parts.run_edit(tmp_path, p, MockBackend(), "right-arm", _mask(2, 2, 20, 20), "x")
    parts.adopt(tmp_path, p, "right-arm", "up", "上げる", res.job_id, 0)
    out = sets.export_project(tmp_path, p)
    assert max(out.record["max_rgb_diff"].values()) <= 1
