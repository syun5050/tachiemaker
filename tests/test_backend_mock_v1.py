from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tachiemaker import compose, parts
from tachiemaker.backends import BackendError, EditRequest, MockBackend
from tachiemaker.project import load_project, new_project, save_project

H, W = 64, 48


def _png(path, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    Image.fromarray(a, "RGB").save(path)


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


@pytest.fixture
def proj(tmp_path):
    p = new_project("t", W, H)
    save_project(p, tmp_path)
    src = tmp_path / "src.png"
    _png(src)
    parts.import_base(tmp_path, src, p)
    return tmp_path, p


def test_mock_is_deterministic_and_changes_only_mask():
    b = MockBackend()
    base = Image.fromarray(np.random.default_rng(0).integers(0, 256, (H, W, 4), dtype=np.uint8), "RGBA")
    req = EditRequest(base=base, mask=_mask(8, 8, 30, 30), prompt="右腕を上げる", seed=3, n=2)
    a, c = b.edit(req), b.edit(req)
    assert [x.tobytes() for x in a] == [x.tobytes() for x in c]
    assert a[0].tobytes() != a[1].tobytes()
    out = np.asarray(a[0])
    m = np.asarray(req.mask) == 0
    assert out[m].tobytes() == np.asarray(base)[m].tobytes()
    assert not np.array_equal(out[~m], np.asarray(base)[~m])


def test_mock_errors():
    b = MockBackend()
    base = Image.new("RGBA", (W, H))
    with pytest.raises(BackendError):
        b.edit(EditRequest(base=base, mask=_mask(0, 0, 0, 0), prompt="x"))
    with pytest.raises(BackendError):
        b.edit(EditRequest(base=base, mask=Image.new("L", (W + 1, H), 255), prompt="x"))
    with pytest.raises(BackendError):
        b.edit(EditRequest(base=base, mask=_mask(1, 1, 5, 5), prompt="x", lora="nope.safetensors"))


def test_edit_pasteback_adopt(proj):
    folder, p = proj
    base = parts.load_base(folder)
    res = parts.run_edit(folder, p, MockBackend(), "right-arm", _mask(4, 4, 24, 40), "上げる", seed=1, n=3)
    assert len(res.previews) == 3
    mask = np.asarray(_mask(4, 4, 24, 40))
    out = np.asarray(res.previews[1])
    assert out[mask == 0].tobytes() == base[mask == 0].tobytes()
    meta = parts.adopt(folder, p, "right-arm", "up", "上げる", res.job_id, 1)
    assert meta["seed"] == 1 and meta["prompt"] == "上げる" and meta["model"] == "mock-v1"
    q = load_project(folder)
    assert [v.id for v in q.slot("right-arm").variants] == ["default", "up"]
    full = np.asarray(Image.open(folder / "slots/right-arm/up/full.png"))
    assert full.tobytes() == out.tobytes()


def test_failed_backend_leaves_no_job(proj):
    folder, p = proj

    class Broken(MockBackend):
        def edit(self, req):
            raise BackendError("接続できません")

    with pytest.raises(BackendError):
        parts.run_edit(folder, p, Broken(), "face", _mask(2, 2, 10, 10), "x")
    assert not (folder / "jobs").exists()


def test_rebuild_layers_stops_on_overlap(proj):
    folder, p = proj
    r1 = parts.run_edit(folder, p, MockBackend(), "right-arm", _mask(4, 4, 24, 40), "a")
    parts.adopt(folder, p, "right-arm", "up", "上げる", r1.job_id, 0)
    r2 = parts.run_edit(folder, p, MockBackend(), "face", _mask(20, 30, 40, 50), "b")
    parts.adopt(folder, p, "face", "smile", "笑顔", r2.job_id, 0)
    with pytest.raises(compose.OverlapError) as ei:
        parts.rebuild_layers(folder, p)
    assert ei.value.overlaps[0].pixels == 4 * 10
