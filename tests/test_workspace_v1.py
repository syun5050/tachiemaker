"""The 4 tabs end to end with the mock backend (R7.3). No GPU, no browser."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tachiemaker import compose
from tachiemaker.workspace import Workspace, mask_from_editor

H, W = 96, 72


def _src(path):
    rng = np.random.default_rng(2)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    a[6:90, 8:64, :3] = rng.integers(0, 256, (84, 56, 3), dtype=np.uint8)
    a[6:90, 8:64, 3] = 255
    Image.fromarray(a, "RGBA").save(path)


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def test_four_tabs_to_the_end(tmp_path):
    ws = Workspace.create(tmp_path, "demo", W, H)
    # Tab 1: base picture, backgrounds, backend and LoRA
    _src(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    assert ws.base_preview("白").size == (W, H)
    assert ws.base_preview("市松").size == (W, H)
    with pytest.raises(Exception, match="見つからない"):
        ws.cut_background()
    loras = ws.list_loras()
    ws.set_style(loras[0], 0.8)
    with pytest.raises(Exception):
        ws.set_style("missing.safetensors", 0.5)
    # Tab 2: mask, redraw, adopt, overlap view
    plan = {
        "right-arm": ("up", "上げる", _mask(2, 20, 20, 70)),
        "face": ("smile", "笑顔", _mask(24, 2, 52, 22)),
        "legs": ("back", "片足を引く", _mask(14, 74, 56, 94)),
    }
    for sid, (vid, label, mask) in plan.items():
        res = ws.redraw(sid, mask, label, seed=1, n=2)
        assert len(res.previews) == 2
        ws.adopt(sid, vid, label, res.job_id, 1)
    img, texts = ws.overlap_view()
    assert img.size == (W, H) and texts == []
    # Tab 3: preview for every combination, check
    for a in ("default", "up"):
        for b in ("default", "smile"):
            for c in ("default", "back"):
                sel = {"right-arm": a, "face": b, "legs": c}
                assert ws.preview(sel, "黒").size == (W, H)
    report = ws.run_check()
    assert report.ok and report.combinations == 2 * 2 * 2 * 1 * 1
    # Tab 4: export
    result = ws.export()
    assert max(result.record["max_rgb_diff"].values()) <= 1
    # R7.2: reopening restores the state
    again = Workspace.open(tmp_path)
    assert [v.id for v in again.project.slot("face").variants] == ["default", "smile"]
    assert again.export().reused


def test_overlap_is_shown_in_red_and_blocks_preview(tmp_path):
    ws = Workspace.create(tmp_path, "demo", W, H)
    _src(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    for sid, vid, mask in (("right-arm", "up", _mask(2, 20, 30, 70)), ("face", "smile", _mask(24, 2, 52, 30))):
        res = ws.redraw(sid, mask, "x")
        ws.adopt(sid, vid, vid, res.job_id, 0)
    img, texts = ws.overlap_view()
    assert texts and "重なって" in texts[0]
    assert (np.asarray(img)[22:30, 24:30] == (255, 0, 0)).all()
    with pytest.raises(compose.OverlapError):
        ws.preview()


def test_mask_from_editor_variants():
    painted = np.zeros((H, W, 4), dtype=np.uint8)
    painted[10:20, 10:20, 3] = 255
    m = mask_from_editor({"background": None, "layers": [Image.fromarray(painted, "RGBA")], "composite": None})
    assert np.asarray(m)[15, 15] == 255 and np.asarray(m)[0, 0] == 0
    with pytest.raises(ValueError):
        mask_from_editor({"layers": [Image.fromarray(np.zeros((H, W, 4), np.uint8), "RGBA")]})
    with pytest.raises(ValueError):
        mask_from_editor(_mask(1, 1, 5, 5), size=(W + 1, H))
    with pytest.raises(ValueError):
        mask_from_editor(None)


def test_import_follows_the_picture_size_until_parts_exist(tmp_path):
    ws = Workspace.create(tmp_path, "demo", 40, 50)  # not the picture's size
    _src(tmp_path / "in.png")
    info = ws.import_base(tmp_path / "in.png")
    assert info["canvas_changed"] and ws.canvas_size() == (W, H)
    assert Workspace.open(tmp_path).canvas_size() == (W, H)
    res = ws.redraw("face", _mask(24, 2, 52, 22), "x")
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    Image.new("RGBA", (W * 2, H * 2), (1, 2, 3, 255)).save(tmp_path / "big.png")
    with pytest.raises(ValueError, match="差し替える"):  # parts exist: ask first, change nothing
        ws.import_base(tmp_path / "big.png")
    assert ws.canvas_size() == (W, H)
    ws.import_base(tmp_path / "big.png", replace=True)  # parts put away, canvas follows
    assert ws.canvas_size() == (W * 2, H * 2)


def test_free_port_is_picked_and_busy_port_is_explained():
    import socket

    from tachiemaker.ui import pick_port, port_free

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert not port_free(busy)
        with pytest.raises(OSError, match="使用中"):
            pick_port(busy)
    assert port_free(pick_port(None))
