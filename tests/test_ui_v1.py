"""UI wiring checks that run in-process (no browser, no GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

gr = pytest.importorskip("gradio")

from tachiemaker import parts, ui  # noqa: E402
from tachiemaker.workspace import Workspace  # noqa: E402

H, W = 96, 72


def _src(path, seed=2):
    rng = np.random.default_rng(seed)
    a = np.full((H, W, 3), 255, dtype=np.uint8)
    a[6:90, 8:64] = rng.integers(0, 256, (84, 56, 3), dtype=np.uint8)
    Image.fromarray(a, "RGB").save(path)


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def _fn(app, name):
    return next(f.fn for f in app.fns.values() if f.name == name)


@pytest.fixture
def ws(tmp_path):
    w = Workspace.create(tmp_path, "demo", W, H)
    _src(tmp_path / "in.png")
    w.import_base(tmp_path / "in.png")
    return w


def test_app_builds_with_four_tabs(ws):
    app = ui.build_app(ws)
    tabs = [b.label for b in app.blocks.values() if isinstance(b, gr.Tab)]
    assert tabs == ["基準絵", "パーツ作成", "組み合わせ", "書き出し"]


def test_pydantic_error_is_one_japanese_line(ws):
    app = ui.build_app(ws)
    _, msg = _fn(app, "do_add_slot")("Hat", "帽子")
    assert msg.startswith("できません: スロット ID 'Hat'")
    assert "validation error" not in msg and "pydantic" not in msg


def test_pick_then_adopt_uses_the_picked_candidate(ws):
    app = ui.build_app(ws)
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔", n=3)
    evt = gr.SelectData(None, {"index": 2, "value": None, "selected": True})
    idx, note = _fn(app, "do_pick")(evt)
    assert idx == 2 and "3 枚目" in note
    _, ovtxt, msg = _fn(app, "do_adopt")("face", "smile", "笑顔", res.job_id, idx)
    assert "採用しました" in msg and ovtxt == "重なりなし"
    full = np.asarray(Image.open(ws.folder / "slots/face/smile/full.png"))
    assert full.tobytes() == np.asarray(res.previews[2]).tobytes()


def test_tab_refresh_lists_new_variants_and_hides_spare_dropdowns(ws):
    app = ui.build_app(ws)
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔")
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    out = _fn(app, "do_layout")(*(["default"] * 5 + [None] * (ui.MAX_SLOTS - 5)))
    face = out[2]
    assert [c[1] for c in face["choices"]] == ["default", "smile"]
    assert all(u["visible"] is False for u in out[5:])


def test_empty_mask_and_missing_prompt_are_refused(ws):
    app = ui.build_app(ws)
    run = _fn(app, "do_run")
    empty = {"background": None, "layers": [Image.new("RGBA", (W, H))], "composite": None}
    assert run("face", empty, "笑顔", 0, 1)[-1].startswith("できません")
    painted = np.zeros((H, W, 4), dtype=np.uint8)
    painted[5:20, 20:40, 3] = 150
    ed = {"background": None, "layers": [Image.fromarray(painted, "RGBA")], "composite": None}
    assert "指示文" in run("face", ed, "  ", 0, 1)[-1]
    out = run("face", ed, "笑顔", 0, 2)
    assert len(out[0]) == 2 and out[-1] == "候補を 2 枚作りました"


def test_replacing_the_base_asks_then_puts_old_results_away(ws, tmp_path):
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔")
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    assert ws.run_check().ok
    _src(tmp_path / "in2.png", seed=9)
    from tachiemaker.workspace import NeedsConfirm

    with pytest.raises(NeedsConfirm, match="差分 1 件"):
        ws.import_base(tmp_path / "in2.png")  # asks first; nothing changes
    assert [v.id for v in ws.project.slot("face").variants] == ["default", "smile"]
    info = ws.import_base(tmp_path / "in2.png", replace=True)
    assert "差分 1 件" in info["moved"]
    archive = Path(info["archive"])
    assert (archive / "slots" / "face" / "smile" / "full.png").is_file() and (archive / "base").is_dir()
    assert [v.id for v in ws.project.slot("face").variants] == ["default"]
    assert ws.run_check().ok
    with pytest.raises(ValueError, match="前の基準絵"):  # a candidate made on the old picture
        ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔")  # remaking is allowed
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    assert ws.run_check().ok


def test_reimporting_the_same_base_keeps_variants(ws, tmp_path):
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔")
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    ws.import_base(tmp_path / "in.png")
    assert not parts.is_stale(ws.folder)


def test_cut_background_refused_after_parts(ws):
    class Fake:
        def estimate(self, rgb):
            return np.ones(rgb.shape[:2], dtype=np.float32), {}

    ws.estimator = Fake()
    assert "背景を透過しました" in ws.cut_background()
    res = ws.redraw("face", _mask(20, 4, 50, 30), "笑顔")
    ws.adopt("face", "smile", "笑顔", res.job_id, 0)
    with pytest.raises(parts.PartsError):
        ws.cut_background()
