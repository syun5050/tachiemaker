"""Ming-Image Design-Layer parts (no GPU): shapes, masks, PSD layout, fallback."""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage

from tachiemaker import compose, mingparts
from tachiemaker.backends.base import BackendError
from tachiemaker.backends.ming import MingLayerClient
from tachiemaker.workspace import Workspace

H, W = 128, 96
SKIN = (250, 220, 200)
INT8 = mingparts.PRESETS["int8-11"].parts  # the synthetic splits are 11-layer (int8) ones


def as_int8(ws: Workspace) -> Workspace:
    """These tests use made-up 11-layer splits: the int8-11 preset."""
    ws.project.ming.preset = "int8-11"
    ws.save()
    return ws


def _rect(layer, y0, y1, x0, x1, rgb, a=255):
    layer[y0:y1, x0:x1, :3] = rgb
    layer[y0:y1, x0:x1, 3] = a


def ming_layers(mouth: bool = False) -> list[np.ndarray]:
    """11 synthetic layers in the int8-11 Ming order (front hair first)."""
    L = {p.id: np.zeros((H, W, 4), dtype=np.uint8) for p in INT8}
    _rect(L["front-hair"], 8, 22, 30, 66, (20, 60, 60))
    for x0 in (38, 52):
        _rect(L["eyes"], 26, 31, x0, x0 + 6, (200, 140, 20))
        _rect(L["eyebrows"], 19, 24, x0, x0 + 6, (30, 30, 30))  # rows 19..21 are under the front hair
    if mouth:
        _rect(L["mouth"], 36, 40, 44, 52, (200, 60, 60))
    _rect(L["head"], 10, 44, 34, 62, SKIN)
    _rect(L["topwear"], 44, 70, 30, 66, (20, 20, 90))
    for x0 in (20, 68):
        _rect(L["arms"], 44, 80, x0, x0 + 8, (20, 20, 90))
        _rect(L["arms"], 80, 86, x0, x0 + 8, SKIN)
        _rect(L["arms"], 86, 87, x0, x0 + 8, SKIN, 100)  # soft fingertips
    _rect(L["bottomwear"], 70, 86, 30, 66, (20, 20, 120))
    _rect(L["legs"], 86, 120, 38, 58, SKIN)
    _rect(L["back-hair"], 6, 60, 26, 70, (10, 40, 40))
    _rect(L["background"], 0, H, 0, W, (255, 255, 255))
    return [L[p.id] for p in INT8]


def base_from(layers: list[np.ndarray]) -> np.ndarray:
    """The base picture = the kept layers composited (bottom to top)."""
    color = np.zeros((H, W, 3))
    alpha = np.zeros((H, W, 1))
    for arr in reversed(layers[:-1]):
        a = arr[:, :, 3:4] / 255.0
        color = arr[:, :, :3] / 255.0 * a + color * (1 - a)
        alpha = a + alpha * (1 - a)
    straight = np.divide(color, alpha, out=np.zeros_like(color), where=alpha > 0)
    return np.rint(np.concatenate([straight, alpha], axis=2) * 255).astype(np.uint8)


def make_ws(tmp_path, mouth=False, split=True) -> Workspace:
    layers = ming_layers(mouth)
    ws = as_int8(Workspace.create(tmp_path, "ming", W, H))
    Image.fromarray(base_from(layers), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    if split:
        ws.store_split([Image.fromarray(a, "RGBA") for a in layers], {"seconds": 1.5, "seed": 42})
    return ws


def test_face_masks_follow_visible_shapes_and_never_overlap(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    run = ws.ming()
    m = mingparts.face_masks(run)
    assert set(m) == {"eyes", "eyebrows", "mouth"}
    assert (m["eyes"][26:31, 38:44] == 255).all() and m["eyes"][40, 40] == 0
    brow = m["eyebrows"]
    assert (brow[20:23, 39:43] >= 240).all()  # also under the front hair (the whole brow shape)
    rows = np.nonzero(brow[:, 40] > 0)[0]
    assert rows.min() == 19 and rows.max() == 23  # no growth into the front hair (rows 8..22); stops 2 px short of the eye
    assert brow[22, 36] > 0 and brow[22, 33] == 0  # a little sideways (row 22: not under the front hair)
    both = (m["eyes"] > 0).astype(int) + (m["eyebrows"] > 0) + (m["mouth"] > 0)
    assert both.max() == 1


def test_almost_empty_mouth_falls_back_to_the_painted_mask(tmp_path):
    ws = make_ws(tmp_path, mouth=False)
    run = ws.ming()
    assert run.meta["mouth_almost_empty"] is True
    assert not ws.ming_handles("mouth") and ws.ming_handles("eyes")
    with pytest.raises(ValueError, match="口"):
        ws.redraw_mask("mouth", None)
    painted = np.zeros((H, W), np.uint8)
    painted[34:42, 42:54] = 255
    rm = ws.redraw_mask("mouth", Image.fromarray(painted, "L"))
    assert rm.source == "painted" and np.array_equal(rm.mask, painted)


def test_arm_mask_is_grown_and_keeps_ming_alpha_at_the_hands(tmp_path):
    ws = make_ws(tmp_path)
    run = ws.ming()
    arms = mingparts.arm_masks(run, ws.project.feather_px, mingparts.ARM_GROW_PX)  # unscaled growth
    right, left = arms["right-arm"], arms["left-arm"]
    assert not ((right > 0) & (left > 0)).any()
    g = mingparts.ARM_GROW_PX
    assert right[60, 20 - g + 1] > 0 and right[60, 20 - g - 1] == 0  # grown sideways on the sleeve
    assert right[60, 24] == 255
    assert right[86, 24] == 100  # fingertips: the Ming alpha as it is
    assert right[84, 24] == 255
    assert right[90, 24] == 0  # no growth below the hand
    assert left[60, 72] == 255 and right[60, 72] == 0


def test_parts_rebuild_the_hollowed_base_exactly(tmp_path):
    ws = make_ws(tmp_path)
    run = ws.ming()
    base = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
    pieces = mingparts.part_layers(run, base)
    assert [p for p, _, _ in pieces][0] == "back-hair" and pieces[-1][0] == "front-hair"
    stacked = np.zeros_like(base)
    count = np.zeros((H, W), int)
    for _, _, img in pieces:
        on = img[:, :, 3] > 0
        count += on
        stacked[on] = img[on]
    assert count.max() == 1
    seen = base[:, :, 3] > 0
    assert np.array_equal(stacked[seen], base[seen])


def test_faint_edge_pixels_take_the_nearest_part(tmp_path):
    ws = make_ws(tmp_path)
    run = ws.ming()
    base = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
    base[120, 45] = (240, 210, 190, 40)  # halo just under the legs (rows 86..119), no Ming layer there
    base[121, 45] = (240, 210, 190, 20)  # and one more step out
    base[2, 2] = (9, 9, 9, 30)  # a lone speck far from everything: no 「その他」, the nearest part takes it
    pieces = {p: img for p, _, img in mingparts.part_layers(run, base)}
    assert pieces["legs"][120, 45, 3] == 40 and pieces["legs"][121, 45, 3] == 20
    assert "other" not in pieces
    assert [p for p, img in pieces.items() if img[2, 2, 3]] == ["back-hair"]  # back hair starts at (6, 26)


def test_ming_flow_to_parts_psd(tmp_path):
    ws = make_ws(tmp_path)
    assert [s.id for s in ws.project.slots] == [d.id for d in mingparts.slot_table("int8-11")]  # 表情 (empty) dropped
    assert ws.project.slot("eyes").variants[0].label == "通常"
    res = ws.redraw("eyes", None, "笑い", seed=1)
    assert json.loads((tmp_path / "jobs" / res.job_id / "job.json").read_text("utf-8"))["mask_source"] == "ming"
    ws.adopt("eyes", "smile", "笑い", res.job_id, 0)
    painted = np.zeros((H, W), np.uint8)
    painted[34:42, 42:54] = 255
    res = ws.redraw("mouth", Image.fromarray(painted, "L"), "開き", seed=2)
    ws.adopt("mouth", "open", "開き", res.job_id, 0)
    res = ws.redraw("right-arm", None, "上げる", seed=3)
    ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    full = compose.to_rgba(Image.open(tmp_path / "slots" / "eyes" / "smile" / "full.png"))
    base = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
    eye_mask = mingparts.face_masks(ws.ming())["eyes"]
    assert compose.outside_identical(full, base, eye_mask)
    report = ws.run_check()
    assert report.ok, [(i.name, i.detail) for i in report.failed()]
    assert any(i.name == "パーツ分け（Ming・シンプル）" and i.ok for i in report.items)
    assert any(i.name == "パーツ分け（Ming・細かく）" and i.ok for i in report.items)
    result = ws.export()
    rec = result.record
    assert rec["layout"] == "ming-parts" and max(rec["max_rgb_diff"].values()) <= 1
    assert rec["combo_count"] == 2 * 2 * 2
    psd = PSDImage.open(result.set_dir / "character.psd")
    top = [l.name for l in psd]  # bottom to top
    # シンプル: 脚・スカート・上着 are one 「体」; 前髪 and 後ろ髪 are one 「髪」 (this split has no 飾り)
    assert top[0] == "体" and top[-1] == "髪" and "後ろ髪" not in top and "前髪" not in top and "髪飾り" not in top
    for gone in ("脚", "スカート", "上着", "その他", "頭", "肌（下地）"):
        assert gone not in top
    groups = {l.name: [c.name for c in l] for l in psd if l.is_group()}
    assert set(groups) == {"目", "口", "右腕"}  # only used slots get a folder (R2.1)
    assert "眉" not in top  # unused and under 1 % of the character: inside 「顔（肌）」 (シンプル)
    assert sorted(groups["目"]) == sorted(["通常", "笑い"])
    assert top.index("目") > top.index("顔（肌）") > top.index("右腕") > top.index("体")


def test_without_ming_nothing_changes(tmp_path):
    ws = make_ws(tmp_path, split=False)
    import socket

    with socket.socket() as s:  # a port nobody listens on (never the real ComfyUI)
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    ws.project.backend.url = f"http://127.0.0.1:{closed}"
    with pytest.raises(BackendError, match="パーツに分けられません: ComfyUI"):
        ws.split_parts()
    assert not (tmp_path / "ming").exists()
    assert ws.ming() is None and not ws.ming_handles("right-arm")
    with pytest.raises(ValueError):
        ws.redraw("right-arm", None, "x")
    m = np.zeros((H, W), np.uint8)
    m[44:80, 20:28] = 255
    res = ws.redraw("right-arm", Image.fromarray(m, "L"), "x")
    ws.adopt("right-arm", "up", "上げる", res.job_id, 0)
    rec = ws.export().record
    assert rec["base_layer"] == "土台" and "layout" not in rec


def test_split_is_ignored_after_the_base_changes(tmp_path):
    ws = make_ws(tmp_path)
    assert ws.ming() is not None
    arr = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
    arr[0, 0] = (1, 2, 3, 4)
    Image.fromarray(arr, "RGBA").save(tmp_path / "base" / "base_rgba.png")
    assert ws.ming() is None


def test_store_split_refuses_layers_without_alpha(tmp_path):
    ws = make_ws(tmp_path, split=False)
    layers = [Image.fromarray(a, "RGBA") for a in ming_layers()]
    layers[3] = layers[3].convert("RGB")
    with pytest.raises(ValueError, match="透明度"):
        ws.store_split(layers, {})
    assert ws.ming() is None


class StubComfy:
    """Just enough of ComfyUIBackend for MingLayerClient."""

    def __init__(self, classes=None):
        from tachiemaker.backends.comfyui import INJECTION_TABLE, bundled_path

        self.table = json.loads(bundled_path(INJECTION_TABLE).read_text(encoding="utf-8"))
        self.classes = classes
        self.graphs = []

    def _json(self, method, path):
        names = {"UNETLoader": "ming_image_0.2_design_layer_int8_convrot.safetensors",
                 "CLIPLoader": "ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors",
                 "VAELoader": "ming_image_vae_bf16.safetensors"}
        fields = {"UNETLoader": "unet_name", "CLIPLoader": "clip_name", "VAELoader": "vae_name"}
        out = {}
        for cls in self.classes:
            req = {fields[cls]: [[names[cls]]]} if cls in fields else {}
            out[cls] = {"input": {"required": req}}
        return out

    def upload(self, img, name):
        self.uploaded = img
        return "tachiemaker/" + name

    def run(self, graph, output_node, timeout_s=None):
        self.graphs.append((graph, output_node, timeout_s))
        return self.size_stub(graph)

    def size_stub(self, graph):
        w, h = graph["66"]["inputs"]["width"], graph["66"]["inputs"]["height"]
        n = graph["75"]["inputs"]["length"]
        return [Image.new("RGBA", (w, h)) for _ in range(n)]


def test_ming_client_puts_values_where_the_table_says():
    wf = json.loads(mingparts_path().read_text(encoding="utf-8"))
    classes = {n["class_type"] for k, n in wf.items() if not k.startswith("_")}
    comfy = StubComfy(classes)
    client = MingLayerClient(comfy)  # type: ignore[arg-type]
    client.preflight()
    assert client.size() == (832, 1216)
    base = Image.new("RGBA", (96, 128), (0, 0, 0, 0))
    layers, seconds = client.decompose(base, "PROMPT", seed=7)
    assert len(layers) == 11 and seconds >= 0
    graph, out, timeout = comfy.graphs[0]
    assert "_comment" not in graph and out == "16" and timeout == client.timeout_s
    assert graph["57"]["inputs"]["prompt"] == "PROMPT"
    assert graph["26"]["inputs"]["noise_seed"] == 7
    assert graph["49"]["inputs"]["image"].startswith("tachiemaker/ming-base-")
    assert graph["21"]["inputs"]["steps"] == 12 and graph["63"]["inputs"]["cfg"] == 2.0
    assert comfy.uploaded.mode == "RGB" and comfy.uploaded.getpixel((0, 0)) == (255, 255, 255)
    # any picture size: same shape as the picture, about 832x1216 pixels, multiples of 16
    assert client.work_size(832, 1216) == (832, 1216)
    assert client.work_size(1024, 1536) == (816, 1232)
    assert graph["66"]["inputs"]["width"] == graph["74"]["inputs"]["width"] == graph["42"]["inputs"]["width"]
    layers, _ = client.decompose(Image.new("RGBA", (1024, 1536)), "P")
    assert layers[0].size == (816, 1232)
    g2 = comfy.graphs[-1][0]
    assert (g2["66"]["inputs"]["width"], g2["66"]["inputs"]["height"]) == (816, 1232)
    assert (g2["74"]["inputs"]["width"], g2["42"]["inputs"]["height"]) == (816, 1232)
    missing = StubComfy(classes - {"EmptyQwenImageLayeredLatentImage"})
    with pytest.raises(BackendError, match="EmptyQwenImageLayeredLatentImage"):
        MingLayerClient(missing).preflight()  # type: ignore[arg-type]


def mingparts_path():
    from tachiemaker.backends.comfyui import bundled_path

    return bundled_path("ming_layer_api.json")


class SplitComfy(StubComfy):
    """Records what is uploaded and lets a test change the base while Ming 'runs'."""

    def __init__(self, classes, during_run=None):
        super().__init__(classes)
        self.uploads = []
        self.during_run = during_run

    def upload(self, img, name):
        self.uploads.append((name, img.copy()))
        return "tachiemaker/" + name

    def run(self, graph, output_node, timeout_s=None):
        if self.during_run:
            self.during_run()
        return super().run(graph, output_node, timeout_s)


def _split_with(ws, comfy):
    from tachiemaker.backends import ming as ming_mod

    ws.backend = type("B", (), {})()  # not ComfyUI: split builds its own client
    orig = ming_mod.MingLayerClient.__init__

    def init(self, _comfy, *a, **k):
        orig(self, comfy, *a, **k)

    import tachiemaker.backends.comfyui as cu

    class FakeBackend:
        def __init__(self, *a, **k):
            self.url = "stub"

        def ping(self):
            pass

    return init, FakeBackend, cu


def _flat(arr):
    a = arr[:, :, 3:4] / 255.0
    return np.rint(arr[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)


def test_reimport_then_split_sends_the_new_picture(tmp_path, monkeypatch):
    from tachiemaker.backends import ming as ming_mod
    from tachiemaker.workspace import NeedsConfirm

    wf = json.loads(mingparts_path().read_text(encoding="utf-8"))
    classes = {n["class_type"] for k, n in wf.items() if not k.startswith("_")}
    comfy = SplitComfy(classes)
    init, FakeBackend, cu = _split_with(make_ws(tmp_path), comfy)
    monkeypatch.setattr(ming_mod.MingLayerClient, "__init__", init)
    monkeypatch.setattr(cu, "ComfyUIBackend", FakeBackend)
    ws = Workspace.open(tmp_path)  # picture A, already split once by make_ws
    a = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
    ws.split_parts()
    assert np.array_equal(np.asarray(comfy.uploads[-1][1]), _flat(a))
    # picture B, same size: the old split must not be used and B must be sent
    layers_b = ming_layers(mouth=True)
    b = base_from(layers_b)
    b[:, :, :3] = 255 - b[:, :, :3]
    Image.fromarray(b, "RGBA").save(tmp_path / "b.png")
    with pytest.raises(NeedsConfirm, match="パーツ分け"):
        ws.import_base(tmp_path / "b.png")
    info = ws.import_base(tmp_path / "b.png", replace=True)
    assert "パーツ分け" in info["moved"] and ws.ming() is None
    assert not (tmp_path / "ming").exists() and (Path(info["archive"]) / "ming" / "current.json").is_file()
    ws.split_parts()
    sent = np.asarray(comfy.uploads[-1][1])
    assert np.array_equal(sent, _flat(b)) and not np.array_equal(sent, _flat(a))
    assert comfy.uploads[-1][0] != comfy.uploads[-2][0]
    assert ws.ming() is not None


def test_base_replaced_during_split_is_not_saved(tmp_path, monkeypatch):
    from tachiemaker.backends import ming as ming_mod

    wf = json.loads(mingparts_path().read_text(encoding="utf-8"))
    classes = {n["class_type"] for k, n in wf.items() if not k.startswith("_")}
    ws = make_ws(tmp_path, split=False)

    def swap():  # the user re-imports another picture while Ming runs
        arr = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
        arr[:, :, :3] = 255 - arr[:, :, :3]
        Image.fromarray(arr, "RGBA").save(tmp_path / "base" / "base_rgba.png")

    comfy = SplitComfy(classes, during_run=swap)
    init, FakeBackend, cu = _split_with(ws, comfy)
    monkeypatch.setattr(ming_mod.MingLayerClient, "__init__", init)
    monkeypatch.setattr(cu, "ComfyUIBackend", FakeBackend)
    with pytest.raises(ValueError, match="差し替えられた"):
        ws.split_parts()
    assert ws.ming() is None
