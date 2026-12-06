"""Face pass (task 7) and the Ming LoRA (task 8), no GPU: ComfyUI is a stand-in."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from tachiemaker import compose, mingparts, parts
from tachiemaker.backends.base import BackendError
from tachiemaker.backends.comfyui import bundled_path
from tachiemaker.backends.ming import MingLayerClient
from tachiemaker.workspace import Workspace

from test_ming_v1 import H, SKIN, W, SplitComfy, ming_layers, base_from, make_ws, mingparts_path

LORA = "mylora.safetensors"
OLD_NODES = {"1", "42", "23", "14", "49", "74", "57", "65", "63", "66", "26", "18", "21", "3", "69", "15",
             "75", "16"}  # the checked workflow, before the LoRA node was added


def _classes():
    wf = json.loads(mingparts_path().read_text(encoding="utf-8"))
    return {n["class_type"] for k, n in wf.items() if not k.startswith("_")}


class LoraComfy(SplitComfy):
    """Also knows one LoRA file."""

    def _json(self, method, path):
        out = super()._json(method, path)
        if "LoraLoaderModelOnly" in out:
            out["LoraLoaderModelOnly"] = {"input": {"required": {"lora_name": [[LORA]]}}}
        return out


def _client(comfy=None):
    return MingLayerClient(comfy or LoraComfy(_classes()))  # type: ignore[arg-type]


# -- task 8: LoRA -------------------------------------------------------------------
def test_no_lora_or_strength_zero_is_exactly_the_checked_graph():
    c = _client()
    plain = c.graph_for()
    assert set(plain) == OLD_NODES and plain["42"]["inputs"]["model"] == ["1", 0]
    assert c.graph_for(LORA, 0.0) == plain and c.graph_for(None, 1.0) == plain and c.graph_for("", 1.0) == plain
    assert "100" in c.graph and c.graph["42"]["inputs"]["model"] == ["100", 0]  # the file keeps the node
    # the graph without a LoRA is the workflow checked on the GPU, node for node (as of 2724499)
    assert plain["42"] == {"class_type": "ModelSamplingFlux", "inputs": {
        "model": ["1", 0], "max_shift": 1.15, "base_shift": 0.5, "width": 832, "height": 1216}}
    assert plain["75"]["inputs"] == {"image": ["15", 0], "batch_index": 1, "length": 11}
    assert plain["66"]["inputs"] == {"width": 832, "height": 1216, "layers": 11, "batch_size": 1}


def test_lora_is_put_between_the_model_and_model_sampling():
    g = _client().graph_for(LORA, 0.5)
    assert g["100"] == {"class_type": "LoraLoaderModelOnly",
                        "inputs": {"model": ["1", 0], "lora_name": LORA, "strength_model": 0.5}}
    assert g["42"]["inputs"]["model"] == ["100", 0] and set(g) == OLD_NODES | {"100"}


def test_decompose_sends_the_lora_graph_only_when_asked():
    comfy = LoraComfy(_classes())
    c = _client(comfy)
    base = Image.new("RGBA", (96, 128))
    c.decompose(base, "P")
    c.decompose(base, "P", lora=LORA, lora_strength=0.0)
    c.decompose(base, "P", lora=LORA, lora_strength=0.7)
    plain, zero, with_lora = (g for g, _, _ in comfy.graphs)
    for g in (plain, zero, with_lora):
        g["49"]["inputs"]["image"] = "x"  # the upload name is different every run
    assert plain == zero and "100" not in plain
    assert with_lora["100"]["inputs"]["lora_name"] == LORA and with_lora["100"]["inputs"]["strength_model"] == 0.7


def test_preflight_checks_the_lora_file_only_when_used():
    comfy = LoraComfy(_classes())
    c = _client(comfy)
    c.preflight()
    c.preflight(LORA, 1.0)
    with pytest.raises(BackendError, match="other.safetensors"):
        c.preflight("other.safetensors", 1.0)
    c.preflight("other.safetensors", 0.0)  # strength 0: not used, not checked
    no_node = LoraComfy(_classes() - {"LoraLoaderModelOnly"})
    MingLayerClient(no_node).preflight()  # type: ignore[arg-type]
    with pytest.raises(BackendError, match="LoraLoaderModelOnly"):
        MingLayerClient(no_node).preflight(LORA, 1.0)  # type: ignore[arg-type]


def test_project_settings_and_old_yaml(tmp_path):
    ws = Workspace.create(tmp_path, "p", W, H)
    m = ws.project.ming
    assert (m.lora, m.lora_strength, m.face_pass, m.face_pass_backdrop) == (None, 0.0, None, "rgb")
    assert ws.face_pass_on() is False  # unset: the preset decides (bf16-10: off)
    ws.project.ming.preset = "int8-11"
    assert ws.face_pass_on() is True  # int8-11: on, as before
    ws.set_ming_options(LORA, 0.5, False)
    again = Workspace.open(tmp_path).project.ming
    assert (again.lora, again.lora_strength, again.face_pass) == (LORA, 0.5, False)
    with pytest.raises(ValueError):
        ws.set_ming_options(LORA, 9.0, True)
    import yaml

    data = yaml.safe_load((tmp_path / "project.yaml").read_text("utf-8"))
    data.pop("ming")
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(data), "utf-8")
    assert Workspace.open(tmp_path).project.ming.face_pass is None  # an old project.yaml opens (preset default)


# -- task 7: the face pass, pure functions -----------------------------------------------
def _canvas_layers(mouth=False):
    return mingparts.canvas_layers_of([Image.fromarray(a, "RGBA") for a in ming_layers(mouth)], (W, H))


def test_face_box_and_size_follow_the_design():
    box = mingparts.face_box(_canvas_layers())
    assert box.as_tuple() == (28, 3, 68, 51)  # head 28x34 +- 20 %
    assert mingparts.face_work_size(box) == (848, 1024)
    assert mingparts.face_work_size(mingparts.FaceBox(311, 0, 690, 583)) == (672, 1024)  # the GPU test's box
    edge = {k: v.copy() for k, v in _canvas_layers().items()}
    for v in edge.values():
        v[:, :, 3] = 0
    edge["head"][0:20, 0:30] = (250, 220, 200, 255)
    assert mingparts.face_box(edge).as_tuple() == (0, 0, 36, 24)  # cut at the picture edge
    edge["head"][:] = 0
    assert mingparts.face_box(edge) is None


def _second_pass(box, size, *, chin=True, eyes=True):
    """Six made-up face-pass layers at ``size`` that cover ``box``."""
    sw, sh = size
    bw, bh = box.size
    layers = {p: np.zeros((sh, sw, 4), np.uint8) for p in mingparts.FACE_PARTS}

    def rect(part, y0, y1, x0, x1, rgb):  # canvas coordinates
        ys, ye = int((y0 - box.y0) / bh * sh), int((y1 - box.y0) / bh * sh)
        xs, xe = int((x0 - box.x0) / bw * sw), int((x1 - box.x0) / bw * sw)
        layers[part][ys:ye, xs:xe] = (*rgb, 255)

    rect("front-hair", 8, 22, 28, 66, (20, 60, 60))  # 2 px more hair on the left than the first pass
    if eyes:
        rect("eyes", 26, 31, 40, 46, (200, 140, 20))  # the left eye, 2 px to the right
        rect("eyes", 26, 31, 52, 58, (200, 140, 20))
    rect("eyebrows", 19, 24, 38, 44, (30, 30, 30))
    rect("eyebrows", 19, 24, 52, 58, (30, 30, 30))
    rect("mouth", 36, 41, 44, 52, (200, 60, 60))
    if chin:
        rect("mouth", 41, 46, 40, 56, SKIN)  # skin the model put on the mouth layer
    rect("head", 10, 44, 34, 62, SKIN)
    rect("background", 0, H, 0, W, (255, 255, 255))
    return [Image.fromarray(layers[p], "RGBA") for p in mingparts.FACE_PARTS]


def _face(layers, **kw):
    box = mingparts.face_box(layers)
    size = mingparts.face_work_size(box)
    return mingparts.FacePass(box, size, _second_pass(box, size, **kw), 70.0)


def test_merge_changes_only_the_box_and_keeps_the_first_pass_outside():
    first = _canvas_layers()
    face = _face(first)
    merged, info = mingparts.merge_face_pass(first, face)
    x0, y0, x1, y1 = face.box.as_tuple()
    outside = np.ones((H, W), bool)
    outside[y0:y1, x0:x1] = False
    for part, arr in first.items():
        assert np.array_equal(merged[part][outside], arr[outside]), part
    assert np.array_equal(merged["legs"], first["legs"]) and np.array_equal(merged["topwear"], first["topwear"])
    assert info["box"] == [x0, y0, x1, y1] and info["replaced"] == ["eyes", "eyebrows", "head"] + ["mouth"]
    eyes = merged["eyes"][:, :, 3]
    assert (eyes[27:30, 41:45] == 255).all() and (eyes[26:31, 38] == 0).all()  # the left eye moved
    assert (merged["front-hair"][12:18, 29, 3] > 30).all() and first["front-hair"][12, 29, 3] == 0  # hair added (faded in)


def test_merge_mouth_only_when_the_first_one_is_almost_empty_and_without_the_chin():
    first = _canvas_layers(mouth=False)
    merged, info = mingparts.merge_face_pass(first, _face(first))
    assert info["mouth_first_pass_empty"] is True and "mouth" in info["replaced"]
    m = merged["mouth"][:, :, 3]
    assert (m[37:40, 46:50] == 255).all() and (m[42:45, 44:52] == 0).all()  # lips yes, chin no
    assert info["mouth_skin_removed"] >= 60
    assert (mingparts.visible_shares(mingparts.MingRun("", None, {}, merged))[mingparts.PART_INDEX["mouth"]]
            >= 0.5).sum() >= 24

    full = _canvas_layers(mouth=True)  # a first mouth exists: it stays
    merged, info = mingparts.merge_face_pass(full, _face(full))
    assert info["mouth_first_pass_empty"] is False and "mouth" not in info["replaced"]
    assert np.array_equal(merged["mouth"], full["mouth"])


def test_merge_keeps_a_part_the_second_pass_lost():
    first = _canvas_layers(mouth=True)
    merged, info = mingparts.merge_face_pass(first, _face(first, eyes=False))
    assert "eyes" in info["kept"] and "eyes" not in info["replaced"]
    assert np.array_equal(merged["eyes"], first["eyes"])  # not erased


def test_the_second_pass_fades_in_and_has_no_fade_on_the_picture_edge():
    box = mingparts.FaceBox(0, 0, 40, 48)
    w = mingparts._box_weight((H, W), box)
    assert w[20, 0] == 1.0 and w[0, 20] == 1.0  # on the picture edge: nothing to blend with
    assert 0 < w[20, 36] < 1 and w[20, 39] < w[20, 36] and w[20, 40] == 0  # the right side fades
    assert w[44, 20] < 1 and w[20, 20] == 1.0
    inner = mingparts._box_weight((H, W), mingparts.FaceBox(20, 20, 60, 70))
    assert inner[40, 20] < inner[40, 24] < inner[40, 28] == 1.0


# -- task 7: the whole flow ------------------------------------------------------------
class FaceComfy(LoraComfy):
    """Pass 1 returns the made-up 11 layers; the face pass returns made-up 6 layers."""

    def __init__(self, classes, fail_face=False):
        super().__init__(classes)
        self.fail_face = fail_face

    def run(self, graph, output_node, timeout_s=None):
        self.graphs.append((graph, output_node, timeout_s))
        w, h = graph["66"]["inputs"]["width"], graph["66"]["inputs"]["height"]
        if graph["75"]["inputs"]["length"] == 11:
            return [Image.fromarray(a, "RGBA").resize((w, h), Image.Resampling.NEAREST)
                    for a in ming_layers(mouth=False)]
        if self.fail_face:
            raise BackendError("ComfyUI で実行が中断されました")
        first = _canvas_layers()
        box = mingparts.face_box(first)
        return [im.resize((w, h), Image.Resampling.NEAREST) for im in _second_pass(box, (w, h))]


_ORIG_INIT = MingLayerClient.__init__  # the real one: a later patch must not wrap an earlier patch


def _patch(monkeypatch, comfy):
    from tachiemaker.backends import ming as ming_mod
    import tachiemaker.backends.comfyui as cu

    def init(self, _comfy, *a, **k):
        _ORIG_INIT(self, comfy, *a, **k)

    class FakeBackend:
        url = "stub"

        def __init__(self, *a, **k):
            pass

        def ping(self):
            pass

        def list_loras(self):
            return [LORA]

    monkeypatch.setattr(ming_mod.MingLayerClient, "__init__", init)
    monkeypatch.setattr(cu, "ComfyUIBackend", FakeBackend)


def _flow_ws(tmp_path, monkeypatch, comfy, mark=True):
    ws = make_ws(tmp_path, split=False)
    if mark:  # the RGB under a transparent pixel (inside the face box): red
        arr = compose.to_rgba(Image.open(tmp_path / "base" / "base_rgba.png"))
        assert arr[4, 30, 3] == 0
        arr[4, 30, :3] = (200, 0, 0)
        Image.fromarray(arr, "RGBA").save(tmp_path / "base" / "base_rgba.png")
    _patch(monkeypatch, comfy)
    ws.backend = type("B", (), {})()
    return ws


def _face_upload(comfy):
    name, img = next((n, i) for n, i in reversed(comfy.uploads) if "face" in n)
    return img


def test_split_runs_the_face_pass_and_stores_everything(tmp_path, monkeypatch):
    comfy = FaceComfy(_classes())
    ws = _flow_ws(tmp_path, monkeypatch, comfy)
    sheet, msg = ws.split_parts()
    run = ws.ming()
    fp = run.meta["face_pass"]
    assert "顔パス" in msg and fp["mouth_pixels"] >= 24 and fp["backdrop"] == "rgb"
    assert run.meta["mouth_almost_empty"] is False  # the second pass gave a mouth
    assert fp["replaced"] == ["eyes", "eyebrows", "head", "mouth"] and fp["mouth_skin_removed"] > 0
    graph_face = comfy.graphs[1][0]
    assert comfy.graphs[0][0]["66"]["inputs"]["layers"] == 11 and graph_face["66"]["inputs"]["layers"] == 6
    assert graph_face["75"]["inputs"]["length"] == 6
    assert (graph_face["66"]["inputs"]["width"], graph_face["66"]["inputs"]["height"]) == tuple(fp["size"])
    assert "Number of layers: 6" in graph_face["57"]["inputs"]["prompt"]
    assert graph_face["57"]["inputs"]["prompt"] == mingparts.FACE_PROMPT
    d = run.folder
    assert len(list((d / "raw").glob("*.png"))) == 11 and len(list((d / "face" / "raw").glob("*.png"))) == 6
    assert len(list((d / "face" / "pass1").glob("*.png"))) == 6
    assert json.loads((d / "face" / "box.json").read_text())["box"] == fp["box"]
    pass1 = compose.to_rgba(Image.open(d / "face" / "pass1" / "mouth.png"))
    assert (pass1[:, :, 3] >= 128).sum() < 24 and (run.layers["mouth"][:, :, 3] >= 128).sum() >= 24
    rows = {i.name: i.detail for i in ws.run_check().items}
    assert rows["顔パス"].startswith("あり（口 ") and rows["パーツの手直し"] == "0 画素"
    assert ws.ming_handles("mouth")  # a mouth range from Ming: no painting needed


def test_backdrop_rgb_keeps_the_colour_under_the_alpha_and_white_covers_it(tmp_path, monkeypatch):
    comfy = FaceComfy(_classes())
    ws = _flow_ws(tmp_path, monkeypatch, comfy)
    ws.split_parts()
    box = ws.ming().meta["face_pass"]["box"]
    sent = _face_upload(comfy)
    assert sent.mode == "RGB" and sent.size == (box[2] - box[0], box[3] - box[1])
    assert sent.getpixel((30 - box[0], 4 - box[1])) == (200, 0, 0)  # rgb: as it is

    comfy2 = FaceComfy(_classes())
    tmp2 = tmp_path / "w"
    ws2 = _flow_ws(tmp2, monkeypatch, comfy2)
    ws2.project.ming.face_pass_backdrop = "white"
    ws2.split_parts()
    box2 = ws2.ming().meta["face_pass"]["box"]
    assert _face_upload(comfy2).getpixel((30 - box2[0], 4 - box2[1])) == (255, 255, 255)
    assert ws2.ming().meta["face_pass"]["backdrop"] == "white"
    first = next(img for n, img in comfy.uploads if "face" not in n)
    assert first.getpixel((30, 4)) == (255, 255, 255)  # the whole picture is still sent on white


def test_face_pass_off_is_the_old_result(tmp_path, monkeypatch):
    comfy = FaceComfy(_classes())
    ws = _flow_ws(tmp_path, monkeypatch, comfy)
    ws.project.ming.face_pass = False
    _, msg = ws.split_parts()
    run = ws.ming()
    assert len(comfy.graphs) == 1 and "face_pass" not in run.meta and not (run.folder / "face").exists()
    assert run.meta["mouth_almost_empty"] is True
    assert ws.run_check().items[-1].detail == "なし"


def test_a_failed_face_pass_keeps_the_first_pass_and_says_why(tmp_path, monkeypatch):
    comfy = FaceComfy(_classes(), fail_face=True)
    ws = _flow_ws(tmp_path, monkeypatch, comfy)
    _, msg = ws.split_parts()
    assert ws.ming() is not None and "face_pass" not in ws.ming().meta
    assert "顔パスは失敗" in msg and "中断" in msg


def test_split_sends_the_lora_from_the_project_settings(tmp_path, monkeypatch):
    comfy = FaceComfy(_classes())
    ws = _flow_ws(tmp_path, monkeypatch, comfy)
    ws.set_ming_options(LORA, 0.8, True)
    ws.split_parts()
    for graph, _, _ in comfy.graphs:  # the whole picture and the face pass
        assert graph["100"]["inputs"]["lora_name"] == LORA and graph["42"]["inputs"]["model"] == ["100", 0]
    assert ws.ming().meta["lora"] == LORA and ws.ming().meta["lora_strength"] == 0.8
    comfy2 = FaceComfy(_classes())
    tmp2 = tmp_path / "z"
    ws2 = _flow_ws(tmp2, monkeypatch, comfy2)
    ws2.set_ming_options(LORA, 0.0, True)
    ws2.split_parts()
    assert all("100" not in g for g, _, _ in comfy2.graphs) and ws2.ming().meta["lora"] is None
    ws3 = _flow_ws(tmp_path / "q", monkeypatch, FaceComfy(_classes()))
    ws3.set_ming_options("missing.safetensors", 1.0, True)
    with pytest.raises(BackendError, match="missing.safetensors"):
        ws3.split_parts()
    assert ws3.ming() is None
