"""ComfyUI backend against a fake ComfyUI server (task 12). No GPU, localhost only."""

from __future__ import annotations

import json
import socket

import numpy as np
import pytest
from PIL import Image

from fake_comfyui import FakeComfy
from tachiemaker import compose, parts, sets
from tachiemaker.backends import BackendError, ComfyUIBackend, EditRequest, T2IRequest, make_backend
from tachiemaker.backends.comfyui import bundled_path, load_workflow
from tachiemaker.project import new_project, save_project
from tachiemaker.workspace import Workspace

H, W = 64, 48


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def _base(transparent=False):
    rng = np.random.default_rng(3)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    a[:, :, :3] = 255
    a[4:60, 8:40, :3] = rng.integers(0, 256, (56, 32, 3), dtype=np.uint8)
    a[:, :, 3] = 255
    if transparent:
        a[:, :, 3] = 0
        a[4:60, 8:40, 3] = 255
    return Image.fromarray(a, "RGBA")


@pytest.fixture
def comfy():
    with FakeComfy() as f:
        yield f


def _backend(comfy, **kw):
    return ComfyUIBackend(comfy.url, poll_s=0.01, **kw)


def test_bundled_workflows_match_the_injection_table():
    b = ComfyUIBackend("http://127.0.0.1:1")  # no request is made here
    for name in ("moss_edit_api.json", "moss_base_api.json"):
        assert load_workflow(bundled_path(name))
    assert b._edit[1].output == "16" and b._t2i[1].output == "11"


def test_values_go_where_the_table_says(comfy):
    b = _backend(comfy)
    req = EditRequest(base=_base(), mask=_mask(10, 10, 30, 40), prompt="Raise her right arm.",
                      negative="bad hands", lora="style-a.safetensors", strength=0.7, seed=41, n=2)
    out = b.edit(req)
    assert len(out) == 2 and all(o.size == (W, H) for o in out)
    assert len(comfy.prompts) == 2
    for i, g in enumerate(comfy.prompts):
        assert g["7"]["inputs"]["prompt"] == "Raise her right arm."
        assert g["8"]["inputs"]["prompt"] == "bad hands"
        assert g["10"]["inputs"]["seed"] == 41 + i
        assert g["5"]["inputs"]["lora_name"] == "style-a.safetensors"
        assert g["5"]["inputs"]["strength_model"] == 0.7 and g["5"]["inputs"]["strength_clip"] == 0.7
        assert g["12"]["inputs"]["image"].startswith("tachiemaker/base-")
        assert g["13"]["inputs"]["image"].startswith("tachiemaker/mask-")
        assert g["13"]["inputs"]["channel"] == "red"
        assert (g["9"]["inputs"]["width"], g["9"]["inputs"]["height"]) == (W, H)
        assert g["4"]["inputs"]["strength_model"] == 1.0  # the MOSS edit LoRA is untouched
    # the mask is sent white = redraw, on the red channel
    mask_png = Image.open(__import__("io").BytesIO(comfy.inputs[comfy.prompts[0]["13"]["inputs"]["image"]]))
    assert np.asarray(mask_png.convert("RGB"))[20, 20, 0] == 255
    assert np.asarray(mask_png.convert("RGB"))[0, 0, 0] == 0


def test_no_lora_takes_the_lora_node_out_and_rewires(comfy):
    """Fix 1: with "none" the style-LoRA node is gone, so its file need not exist."""
    comfy.loras.remove("moss-masterpieces-moss-timestep.safetensors")
    b = _backend(comfy)
    b.edit(EditRequest(base=_base(), mask=_mask(10, 10, 30, 40), prompt="smile"))
    g = comfy.prompts[0]
    default = load_workflow(bundled_path("moss_edit_api.json"))
    assert "5" not in g
    assert g["6"]["inputs"]["model"] == ["4", 0]  # was ["5", 0] -> node 5's model input
    assert g["7"]["inputs"]["clip"] == ["2", 0] and g["8"]["inputs"]["clip"] == ["2", 0]  # was ["5", 1]
    refs = [v for n in g.values() for v in n["inputs"].values() if isinstance(v, list) and len(v) == 2]
    assert all(str(r[0]) in g for r in refs)  # no link points to a missing node
    assert g["4"]["inputs"]["lora_name"] == "moss_image_edit_lora_rank_64_bf16.safetensors"  # edit LoRA stays
    assert g["8"]["inputs"]["prompt"] == default["8"]["inputs"]["prompt"]
    assert "5" in b._edit[0]  # the template itself is untouched


def test_no_lora_on_t2i_takes_node_4_out(comfy):
    comfy.loras.remove("moss-masterpieces-moss-timestep.safetensors")
    _backend(comfy).txt2img(T2IRequest(prompt="x", width=64, height=96))
    g = comfy.prompts[0]
    assert "4" not in g and g["5"]["inputs"]["model"] == ["1", 0]
    assert g["6"]["inputs"]["clip"] == ["2", 0] and g["7"]["inputs"]["clip"] == ["2", 0]


def test_chosen_lora_keeps_the_node(comfy):
    _backend(comfy).edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x",
                                     lora="style-a.safetensors", strength=0.5))
    g = comfy.prompts[0]
    assert g["5"]["inputs"]["lora_name"] == "style-a.safetensors" and g["6"]["inputs"]["model"] == ["5", 0]


@pytest.mark.parametrize("new_format", [False, True])
def test_preflight_passes_when_everything_is_there(comfy, new_format):
    comfy.new_combo_format = new_format
    b = _backend(comfy)
    b.preflight()
    assert b.list_loras() == comfy.loras


def test_preflight_lists_every_problem_at_once(comfy):
    """Fix 2: missing node classes and model files are named in one message."""
    comfy.classes.discard("TextEncodeMOSSImageEdit")
    comfy.models[("UNETLoader", "unet_name")] = ["other.safetensors"]
    comfy.models[("VAELoader", "vae_name")] = []
    comfy.loras.remove("moss_image_edit_lora_rank_64_bf16.safetensors")
    comfy.loras.remove("moss-masterpieces-moss-timestep.safetensors")  # style slot: not checked
    with pytest.raises(BackendError) as ei:
        _backend(comfy).preflight()
    msg = str(ei.value)
    assert "ノード TextEncodeMOSSImageEdit がありません" in msg
    assert "models/diffusion_models に moss_image_sft_int8_convrot.safetensors がありません" in msg
    assert "models/vae に flux2-vae_small.safetensors がありません" in msg
    assert "models/loras に moss_image_edit_lora_rank_64_bf16.safetensors がありません" in msg
    assert "moss-masterpieces" not in msg
    assert msg.count("TextEncodeMOSSImageEdit") == 1  # same node in two places: once


@pytest.mark.parametrize("w,h", [(50, 64), (48, 70)])
def test_size_not_multiple_of_16_is_refused_first(comfy, w, h):
    """Fix 3."""
    base = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    mask = Image.new("L", (w, h), 0)
    mask.paste(255, (1, 1, 9, 9))
    b = _backend(comfy)
    with pytest.raises(BackendError, match="16の倍数"):
        b.edit(EditRequest(base=base, mask=mask, prompt="x"))
    with pytest.raises(BackendError, match="16の倍数"):
        b.txt2img(T2IRequest(prompt="x", width=w, height=h))
    assert comfy.uploads == [] and comfy.prompts == []


def test_negative_seed_is_refused(comfy):
    """Fix 4."""
    b = _backend(comfy)
    with pytest.raises(BackendError, match="シード"):
        b.edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x", seed=-1))
    with pytest.raises(BackendError, match="シード"):
        b.txt2img(T2IRequest(prompt="x", width=64, height=96, seed=-5))
    assert comfy.prompts == []


@pytest.mark.parametrize("url,direct", [
    ("http://127.0.0.1:8188", True), ("http://localhost:8000", True), ("http://[::1]:8188", True),
    ("http://192.168.1.20:8188", False),
])
def test_local_server_skips_proxy(url, direct, monkeypatch):
    """Fix 5: a proxy in the environment is not used for this PC's own ComfyUI."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    b = ComfyUIBackend(url)
    handlers = [h for h in b._opener.handlers if isinstance(h, __import__("urllib.request").request.ProxyHandler)]
    assert all(not h.proxies for h in handlers) is direct


def test_local_server_works_with_a_bad_proxy_set(comfy, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "")
    _backend(comfy).ping()


def test_raw_redraw_is_returned_and_compose_keeps_outside(comfy):
    """MOSS changes every pixel; only the inside of the mask may reach the variant."""
    b = _backend(comfy)
    base = _base()
    mask = _mask(10, 10, 30, 40)
    raw = b.edit(EditRequest(base=base, mask=mask, prompt="x", seed=5))[0]
    base_rgb = np.asarray(base.convert("RGB"))
    assert (np.asarray(raw) != base_rgb).any(axis=2).mean() > 0.9  # whole picture redrawn
    v = compose.build_variant(np.asarray(base), raw, np.asarray(mask), 4)
    outside = np.asarray(mask) == 0
    assert v[outside].tobytes() == np.asarray(base)[outside].tobytes()


def test_t2i_injects_prompt_seed_batch(comfy):
    b = _backend(comfy)
    imgs = b.txt2img(T2IRequest(prompt="1girl", negative="lowres", width=64, height=96, seed=9, n=3))
    g = comfy.prompts[0]
    assert g["6"]["inputs"]["text"] == "1girl" and g["7"]["inputs"]["text"] == "lowres"
    assert g["9"]["inputs"]["seed"] == 9 and g["8"]["inputs"]["batch_size"] == 3
    assert len(imgs) == 3 and imgs[0].size == (64, 96)


def test_list_loras_and_missing_lora_is_refused_before_running(comfy):
    b = _backend(comfy)
    assert b.list_loras() == comfy.loras
    with pytest.raises(BackendError, match="ありません"):
        b.edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x", lora="nope.safetensors"))
    assert comfy.prompts == [] and comfy.uploads == []


def test_comfy_validation_error_is_shown(comfy):
    b = _backend(comfy)
    comfy.models[("UNETLoader", "unet_name")] = []  # model file gone after connecting
    with pytest.raises(BackendError, match="unet_name"):
        b.edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x"))


def test_execution_error_is_shown(comfy):
    comfy.fail_run = True
    with pytest.raises(BackendError, match="CUDA out of memory"):
        _backend(comfy).edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x"))


def test_timeout(comfy):
    comfy.pending_polls = 10**6
    b = _backend(comfy, timeout_s=0.2)
    with pytest.raises(BackendError, match="秒以内"):
        b.edit(EditRequest(base=_base(), mask=_mask(1, 1, 9, 9), prompt="x"))


def _closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_unreachable_server_message():
    b = ComfyUIBackend(f"http://127.0.0.1:{_closed_port()}", request_timeout_s=2)
    with pytest.raises(BackendError, match="接続できません"):
        b.ping()


@pytest.mark.parametrize("url", ["ftp://x", "127.0.0.1:8188", ""])
def test_bad_url_refused(url):
    with pytest.raises(BackendError):
        ComfyUIBackend(url)


def test_url_and_workflows_come_from_project_yaml(comfy, tmp_path):
    p = new_project("x", W, H)
    p.backend.kind = "comfyui"
    p.backend.url = comfy.url + "/"
    p.backend.timeout_s = 30
    b = make_backend(p, tmp_path)
    assert isinstance(b, ComfyUIBackend) and b.url == comfy.url and b.timeout_s == 30
    # a custom workflow next to the project, with its own table row
    wf = load_workflow(bundled_path("moss_edit_api.json"))
    (tmp_path / "wf").mkdir()
    (tmp_path / "wf" / "my_edit.json").write_text(json.dumps({"prompt": wf}), encoding="utf-8")
    table = json.loads(bundled_path("injection_table.json").read_text(encoding="utf-8"))
    table["workflows"]["my_edit.json"] = dict(table["workflows"]["moss_edit_api.json"],
                                              output={"node_id": "15", "input_name": None})
    (tmp_path / "wf" / "table.json").write_text(json.dumps(table), encoding="utf-8")
    p.backend.edit_workflow = "wf/my_edit.json"
    p.backend.injection_table = "wf/table.json"
    b = make_backend(p, tmp_path)
    assert b._edit[1].output == "15"


def test_bad_table_row_is_refused(tmp_path):
    table = json.loads(bundled_path("injection_table.json").read_text(encoding="utf-8"))
    table["workflows"]["moss_edit_api.json"]["seed"]["node_id"] = "99"
    (tmp_path / "t.json").write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(BackendError, match="ノード 99"):
        ComfyUIBackend("http://127.0.0.1:1", injection_table=tmp_path / "t.json")


# -- through the app ------------------------------------------------------------
def _project(tmp_path, transparent=False):
    p = new_project("t", W, H)
    p.slots[:] = [s for s in p.slots if s.id in ("right-arm", "face")]
    save_project(p, tmp_path)
    _base(transparent).save(tmp_path / "src.png")
    parts.import_base(tmp_path, tmp_path / "src.png", p)
    return p


def test_edit_adopt_export_through_comfyui(comfy, tmp_path):
    p = _project(tmp_path)
    b = _backend(comfy)
    base = parts.load_base(tmp_path)
    for slot, vid, m in (("right-arm", "up", _mask(2, 8, 20, 50)), ("face", "smile", _mask(24, 2, 44, 20))):
        res = parts.run_edit(tmp_path, p, b, slot, m, "redraw", seed=100, n=2)
        outside = np.asarray(m) == 0
        for prev in res.previews:
            assert np.asarray(prev)[outside].tobytes() == base[outside].tobytes()
        meta = parts.adopt(tmp_path, p, slot, vid, vid, res.job_id, 1)
        assert meta["backend"] == "comfyui" and meta["workflow"] == "moss_edit_api.json"
        assert meta["candidate_seed"] == 101 and "moss_image_sft" in meta["model"]
    out = sets.export_project(tmp_path, p)
    assert out.record["combo_count"] == 4 and max(out.record["max_rgb_diff"].values()) <= 1


def test_failure_leaves_project_untouched(comfy, tmp_path):
    p = _project(tmp_path)
    comfy.fail_run = True
    with pytest.raises(BackendError):
        parts.run_edit(tmp_path, p, _backend(comfy), "face", _mask(24, 2, 44, 20), "x")
    assert not (tmp_path / "jobs").exists()


def test_opaque_redraw_gets_matte_alpha_on_a_transparent_base(comfy, tmp_path):
    p = _project(tmp_path, transparent=True)

    class Matte:
        def estimate(self, rgb):
            a = np.zeros(rgb.shape[:2], dtype=np.float32)
            a[:, 2:40] = 1.0  # the redrawn arm reaches x=2..8, outside the old body
            return a, {}

    m = _mask(2, 8, 20, 50)
    with_matte = parts.run_edit(tmp_path, p, _backend(comfy), "right-arm", m, "x", estimator=Matte())
    without = parts.run_edit(tmp_path, p, _backend(comfy), "right-arm", m, "x")
    assert np.asarray(with_matte.previews[0])[30, 4, 3] > 150  # new arm visible (2px into the soft edge)
    # no matte on an arm: opaque inside the mask unless it is the white backdrop (parts.arm_candidate)
    rgb = np.asarray(without.candidates[0].convert("RGB"))[30, 4]
    white = bool(parts.backdrop_like(rgb[None, None])[0, 0])
    assert (np.asarray(without.previews[0])[30, 4, 3] == 0) == white
    outside = np.asarray(m) == 0
    base = parts.load_base(tmp_path)
    assert np.asarray(with_matte.previews[0])[outside].tobytes() == base[outside].tobytes()


def test_workspace_switch_backend(comfy, tmp_path):
    ws = Workspace.create(tmp_path, "d", W, H)
    msg = ws.switch_backend("comfyui", comfy.url)
    assert "ComfyUI" in msg and isinstance(ws.backend, ComfyUIBackend)
    assert Workspace.open(tmp_path).project.backend.url == comfy.url
    with pytest.raises(BackendError):
        ws.switch_backend("comfyui", f"http://127.0.0.1:{_closed_port()}")
    assert isinstance(ws.backend, ComfyUIBackend) and ws.project.backend.url == comfy.url
    comfy.models[("VAELoader", "vae_name")] = []  # preflight runs on the engine button
    ws.switch_backend("mock")
    with pytest.raises(BackendError, match="models/vae"):
        ws.switch_backend("comfyui", comfy.url)
    assert ws.project.backend.kind == "mock"
    assert ws.switch_backend("mock") == "バックエンド: モック"


def test_ui_backend_button(comfy, tmp_path):
    ui = pytest.importorskip("tachiemaker.ui")
    ws = Workspace.create(tmp_path, "d", W, H)
    app = ui.build_app(ws)
    do_backend = next(f.fn for f in app.fns.values() if f.name == "do_backend")
    kind, loras, msg = do_backend("comfyui", comfy.url)
    assert "ComfyUI" in msg and "style-a.safetensors" in loras["choices"][1]
    kind, _, msg = do_backend("comfyui", f"http://127.0.0.1:{_closed_port()}")
    assert "接続できません" in msg and "変えていません" in msg and kind["value"] == "comfyui"
