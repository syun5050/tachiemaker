"""fix/parts-cleanup: specks, mottled owners, no 「その他」, part layouts, BF16 preset (no GPU)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage

from tachiemaker import mingparts, parts
from tachiemaker.backends.base import BackendError
from tachiemaker.backends.comfyui import bundled_path
from tachiemaker.backends.ming import MingLayerClient
from tachiemaker.workspace import Workspace

from test_ming_v1 import H, W, StubComfy, base_from, make_ws, ming_layers


# -- 1. 土台のゴミ ---------------------------------------------------------------------
def _speck_base() -> np.ndarray:
    base = np.zeros((200, 160, 4), np.uint8)
    base[40:160, 40:120] = (200, 100, 50, 255)  # the body
    base[10, 10] = (9, 9, 9, 8)  # faint: alpha 8
    base[39, 60] = (9, 9, 9, 5)  # faint, touching the body
    base[5:8, 140:143] = (9, 9, 9, 200)  # 9 px island away from the body
    base[170:180, 10:20] = (9, 9, 9, 200)  # 100 px island
    return base


def test_clean_base_drops_faint_pixels_and_small_islands_by_picture_size():
    base = _speck_base()
    out, n = parts.clean_base(base)
    # 160 px wide: the island limit is 64 * (160/1024)^2 = 2 px, so only the faint pixels go
    assert n == 2 and out[10, 10, 3] == 0 and out[39, 60, 3] == 0 and out[6, 141, 3] == 200
    big = np.zeros((800, 1024, 4), np.uint8)  # 1024 wide: limit 64 px
    big[100:700, 300:700] = (200, 100, 50, 255)
    big[10:13, 10:13] = (9, 9, 9, 200)  # 9 px: goes
    big[750:760, 10:20] = (9, 9, 9, 200)  # 100 px: stays
    out, n = parts.clean_base(big)
    assert n == 9 and out[11, 11, 3] == 0 and out[755, 15, 3] == 200
    assert (out[:, :, :3] == big[:, :, :3]).all()  # only the alpha changes
    assert np.array_equal(out[100:700, 300:700], big[100:700, 300:700])


def test_load_base_cleans_but_the_file_stays_and_the_setting_turns_it_off(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    path = tmp_path / "base" / "base_rgba.png"
    arr = np.asarray(Image.open(path).convert("RGBA")).copy()
    arr[2, 2] = (9, 9, 9, 6)
    Image.fromarray(arr, "RGBA").save(path)
    before = path.read_bytes()
    assert parts.load_base(tmp_path)[2, 2, 3] == 0 and parts.base_specks(tmp_path) == 1
    assert path.read_bytes() == before
    item = next(i for i in ws.run_check().items if i.name == "土台のゴミ")
    assert item.ok and "1 画素" in item.detail
    ws.project.clean_specks = False
    ws.save()
    assert parts.load_base(tmp_path)[2, 2, 3] == 6 and parts.base_specks(tmp_path) is None


# -- 2. まだら / 3. その他 ----------------------------------------------------------------
def _run(layers: dict[str, np.ndarray]) -> mingparts.MingRun:
    return mingparts.MingRun("t", None, {}, layers)  # type: ignore[arg-type]


def test_small_islands_go_to_the_part_around_them_but_eyes_stay():
    h, w = 64, 1024  # 1024 wide: islands under 150 px move
    layers = {p.id: np.zeros((h, w, 4), np.uint8) for p in mingparts.PARTS}
    layers["topwear"][:, :] = (0, 0, 90, 255)
    layers["back-hair"][10:13, 10:13] = (0, 0, 9, 255)  # 9 px inside the topwear
    layers["topwear"][10:13, 10:13, 3] = 0
    layers["eyes"][40:42, 40:42] = (9, 90, 9, 255)  # 4 px eye: kept
    alpha = np.full((h, w), 255, np.uint8)
    own = mingparts.owners(_run(layers), alpha)
    assert (own[10:13, 10:13] == mingparts.PART_INDEX["topwear"]).all()
    assert (own[40:42, 40:42] == mingparts.PART_INDEX["eyes"]).all()
    assert (own >= 0).all()  # no 「その他」 (-2) left


def test_no_other_layer_and_far_specks_take_the_nearest_part(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    base = parts.load_base(tmp_path)
    base[125, 2] = (9, 9, 9, 200)  # far from everything (not cleaned: passed in directly)
    pieces = mingparts.part_layers(ws.ming(), base)
    assert all(pid != "other" and label != "その他" for pid, label, _ in pieces)
    claimed = sum((img[:, :, 3] > 0).astype(int) for _, _, img in pieces)
    assert (claimed == (base[:, :, 3] > 0)).all()
    assert "その他" not in mingparts.overlay_legend() and (mingparts.owner_map(ws.ming(), base[:, :, 3]) != -2).all()


# -- 4. まとめ方 ------------------------------------------------------------------------
def test_layouts_keep_the_picture_and_the_arm_side(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    pieces = mingparts.part_layers(ws.ming(), parts.load_base(tmp_path))
    simple = mingparts.layout_layers(pieces, "simple")
    names = [label for _, label, _ in simple]
    assert names[0] == "体" and names.index("体") < names.index("左腕") < names.index("頭")
    # 前髪と後ろ髪は「髪」1 枚 (fix/shoulder-edges); 後ろ髪 is not in 「体」
    assert not {"脚", "スカート", "上着", "後ろ髪", "前髪"} & set(names) and names.count("髪") == 1
    kept = mingparts.layout_layers(pieces, "simple", keep={"topwear"})  # 上着 has a folder: stays
    assert "上着" in [label for _, label, _ in kept]
    for layout in mingparts.LAYOUTS:
        out = mingparts.layout_layers(pieces, layout)
        a = sum((img[:, :, 3] > 0).astype(int) for _, _, img in out)
        b = sum((img[:, :, 3] > 0).astype(int) for _, _, img in pieces)
        assert (a == b).all() and a.max() == 1


def test_detailed_merges_a_tiny_part_into_its_longest_neighbour_on_the_same_side():
    h, w = 100, 100
    img = {k: np.zeros((h, w, 4), np.uint8) for k in ("back-hair", "bottomwear", "legs", "head")}
    img["bottomwear"][20:80, 10:60, 3] = 255
    img["back-hair"][20:80, 60:90, 3] = 255
    img["legs"][80:85, 10:12, 3] = 255  # 10 px < 1 %, touches the skirt only
    img["head"][0:20, 10:60, 3] = 255
    pieces = [(p, mingparts.PART_BY_ID[p].label, img[p]) for p in ("back-hair", "legs", "bottomwear", "head")]
    out = mingparts.layout_layers(pieces, "detailed")
    assert [label for _, label, _ in out] == ["後ろ髪", "スカート・脚", "頭"]


# -- 5. BF16 preset ----------------------------------------------------------------------
BF16 = mingparts.PRESETS["bf16-10"]


def bf16_layers() -> list[np.ndarray]:
    """10 layers in the BF16 Ming order, made from the 11-layer test picture."""
    int8 = dict(zip([p.id for p in mingparts.PRESETS["int8-11"].parts], ming_layers(True)))
    clothes = np.zeros_like(int8["topwear"])
    for pid in ("legs", "bottomwear", "topwear"):  # one layer: 服と脚
        on = int8[pid][:, :, 3] > 0
        clothes[on] = int8[pid][on]
    orn = np.zeros_like(clothes)
    orn[8:11, 60:64] = (200, 20, 120, 255)  # a hair ornament on the front hair
    have = {**int8, "clothes": clothes, "ornament": orn}
    return [have[pid] for pid in BF16.order]


def test_bf16_split_sets_up_its_slots_and_the_simple_psd(tmp_path):
    ws = Workspace.create(tmp_path, "bf", W, H)
    assert ws.project.ming.preset == "bf16-10" and ws.project.ming.part_layout == "simple"
    layers = bf16_layers()
    Image.fromarray(base_from(layers), "RGBA").save(tmp_path / "in.png")
    ws.import_base(tmp_path / "in.png")
    ws.store_split([Image.fromarray(a, "RGBA") for a in layers], {})
    run = ws.ming()
    assert run.preset == "bf16-10" and run.meta["preset"] == "bf16-10"
    ids = [s.id for s in ws.project.slots]
    assert "clothes" in ids and not {"topwear", "bottomwear", "legs"} & set(ids)
    res = ws.redraw("eyes", None, "笑い", seed=1)
    ws.adopt("eyes", "smile", "笑い", res.job_id, 0)
    report = ws.run_check()
    assert report.ok, [(i.name, i.detail) for i in report.failed()]
    top = [l.name for l in PSDImage.open(ws.export().set_dir / "character.psd")]
    assert top[0] == "体" and top[-1] == "髪"  # 飾り is a layer of its own, just under the arm folders (10b)
    assert top.index("髪飾り") < top.index("顔（肌）")
    assert "顔（肌）" in top and "頭" not in top and "肌（下地）" not in top
    with pytest.raises(ValueError, match="10 枚必要"):
        ws.store_split([Image.fromarray(a, "RGBA") for a in ming_layers(True)], {})


def test_bf16_preflight_stops_with_the_missing_file_name():
    wf = json.loads(bundled_path(BF16.workflow).read_text(encoding="utf-8"))
    classes = {n["class_type"] for k, n in wf.items() if not k.startswith("_")}
    client = MingLayerClient(StubComfy(classes), bundled_path(BF16.workflow))  # type: ignore[arg-type]
    with pytest.raises(BackendError, match="ming_image_0.2_design_layer_bf16.safetensors が見つかりません"):
        client.preflight(BF16.lora, BF16.lora_strength)
    assert client.models(BF16.lora, 1.0)[0] == "ming_image_0.2_design_layer_bf16.safetensors"
    assert BF16.lora in client.models(BF16.lora, 1.0)
    assert mingparts.default_prompt(None, "bf16-10").startswith("Decompose this image into 10 layers")


def test_bf16_split_does_not_fall_back_to_int8(tmp_path, monkeypatch):
    from tachiemaker.backends import ming as ming_mod
    import tachiemaker.backends.comfyui as cu

    wf = json.loads(bundled_path(BF16.workflow).read_text(encoding="utf-8"))
    comfy = StubComfy({n["class_type"] for k, n in wf.items() if not k.startswith("_")})
    orig = ming_mod.MingLayerClient.__init__

    def init(self, _comfy, *a, **k):
        orig(self, comfy, *a, **k)

    class FakeBackend:
        url = "stub"

        def __init__(self, *a, **k):
            pass

        def ping(self):
            pass

        def list_loras(self):
            return [BF16.lora]

    monkeypatch.setattr(ming_mod.MingLayerClient, "__init__", init)
    monkeypatch.setattr(cu, "ComfyUIBackend", FakeBackend)
    ws = make_ws(tmp_path, split=False)
    ws.set_ming_options(None, 0.0, False, preset="bf16-10")
    ws.backend = type("B", (), {})()
    with pytest.raises(BackendError, match="が見つかりません"):
        ws.split_parts()
    assert comfy.graphs == [] and ws.ming() is None


# -- 7. radio_names is gone (YMM4 does not use "*") ----------------------------------------
def test_old_radio_names_key_still_loads_and_names_have_no_star(tmp_path):
    ws = make_ws(tmp_path, mouth=True)
    res = ws.redraw("eyes", None, "笑い", seed=1)
    ws.adopt("eyes", "smile", "笑い", res.job_id, 0)
    yml = tmp_path / "project.yaml"
    yml.write_text(yml.read_text(encoding="utf-8") + "radio_names: true\n", encoding="utf-8")
    ws = Workspace.open(tmp_path, backend=ws.backend)
    out = ws.export()
    psd = PSDImage.open(out.set_dir / "character.psd")
    eyes = next(l for l in psd if l.is_group() and l.name == "目")
    assert sorted(c.name for c in eyes) == ["笑い", "通常"]
    assert "radio_names" not in out.record
