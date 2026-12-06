"""Ming-Image 0.2 Design-Layer layer split through ComfyUI (standard nodes only).

The bundled ``workflows/ming_layer_api.json`` is the checked workflow as it is
(832x1216, 12 steps, CFG 2.0). The injection table puts in only the base
picture (node 49), the prompt (node 57) and the seed (node 26). Keys starting
with ``_`` (the workflow's comment) are not sent.

Output: SaveImage node 16 gets the layers in Ming order (front-most first): 11 with the
bundled int8 workflow, 10 with ``ming_layer_bf16_api.json`` (BF16 model + Tachie LoRA;
same graph, only the model file differs). ``mingparts.PRESETS`` says which one is used.

The same graph also serves the face pass (6 layers, any size: the table's
``layers`` and ``length`` rows) and a Ming LoRA (node 100 between the model and
ModelSamplingFlux). Without a LoRA, or with strength 0, node 100 is taken out and
node 42 reads the model directly, so the graph sent is exactly the checked one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from .base import BackendError
from .comfyui import MODEL_INPUTS, SIZE_STEP, ComfyUIBackend, Injection, _choices, bundled_path

MING_WORKFLOW = "ming_layer_api.json"
MING_LAYERS = 11
MING_TIMEOUT_S = 1800.0
LORA_NODE = "100"  # LoraLoaderModelOnly in ming_layer_api.json


def load_ming_workflow(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise BackendError(f"Ming のワークフローが読めません: {path}")
    graph = {k: v for k, v in data.items() if not str(k).startswith("_")}
    if not graph or not all(isinstance(v, dict) and "class_type" in v for v in graph.values()):
        raise BackendError(f"ComfyUI の API 形式のワークフローではありません: {path}")
    return graph


class MingLayerClient:
    """Run the Ming layer split on the ComfyUI server ``comfy`` talks to."""

    def __init__(self, comfy: ComfyUIBackend, workflow: str | Path | None = None,
                 timeout_s: float = MING_TIMEOUT_S):
        self.comfy = comfy
        self.path = Path(workflow) if workflow else bundled_path(MING_WORKFLOW)
        self.graph = load_ming_workflow(self.path)
        # a bundled workflow has its own row; another file uses the row of the checked one
        rows = comfy.table.get("workflows", comfy.table)
        self.inj = Injection.from_table(comfy.table, self.path.name if self.path.name in rows else MING_WORKFLOW,
                                        self.graph)
        self.timeout_s = timeout_s
        self.workflow_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def size(self) -> tuple[int, int]:
        """The size the bundled workflow was made for (832x1216)."""
        for node in self.graph.values():
            if node.get("class_type") == "EmptyQwenImageLayeredLatentImage":
                return int(node["inputs"]["width"]), int(node["inputs"]["height"])
        raise BackendError("Ming のワークフローにレイヤー用の潜在ノードがありません")

    def work_size(self, width: int, height: int) -> tuple[int, int]:
        """Ming's size for a ``width`` x ``height`` picture: the same shape, about as
        many pixels as the workflow size (so VRAM and time stay about the same),
        both sides a multiple of 16."""
        if width <= 0 or height <= 0:
            raise BackendError(f"絵の大きさが変です: {width}x{height}")
        w0, h0 = self.size()
        if width * h0 == height * w0:
            return w0, h0
        scale = ((w0 * h0) / (width * height)) ** 0.5
        w = max(SIZE_STEP, int(round(width * scale / SIZE_STEP)) * SIZE_STEP)
        h = max(SIZE_STEP, int(round(height * scale / SIZE_STEP)) * SIZE_STEP)
        return w, h

    def _set_size(self, graph: dict[str, Any], w: int, h: int) -> None:
        for node in graph.values():
            if node.get("class_type") in ("EmptyQwenImageLayeredLatentImage", "ImageScale", "ModelSamplingFlux"):
                node["inputs"]["width"] = w
                node["inputs"]["height"] = h

    def graph_for(self, lora: str | None = None, strength: float = 1.0) -> dict[str, Any]:
        """A copy of the workflow with or without the LoRA node.

        ``lora`` empty or ``strength`` 0: node 100 is removed and the nodes that read it
        read its model input instead, so the graph is the one without any LoRA."""
        graph = copy.deepcopy(self.graph)
        if lora and float(strength) != 0.0:
            self.inj.put(graph, "lora_name", lora)
            self.inj.put(graph, "strength_model", float(strength))
            return graph
        node = graph.pop(LORA_NODE, None)
        if node is not None:
            source = node["inputs"]["model"]
            for other in graph.values():
                for k, v in other.get("inputs", {}).items():
                    if v == [LORA_NODE, 0]:
                        other["inputs"][k] = list(source)
        return graph

    def models(self, lora: str | None = None, strength: float = 1.0) -> list[str]:
        names = []
        for node in self.graph_for(lora, strength).values():
            for field, _ in MODEL_INPUTS.get(node.get("class_type", ""), ()):
                v = node.get("inputs", {}).get(field)
                if isinstance(v, str):
                    names.append(v)
        return names

    def preflight(self, lora: str | None = None, strength: float = 1.0) -> None:
        """Every node class and model file the graph will use must be on the server.
        Raises BackendError."""
        info = self.comfy._json("GET", "/object_info")
        if not isinstance(info, dict):
            raise BackendError("ComfyUI の /object_info が読めません")
        problems: list[str] = []
        for node in self.graph_for(lora, strength).values():
            cls = node.get("class_type", "")
            if cls not in info:
                msg = f"ノード {cls} がありません"
                if msg not in problems:
                    problems.append(msg)
                continue
            for field, folder in MODEL_INPUTS.get(cls, ()):
                name = node.get("inputs", {}).get(field)
                choices = _choices(info[cls], field)
                if isinstance(name, str) and choices is not None and name not in choices:
                    problems.append(f"{name} が見つかりません（models/{folder} にありません）")
        if problems:
            raise BackendError("ComfyUI で Ming を使えません: " + "; ".join(problems))

    def decompose(self, base: Image.Image, prompt: str, seed: int = 42,
                  tag: str = "", *, layers: int = MING_LAYERS, size: tuple[int, int] | None = None,
                  lora: str | None = None, lora_strength: float = 1.0,
                  flatten: bool = True) -> tuple[list[Image.Image], float]:
        """``layers`` RGBA layers (Ming order; 11 for the picture, 6 for the face pass)
        and the seconds the run took (upload to last image).
        ``tag`` (the base picture's hash) goes into the uploaded file name, so ComfyUI's
        input folder shows which picture each run used. ``size`` (multiples of 16) is for
        the face pass; the default follows the picture. ``flatten`` False sends the RGB
        under the transparency as it is (ComfyUI's LoadImage drops the alpha anyway)."""
        if int(seed) < 0:
            raise BackendError(f"シードは0以上にしてください（今は {seed}）")
        if not prompt.strip():
            raise BackendError("Ming の指示文が空です")
        if layers < 1:
            raise BackendError(f"レイヤー数が変です: {layers}")
        rgba = base.convert("RGBA")
        if flatten:
            flat = Image.new("RGB", rgba.size, (255, 255, 255))  # Ming sees the picture on white
            flat.paste(rgba, (0, 0), rgba)
        else:
            flat = rgba.convert("RGB")
        t0 = time.monotonic()
        name = self.comfy.upload(flat, f"ming-base-{tag + '-' if tag else ''}{uuid.uuid4().hex[:8]}.png")
        graph = self.graph_for(lora, lora_strength)
        size = size or self.work_size(*rgba.size)
        if size[0] % SIZE_STEP or size[1] % SIZE_STEP or min(size) <= 0:
            raise BackendError(f"Ming の大きさは {SIZE_STEP} の倍数にしてください: {size[0]}x{size[1]}")
        self._set_size(graph, *size)
        self.inj.put(graph, "image", name)
        self.inj.put(graph, "prompt", prompt)
        self.inj.put(graph, "seed", int(seed))
        self.inj.put(graph, "layers", int(layers))
        self.inj.put(graph, "length", int(layers))
        images = self.comfy.run(graph, self.inj.output, timeout_s=self.timeout_s)
        seconds = time.monotonic() - t0
        if len(images) != layers:
            raise BackendError(f"Ming のレイヤーが {len(images)} 枚でした（{layers} 枚のはず）")
        for i, im in enumerate(images, start=1):
            if im.size != size:
                raise BackendError(f"Ming のレイヤー {i} の寸法 {im.size} が送った {size} と違います")
        def with_alpha(im: Image.Image) -> Image.Image:
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                return im.convert("RGBA")
            return im  # no alpha: mingparts.save_run refuses it with a reason

        return [with_alpha(im) for im in images], seconds
