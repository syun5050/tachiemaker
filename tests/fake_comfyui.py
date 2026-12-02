"""A tiny stand-in for ComfyUI's HTTP API, on 127.0.0.1 only (no GPU, no network).

It does what MOSS does at the level the app can see: it redraws the WHOLE
picture (every pixel changes), and it also writes ComfyUI's own masked
composite to the other SaveImage node. Endpoints: /system_stats,
/object_info/LoraLoader, /upload/image, /prompt, /history/<id>, /view.
"""

from __future__ import annotations

import email.parser
import email.policy
import io
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image


class FakeComfy:
    def __init__(self, loras=("style-a.safetensors", "moss-masterpieces-moss-timestep.safetensors",
                              "moss_image_edit_lora_rank_64_bf16.safetensors")):
        self.loras = list(loras)
        # model files per loader input, as /object_info lists them
        self.models = {
            ("UNETLoader", "unet_name"): ["moss_image_sft_int8_convrot.safetensors"],
            ("CLIPLoader", "clip_name"): ["qwen3.5_9b_w4a8_gptq.safetensors"],
            ("VAELoader", "vae_name"): ["flux2-vae_small.safetensors"],
        }
        self.classes = {
            "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoader", "LoraLoaderModelOnly",
            "SkipLayerGuidanceDiTSimple", "TextEncodeMOSSImageEdit", "CLIPTextEncode",
            "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "LoadImage", "LoadImageMask",
            "ImageCompositeMasked", "SaveImage",
        }
        self.new_combo_format = False  # ["COMBO", {"options": [...]}] like newer ComfyUI
        self.inputs: dict[str, bytes] = {}
        self.outputs: dict[str, bytes] = {}
        self.history: dict[str, dict] = {}
        self.prompts: list[dict] = []  # every graph received, in order
        self.uploads: list[str] = []
        self.fail_run = False  # simulate an execution error
        self.pending_polls = 1  # /history answers "not yet" this many times
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeComfy":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _all_models(self) -> dict[tuple[str, str], list[str]]:
        out = dict(self.models)
        out[("LoraLoader", "lora_name")] = self.loras
        out[("LoraLoaderModelOnly", "lora_name")] = self.loras
        return out

    def _node_info(self, cls: str) -> dict:
        required = {}
        for (c, field), names in self._all_models().items():
            if c == cls:
                required[field] = ["COMBO", {"options": list(names)}] if self.new_combo_format else [list(names)]
        return {"input": {"required": required}, "name": cls}

    # -- "execution" -------------------------------------------------------------
    def _execute(self, graph: dict) -> dict:
        def img_of(node_id: str) -> Image.Image:
            return Image.open(io.BytesIO(self.inputs[graph[node_id]["inputs"]["image"]])).convert("RGB")

        outputs: dict[str, dict] = {}
        latent = next(n for n in graph.values() if n["class_type"].startswith("Empty"))
        w, h = latent["inputs"]["width"], latent["inputs"]["height"]
        seed = next(n["inputs"]["seed"] for n in graph.values() if n["class_type"] == "KSampler")
        rng = np.random.default_rng(seed)
        loaders = [n for n in graph.values() if n["class_type"] == "LoadImage"]
        if loaders:  # edit: redraw everything from the input picture
            src = np.asarray(img_of(next(k for k, n in graph.items() if n["class_type"] == "LoadImage")))
            if src.shape[:2] != (h, w):
                raise ValueError("latent size differs from the input image")
            shift = rng.integers(20, 236, 3, dtype=np.int16)
            raw = ((src.astype(np.int16) + shift) % 256).astype(np.uint8)
        else:  # text to image
            batch = latent["inputs"].get("batch_size", 1)
            raw = rng.integers(0, 256, (batch, h, w, 3), dtype=np.uint8)
        for nid, node in graph.items():
            if node["class_type"] != "SaveImage":
                continue
            src_id = node["inputs"]["images"][0]
            src_node = graph[src_id]
            if src_node["class_type"] == "ImageCompositeMasked":  # ComfyUI-side composite
                mask_id = src_node["inputs"]["mask"][0]
                m = np.asarray(img_of(mask_id))[:, :, 0:1] > 127
                frames = [np.where(m, raw, np.asarray(img_of(src_node["inputs"]["destination"][0])))]
            else:
                frames = list(raw) if raw.ndim == 4 else [raw]
            images = []
            for i, f in enumerate(frames):
                name = f"{node['inputs']['filename_prefix'].replace('/', '_')}_{uuid.uuid4().hex[:6]}_{i}.png"
                buf = io.BytesIO()
                Image.fromarray(f, "RGB").save(buf, format="PNG")
                self.outputs[name] = buf.getvalue()
                images.append({"filename": name, "subfolder": "", "type": "output"})
            outputs[nid] = {"images": images}
        return outputs

    # -- HTTP --------------------------------------------------------------------
    def _handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output quiet
                pass

            def _send(self, code: int, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlsplit(self.path)
                if u.path == "/system_stats":
                    return self._send(200, {"system": {"os": "fake"}})
                if u.path == "/object_info":
                    return self._send(200, {c: fake._node_info(c) for c in fake.classes})
                if u.path.startswith("/object_info/"):
                    cls = u.path.rsplit("/", 1)[1]
                    return self._send(200, {cls: fake._node_info(cls)} if cls in fake.classes else {})
                if u.path.startswith("/history/"):
                    pid = u.path.rsplit("/", 1)[1]
                    with fake._lock:
                        if fake.pending_polls > 0:
                            fake.pending_polls -= 1
                            return self._send(200, {})
                        return self._send(200, {pid: fake.history[pid]} if pid in fake.history else {})
                if u.path == "/view":
                    name = parse_qs(u.query)["filename"][0]
                    if name not in fake.outputs:
                        return self._send(404, {"error": "not found"})
                    return self._send(200, fake.outputs[name], "image/png")
                return self._send(404, {"error": "unknown"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                if self.path == "/upload/image":
                    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(
                        b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
                    fields, data, fname = {}, None, None
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition")
                        if part.get_filename():
                            data, fname = part.get_payload(decode=True), part.get_filename()
                        else:
                            fields[name] = part.get_content().strip()
                    sub = fields.get("subfolder", "")
                    key = f"{sub}/{fname}" if sub else fname
                    fake.inputs[key] = data
                    fake.uploads.append(key)
                    return self._send(200, {"name": fname, "subfolder": sub, "type": "input"})
                if self.path == "/prompt":
                    graph = json.loads(body)["prompt"]
                    fake.prompts.append(graph)
                    errors = {}
                    for nid, node in graph.items():
                        cls = node["class_type"]
                        for (c, field), names in fake._all_models().items():
                            if c == cls and node["inputs"].get(field) not in names:
                                errors[nid] = {"class_type": cls, "errors": [{
                                    "message": "Value not in list",
                                    "details": f"{field}: '{node['inputs'].get(field)}' not in list"}]}
                    if errors:
                        return self._send(400, {
                            "error": {"type": "prompt_outputs_failed_validation",
                                      "message": "Prompt outputs failed validation"},
                            "node_errors": errors})
                    pid = uuid.uuid4().hex
                    if fake.fail_run:
                        fake.history[pid] = {"outputs": {}, "status": {
                            "status_str": "error", "completed": False, "messages": [
                                ["execution_error", {"exception_message": "CUDA out of memory"}]]}}
                    else:
                        fake.history[pid] = {"outputs": fake._execute(graph),
                                             "status": {"status_str": "success", "completed": True}}
                    return self._send(200, {"prompt_id": pid, "number": len(fake.prompts), "node_errors": {}})
                return self._send(404, {"error": "unknown"})

        return H
