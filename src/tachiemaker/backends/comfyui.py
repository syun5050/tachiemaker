"""ComfyUI backend (task 12): send the bundled MOSS workflows to a ComfyUI server.

Flow per candidate (ComfyUI's standard HTTP API):
    POST /upload/image   base picture and mask -> names on the server
    POST /prompt         the workflow with values put in by the injection table
    GET  /history/{id}   wait until the run is done
    GET  /view           download the output image
LoRA list: GET /object_info/LoraLoader.

The values go exactly where ``workflows/injection_table.json`` says: prompt,
negative, seed, lora_name, strength (both strength_model and strength_clip),
image and mask; batch for the base-picture workflow.

MOSS redraws the WHOLE picture. This backend returns the raw redraw (the
workflow's "raw" SaveImage node); ``parts.run_edit`` then keeps only the part
inside the mask with ``compose.build_variant``, so the outside of the mask stays
the base picture byte for byte. The workflow's own ComfyUI-side composite is
ignored.

The app does not know the model. Swapping the workflow JSON (and its row in the
injection table) changes the model.
"""

from __future__ import annotations

import copy
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from PIL import Image

from .base import (
    BackendError, BackendInfo, EditRequest, T2IRequest, check_edit_request, check_lora,
)

EDIT_WORKFLOW = "moss_edit_api.json"
T2I_WORKFLOW = "moss_base_api.json"
INJECTION_TABLE = "injection_table.json"
# Which SaveImage node holds the picture we want. The injection table has no
# output row, so the bundled workflows are listed here; a table row
# ``"output": {"node_id": ...}`` overrides it.
DEFAULT_OUTPUT_NODES = {
    "moss_edit_api.json": "16",  # raw redraw (node 15 is ComfyUI's own composite)
    "moss_base_api.json": "11",
}
LATENT_CLASSES = ("EmptyFlux2LatentImage", "EmptyLatentImage", "EmptySD3LatentImage")
UPLOAD_SUBFOLDER = "tachiemaker"


def bundled_path(name: str) -> Path:
    return Path(str(resources.files("tachiemaker.backends").joinpath("workflows", name)))


def load_workflow(path: str | Path) -> dict[str, Any]:
    """API-format workflow. Accepts ``{"prompt": {...}}`` or the bare node map."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    graph = data.get("prompt", data) if isinstance(data, dict) else None
    if not isinstance(graph, dict) or not all(
        isinstance(v, dict) and "class_type" in v for v in graph.values()
    ):
        raise BackendError(f"ComfyUI の API 形式のワークフローではありません: {path}")
    return graph


@dataclass(frozen=True)
class Slot:
    node_id: str
    inputs: tuple[str, ...]


def _slot(row: Any) -> Slot | None:
    if not isinstance(row, dict) or row.get("node_id") is None:
        return None
    names = row.get("input_name")
    names = tuple(names) if isinstance(names, list) else (names,)
    return Slot(str(row["node_id"]), tuple(str(n) for n in names))


@dataclass(frozen=True)
class Injection:
    workflow: str
    fields: dict[str, Slot]
    output: str

    @classmethod
    def from_table(cls, table: dict[str, Any], workflow_name: str, graph: dict[str, Any]) -> "Injection":
        rows = table.get("workflows", table).get(workflow_name)
        if not isinstance(rows, dict):
            raise BackendError(f"差し込み表に {workflow_name} の行がありません")
        fields = {k: s for k, v in rows.items() if (s := _slot(v)) is not None and k != "output"}
        out = _slot(rows.get("output"))
        output = out.node_id if out else DEFAULT_OUTPUT_NODES.get(workflow_name, "")
        if not output:
            saves = [nid for nid, n in graph.items() if n.get("class_type") == "SaveImage"]
            if len(saves) != 1:
                raise BackendError(f"{workflow_name} の出力ノードが決められません（差し込み表に output を書いてください）")
            output = saves[0]
        for name, s in [*fields.items(), ("output", Slot(output, ()))]:
            node = graph.get(s.node_id)
            if node is None:
                raise BackendError(f"差し込み表の {name} のノード {s.node_id} が {workflow_name} にありません")
            missing = [i for i in s.inputs if i not in node.get("inputs", {})]
            if missing:
                raise BackendError(f"差し込み表の {name}: ノード {s.node_id} に入力 {missing} がありません")
        return cls(workflow_name, fields, output)

    def put(self, graph: dict[str, Any], field: str, value: Any) -> None:
        s = self.fields.get(field)
        if s is None:
            raise BackendError(f"{self.workflow} には {field} の差し込み先がありません")
        for name in s.inputs:
            graph[s.node_id]["inputs"][name] = value

    def has(self, field: str) -> bool:
        return field in self.fields

    def get(self, graph: dict[str, Any], field: str) -> Any:
        s = self.fields[field]
        return graph[s.node_id]["inputs"][s.inputs[0]]


def _set_canvas(graph: dict[str, Any], width: int, height: int) -> None:
    """Make the empty latent match the base picture, so the redraw lines up."""
    for node in graph.values():
        if node.get("class_type") in LATENT_CLASSES:
            node["inputs"]["width"] = width
            node["inputs"]["height"] = height


# Loader nodes whose file inputs must exist on the server: (input, models/<folder>)
MODEL_INPUTS: dict[str, tuple[tuple[str, str], ...]] = {
    "UNETLoader": (("unet_name", "diffusion_models"),),
    "CLIPLoader": (("clip_name", "text_encoders"),),
    "VAELoader": (("vae_name", "vae"),),
    "LoraLoader": (("lora_name", "loras"),),
    "LoraLoaderModelOnly": (("lora_name", "loras"),),
    "CheckpointLoaderSimple": (("ckpt_name", "checkpoints"),),
}
SIZE_STEP = 16  # Flux2-type empty latents round width/height to this


def _choices(node_info: Any, field: str) -> list[str] | None:
    """Options of a combo input in /object_info, old (``[[...]]``) or new (``["COMBO", {options}]``) form."""
    try:
        spec = node_info["input"].get("required", {}).get(field) or node_info["input"].get("optional", {})[field]
    except (KeyError, TypeError, AttributeError):
        return None
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return [str(x) for x in spec[0]]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return [str(x) for x in spec[1].get("options", [])]
    return None


def _bypass_node(graph: dict[str, Any], node_id: str) -> None:
    """Remove a model/clip pass-through node: links to its output 0 go to its ``model``
    input, links to output 1 go to its ``clip`` input."""
    node = graph.pop(node_id)
    feeds = {0: node["inputs"].get("model"), 1: node["inputs"].get("clip")}
    for other in graph.values():
        for key, val in other.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and str(val[0]) == node_id:
                src = feeds.get(val[1])
                if src is None:
                    raise BackendError(f"ノード {node_id} を外せません（出力 {val[1]} の代わりがありません）")
                other["inputs"][key] = list(src)


def _check_size(width: int, height: int) -> None:
    if width % SIZE_STEP or height % SIZE_STEP:
        raise BackendError(
            f"基準絵の幅と高さは16の倍数にしてください（今は {width}x{height}）。"
            "MOSSの出力サイズが合わなくなります")


def _check_seed(seed: int) -> None:
    if int(seed) < 0:
        raise BackendError(f"シードは0以上にしてください（今は {seed}）")


def _is_local(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _check_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise BackendError(f"ComfyUI の URL は http://ホスト:ポート の形にしてください: {url!r}")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _multipart(fields: dict[str, str], file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    out.write(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n".encode()
    )
    out.write(data)
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def _comfy_error(body: str) -> str:
    """Short Japanese summary of a ComfyUI error body (/prompt 400 or history)."""
    try:
        data = json.loads(body)
    except ValueError:
        return body[:300]
    msgs = []
    err = data.get("error")
    if isinstance(err, dict):
        msgs.append(str(err.get("message") or err.get("type") or err))
    for nid, ne in (data.get("node_errors") or {}).items():
        for e in ne.get("errors", []):
            detail = e.get("details") or e.get("message")
            msgs.append(f"ノード {nid}（{ne.get('class_type', '?')}）: {detail}")
    return "; ".join(msgs) or body[:300]


class ComfyUIBackend:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8188",
        *,
        edit_workflow: str | Path | None = None,
        t2i_workflow: str | Path | None = None,
        injection_table: str | Path | None = None,
        timeout_s: float = 600.0,
        poll_s: float = 1.0,
        request_timeout_s: float = 30.0,
    ):
        self.url = _check_url(url)
        self.edit_path = Path(edit_workflow) if edit_workflow else bundled_path(EDIT_WORKFLOW)
        self.t2i_path = Path(t2i_workflow) if t2i_workflow else bundled_path(T2I_WORKFLOW)
        table_path = Path(injection_table) if injection_table else bundled_path(INJECTION_TABLE)
        self.table = json.loads(table_path.read_text(encoding="utf-8-sig"))
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.request_timeout_s = request_timeout_s
        self.client_id = f"tachiemaker-{uuid.uuid4().hex[:12]}"
        # A Windows proxy/VPN setting can catch even 127.0.0.1; local servers go direct.
        self._opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
                        if _is_local(self.url) else urllib.request.build_opener())
        self._edit = self._prepare(self.edit_path)
        self._t2i = self._prepare(self.t2i_path)

    def _prepare(self, path: Path) -> tuple[dict[str, Any], Injection]:
        graph = load_workflow(path)
        return graph, Injection.from_table(self.table, path.name, graph)

    # -- HTTP -------------------------------------------------------------------
    def _request(self, method: str, path: str, *, data: bytes | None = None,
                 ctype: str | None = None) -> bytes:
        req = urllib.request.Request(self.url + path, data=data, method=method)
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with self._opener.open(req, timeout=self.request_timeout_s) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise BackendError(f"ComfyUI がエラーを返しました（{exc.code}）: {_comfy_error(body)}") from exc
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise BackendError(f"ComfyUI（{self.url}）に接続できません: {reason}") from exc

    def _json(self, method: str, path: str, payload: Any | None = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        raw = self._request(method, path, data=data, ctype="application/json" if data else None)
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise BackendError(f"ComfyUI の応答が JSON ではありません: {path}") from exc

    def ping(self) -> None:
        """Raise BackendError when the server cannot be reached."""
        self._json("GET", "/system_stats")

    def upload(self, img: Image.Image, name: str) -> str:
        body, ctype = _multipart(
            {"type": "input", "subfolder": UPLOAD_SUBFOLDER, "overwrite": "true"},
            "image", name, _png_bytes(img),
        )
        raw = self._request("POST", "/upload/image", data=body, ctype=ctype)
        try:
            info = json.loads(raw)
        except ValueError as exc:
            raise BackendError("ComfyUI のアップロード応答が読めません") from exc
        sub = info.get("subfolder") or ""
        return f"{sub}/{info['name']}" if sub else info["name"]

    def _in_queue(self, pid: str) -> bool:
        """True when ``pid`` is running or waiting (or the queue cannot be read)."""
        try:
            q = self._json("GET", "/queue")
        except BackendError:
            return True
        if not isinstance(q, dict) or not ({"queue_running", "queue_pending"} & set(q)):
            return True  # a server without /queue: do not guess
        for item in [*q.get("queue_running", []), *q.get("queue_pending", [])]:
            if isinstance(item, list) and len(item) > 1 and item[1] == pid:
                return True
        return False

    def run(self, graph: dict[str, Any], output_node: str, timeout_s: float | None = None) -> list[Image.Image]:
        res = self._json("POST", "/prompt", {"prompt": graph, "client_id": self.client_id})
        if res.get("node_errors"):
            raise BackendError(f"ComfyUI がワークフローを受け付けません: {_comfy_error(json.dumps(res))}")
        pid = res.get("prompt_id")
        if not pid:
            raise BackendError(f"ComfyUI が prompt_id を返しませんでした: {res}")
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        missing = 0
        while True:
            hist = self._json("GET", f"/history/{urllib.parse.quote(pid)}").get(pid)
            if hist:
                status = hist.get("status") or {}
                if status.get("status_str") == "error":
                    msgs = [m[1].get("exception_message", "") for m in status.get("messages", [])
                            if isinstance(m, list) and len(m) == 2 and m[0] == "execution_error"]
                    if not msgs and any(isinstance(m, list) and m and m[0] == "execution_interrupted"
                                        for m in status.get("messages", [])):
                        raise BackendError("ComfyUI で実行が中断されました（ComfyUI の画面で止めたり消したりしていませんか）")
                    raise BackendError("ComfyUI の実行に失敗しました: " + ("; ".join(msgs) or "理由不明"))
                if status.get("completed", True) and output_node in hist.get("outputs", {}):
                    break
                if status.get("completed"):
                    raise BackendError(f"ComfyUI の出力ノード {output_node} に画像がありません")
            elif not self._in_queue(pid):
                missing += 1  # neither queued nor finished: removed from the queue
                if missing >= 3:
                    raise BackendError("ComfyUI のキューからこの実行が消えました（ComfyUI の画面で消していませんか）。"
                                       "もう一度押してください")
            else:
                missing = 0
            if time.monotonic() > deadline:
                raise BackendError(f"ComfyUI が {timeout_s:.0f} 秒以内に終わりませんでした")
            time.sleep(self.poll_s)
        images = []
        for info in hist["outputs"][output_node].get("images", []):
            q = urllib.parse.urlencode({
                "filename": info["filename"], "subfolder": info.get("subfolder", ""),
                "type": info.get("type", "output"),
            })
            images.append(Image.open(io.BytesIO(self._request("GET", f"/view?{q}"))).copy())
        if not images:
            raise BackendError(f"ComfyUI の出力ノード {output_node} に画像がありません")
        return images

    # -- EditBackend ------------------------------------------------------------
    def info(self) -> BackendInfo:
        graph, _ = self._edit
        unets = sorted({n["inputs"].get("unet_name") or n["inputs"].get("ckpt_name", "")
                        for n in graph.values() if n.get("class_type") in ("UNETLoader", "CheckpointLoaderSimple")})
        return BackendInfo(kind="comfyui", model=", ".join(u for u in unets if u),
                           workflow=self.edit_path.name, extra={"url": self.url})

    def list_loras(self) -> list[str]:
        data = self._json("GET", "/object_info/LoraLoader")
        names = _choices(data.get("LoraLoader") if isinstance(data, dict) else None, "lora_name")
        if names is None:
            raise BackendError("ComfyUI に LoraLoader がありません")
        return names

    def _style(self, graph: dict[str, Any], inj: Injection, lora: str | None, strength: float) -> None:
        if lora:
            inj.put(graph, "lora_name", lora)
            inj.put(graph, "strength", float(strength))
        elif inj.has("lora_name"):
            # "none": take the style-LoRA node out of the graph. Leaving it at strength 0
            # still makes ComfyUI check that its file exists ("Value not in list").
            _bypass_node(graph, inj.fields["lora_name"].node_id)

    def preflight(self) -> None:
        """Check, before any redraw, that ComfyUI has every node and model file the workflows use.

        All problems are collected into one message. The style-LoRA slot is not checked: with
        "none" it is taken out of the graph, and a chosen LoRA is checked by ``check_lora``.
        """
        info = self._json("GET", "/object_info")
        if not isinstance(info, dict):
            raise BackendError("ComfyUI の /object_info が読めません")
        problems: list[str] = []
        seen: set[tuple[str, str]] = set()
        for graph, inj in (self._edit, self._t2i):
            style = inj.fields["lora_name"].node_id if inj.has("lora_name") else None
            for nid, node in graph.items():
                cls = node.get("class_type", "")
                if cls not in info:
                    msg = f"ComfyUI にノード {cls} がありません。MOSS 対応の新しい ComfyUI で起動してください"
                    if msg not in problems:
                        problems.append(msg)
                    continue
                if nid == style:
                    continue
                for field, folder in MODEL_INPUTS.get(cls, ()):
                    name = node.get("inputs", {}).get(field)
                    if not isinstance(name, str) or (cls, name) in seen:
                        continue
                    seen.add((cls, name))
                    choices = _choices(info[cls], field)
                    if choices is not None and name not in choices:
                        problems.append(f"ComfyUI の models/{folder} に {name} がありません")
        if problems:
            raise BackendError("ComfyUI の準備が足りません: " + "; ".join(problems))

    def edit(self, req: EditRequest) -> list[Image.Image]:
        """One redraw per candidate; candidate i uses seed + i. Returns the RAW full redraws."""
        _check_size(*req.base.size)
        _check_seed(req.seed)
        check_edit_request(req)
        check_lora(self, req.lora)
        template, inj = self._edit
        w, h = req.base.size
        # MOSS paints on an opaque picture: put the base on white (design.md).
        flat = Image.new("RGB", (w, h), (255, 255, 255))
        flat.paste(req.base.convert("RGBA"), (0, 0), req.base.convert("RGBA"))
        mask = req.mask.convert("L").point(lambda v: 255 if v > 0 else 0).convert("RGB")  # red channel
        tag = uuid.uuid4().hex[:8]
        base_name = self.upload(flat, f"base-{tag}.png")
        mask_name = self.upload(mask, f"mask-{tag}.png")
        out: list[Image.Image] = []
        for i in range(req.n):
            graph = copy.deepcopy(template)
            inj.put(graph, "prompt", req.prompt)
            if req.negative.strip():
                inj.put(graph, "negative", req.negative)  # empty: keep the workflow's negative
            inj.put(graph, "seed", int(req.seed) + i)
            self._style(graph, inj, req.lora, req.strength)
            inj.put(graph, "image", base_name)
            inj.put(graph, "mask", mask_name)
            _set_canvas(graph, w, h)
            img = self.run(graph, inj.output)[0].convert("RGB")
            if img.size != (w, h):
                raise BackendError(f"ComfyUI の出力 {img.size} が基準絵 {(w, h)} と違います")
            out.append(img)
        return out

    def txt2img(self, req: T2IRequest) -> list[Image.Image]:
        _check_size(req.width, req.height)
        _check_seed(req.seed)
        check_lora(self, req.lora)
        template, inj = self._t2i
        graph = copy.deepcopy(template)
        if req.prompt.strip():
            inj.put(graph, "prompt", req.prompt)
        if req.negative.strip():
            inj.put(graph, "negative", req.negative)
        inj.put(graph, "seed", int(req.seed))
        self._style(graph, inj, req.lora, req.strength)
        if inj.has("batch"):
            inj.put(graph, "batch", int(req.n))
        _set_canvas(graph, req.width, req.height)
        return [im.convert("RGB") for im in self.run(graph, inj.output)]
