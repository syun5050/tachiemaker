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
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as r:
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

    def run(self, graph: dict[str, Any], output_node: str) -> list[Image.Image]:
        res = self._json("POST", "/prompt", {"prompt": graph, "client_id": self.client_id})
        if res.get("node_errors"):
            raise BackendError(f"ComfyUI がワークフローを受け付けません: {_comfy_error(json.dumps(res))}")
        pid = res.get("prompt_id")
        if not pid:
            raise BackendError(f"ComfyUI が prompt_id を返しませんでした: {res}")
        deadline = time.monotonic() + self.timeout_s
        while True:
            hist = self._json("GET", f"/history/{urllib.parse.quote(pid)}").get(pid)
            if hist:
                status = hist.get("status") or {}
                if status.get("status_str") == "error":
                    msgs = [m[1].get("exception_message", "") for m in status.get("messages", [])
                            if isinstance(m, list) and len(m) == 2 and m[0] == "execution_error"]
                    raise BackendError("ComfyUI の実行に失敗しました: " + ("; ".join(msgs) or "理由不明"))
                if status.get("completed", True) and output_node in hist.get("outputs", {}):
                    break
                if status.get("completed"):
                    raise BackendError(f"ComfyUI の出力ノード {output_node} に画像がありません")
            if time.monotonic() > deadline:
                raise BackendError(f"ComfyUI が {self.timeout_s:.0f} 秒以内に終わりませんでした")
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
        try:
            names = data["LoraLoader"]["input"]["required"]["lora_name"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError("ComfyUI に LoraLoader がありません") from exc
        if isinstance(names, str) and names == "COMBO":  # newer ComfyUI: options in the 2nd item
            names = data["LoraLoader"]["input"]["required"]["lora_name"][1].get("options", [])
        return list(names)

    def _style(self, graph: dict[str, Any], inj: Injection, lora: str | None, strength: float) -> None:
        if lora:
            inj.put(graph, "lora_name", lora)
            inj.put(graph, "strength", float(strength))
        else:  # "none": the loader stays but adds nothing (strength 0, design.md)
            inj.put(graph, "strength", 0.0)

    def edit(self, req: EditRequest) -> list[Image.Image]:
        """One redraw per candidate; candidate i uses seed + i. Returns the RAW full redraws."""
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
