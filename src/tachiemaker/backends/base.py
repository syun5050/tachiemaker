"""EditBackend interface (task 6, design.md "バックエンド").

The app does not know which model redraws the picture. A backend takes the
base picture and a mask and returns full-canvas candidates. Pasting the
candidate back (so the outside of the mask stays untouched) is done by
``compose.py``, never by a backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from PIL import Image


class BackendError(RuntimeError):
    """Connection failure, missing LoRA, or a failed run. The message is shown to the user."""


@dataclass(frozen=True)
class EditRequest:
    base: Image.Image  # full-canvas RGBA
    mask: Image.Image  # same size, "L"; white = redraw
    prompt: str
    negative: str = ""
    lora: str | None = None
    strength: float = 0.0
    seed: int = 0
    n: int = 1
    denoise: float = 1.0


@dataclass(frozen=True)
class T2IRequest:
    prompt: str
    negative: str = ""
    width: int = 832
    height: int = 1216
    lora: str | None = None
    strength: float = 0.0
    seed: int = 0
    n: int = 1


@dataclass(frozen=True)
class BackendInfo:
    """What gets recorded with an adopted candidate (R3.3)."""

    kind: str
    model: str = ""
    workflow: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class EditBackend(Protocol):
    def info(self) -> BackendInfo: ...

    def list_loras(self) -> list[str]: ...

    def txt2img(self, req: T2IRequest) -> list[Image.Image]: ...

    def edit(self, req: EditRequest) -> list[Image.Image]: ...


def check_lora(backend: EditBackend, lora: str | None) -> None:
    """Refuse before generating when the chosen LoRA is not on the backend (R4.2)."""
    if lora is None:
        return
    available = backend.list_loras()
    if lora not in available:
        raise BackendError(
            f"LoRA '{lora}' がバックエンドにありません。選べるもの: {', '.join(available) or 'なし'}"
        )


def check_edit_request(req: EditRequest) -> None:
    if req.base.size != req.mask.size:
        raise BackendError(
            f"マスクの寸法 {req.mask.size} が基準絵 {req.base.size} と違います"
        )
    if req.n < 1 or req.n > 16:
        raise BackendError("枚数は 1〜16 にしてください")
    if not 0.0 <= req.denoise <= 1.0:
        raise BackendError("denoise は 0〜1 にしてください")
    if req.mask.getbbox() is None:
        raise BackendError("マスクが空です。描き直す範囲を塗ってください")
