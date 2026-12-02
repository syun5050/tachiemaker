from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .base import BackendError, BackendInfo, EditBackend, EditRequest, T2IRequest
from .comfyui import ComfyUIBackend
from .mock import MockBackend

if TYPE_CHECKING:
    from ..project import Project

__all__ = [
    "BackendError", "BackendInfo", "ComfyUIBackend", "EditBackend", "EditRequest",
    "MockBackend", "T2IRequest", "make_backend",
]


def make_backend(project: "Project", folder: str | Path | None = None) -> EditBackend:
    """The backend project.yaml asks for. Relative workflow paths are under the project folder."""
    cfg = project.backend
    if cfg.kind == "mock":
        return MockBackend()

    def resolve(p: str | None) -> Path | None:
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() or folder is None else Path(folder) / path

    return ComfyUIBackend(
        cfg.url,
        edit_workflow=resolve(cfg.edit_workflow),
        t2i_workflow=resolve(cfg.t2i_workflow),
        injection_table=resolve(cfg.injection_table),
        timeout_s=cfg.timeout_s,
    )
