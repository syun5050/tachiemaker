"""Make a project with a made-up Ming split, to check the screens without a GPU.

    python tests/mock_split_demo.py <new-folder>
    python -m tachiemaker.ui <new-folder> --open

The picture and the 11 layers are the synthetic ones from test_ming_v1.py,
scaled up 4x. Nothing is sent to ComfyUI ("パーツに分ける" is not used: the
split is stored directly). The redraw engine is the mock.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_ming_v1 import H, W, base_from, ming_layers  # noqa: E402

from tachiemaker.workspace import Workspace  # noqa: E402

SCALE = 4


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 1
    folder = Path(argv[0])
    if folder.exists() and any(folder.iterdir()):
        print(f"{folder} は空ではありません。新しいフォルダを指定してください", file=sys.stderr)
        return 1
    size = (W * SCALE, H * SCALE)
    small = ming_layers(mouth=True)
    layers = [Image.fromarray(a, "RGBA").resize(size, Image.Resampling.NEAREST) for a in small]
    ws = Workspace.create(folder, "mock-demo", *size)
    base = Image.fromarray(base_from(small), "RGBA").resize(size, Image.Resampling.NEAREST)  # = the layers stacked
    base.save(folder / "mock-base.png")
    ws.import_base(folder / "mock-base.png")
    _, msg = ws.store_split(layers, {"seconds": 0.0, "note": "mock split (tests/mock_split_demo.py)", "preset": "int8-11"})
    print(msg)
    print(f"python -m tachiemaker.ui {folder} --open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
