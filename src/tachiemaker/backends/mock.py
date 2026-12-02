"""Mock backend: deterministic fake redraw with no GPU (task 6).

Inside the mask it shifts the hue of the base picture by an amount derived from
(prompt, seed, index) and writes the instruction text into the masked area.
Outside the mask it returns the base as is. The same input always gives the
same output. Used for tests, UI development and GPU-free trials.
"""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .base import (
    BackendInfo, EditRequest, T2IRequest, check_edit_request, check_lora,
)

MOCK_LORAS = ["mock-style.safetensors", "mock-sketch.safetensors"]
_JP_FONTS = ("C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")


def _font(size: int = 14):
    """A font that has Japanese glyphs; the default font draws them as boxes."""
    for name in _JP_FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _digest(*parts: object) -> int:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


class MockBackend:
    def info(self) -> BackendInfo:
        return BackendInfo(kind="mock", model="mock-v1", workflow="mock-edit")

    def list_loras(self) -> list[str]:
        return list(MOCK_LORAS)

    def txt2img(self, req: T2IRequest) -> list[Image.Image]:
        check_lora(self, req.lora)
        out = []
        for i in range(req.n):
            d = _digest("t2i", req.prompt, req.seed, i)
            rng = np.random.default_rng(d)
            arr = np.full((req.height, req.width, 3), 255, dtype=np.uint8)
            x0, x1 = req.width // 4, req.width * 3 // 4
            y0, y1 = req.height // 10, req.height * 9 // 10
            arr[y0:y1, x0:x1] = rng.integers(40, 220, 3, dtype=np.uint8)
            img = Image.fromarray(arr, "RGB")
            ImageDraw.Draw(img).text((x0 + 4, y0 + 4), f"モック {req.seed}+{i}", fill=(0, 0, 0), font=_font(16))
            out.append(img.convert("RGBA"))
        return out

    def edit(self, req: EditRequest) -> list[Image.Image]:
        check_edit_request(req)
        check_lora(self, req.lora)
        base = req.base.convert("RGBA")
        mask = req.mask.convert("L")
        bbox = mask.getbbox()
        out: list[Image.Image] = []
        for i in range(req.n):
            d = _digest("edit", req.prompt, req.negative, req.lora, req.strength, req.seed, i)
            shift = 24 + int(d % 208)  # hue step out of 256, never 0
            hsv = np.asarray(base.convert("RGB").convert("HSV"), dtype=np.uint8).copy()
            hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int32) + shift) % 256).astype(np.uint8)
            rgb = np.asarray(Image.fromarray(hsv, "HSV").convert("RGB"), dtype=np.float64)
            # Grey areas keep their colour under a hue shift, so also mix in a tint.
            tint = np.array([(d >> 8) % 256, (d >> 16) % 256, (d >> 24) % 256], dtype=np.float64)
            rgb = np.rint(rgb * 0.7 + tint * 0.3).astype(np.uint8)
            shifted = Image.fromarray(rgb, "RGB").convert("RGBA")
            shifted.putalpha(base.getchannel("A"))
            draw = ImageDraw.Draw(shifted)
            label = f"{req.prompt[:24]} #{req.seed}+{i}"
            draw.text((bbox[0] + 3, bbox[1] + 3), label, fill=(0, 0, 0, 255), font=_font(14),
                      stroke_width=2, stroke_fill=(255, 255, 255, 255))
            cand = base.copy()
            cand.paste(shifted, (0, 0), mask)  # only the masked area differs
            out.append(cand)
        return out
