"""Strict fake of the pinned KohakuMossTrainer inference API (CPU tests)."""

import json
import os
from types import SimpleNamespace

from PIL import Image

CALLS = os.environ["FAKE_CALLS"]
REQUIRED_FROM = {"variant", "dtype", "device", "adapters", "adapter_mode",
                 "text_plan", "vae_plan", "memory"}
REQUIRED_GEN = {"prompts", "negative_prompts", "sizes", "seeds", "steps", "cfg",
                "shift", "batch", "cfg_mode", "progress"}


class Stack:
    def __init__(self, partial: bool):
        self.effective_mode = (
            "merge + bypass (1 layer on stored bases)" if partial
            else "merge + bypass (2 layers on stored bases)"
        )
        self.bypassed = 1 if partial else 2
        self.earlier = {"blocks.0.attn": 1}
        if not partial:
            self.earlier["blocks.1.attn"] = 2
        self.forwards = {}
        self.originals = {}


class Backbone:
    def named_modules(self):
        for name in ("", "blocks.0.attn", "blocks.1.attn"):
            yield name, SimpleNamespace()


class Pipe:
    def __init__(self, kwargs):
        self.adapters = [Stack(bool(os.environ.get("FAKE_PARTIAL")))] if kwargs["adapters"] else []
        self.sources = {
            "transformer": os.environ.get("FAKE_DIT", "fake-transformer.safetensors"),
            "text_encoder": "fake-te",
            "vae": "fake-vae",
        }
        self.backbone = Backbone()

    def generate(self, **kwargs):
        assert set(kwargs) == REQUIRED_GEN, sorted(kwargs)
        with open(CALLS, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call": "generate", "kwargs": kwargs}, default=str) + "\n")
        height, width = kwargs["sizes"][0]
        return SimpleNamespace(
            images=[Image.new("RGB", (width, height))],
            settings={
                "sources": {"transformer": "fake-transformer.safetensors"},
                "steps": kwargs["steps"], "cfg": kwargs["cfg"], "shift": kwargs["shift"],
            },
        )


class MossPipeline:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert set(kwargs) == REQUIRED_FROM, sorted(kwargs)
        with open(CALLS, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call": "from_pretrained", "path": path,
                                     "kwargs": kwargs}, default=str) + "\n")
        return Pipe(kwargs)
