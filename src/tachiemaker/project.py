"""Project settings v1.0 (task 2): project.yaml, free slots and variants.

- Slots are any number. The default set is 右腕・左腕・表情・足・小物.
- Every slot owns a default variant "基準絵のまま" (id ``default``). It is added
  automatically and always comes first (R2.4).
- IDs follow ``schema.validate_id``. Labels may be Japanese.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .schema import validate_id

DEFAULT_VARIANT_ID = "default"
DEFAULT_VARIANT_LABEL = "基準絵のまま"
PROJECT_FILE = "project.yaml"
DEFAULT_SLOTS: tuple[tuple[str, str], ...] = (
    ("right-arm", "右腕"),
    ("left-arm", "左腕"),
    ("face", "表情"),
    ("legs", "足"),
    ("accessory", "小物"),
)


def _label(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("表示名が空です")
    if len(value) > 255:
        raise ValueError("表示名が長すぎます（255 文字まで）")
    if "/" in value or "\\" in value:
        raise ValueError(f"表示名 '{value}' にパス区切りは使えません")
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Canvas(_Strict):
    width: int = Field(gt=0, le=30000)
    height: int = Field(gt=0, le=30000)


class BackendConfig(_Strict):
    kind: Literal["mock", "comfyui"] = "mock"
    url: str = "http://127.0.0.1:8188"
    edit_workflow: str | None = None  # None: bundled moss_edit_api.json
    t2i_workflow: str | None = None  # None: bundled moss_base_api.json
    injection_table: str | None = None  # None: bundled injection_table.json
    timeout_s: float = Field(default=600.0, gt=0, le=7200)


class StyleConfig(_Strict):
    lora: str | None = None
    strength: float = Field(default=0.0, ge=0, le=10)
    base_prompt: str = ""


class MingConfig(_Strict):
    """Settings of "パーツに分ける" (Ming-Image Design-Layer)."""

    lora: str | None = None  # a LoRA of the Ming model (ComfyUI loras list)
    lora_strength: float = Field(default=0.0, ge=0, le=2)  # 0 = the same graph as without a LoRA
    # split the face once more, larger (design 4). None = the preset's default (bf16-10: off,
    # because on both test pictures it made the BF16 face worse; int8-11: on).
    face_pass: bool | None = None
    # What the face pass sends under the transparency: "rgb" = the picture's RGB as it is
    # (the alpha is dropped, the better result on the test picture), "white" = on white.
    face_pass_backdrop: Literal["rgb", "white"] = "rgb"
    # 目と眉の入れ替え: "auto" swaps Ming's 目 and 眉 layers when the 目 layer sits above the 眉
    # layer (some Ming runs mix them up), "on" always, "off" never. Saved Ming files stay as they are.
    swap_eyes_brows: Literal["auto", "on", "off"] = "auto"
    # Which Ming setup 「パーツに分ける」 uses (mingparts.PRESETS): "bf16-10" = BF16 + Tachie LoRA,
    # 10 layers; "int8-11" = the int8 model, 11 layers. A split keeps the preset it was made with.
    preset: Literal["bf16-10", "int8-11"] = "bf16-10"
    # パーツのまとめ方 in the PSD: "simple" = the fixed clothes and legs under the arms become
    # one 「体」 (後ろ髪 stays a layer of its own, at the bottom); "detailed" = one layer per part (parts under 1% of the character are merged).
    part_layout: Literal["simple", "detailed"] = "simple"
    # 腕のポーズの作り方: "ming" = 描き直した絵をもう一度 Ming で分け、その腕レイヤーをそのまま使う
    # （mingarms。候補に Ming の結果がまだ無い腕は "diff" になる）; "diff" = 元の絵と描き直した絵の差から
    # 新しい腕を推定する今までのやり方
    arm_source: Literal["ming", "diff"] = "ming"


class Variant(_Strict):
    id: str
    label: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "バリエーション ID")

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _label(v)


class Slot(_Strict):
    id: str
    label: str
    variants: list[Variant] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "スロット ID")

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _label(v)

    @model_validator(mode="after")
    def _check(self) -> "Slot":
        if not self.variants or self.variants[0].id != DEFAULT_VARIANT_ID:
            rest = [v for v in self.variants if v.id != DEFAULT_VARIANT_ID]
            self.variants = [Variant(id=DEFAULT_VARIANT_ID, label=DEFAULT_VARIANT_LABEL), *rest]
        ids = [v.id for v in self.variants]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"{self.id} のバリエーション ID が重複しています: {dup}")
        labels = [v.label for v in self.variants]
        dup_l = sorted({x for x in labels if labels.count(x) > 1})
        if dup_l:
            raise ValueError(f"{self.id} のバリエーション表示名が重複しています: {dup_l}")
        return self

    def variant(self, variant_id: str) -> Variant:
        for v in self.variants:
            if v.id == variant_id:
                return v
        raise KeyError(f"{self.id} にバリエーション '{variant_id}' はありません")

    def add_variant(self, variant_id: str, label: str) -> Variant:
        new = Variant(id=variant_id, label=label)
        if any(v.id == new.id for v in self.variants):
            raise ValueError(f"バリエーション ID '{new.id}' は既にあります")
        if any(v.label == new.label for v in self.variants):
            raise ValueError(f"バリエーション表示名 '{new.label}' は既にあります")
        self.variants.append(new)
        return new


def default_slots() -> list[Slot]:
    return [Slot(id=i, label=l) for i, l in DEFAULT_SLOTS]


class Project(_Strict):
    name: str
    canvas: Canvas
    backend: BackendConfig = Field(default_factory=BackendConfig)
    style: StyleConfig = Field(default_factory=StyleConfig)
    ming: MingConfig = Field(default_factory=MingConfig)
    feather_px: int = Field(default=4, ge=0, le=64)
    slots: list[Slot] = Field(default_factory=default_slots)
    # Growth of a Ming slot range in pixels on a 1024 px wide picture (slot ID -> px).
    # Missing slots use the default in mingparts.SLOT_TABLE.
    slot_grow_px: dict[str, int] = Field(default_factory=dict)
    # 腕の「ポーズを変える（範囲を広げる）」: arm slot IDs whose range is the whole movable box
    slot_pose: list[str] = Field(default_factory=list)
    # 土台のゴミを消す: faint pixels and small islands away from the body are made transparent
    # when the base is read (parts.load_base). base_rgba.png itself is never changed.
    clean_specks: bool = True

    @model_validator(mode="before")
    @classmethod
    def _drop_old_keys(cls, data: Any) -> Any:
        # radio_names（名前の頭の「*」）はやめた: YMM4 では 1 つだけ選ぶ形にならなかった。古い project.yaml は読める
        if isinstance(data, dict) and "radio_names" in data:
            data = {k: v for k, v in data.items() if k != "radio_names"}
        return data

    @field_validator("slot_pose")
    @classmethod
    def _v_pose(cls, v: list[str]) -> list[str]:
        for k in v:
            validate_id(k, "スロット ID")
        return sorted(set(v))

    @field_validator("slot_grow_px")
    @classmethod
    def _v_grow(cls, v: dict[str, int]) -> dict[str, int]:
        for k, px in v.items():
            validate_id(k, "スロット ID")
            if not 0 <= px <= 128:
                raise ValueError(f"{k} の範囲の広さ {px} は 0〜128 にしてください")
        return v

    @field_validator("name")
    @classmethod
    def _v_name(cls, v: str) -> str:
        return _label(v)

    @model_validator(mode="after")
    def _check(self) -> "Project":
        if not self.slots:
            raise ValueError("スロットが 1 つもありません")
        ids = [s.id for s in self.slots]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"スロット ID が重複しています: {dup}")
        labels = [s.label for s in self.slots]
        dup_l = sorted({x for x in labels if labels.count(x) > 1})
        if dup_l:
            raise ValueError(f"スロット表示名が重複しています: {dup_l}")
        return self

    def slot(self, slot_id: str) -> Slot:
        for s in self.slots:
            if s.id == slot_id:
                return s
        raise KeyError(f"スロット '{slot_id}' はありません")

    def add_slot(self, slot_id: str, label: str) -> Slot:
        new = Slot(id=slot_id, label=label)
        if any(s.id == new.id for s in self.slots):
            raise ValueError(f"スロット ID '{new.id}' は既にあります")
        if any(s.label == new.label for s in self.slots):
            raise ValueError(f"スロット表示名 '{new.label}' は既にあります")
        self.slots.append(new)
        return new


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader: Any, node: Any) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for k_node, v_node in node.value:
        key = loader.construct_object(k_node, deep=True)
        if key in out:
            raise ValueError(f"YAML のキー '{key}' が重複しています")
        out[key] = loader.construct_object(v_node, deep=True)
    return out


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _expand(data: dict[str, Any]) -> dict[str, Any]:
    """Accept design.md's short slot form ``{id, label}`` as well as full form."""
    return data


def load_project(path: str | Path) -> Project:
    """Read project.yaml (or a folder containing it)."""
    path = Path(path)
    if path.is_dir():
        path = path / PROJECT_FILE
    data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_UniqueKeyLoader)
    if not isinstance(data, dict):
        raise ValueError("project.yaml はマッピングで書いてください")
    return Project.model_validate(_expand(data))


def dump_project(project: Project) -> str:
    return yaml.safe_dump(project.model_dump(mode="json"), allow_unicode=True, sort_keys=False)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_project(project: Project, folder: str | Path) -> Path:
    """Write ``<folder>/project.yaml`` atomically. Validates by round trip first."""
    text = dump_project(project)
    Project.model_validate(yaml.safe_load(text))
    path = Path(folder) / PROJECT_FILE
    _atomic_write(path, text)
    return path


def new_project(name: str, width: int, height: int, **kwargs: Any) -> Project:
    return Project(name=name, canvas=Canvas(width=width, height=height), **kwargs)


# -- working state (state.json) ---------------------------------------------
def load_state(folder: str | Path) -> dict[str, Any]:
    path = Path(folder) / "state.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(folder: str | Path, state: dict[str, Any]) -> Path:
    path = Path(folder) / "state.json"
    _atomic_write(path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    return path
