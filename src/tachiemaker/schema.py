"""Part set, project and generation-setting contracts (tasks 1 and 4).

The part-set slice (IDs, options, defaults, draw order) lives here together
with the project settings: the fixed character/framing/style fields, the
generation canvas, poses, expressions and the single character LoRA. Plan
rows are built from this contract in prompts.py.

Rules (design.md, "エッジケース" and "同じ素材セットで全組を成立させる"):
- The five slots are fixed: body, left_arm, right_arm, face, ornament.
  "left"/"right" are the character's own left/right.
- Option and fixed-layer IDs are lowercase ASCII letters/digits joined by
  single hyphens. Windows device names are refused.
- ``none`` is the option that shows zero images. Only ``ornament`` may use
  it, and it must offer it (R6.3: "髪飾りなしの場合は飾り 0 枚").
- Combination IDs join option IDs in slot order with ``__``.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterator, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SlotId = Literal["body", "left_arm", "right_arm", "face", "ornament"]
SLOT_ORDER: tuple[str, ...] = ("body", "left_arm", "right_arm", "face", "ornament")
OPTIONAL_SLOTS: frozenset[str] = frozenset({"ornament"})
NONE_OPTION = "none"
COMBO_SEPARATOR = "__"

_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_MAX_ID_LEN = 40


def validate_id(value: str, what: str = "ID") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} が空です")
    if len(value) > _MAX_ID_LEN:
        raise ValueError(f"{what} '{value}' が長すぎます（{_MAX_ID_LEN} 文字まで）")
    if not _ID_RE.match(value):
        raise ValueError(
            f"{what} '{value}' は小文字の英数字と単一ハイフンだけで書いてください"
        )
    if value in _WINDOWS_RESERVED:
        raise ValueError(f"{what} '{value}' は Windows の予約名なので使えません")
    return value


def _validate_label(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("表示名が空です")
    if len(value) > 255:
        raise ValueError(f"表示名 '{value[:20]}…' が長すぎます（255 文字まで）")
    if "/" in value or "\\" in value:
        raise ValueError(f"表示名 '{value}' にパス区切りは使えません")
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Canvas(_Strict):
    width: int = Field(gt=0, le=30000)
    height: int = Field(gt=0, le=30000)


class PartOption(_Strict):
    id: str
    label: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "選択肢 ID")

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _validate_label(v)


class PartSlot(_Strict):
    id: SlotId
    label: str
    options: list[PartOption] = Field(min_length=1)
    default: str

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _validate_label(v)

    @property
    def optional(self) -> bool:
        return self.id in OPTIONAL_SLOTS

    def option(self, option_id: str) -> PartOption:
        for opt in self.options:
            if opt.id == option_id:
                return opt
        raise KeyError(f"{self.id} に選択肢 '{option_id}' はありません")

    def image_options(self) -> list[PartOption]:
        """Options that carry an image (everything except ``none``)."""
        return [o for o in self.options if o.id != NONE_OPTION]

    @model_validator(mode="after")
    def _check(self) -> "PartSlot":
        ids = [o.id for o in self.options]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"{self.id} の選択肢 ID が重複しています: {dup}")
        labels = [o.label for o in self.image_options()]
        dup_l = sorted({x for x in labels if labels.count(x) > 1})
        if dup_l:
            raise ValueError(f"{self.id} の表示名が重複しています: {dup_l}")
        if self.label in labels:
            raise ValueError(f"{self.id} の部位名と選択肢名が同じです: {self.label}")
        if self.default not in ids:
            raise ValueError(f"{self.id} の既定値 '{self.default}' が選択肢にありません")
        if self.optional:
            if NONE_OPTION not in ids:
                raise ValueError(f"{self.id} には選択肢 '{NONE_OPTION}' が必要です")
        elif NONE_OPTION in ids:
            raise ValueError(f"必須部位 {self.id} に '{NONE_OPTION}' は使えません")
        if not self.image_options():
            raise ValueError(f"{self.id} に画像を持つ選択肢がありません")
        return self


class FixedLayer(_Strict):
    """A layer that is not switched per combination (bangs, back hair, guides)."""

    id: str
    label: str
    visible: bool = True

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "固定レイヤー ID")

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _validate_label(v)


class PartSet(_Strict):
    """One character, one view: canvas, slots, fixed layers and draw order."""

    set_id: str
    canvas: Canvas
    slots: list[PartSlot]
    fixed: list[FixedLayer] = Field(default_factory=list)
    draw_order: list[str] = Field(description="bottom to top: slot IDs and fixed IDs")

    @field_validator("set_id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "素材セット ID")

    @model_validator(mode="after")
    def _check(self) -> "PartSet":
        slot_ids = [s.id for s in self.slots]
        if sorted(slot_ids) != sorted(SLOT_ORDER):
            missing = [s for s in SLOT_ORDER if s not in slot_ids]
            dup = sorted({s for s in slot_ids if slot_ids.count(s) > 1})
            raise ValueError(f"部位は 5 種類ちょうどが必要です（不足 {missing}、重複 {dup}）")
        fixed_ids = [f.id for f in self.fixed]
        dup_f = sorted({f for f in fixed_ids if fixed_ids.count(f) > 1})
        if dup_f:
            raise ValueError(f"固定レイヤー ID が重複しています: {dup_f}")
        clash = sorted(set(fixed_ids) & set(slot_ids) | ({NONE_OPTION} & set(fixed_ids)))
        if clash:
            raise ValueError(f"固定レイヤー ID が予約名と衝突しています: {clash}")
        expected = set(slot_ids) | set(fixed_ids)
        order = self.draw_order
        dup_o = sorted({x for x in order if order.count(x) > 1})
        unknown = sorted(set(order) - expected)
        missing_o = sorted(expected - set(order))
        if dup_o or unknown or missing_o:
            raise ValueError(
                f"描画順が不正です（重複 {dup_o}、不明 {unknown}、不足 {missing_o}）"
            )
        top_labels = [s.label for s in self.slots] + [f.label for f in self.fixed]
        dup_t = sorted({x for x in top_labels if top_labels.count(x) > 1})
        if dup_t:
            raise ValueError(f"部位・固定レイヤーの表示名が重複しています: {dup_t}")
        return self

    # -- lookups ---------------------------------------------------------
    def slot(self, slot_id: str) -> PartSlot:
        for s in self.slots:
            if s.id == slot_id:
                return s
        raise KeyError(slot_id)

    def fixed_layer(self, fixed_id: str) -> FixedLayer:
        for f in self.fixed:
            if f.id == fixed_id:
                return f
        raise KeyError(fixed_id)

    def is_slot(self, layer_id: str) -> bool:
        return layer_id in SLOT_ORDER

    # -- selections ------------------------------------------------------
    def default_selection(self) -> dict[str, str]:
        return {sid: self.slot(sid).default for sid in SLOT_ORDER}

    def check_selection(self, selection: dict[str, str]) -> dict[str, str]:
        if set(selection) != set(SLOT_ORDER):
            raise ValueError(f"選択は 5 部位すべてが必要です: {sorted(selection)}")
        for sid, oid in selection.items():
            self.slot(sid).option(oid)
        return {sid: selection[sid] for sid in SLOT_ORDER}

    def combo_id(self, selection: dict[str, str]) -> str:
        sel = self.check_selection(selection)
        return COMBO_SEPARATOR.join(sel[s] for s in SLOT_ORDER)

    def combinations(self) -> Iterator[dict[str, str]]:
        """Every selection, in slot order then option order."""
        pools = [[o.id for o in self.slot(s).options] for s in SLOT_ORDER]
        for ids in itertools.product(*pools):
            yield dict(zip(SLOT_ORDER, ids))


# -- file I/O --------------------------------------------------------------
def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"JSON のキー '{key}' が重複しています")
        out[key] = value
    return out


def load_partset(path: str | Path) -> PartSet:
    text = Path(path).read_text(encoding="utf-8-sig")
    data = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    return PartSet.model_validate(data)


def dump_partset(partset: PartSet) -> str:
    return partset.model_dump_json(indent=2) + "\n"


# -- project and generation settings (task 1) -----------------------------
SIZE_STEP = 16


def _validate_text(value: str, what: str, limit: int = 1000) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{what} が空です")
    if len(value) > limit:
        raise ValueError(f"{what} が長すぎます（{limit} 文字まで）")
    return value


def _validate_trigger(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("識別語が空です")
    if len(value) > 64:
        raise ValueError("識別語が長すぎます（64 文字まで）")
    if "," in value or any(ch.isspace() for ch in value):
        raise ValueError("識別語は空白・カンマを含まない 1 語にしてください")
    return value


def _normalised_phrase(text: str) -> str:
    return " ".join(text.casefold().split())


def _contains_phrase(text: str, phrase: str) -> bool:
    normalised = _normalised_phrase(phrase)
    return bool(normalised) and normalised in _normalised_phrase(text)


def _trigger_pattern(trigger: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(trigger)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _contains_trigger(text: str, trigger: str) -> bool:
    return bool(_trigger_pattern(trigger).search(text))


def count_trigger(text: str, trigger: str) -> int:
    return len(_trigger_pattern(trigger.strip()).findall(text))


class GenerationCanvas(_Strict):
    width: int = Field(gt=0, le=30000)
    height: int = Field(gt=0, le=30000)

    @model_validator(mode="after")
    def _check_step(self) -> "GenerationCanvas":
        for name, value in (("幅", self.width), ("高さ", self.height)):
            if value % SIZE_STEP != 0:
                raise ValueError(
                    f"生成{name} {value} は 16 の正の倍数にしてください"
                )
        return self


class Anchor(_Strict):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class PoseSpec(_Strict):
    id: str
    prompt: str
    seed: int = Field(ge=0, le=2**32 - 1)
    base_expression: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "ポーズ ID")

    @field_validator("prompt")
    @classmethod
    def _v_prompt(cls, v: str) -> str:
        return _validate_text(v, "ポーズの prompt")

    @field_validator("base_expression")
    @classmethod
    def _v_base(cls, v: str) -> str:
        return validate_id(v, "基準表情 ID")


class ExpressionSpec(_Strict):
    id: str
    label: str
    prompt: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return validate_id(v, "表情 ID")

    @field_validator("label")
    @classmethod
    def _v_label(cls, v: str) -> str:
        return _validate_label(v)

    @field_validator("prompt")
    @classmethod
    def _v_prompt(cls, v: str) -> str:
        return _validate_text(v, "表情の prompt")


class ModelSpec(_Strict):
    repo: str
    revision: str

    @field_validator("repo")
    @classmethod
    def _v_repo(cls, v: str) -> str:
        return _validate_text(v, "Base の repo", 300)

    @field_validator("revision")
    @classmethod
    def _v_revision(cls, v: str) -> str:
        return _validate_text(v, "Base の revision", 300)


class LoraSpec(_Strict):
    name: str
    path: str
    strength: float = Field(gt=0, le=10)
    sha256: str | None = None

    @field_validator("name")
    @classmethod
    def _v_name(cls, v: str) -> str:
        return _validate_text(v, "LoRA の name", 200)

    @field_validator("path")
    @classmethod
    def _v_path(cls, v: str) -> str:
        value = _validate_text(v, "LoRA の path", 500)
        if "\x00" in value:
            raise ValueError("LoRA の path に NUL は使えません")
        return value

    @field_validator("sha256")
    @classmethod
    def _v_sha(cls, v: str | None) -> str | None:
        if v is None:
            return None
        value = v.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("LoRA の sha256 は 64 桁の十六進にしてください")
        return value


class InferenceSpec(_Strict):
    steps: int = Field(gt=0, le=1000)
    cfg: float = Field(gt=0, le=100)
    shift: float = Field(ge=0, le=100)
    sampler: str

    @field_validator("sampler")
    @classmethod
    def _v_sampler(cls, v: str) -> str:
        return _validate_text(v, "サンプラー", 100)


class GenerationSpec(_Strict):
    mode: Literal["local", "import"] = "local"
    base: ModelSpec | None = None
    lora: LoraSpec | None = None
    inference: InferenceSpec | None = None

    @model_validator(mode="after")
    def _check_local(self) -> "GenerationSpec":
        if self.mode == "local":
            missing = [
                name
                for name in ("base", "lora", "inference")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    "ローカル生成には base / lora / inference が必要です"
                    f"（不足: {', '.join(missing)}）"
                )
        return self

    @property
    def generation_known(self) -> bool:
        return self.mode == "local"


class ProjectConfig(_Strict):
    schema_version: Literal[1] = 1
    character_id: str
    trigger: str
    identity: str
    outfit: str
    framing: str
    style: str
    negative: str
    canvas: GenerationCanvas
    anchor: Anchor
    default_parts: dict[str, str]
    poses: list[PoseSpec] = Field(min_length=1)
    expressions: list[ExpressionSpec] = Field(min_length=1)
    generation: GenerationSpec

    @model_validator(mode="before")
    @classmethod
    def _expand_id_maps(cls, data: Any) -> Any:
        """Accept the design's ID-keyed pose/expression maps as well as lists."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for field in ("poses", "expressions"):
            value = data.get(field)
            if isinstance(value, dict):
                items = []
                for item_id, item in value.items():
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"{field} の '{item_id}' はマッピングで書いてください"
                        )
                    if "id" in item:
                        raise ValueError(
                            f"{field} の '{item_id}' に id を重ねて書けません"
                        )
                    items.append({"id": item_id, **item})
                data[field] = items
        return data

    @field_validator("character_id")
    @classmethod
    def _v_character(cls, v: str) -> str:
        return validate_id(v, "キャラクター ID")

    @field_validator("trigger")
    @classmethod
    def _v_trigger(cls, v: str) -> str:
        return _validate_trigger(v)

    @field_validator("identity", "outfit", "framing", "style", "negative")
    @classmethod
    def _v_fixed(cls, v: str) -> str:
        return _validate_text(v, "固定項目")

    @field_validator("default_parts")
    @classmethod
    def _v_default_parts(cls, v: dict[str, str]) -> dict[str, str]:
        if set(v) != set(SLOT_ORDER):
            raise ValueError(
                "default_parts は 5 部位ちょうどが必要です"
                f"（不足 {sorted(set(SLOT_ORDER) - set(v))}、"
                f"不明 {sorted(set(v) - set(SLOT_ORDER))}）"
            )
        return {
            slot: validate_id(v[slot], f"{slot} の既定値") for slot in SLOT_ORDER
        }

    @model_validator(mode="after")
    def _check_project(self) -> "ProjectConfig":
        if self.anchor.x > self.canvas.width or self.anchor.y > self.canvas.height:
            raise ValueError(
                f"基準位置 ({self.anchor.x}, {self.anchor.y}) が "
                f"キャンバス {self.canvas.width}x{self.canvas.height} の外です"
            )
        pose_ids = [pose.id for pose in self.poses]
        duplicate_poses = sorted(
            {value for value in pose_ids if pose_ids.count(value) > 1}
        )
        if duplicate_poses:
            raise ValueError(f"ポーズ ID が重複しています: {duplicate_poses}")
        expression_ids = [expression.id for expression in self.expressions]
        duplicate_expressions = sorted(
            {
                value
                for value in expression_ids
                if expression_ids.count(value) > 1
            }
        )
        if duplicate_expressions:
            raise ValueError(
                f"表情 ID が重複しています: {duplicate_expressions}"
            )
        labels = [expression.label for expression in self.expressions]
        duplicate_labels = sorted(
            {value for value in labels if labels.count(value) > 1}
        )
        if duplicate_labels:
            raise ValueError(f"表情の表示名が重複しています: {duplicate_labels}")
        for pose in self.poses:
            if pose.base_expression not in expression_ids:
                raise ValueError(
                    f"ポーズ '{pose.id}' の基準表情 "
                    f"'{pose.base_expression}' がありません"
                )

        for name in ("identity", "outfit", "framing", "style", "negative"):
            if _contains_trigger(getattr(self, name), self.trigger):
                raise ValueError(
                    f"固定項目 {name} に識別語 '{self.trigger}' が入っています"
                )

        fixed = {
            "identity": self.identity,
            "outfit": self.outfit,
            "framing": self.framing,
            "style": self.style,
            "negative": self.negative,
        }
        for kind, specs in (("ポーズ", self.poses), ("表情", self.expressions)):
            for spec in specs:
                if _contains_trigger(spec.prompt, self.trigger):
                    raise ValueError(
                        f"{kind} '{spec.id}' の prompt に固定の識別語 "
                        f"'{self.trigger}' が入っています"
                    )
                for field, phrase in fixed.items():
                    if _contains_phrase(spec.prompt, phrase):
                        raise ValueError(
                            f"{kind} '{spec.id}' の prompt が固定項目 "
                            f"{field} を上書きしています"
                        )
        return self

    def check_default_parts(self, partset: PartSet) -> None:
        try:
            partset.check_selection(dict(self.default_parts))
        except KeyError as exc:
            raise ValueError(
                f"既定の部位が素材セットにありません: {exc}"
            ) from exc


# -- project file I/O ------------------------------------------------------
class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader: Any, node: Any) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise ValueError(f"YAML のキー '{key}' が重複しています")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_project(path: str | Path) -> ProjectConfig:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    elif suffix == ".json":
        data = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    else:
        raise ValueError("設定ファイルは .yaml / .yml / .json にしてください")
    if not isinstance(data, dict):
        raise ValueError("設定はマッピング（オブジェクト）で書いてください")
    return ProjectConfig.model_validate(data)


def dump_project(project: ProjectConfig, fmt: str = "yaml") -> str:
    data = project.model_dump(mode="json")
    if fmt == "json":
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if fmt in ("yaml", "yml"):
        return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    raise ValueError("fmt は yaml または json にしてください")

