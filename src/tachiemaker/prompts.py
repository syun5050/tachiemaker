"""Task 4: expand fixed fields, poses and expressions into a stable plan.

The plan is one row per (pose, expression). The variant ID and seed depend only
on the pose and expression IDs and the pose's own seed, so reordering poses or
adding another pose never changes an existing row. The fixed fields (trigger,
identity, outfit, framing, style, negative) are shared by every row; changing
the expression changes only the expression prompt, expression ID and variant ID.

A local plan records the Base revision, the single character LoRA and all
inference settings. A missing LoRA fingerprint is marked "unverified" instead
of being invented; execution (task 6) must verify it. Import plans may leave
the generation fields null.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .schema import (
    COMBO_SEPARATOR,
    ExpressionSpec,
    PoseSpec,
    ProjectConfig,
    count_trigger,
)


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlanModel(_Row):
    repo: str
    revision: str


class PlanLora(_Row):
    name: str
    path: str
    sha256: str | None
    strength: float
    fingerprint_status: Literal["verified", "unverified"]


class PlanInference(_Row):
    steps: int
    cfg: float
    shift: float
    sampler: str


class PlanRow(_Row):
    variant_id: str
    pose_id: str
    expression_id: str
    base_expression: str
    base_variant_id: str
    seed: int
    prompt: str
    negative: str
    width: int
    height: int
    model: PlanModel | None
    lora: PlanLora | None
    inference: PlanInference | None
    generation_known: bool
    image: str | None = None


@dataclass(frozen=True)
class Plan:
    project: ProjectConfig
    rows: list[PlanRow]

    def by_variant(self) -> dict[str, PlanRow]:
        return {row.variant_id: row for row in self.rows}

    def jsonl(self) -> str:
        return "".join(
            json.dumps(
                row.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
            for row in self.rows
        )


def _normalise(text: str) -> str:
    return " ".join(text.split()).strip(" ,")


def build_prompt(
    project: ProjectConfig, pose: PoseSpec, expression: ExpressionSpec
) -> str:
    parts = [
        project.trigger,
        project.identity,
        project.outfit,
        project.framing,
        project.style,
        pose.prompt,
        expression.prompt,
    ]
    cleaned = [_normalise(part) for part in parts]
    prompt = ", ".join(part for part in cleaned if part)
    if count_trigger(prompt, project.trigger) != 1:
        raise ValueError(
            f"識別語 '{project.trigger}' がプロンプトに 1 回だけ入っていません: "
            f"{prompt}"
        )
    return prompt


def _model(project: ProjectConfig) -> PlanModel | None:
    spec = project.generation.base
    if spec is None:
        return None
    return PlanModel(repo=spec.repo, revision=spec.revision)


def _lora(project: ProjectConfig) -> PlanLora | None:
    spec = project.generation.lora
    if spec is None:
        return None
    return PlanLora(
        name=spec.name,
        path=spec.path,
        sha256=spec.sha256,
        strength=spec.strength,
        fingerprint_status="verified" if spec.sha256 else "unverified",
    )


def _inference(project: ProjectConfig) -> PlanInference | None:
    spec = project.generation.inference
    if spec is None:
        return None
    return PlanInference(
        steps=spec.steps,
        cfg=spec.cfg,
        shift=spec.shift,
        sampler=spec.sampler,
    )


def build_plan(project: ProjectConfig) -> Plan:
    """Build pose-major, expression-minor rows; IDs and seeds do not move."""
    model = _model(project)
    lora = _lora(project)
    inference = _inference(project)
    generation_known = project.generation.generation_known
    expression_ids = {expression.id for expression in project.expressions}
    rows: list[PlanRow] = []
    base_variants: dict[str, str] = {}
    for pose in project.poses:
        if pose.base_expression not in expression_ids:
            raise ValueError(
                f"ポーズ '{pose.id}' の基準表情 "
                f"'{pose.base_expression}' がありません"
            )
        base_variant = f"{pose.id}{COMBO_SEPARATOR}{pose.base_expression}"
        base_variants[pose.id] = base_variant
        for expression in project.expressions:
            rows.append(
                PlanRow(
                    variant_id=f"{pose.id}{COMBO_SEPARATOR}{expression.id}",
                    pose_id=pose.id,
                    expression_id=expression.id,
                    base_expression=pose.base_expression,
                    base_variant_id=base_variant,
                    seed=pose.seed,
                    prompt=build_prompt(project, pose, expression),
                    negative=project.negative,
                    width=project.canvas.width,
                    height=project.canvas.height,
                    model=model,
                    lora=lora,
                    inference=inference,
                    generation_known=generation_known,
                )
            )
    variant_ids = [row.variant_id for row in rows]
    duplicates = sorted(
        {value for value in variant_ids if variant_ids.count(value) > 1}
    )
    if duplicates:
        raise ValueError(f"差分 ID が重複しています: {duplicates}")
    for pose in project.poses:
        base = base_variants[pose.id]
        base_rows = [
            row
            for row in rows
            if row.pose_id == pose.id and row.variant_id == base
        ]
        if len(base_rows) != 1:
            raise ValueError(
                f"ポーズ '{pose.id}' の基準表情の行が "
                f"1 件ではありません: {len(base_rows)}"
            )
    missing_bases = sorted({row.base_variant_id for row in rows} - set(variant_ids))
    if missing_bases:
        raise ValueError(f"基準 ID が計画にありません: {missing_bases}")
    return Plan(project=project, rows=rows)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write_plan(plan: Plan, path: str | Path) -> Path:
    path = Path(path)
    _write_text(path, plan.jsonl())
    return path
