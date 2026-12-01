"""Task 7: import existing generated images by differential ID.

The correspondence table is JSONL with one row per image:

    {"variant_id": "idle__neutral", "image": "imports/full/idle__neutral.png",
     "seed": 9001, "model": "external-demo", "model_revision": "rev-a"}
    {"part_id": "right_arm", "option_id": "up",
     "image": "imports/parts/right_arm_up.png"}

Paths are relative to the project. Full-body images must match the plan row's
width/height and are stored under raw/<variant_id>.<ext>. Part images are
transparent PNGs on the part set canvas and are stored under
parts/<part_id>/<option_id>.png. The record keeps the source SHA-256, the
stored copy, origin=external, and only the generation fields the table
actually provides. A planned seed/model is never copied into an unknown field.

The import is one task-5 job: runs/<run_id>/import.state.json, the project
lock, atomic copies/JSONL and output hash checks. The table is re-orderable:
the state fingerprint uses canonical rows, so reversing the table reuses the
same import output.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

from .dataset import atomic_write_text
from .jobs import (
    Job,
    JobInterrupted,
    OutputRef,
    PIPELINE_VERSION,
    ProjectBusyError,
    ProjectLock,
    fingerprint,
    sha256_file,
    sha256_json,
    utc_now,
)
from .prompts import PlanRow
from .schema import PartSet, load_partset, validate_id

IMPORT_STATE_NAME = "import.state.json"
IMPORT_JSONL_NAME = "import.jsonl"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
GENERATION_FIELDS: tuple[str, ...] = (
    "seed",
    "model",
    "model_revision",
    "lora",
    "lora_sha256",
    "lora_strength",
    "steps",
    "cfg",
    "shift",
    "sampler",
    "prompt",
)


class ImportValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"キー '{key}' が重複しています")
        out[key] = value
    return out


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(error["msg"] for error in exc.errors())


def _optional_text(value: str | None, what: str) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        raise ValueError(f"{what} が空です")
    return value


class GenerationConditions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int | None = None
    model: str | None = None
    model_revision: str | None = None
    lora: str | None = None
    lora_sha256: str | None = None
    lora_strength: float | None = None
    steps: int | None = None
    cfg: float | None = None
    shift: float | None = None
    sampler: str | None = None
    prompt: str | None = None

    @field_validator("seed")
    @classmethod
    def _v_seed(cls, v: int | None) -> int | None:
        if v is not None and not 0 <= v <= 2**32 - 1:
            raise ValueError("seed は 0〜2^32-1 にしてください")
        return v

    @field_validator("steps")
    @classmethod
    def _v_steps(cls, v: int | None) -> int | None:
        if v is not None and not 1 <= v <= 1000:
            raise ValueError("steps は 1〜1000 にしてください")
        return v

    @field_validator("cfg")
    @classmethod
    def _v_cfg(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("cfg は正の値にしてください")
        return v

    @field_validator("shift")
    @classmethod
    def _v_shift(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError("shift は 0 以上にしてください")
        return v

    @field_validator("lora_strength")
    @classmethod
    def _v_strength(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("lora_strength は正の値にしてください")
        return v

    @field_validator("lora_sha256")
    @classmethod
    def _v_sha(cls, v: str | None) -> str | None:
        if v is None:
            return None
        value = v.strip().lower()
        if not len(value) == 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("lora_sha256 は 64 桁の十六進にしてください")
        return value

    @field_validator(
        "model", "model_revision", "lora", "sampler", "prompt"
    )
    @classmethod
    def _v_text(cls, v: str | None, info) -> str | None:
        return _optional_text(v, info.field_name)

    @property
    def known_fields(self) -> list[str]:
        return [
            name
            for name in GENERATION_FIELDS
            if getattr(self, name) is not None
        ]

    @property
    def core_known(self) -> bool:
        return (
            self.seed is not None
            and self.model is not None
            and self.model_revision is not None
        )


class ImportRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant_id: str | None = None
    part_id: str | None = None
    option_id: str | None = None
    image: str
    seed: int | None = None
    model: str | None = None
    model_revision: str | None = None
    lora: str | None = None
    lora_sha256: str | None = None
    lora_strength: float | None = None
    steps: int | None = None
    cfg: float | None = None
    shift: float | None = None
    sampler: str | None = None
    prompt: str | None = None

    @field_validator("variant_id", "part_id", "option_id")
    @classmethod
    def _v_id(cls, v: str | None) -> str | None:
        return _optional_text(v, "ID")

    @field_validator("image")
    @classmethod
    def _v_image(cls, v: str) -> str:
        value = v.strip()
        if not value:
            raise ValueError("image が空です")
        return value

    @field_validator("seed")
    @classmethod
    def _v_seed(cls, v: int | None) -> int | None:
        if v is not None and not 0 <= v <= 2**32 - 1:
            raise ValueError("seed は 0〜2^32-1 にしてください")
        return v

    @field_validator("steps")
    @classmethod
    def _v_steps(cls, v: int | None) -> int | None:
        if v is not None and not 1 <= v <= 1000:
            raise ValueError("steps は 1〜1000 にしてください")
        return v

    @field_validator("cfg")
    @classmethod
    def _v_cfg(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("cfg は正の値にしてください")
        return v

    @field_validator("shift")
    @classmethod
    def _v_shift(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError("shift は 0 以上にしてください")
        return v

    @field_validator("lora_strength")
    @classmethod
    def _v_strength(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("lora_strength は正の値にしてください")
        return v

    @field_validator("lora_sha256")
    @classmethod
    def _v_sha(cls, v: str | None) -> str | None:
        if v is None:
            return None
        value = v.strip().lower()
        if not len(value) == 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("lora_sha256 は 64 桁の十六進にしてください")
        return value

    @field_validator(
        "model", "model_revision", "lora", "sampler", "prompt"
    )
    @classmethod
    def _v_text(cls, v: str | None, info) -> str | None:
        return _optional_text(v, info.field_name)

    @model_validator(mode="after")
    def _check_target(self) -> "ImportRow":
        full = self.variant_id is not None
        part = self.part_id is not None or self.option_id is not None
        if full and part:
            raise ValueError(
                "variant_id と part_id/option_id は同時に指定できません"
            )
        if full:
            return self
        if self.part_id is None or self.option_id is None:
            raise ValueError(
                "variant_id か part_id+option_id のどちらかが必要です"
            )
        return self

    @property
    def is_full_body(self) -> bool:
        return self.variant_id is not None

    @property
    def label(self) -> str:
        if self.variant_id is not None:
            return self.variant_id
        return f"{self.part_id}:{self.option_id}"

    def generation(self) -> GenerationConditions:
        return GenerationConditions(
            seed=self.seed,
            model=self.model,
            model_revision=self.model_revision,
            lora=self.lora,
            lora_sha256=self.lora_sha256,
            lora_strength=self.lora_strength,
            steps=self.steps,
            cfg=self.cfg,
            shift=self.shift,
            sampler=self.sampler,
            prompt=self.prompt,
        )


class ImportRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["full_body", "part"]
    variant_id: str | None = None
    pose_id: str | None = None
    expression_id: str | None = None
    base_variant_id: str | None = None
    part_id: str | None = None
    option_id: str | None = None
    set_id: str | None = None
    source_image: str
    source_sha256: str
    stored_image: str
    stored_sha256: str
    width: int
    height: int
    origin: Literal["external"] = "external"
    generation: GenerationConditions
    generation_known: bool
    known_conditions: list[str]
    imported_at: str


@dataclass
class ImportResult:
    records: list[ImportRecord]
    output_path: Path
    state_path: Path
    reused: bool
    repaired_outputs: list[str]
    job_status: str = "completed"


@dataclass(frozen=True)
class _Validated:
    row: ImportRow
    line_no: int
    source_image: str
    source_path: Path
    source_sha256: str
    width: int
    height: int
    kind: Literal["full_body", "part"]
    plan: PlanRow | None
    set_id: str | None
    stored_image: str


def _load_table(project_dir: Path, table_path: Path) -> tuple[list[tuple[int, ImportRow]], list[str]]:
    errors: list[str] = []
    rows: list[tuple[int, ImportRow]] = []
    text = table_path.read_text(encoding="utf-8-sig")
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line, object_pairs_hook=_no_duplicate_keys)
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(f"行 {line_no}: 対応表の JSON が不正です: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"行 {line_no}: 対応表の行は JSON オブジェクトで書いてください")
            continue
        try:
            row = ImportRow.model_validate(data)
        except ValidationError as exc:
            image = data.get("image", "?")
            errors.append(
                f"行 {line_no}: 対応表の列が不正です: "
                f"{_validation_message(exc)} (image: {image})"
            )
            continue
        rows.append((line_no, row))
    return rows, errors


def _resolve_image(project_dir: Path, value: str) -> tuple[str, Path]:
    normalized = value.replace("\\", "/").strip()
    path = Path(normalized)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise ValueError("画像パスはプロジェクトからの相対パスにしてください")
    resolved = (project_dir / path).resolve()
    try:
        resolved.relative_to(project_dir.resolve())
    except ValueError as exc:
        raise ValueError("画像パスがプロジェクトの外を指しています") from exc
    return path.as_posix(), resolved


def _load_plan(plan_path: Path) -> dict[str, PlanRow]:
    if not plan_path.is_file():
        raise FileNotFoundError(f"計画がありません: {plan_path}")
    rows = []
    for line in plan_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(PlanRow.model_validate_json(line))
    if not rows:
        raise ValueError(f"計画に行がありません: {plan_path}")
    return {row.variant_id: row for row in rows}


def _validate(
    project_dir: Path,
    plan_path: Path,
    table_path: Path,
    partset_path: Path | None,
) -> tuple[list[_Validated], PartSet | None]:
    errors: list[str] = []
    rows, table_errors = _load_table(project_dir, table_path)
    errors.extend(table_errors)
    plan_by_variant = _load_plan(plan_path)
    partset = (
        load_partset(partset_path) if partset_path is not None else None
    )
    seen_full: dict[str, str] = {}
    seen_part: dict[tuple[str, str], str] = {}
    validated: list[_Validated] = []

    for line_no, row in rows:
        label = row.label
        try:
            source_image, source_path = _resolve_image(
                project_dir, row.image
            )
        except ValueError as exc:
            errors.append(f"行 {line_no} ({label}): {exc}: {row.image}")
            continue
        if not source_path.is_file():
            errors.append(
                f"行 {line_no} ({label}): 画像がありません: {source_image}"
            )
            continue

        if row.is_full_body:
            variant_id = row.variant_id or ""
            if variant_id not in plan_by_variant:
                errors.append(
                    f"行 {line_no}: 未知の variant_id '{variant_id}': "
                    f"{source_image}"
                )
                continue
            if variant_id in seen_full:
                errors.append(
                    f"行 {line_no}: variant_id '{variant_id}' が重複しています: "
                    f"{seen_full[variant_id]} と {source_image}"
                )
                continue
            seen_full[variant_id] = source_image
            plan = plan_by_variant[variant_id]
            suffix = source_path.suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                errors.append(
                    f"行 {line_no} ({label}): 未対応の画像形式 '{suffix}': "
                    f"{source_image}"
                )
                continue
            try:
                with Image.open(source_path) as image:
                    image.load()
                    width, height = image.size
            except (OSError, ValueError) as exc:
                errors.append(
                    f"行 {line_no} ({label}): 画像を読めません: "
                    f"{source_image}: {exc}"
                )
                continue
            if (width, height) != (plan.width, plan.height):
                errors.append(
                    f"行 {line_no}: 寸法不一致 variant_id '{variant_id}': "
                    f"期待 {plan.width}x{plan.height}, 実際 {width}x{height}: "
                    f"{source_image}"
                )
                continue
            validated.append(
                _Validated(
                    row=row,
                    line_no=line_no,
                    source_image=source_image,
                    source_path=source_path,
                    source_sha256=sha256_file(source_path),
                    width=width,
                    height=height,
                    kind="full_body",
                    plan=plan,
                    set_id=None,
                    stored_image=f"raw/{variant_id}{suffix}",
                )
            )
            continue

        part_id = row.part_id or ""
        option_id = row.option_id or ""
        key = (part_id, option_id)
        if partset is None:
            errors.append(
                f"行 {line_no} ({label}): 部位の取り込みには --partset が "
                f"必要です: {source_image}"
            )
            continue
        if key in seen_part:
            errors.append(
                f"行 {line_no}: 部位 '{part_id}:{option_id}' が重複しています: "
                f"{seen_part[key]} と {source_image}"
            )
            continue
        seen_part[key] = source_image
        try:
            partset.slot(part_id).option(option_id)
        except KeyError:
            errors.append(
                f"行 {line_no}: 未知の部位/選択肢 '{part_id}:{option_id}': "
                f"{source_image}"
            )
            continue
        if source_path.suffix.lower() != ".png":
            errors.append(
                f"行 {line_no} ({label}): 部位は透過 PNG にしてください: "
                f"{source_image}"
            )
            continue
        try:
            with Image.open(source_path) as image:
                image.load()
                width, height = image.size
                bands = image.getbands()
                palette_alpha = (
                    image.mode == "P" and "transparency" in image.info
                )
        except (OSError, ValueError) as exc:
            errors.append(
                f"行 {line_no} ({label}): 画像を読めません: "
                f"{source_image}: {exc}"
            )
            continue
        if "A" not in bands and not palette_alpha:
            errors.append(
                f"行 {line_no} ({label}): 部位 PNG にアルファがありません: "
                f"{source_image}"
            )
            continue
        expected = (partset.canvas.width, partset.canvas.height)
        if (width, height) != expected:
            errors.append(
                f"行 {line_no}: 寸法不一致 部位 '{part_id}:{option_id}': "
                f"期待 {expected[0]}x{expected[1]}, 実際 {width}x{height}: "
                f"{source_image}"
            )
            continue
        validated.append(
            _Validated(
                row=row,
                line_no=line_no,
                source_image=source_image,
                source_path=source_path,
                source_sha256=sha256_file(source_path),
                width=width,
                height=height,
                kind="part",
                plan=None,
                set_id=partset.set_id,
                stored_image=f"parts/{part_id}/{option_id}.png",
            )
        )

    if errors:
        raise ImportValidationError(errors)
    validated.sort(
        key=lambda item: (
            item.kind,
            item.row.variant_id or "",
            item.row.part_id or "",
            item.row.option_id or "",
        )
    )
    return validated, partset


def _input_hash(
    plan_hash: str,
    partset_hash: str | None,
    validated: list[_Validated],
) -> str:
    rows = []
    for item in validated:
        rows.append(
            {
                "kind": item.kind,
                "variant_id": item.row.variant_id,
                "part_id": item.row.part_id,
                "option_id": item.row.option_id,
                "source_image": item.source_image,
                "source_sha256": item.source_sha256,
                "width": item.width,
                "height": item.height,
                "generation": item.row.generation().model_dump(mode="json"),
            }
        )
    rows.sort(
        key=lambda row: (
            row["kind"],
            row["variant_id"] or "",
            row["part_id"] or "",
            row["option_id"] or "",
        )
    )
    return fingerprint(
        PIPELINE_VERSION, "import", plan_hash, partset_hash, rows
    )


def _copy_atomic(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return destination


def _store(
    run_dir: Path,
    validated: list[_Validated],
    imported_at: str,
) -> list[ImportRecord]:
    records: list[ImportRecord] = []
    for item in validated:
        destination = run_dir / item.stored_image
        _copy_atomic(item.source_path, destination)
        stored_hash = sha256_file(destination)
        if stored_hash != item.source_sha256:
            raise ValueError(
                f"保存した画像の SHA-256 が元画像と違います: "
                f"{item.stored_image}"
            )
        generation = item.row.generation()
        plan = item.plan
        records.append(
            ImportRecord(
                kind=item.kind,
                variant_id=item.row.variant_id,
                pose_id=plan.pose_id if plan is not None else None,
                expression_id=plan.expression_id if plan is not None else None,
                base_variant_id=(
                    plan.base_variant_id if plan is not None else None
                ),
                part_id=item.row.part_id,
                option_id=item.row.option_id,
                set_id=item.set_id,
                source_image=item.source_image,
                source_sha256=item.source_sha256,
                stored_image=item.stored_image,
                stored_sha256=stored_hash,
                width=item.width,
                height=item.height,
                origin="external",
                generation=generation,
                generation_known=generation.core_known,
                known_conditions=generation.known_fields,
                imported_at=imported_at,
            )
        )
    return records


def _record_line(record: ImportRecord) -> str:
    return json.dumps(
        record.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _load_records(path: Path) -> list[ImportRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"取り込み記録がありません: {path}")
    return [
        ImportRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def import_images(
    project_dir: str | Path,
    run_id: str,
    table_path: str | Path,
    partset_path: str | Path | None = None,
    stop_after: str | None = None,
    command: str | None = None,
) -> ImportResult:
    project_dir = Path(project_dir).resolve()
    validate_id(run_id, "run ID")
    table_path = Path(table_path)
    if not table_path.is_file():
        raise FileNotFoundError(f"対応表がありません: {table_path}")
    partset_path = (
        Path(partset_path) if partset_path is not None else None
    )
    if partset_path is not None and not partset_path.is_file():
        raise FileNotFoundError(f"素材セットがありません: {partset_path}")

    run_dir = project_dir / "runs" / run_id
    plan_path = run_dir / "plan.jsonl"
    if not plan_path.is_file():
        raise FileNotFoundError(f"計画がありません: {plan_path}")

    plan_hash = sha256_file(plan_path)
    partset_hash = (
        sha256_file(partset_path) if partset_path is not None else None
    )
    state_path = run_dir / IMPORT_STATE_NAME
    output_path = run_dir / IMPORT_JSONL_NAME
    settings_hash = sha256_json(
        {
            "run_id": run_id,
            "plan": plan_path.name,
            "partset": (
                partset_path.name if partset_path is not None else None
            ),
        }
    )
    invalid_hash = fingerprint(
        PIPELINE_VERSION,
        "import-invalid",
        sha256_file(table_path),
        plan_hash,
        partset_hash,
    )

    with ProjectLock(project_dir):
        job = Job.open(
            state_path,
            job_id=f"import:{run_id}",
            kind="import",
            command=command or "import",
        )
        job.start()
        try:
            validated, partset = _validate(
                project_dir, plan_path, table_path, partset_path
            )
            input_hash = _input_hash(
                plan_hash, partset_hash, validated
            )
            if job.stage_valid("import", input_hash):
                records = _load_records(output_path)
                job.finish()
                return ImportResult(
                    records=records,
                    output_path=output_path,
                    state_path=state_path,
                    reused=True,
                    repaired_outputs=[],
                )

            repaired: list[str] = []
            if (
                job.has_stage("import")
                and job.stage_input("import") == input_hash
            ):
                repaired = job.invalid_outputs("import")

            job.begin_stage("import", input_hash, settings_hash)
            imported_at = utc_now()
            records = _store(run_dir, validated, imported_at)
            atomic_write_text(
                output_path,
                "".join(_record_line(record) + "\n" for record in records),
            )
            outputs = [
                OutputRef.from_path(output_path, run_dir)
            ] + [
                OutputRef.from_path(run_dir / record.stored_image, run_dir)
                for record in records
            ]
            job.complete_stage("import", outputs)
            job.raise_if_stop(stop_after, "import")
            job.finish()
            return ImportResult(
                records=records,
                output_path=output_path,
                state_path=state_path,
                reused=False,
                repaired_outputs=repaired,
            )
        except ImportValidationError as exc:
            job.begin_stage("import", invalid_hash, settings_hash)
            job.fail_stage("import", exc)
            raise
        except JobInterrupted:
            raise
        except Exception as exc:
            if job.has_stage("import") and job.stage_status("import") == "running":
                job.fail_stage("import", exc)
            else:
                job.begin_stage("import", invalid_hash, settings_hash)
                job.fail_stage("import", exc)
            raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.importer",
        description="対応表の差分 ID で既存画像を外部取り込みします。",
    )
    parser.add_argument("--project", required=True, help="制作フォルダ")
    parser.add_argument(
        "--run-id", default="plan", help="runs/<run_id>/ の計画と状態"
    )
    parser.add_argument("--table", required=True, help="対応表 JSONL")
    parser.add_argument(
        "--partset", default=None, help="部位取り込み用の素材セット JSON"
    )
    parser.add_argument(
        "--json", action="store_true", help="import.jsonl だけを標準出力に出す"
    )
    args = parser.parse_args(argv)
    command = "python -m tachiemaker.cli import " + " ".join(argv)
    try:
        result = import_images(
            args.project,
            args.run_id,
            args.table,
            args.partset,
            command=command,
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except ImportValidationError as exc:
        print("取り込めませんでした。", file=sys.stderr)
        for error in exc.errors:
            print(f"- {error}", file=sys.stderr)
        state_path = (
            Path(args.project) / "runs" / args.run_id / IMPORT_STATE_NAME
        )
        print(f"状態: {state_path}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"取り込めません: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(result.output_path.read_text(encoding="utf-8"), end="")
        return 0

    if result.reused:
        print("再利用: import")
    if result.repaired_outputs:
        print(
            "前回の出力異常を検出: "
            + "、".join(result.repaired_outputs)
        )
    print(f"{'kind':<9} {'ID':<24} {'source':<40} {'stored':<32} size")
    print("-" * 120)
    for record in result.records:
        label = record.variant_id or f"{record.part_id}:{record.option_id}"
        print(
            f"{record.kind:<9} {label:<24} {record.source_image:<40} "
            f"{record.stored_image:<32} {record.width}x{record.height}"
        )
    print()
    print(f"取り込み: {len(result.records)} 件")
    print(f"import.jsonl: {result.output_path}")
    print(f"状態: {result.state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
