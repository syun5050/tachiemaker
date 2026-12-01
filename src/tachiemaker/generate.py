"""Task 6: connect a pinned KohakuMossTrainer runner for local generation.

One plan row becomes one fixed kohakumoss/sample-v1 input. Each attempt gets an
empty directory. The runner writes image.png and result.json; this module
validates Base revision, runner commit, the single character LoRA (source, SHA,
target layers, tensor keys/shapes), the effective mode, and the image size.

The task-5 Job record keys each candidate by its input hash. A successful
attempt is reused only while its outputs remain valid; a failed candidate gets
a new attempt without touching other candidates' successful files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .jobs import (
    Job, JobInterrupted, OutputRef, PIPELINE_VERSION, ProjectLock,
    ProjectBusyError, atomic_write_json, fingerprint, sha256_file, sha256_json,
    utc_now,
)
from .prompts import PlanRow
from .schema import load_project

GENERATE_VERSION = "generate-v1"
STATE_NAME = "generate.state.json"
INDEX_NAME = "generate.json"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class GenerateError(ValueError):
    pass


class RunnerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema: int = 1
    repo: str
    commit: str
    input_schema: str
    base_repo: str
    base_revision: str
    command: list[str]
    cwd: str = "."
    python: str | None = None


class LoraSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset_fingerprint: str
    trainer_repo: str
    trainer_commit: str


class LoraManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema: int = 1
    name: str
    base_repo: str
    base_revision: str
    sha256: str
    source: LoraSource
    target_layers: list[str]
    tensor_keys: list[str]
    tensor_shapes: dict[str, list[int]]


class InputAdapter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    path: str
    sha256: str
    strength: float
    target_layers: list[str]
    tensor_keys: list[str]
    tensor_shapes: dict[str, list[int]]


class GenerateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema: Literal["kohakumoss/sample-v1"] = "kohakumoss/sample-v1"
    variant_id: str
    prompt: str
    negative: str
    seed: int
    size: list[int]
    model: dict[str, str]
    adapters: list[InputAdapter]
    inference: dict[str, Any]
    output: dict[str, str]


class ResultAdapter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    path: str
    sha256: str
    strength: float
    loaded: bool
    requested_mode: Literal["merge", "bypass", "none"]
    effective_mode: Literal["not_loaded", "merge", "bypass", "merge+bypass"]
    applied_layers: list[str]
    applied_modules: list[str] = Field(default_factory=list)
    bypassed_layers: int = 0
    missing_layers: list[str] = Field(default_factory=list)
    keys: list[str]
    shapes: dict[str, list[int]]


class RunnerResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema: int = 1
    runner_commit: str
    trainer_commit: str
    trainer_commit_method: str
    trainer_import_file: str
    trainer_checkout_root: str
    trainer_worktree_clean: bool
    official_base_revision: str
    repack_revision: str
    dit_file: str
    dit_sha256: str
    base_repo: str
    base_revision: str
    seed: int
    size: list[int]
    adapters: list[ResultAdapter]
    settings: dict[str, Any]
    image: str


@dataclass
class GenerateResult:
    variant_id: str
    attempt_dir: Path
    image: Path
    image_sha256: str
    attempt: dict[str, Any]
    reused: bool
    state_path: Path


def _safetensors(path: Path) -> dict[str, list[int]]:
    try:
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise GenerateError(f"LoRA のヘッダが短すぎます: {path}")
            length = struct.unpack("<Q", prefix)[0]
            header = json.loads(stream.read(length).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GenerateError(f"LoRA の safetensors ヘッダを読めません: {exc}") from exc
    if not isinstance(header, dict):
        raise GenerateError("LoRA のヘッダがオブジェクトではありません")
    shapes: dict[str, list[int]] = {}
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(value, dict) or "shape" not in value:
            raise GenerateError(f"LoRA のテンソル定義が不正です: {key}")
        shapes[key] = [int(v) for v in value["shape"]]
    return shapes


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_dir():
        path = path / "project.yaml"
    if not path.is_file():
        raise GenerateError(f"project がありません: {path}")
    return path.resolve()


def _plan_row(project_dir: Path, run_id: str, variant_id: str) -> tuple[Path, PlanRow]:
    plan_path = project_dir / "runs" / run_id / "plan.jsonl"
    if not plan_path.is_file():
        raise GenerateError(f"plan.jsonl がありません: {plan_path}")
    rows: list[PlanRow] = []
    for line in plan_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(PlanRow.model_validate(json.loads(line)))
        except (ValueError, json.JSONDecodeError) as exc:
            raise GenerateError(f"plan.jsonl の行が不正です: {exc}") from exc
    found = [row for row in rows if row.variant_id == variant_id]
    if len(found) != 1:
        raise GenerateError(
            f"候補 '{variant_id}' が plan に 1 行だけありません: {len(found)}"
        )
    return plan_path, found[0]


def _check_pinned(value: str, what: str) -> None:
    if not COMMIT_RE.fullmatch(value or ""):
        raise GenerateError(f"{what} が 40 桁の commit に固定されていません: {value!r}")


def _load_specs(project_dir: Path, project, row: PlanRow, runner_path: Path, lora_manifest_path: Path | None):
    try:
        runner = RunnerSpec.model_validate_json(runner_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise GenerateError(f"runner 設定が不正です: {exc}") from exc
    _check_pinned(runner.commit, "runner commit")
    if runner.base_repo != project.generation.base.repo:
        raise GenerateError("runner の Base repo がプロジェクトと違います")
    if runner.base_revision != project.generation.base.revision:
        raise GenerateError(
            f"runner の Base revision がプロジェクトと違います: "
            f"{runner.base_revision} != {project.generation.base.revision}"
        )
    if runner.base_revision != row.model.revision:
        raise GenerateError("plan の Base revision が現在の runner と違います")
    lora_path = project_dir / project.generation.lora.path
    manifest_path = lora_manifest_path or Path(str(lora_path) + ".json")
    if not manifest_path.is_file():
        raise GenerateError(f"LoRA の出所記録がありません: {manifest_path}")
    if not lora_path.is_file():
        raise GenerateError(f"LoRA がありません: {lora_path}")
    try:
        manifest = LoraManifest.model_validate_json(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise GenerateError(f"LoRA の出所記録が不正です: {exc}") from exc
    _check_pinned(manifest.base_revision, "LoRA の Base revision")
    _check_pinned(manifest.source.trainer_commit, "LoRA の学習元 commit")
    _check_pinned(runner.commit, "runner commit")
    if manifest.base_repo != project.generation.base.repo:
        raise GenerateError("LoRA の Base repo がプロジェクトと違います")
    if manifest.base_revision != project.generation.base.revision:
        raise GenerateError(
            f"LoRA の Base revision がプロジェクトと違います: "
            f"{manifest.base_revision} != {project.generation.base.revision}"
        )
    if not manifest.target_layers:
        raise GenerateError("LoRA の対象層がゼロです")
    actual_sha = sha256_file(lora_path)
    if manifest.sha256 != actual_sha:
        raise GenerateError("LoRA の SHA-256 が記録と一致しません")
    if project.generation.lora.sha256 and project.generation.lora.sha256 != actual_sha:
        raise GenerateError("project の LoRA SHA-256 が実ファイルと一致しません")
    actual_shapes = _safetensors(lora_path)
    recorded_keys = set(manifest.tensor_keys)
    if set(actual_shapes) != recorded_keys:
        raise GenerateError(
            "LoRA のキーが記録と一致しません: "
            f"実 {sorted(actual_shapes)[:5]} / 記録 {sorted(recorded_keys)[:5]}"
        )
    for key, shape in manifest.tensor_shapes.items():
        if actual_shapes.get(key) != shape:
            raise GenerateError(
                f"LoRA の形状が記録と一致しません: {key} "
                f"{actual_shapes.get(key)} != {shape}"
            )
    for layer in manifest.target_layers:
        if not any(key.startswith(layer + ".") or key.startswith(layer + "/") for key in actual_shapes):
            raise GenerateError(f"LoRA の対象層に対応するテンソルがありません: {layer}")
    if len(actual_shapes) == 0:
        raise GenerateError("LoRA に対象テンソルがゼロです")
    return runner, manifest, manifest_path, lora_path, actual_sha, actual_shapes


def _validate_result(
    result: RunnerResult, spec: RunnerSpec, project, row: PlanRow,
    manifest: LoraManifest, adapter: InputAdapter, strength: float,
    image: Path,
) -> None:
    if result.runner_commit != spec.commit:
        raise GenerateError(
            f"runner commit が固定版と違います: {result.runner_commit} != {spec.commit}"
        )
    if result.trainer_commit != spec.commit:
        raise GenerateError(
            f"import した trainer commit が固定版と違います: "
            f"{result.trainer_commit} != {spec.commit}"
        )
    if result.official_base_revision != project.generation.base.revision:
        raise GenerateError("公式 Base revision がプロジェクトと違います")
    if len(result.repack_revision) != 40 or any(
        c not in "0123456789abcdef" for c in result.repack_revision
    ):
        raise GenerateError("Comfy-Org repack revision が 40 桁の commit ではありません")
    if len(result.dit_sha256) != 64:
        raise GenerateError("選択 DiT の SHA-256 が記録されていません")
    if result.base_repo != project.generation.base.repo:
        raise GenerateError("生成結果の Base repo が一致しません")
    if result.base_revision != project.generation.base.revision:
        raise GenerateError("生成結果の Base revision が一致しません")
    if result.seed != row.seed or tuple(result.size) != (row.height, row.width):
        raise GenerateError("生成結果の seed/size が計画と違います")
    if len(result.adapters) != 1:
        raise GenerateError(f"適用アダプターが 1 本ではありません: {len(result.adapters)}")
    got = result.adapters[0]
    if got.path != str(adapter.path) or got.sha256 != manifest.sha256:
        raise GenerateError("生成結果の LoRA パス/SHA-256 が一致しません")
    if abs(got.strength - strength) > 1e-9:
        raise GenerateError("生成結果の LoRA 強度が一致しません")
    if got.keys != manifest.tensor_keys or got.shapes != manifest.tensor_shapes:
        raise GenerateError("生成結果の LoRA キー/形状が記録と一致しません")
    if strength == 0:
        if got.loaded or got.requested_mode != "none" or got.effective_mode != "not_loaded":
            raise GenerateError("強度0でアダプターがロードされています")
        if got.applied_layers:
            raise GenerateError("強度0で層が適用されています")
        if got.bypassed_layers:
            raise GenerateError("強度0で bypass 層が記録されています")
    else:
        if not got.loaded:
            raise GenerateError("有効強度でアダプターがロードされていません")
        if got.requested_mode != "merge":
            raise GenerateError("有効強度で merge が要求されていません")
        if got.effective_mode not in ("merge", "bypass", "merge+bypass"):
            raise GenerateError(f"有効強度の実効モードが不明です: {got.effective_mode}")
        if not got.applied_layers:
            raise GenerateError("適用を確認できない生成を成功扱いできません")
        outside = sorted(set(got.applied_layers) - set(manifest.target_layers))
        if outside:
            raise GenerateError(f"記録にない対象層が適用されました: {outside}")
        missing = sorted(set(manifest.target_layers) - set(got.applied_layers))
        if missing:
            raise GenerateError(
                f"予定した対象層の一部が未適用です: {missing} "
                f"(適用 {got.applied_layers})"
            )
        if got.missing_layers:
            raise GenerateError(f"runner が未対応と報告した層があります: {got.missing_layers}")
        if got.effective_mode == "merge+bypass" and got.bypassed_layers <= 0:
            raise GenerateError("merge+bypass の bypass 層数が記録されていません")
    try:
        with Image.open(image) as img:
            if img.size != (row.width, row.height):
                raise GenerateError(
                    f"生成画像の寸法が {img.size} で計画 {row.width}x{row.height} と違います"
                )
            img.verify()
    except (OSError, ValueError) as exc:
        raise GenerateError(f"生成画像がありません/壊れています: {exc}") from exc


def _candidate_index_update(run_dir: Path, variant_id: str, payload: dict[str, Any]) -> None:
    path = run_dir / INDEX_NAME
    data = {"schema": 1, "candidates": {}}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"schema": 1, "candidates": {}}
    data.setdefault("candidates", {})[variant_id] = payload
    data["updated_at"] = utc_now()
    atomic_write_json(path, data)


def _attempt_number(run_dir: Path, variant_id: str) -> int:
    root = run_dir / "generate" / variant_id
    if not root.exists():
        return 1
    numbers = []
    for child in root.iterdir():
        if child.is_dir() and child.name.startswith("attempt-"):
            try:
                numbers.append(int(child.name.split("-")[1]))
            except (IndexError, ValueError):
                pass
    return max(numbers, default=0) + 1


def run_generate(
    project_path: str | Path,
    run_id: str,
    variant_id: str,
    runner_path: str | Path,
    lora_manifest_path: str | Path | None = None,
    strength: float | None = None,
    timeout: float = 3600.0,
    command: str | None = None,
) -> GenerateResult:
    project_file = _project_path(project_path)
    project_dir = project_file.parent
    project = load_project(project_file)
    if project.generation.mode != "local" or not project.generation.generation_known:
        raise GenerateError("ローカル生成の完全な設定がありません")
    if project.generation.lora is None or project.generation.base is None or project.generation.inference is None:
        raise GenerateError("Base / LoRA / 推論設定が不足しています")
    _check_pinned(project.generation.base.revision, "Base revision")
    plan_path, row = _plan_row(project_dir, run_id, variant_id)
    if row.model is None or row.lora is None or row.inference is None or not row.generation_known:
        raise GenerateError("plan に生成条件がありません")
    if row.width % 16 or row.height % 16:
        raise GenerateError("生成寸法が 16 の倍数ではありません")
    runner_path = Path(runner_path).resolve()
    spec, manifest, manifest_path, lora_path, actual_sha, actual_shapes = _load_specs(
        project_dir, project, row, runner_path,
        Path(lora_manifest_path).resolve() if lora_manifest_path else None,
    )
    chosen_strength = project.generation.lora.strength if strength is None else float(strength)
    if chosen_strength < 0 or chosen_strength > 10:
        raise GenerateError("LoRA 強度は 0〜10 にしてください")
    if row.lora.sha256 and row.lora.sha256 != actual_sha:
        raise GenerateError("plan の LoRA SHA-256 が実ファイルと一致しません")
    adapter_path = str(lora_path)
    input_payload = GenerateInput(
        variant_id=variant_id, prompt=row.prompt, negative=row.negative,
        seed=row.seed, size=[row.height, row.width],
        model={"repo": project.generation.base.repo, "revision": project.generation.base.revision},
        adapters=[InputAdapter(
            name=manifest.name, path=adapter_path, sha256=actual_sha,
            strength=chosen_strength, target_layers=manifest.target_layers,
            tensor_keys=manifest.tensor_keys, tensor_shapes=manifest.tensor_shapes,
        )],
        inference=row.inference.model_dump(mode="json"),
        output={"directory": ""},
    )
    input_hash = fingerprint(
        PIPELINE_VERSION, GENERATE_VERSION, sha256_file(project_file),
        sha256_file(plan_path), sha256_file(runner_path), sha256_file(manifest_path),
        row.model_dump(mode="json"), actual_sha, chosen_strength,
        sha256_json(input_payload.model_dump(mode="json")),
    )
    settings_hash = sha256_json({"version": GENERATE_VERSION, "vendor": "KohakuMossTrainer"})
    run_dir = project_dir / "runs" / run_id
    state_path = run_dir / STATE_NAME
    stage = f"candidate:{variant_id}"
    with ProjectLock(project_dir):
        job = Job.open(state_path, job_id=f"generate:{run_id}", kind="generate", command=command or "generate")
        job.start()
        try:
            if job.stage_valid(stage, input_hash):
                attempt_path = None
                for ref in job.record.stages[stage].outputs:
                    p = ref.resolve(run_dir)
                    if p.name == "attempt.json" and p.is_file():
                        attempt_path = p
                if attempt_path is None:
                    raise GenerateError("成功済み候補の attempt.json がありません")
                attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                image = attempt_path.parent / attempt["image"]
                job.finish()
                return GenerateResult(
                    variant_id, attempt_path.parent, image, attempt["image_sha256"],
                    attempt, True, state_path,
                )
            job.begin_stage(stage, input_hash, settings_hash)
            number = _attempt_number(run_dir, variant_id)
            attempt_dir = run_dir / "generate" / variant_id / f"attempt-{number:03d}"
            attempt_dir.mkdir(parents=True, exist_ok=False)
            input_path = attempt_dir / "input.json"
            log_path = attempt_dir / "log.txt"
            payload = input_payload.model_copy(update={"output": {"directory": str(attempt_dir)}})
            atomic_write_json(input_path, payload.model_dump(mode="json"))
            command_list = [
                part.replace("{trainer_python}", spec.python or sys.executable)
                    .replace("{python}", sys.executable)
                    .replace("{input}", str(input_path))
                    .replace("{output}", str(attempt_dir))
                    .replace("{log}", str(log_path))
                    .replace("{project}", str(project_dir))
                    .replace("{run}", str(run_dir))
                for part in spec.command
            ]
            cwd = (project_dir / spec.cwd).resolve()
            started = utc_now()
            timed_out = False
            try:
                proc = subprocess.run(
                    command_list, cwd=cwd, capture_output=True, text=True,
                    timeout=timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
                exit_code = proc.returncode
                stdout, stderr = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -1
                stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            captured = (
                f"$ {' '.join(command_list)}\n"
                f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n"
            )
            if log_path.is_file():
                log_path.write_text(log_path.read_text(encoding="utf-8") + captured, encoding="utf-8")
            else:
                log_path.write_text(captured, encoding="utf-8")
            error = None
            result = None
            image = None
            if timed_out:
                error = f"ランナーがタイムアウトしました: {timeout}s"
            elif exit_code != 0:
                error = f"ランナーが終了コード {exit_code} で失敗しました: {stderr.strip()[-300:]}"
            else:
                result_path = attempt_dir / "result.json"
                if not result_path.is_file():
                    error = "ランナーが result.json を出力しませんでした"
                else:
                    try:
                        result = RunnerResult.model_validate_json(result_path.read_text(encoding="utf-8-sig"))
                        image = attempt_dir / result.image
                        _validate_result(result, spec, project, row, manifest, payload.adapters[0], chosen_strength, image)
                    except (OSError, ValueError) as exc:
                        error = f"生成結果が要件を満たしません: {exc}"
            finished = utc_now()
            if error is not None:
                attempt = {
                    "schema": 1, "variant_id": variant_id, "status": "failed",
                    "attempt": attempt_dir.name, "input": "input.json",
                    "input_sha256": sha256_file(input_path), "command": command_list,
                    "exit_code": exit_code, "started_at": started, "finished_at": finished,
                    "log": "log.txt", "error": error,
                }
                atomic_write_json(attempt_dir / "attempt.json", attempt)
                _candidate_index_update(run_dir, variant_id, {
                    "status": "failed", "attempt": str(attempt_dir.relative_to(project_dir)),
                    "error": error, "updated_at": utc_now(),
                })
                job.fail_stage(stage, GenerateError(error))
                job.finish()
                raise GenerateError(f"生成に失敗しました（{variant_id} / {attempt_dir.name}）: {error}")
            assert result is not None and image is not None
            image_sha = sha256_file(image)
            actual_settings = {
                "requested": payload.model_dump(mode="json"),
                "result": result.model_dump(mode="json"),
                "runner": spec.model_dump(mode="json"),
                "lora_manifest": manifest.model_dump(mode="json"),
                "actual_lora_sha256": actual_sha,
                "actual_lora_shapes": actual_shapes,
                "strength": chosen_strength,
                "runner_commit": spec.commit,
                "base_repo": project.generation.base.repo,
                "base_revision": project.generation.base.revision,
            }
            atomic_write_json(attempt_dir / "settings.json", actual_settings)
            attempt = {
                "schema": 1, "variant_id": variant_id, "status": "success",
                "attempt": attempt_dir.name, "input": "input.json",
                "input_sha256": sha256_file(input_path),
                "image": "image.png", "image_sha256": image_sha,
                "settings": "settings.json", "result": "result.json", "log": "log.txt",
                "runner_commit": spec.commit, "trainer_commit": result.trainer_commit,
                "trainer_commit_method": result.trainer_commit_method,
                "trainer_import_file": result.trainer_import_file,
                "trainer_checkout_root": result.trainer_checkout_root,
                "trainer_worktree_clean": result.trainer_worktree_clean,
                "official_base_revision": result.official_base_revision,
                "repack_revision": result.repack_revision,
                "dit_file": result.dit_file, "dit_sha256": result.dit_sha256,
                "base_repo": project.generation.base.repo,
                "base_revision": project.generation.base.revision,
                "strength": chosen_strength,
                "loaded": result.adapters[0].loaded,
                "requested_mode": result.adapters[0].requested_mode,
                "effective_mode": result.adapters[0].effective_mode,
                "bypassed_layers": result.adapters[0].bypassed_layers,
                "missing_layers": result.adapters[0].missing_layers,
                "applied_layers": result.adapters[0].applied_layers,
                "applied_modules": result.adapters[0].applied_modules,
                "applied_layer_count": len(result.adapters[0].applied_layers),
                "lora_source": manifest.source.model_dump(mode="json"),
                "started_at": started, "finished_at": finished, "exit_code": exit_code,
            }
            atomic_write_json(attempt_dir / "attempt.json", attempt)
            outputs = [
                OutputRef.from_path(attempt_dir / name, run_dir)
                for name in ("attempt.json", "input.json", "result.json", "settings.json", "image.png", "log.txt")
            ]
            job.complete_stage(stage, outputs)
            _candidate_index_update(run_dir, variant_id, {
                "status": "success", "attempt": str(attempt_dir.relative_to(project_dir)),
                "image": str(image.relative_to(project_dir)), "image_sha256": image_sha,
                "runner_commit": spec.commit, "strength": chosen_strength,
                "effective_mode": result.adapters[0].effective_mode,
                "applied_layer_count": len(result.adapters[0].applied_layers),
                "updated_at": utc_now(),
            })
            job.finish()
            return GenerateResult(variant_id, attempt_dir, image, image_sha, attempt, False, state_path)
        except JobInterrupted:
            raise
        except GenerateError:
            raise
        except Exception as exc:
            if job.has_stage(stage) and job.stage_status(stage) == "running":
                job.fail_stage(stage, exc)
                job.finish()
            raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m tachiemaker.cli generate")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", default="generate")
    parser.add_argument("--variant-id", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--lora-manifest", default=None)
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    command = "python -m tachiemaker.cli generate " + " ".join(argv)
    try:
        result = run_generate(
            args.project, args.run_id, args.variant_id, args.runner,
            args.lora_manifest, args.strength, args.timeout, command,
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except GenerateError as exc:
        print(f"生成できません: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.attempt, ensure_ascii=False, indent=2))
        return 0
    print(f"候補: {result.variant_id}")
    print(f"試行: {result.attempt_dir}")
    print(f"画像: {result.image}")
    print(f"再利用: {'はい' if result.reused else 'いいえ'}")
    print(f"実効モード: {result.attempt['effective_mode']}")
    print(f"適用層: {result.attempt['applied_layer_count']}")
    print(f"runner commit: {result.attempt['runner_commit']}")
    print(f"状態: {result.state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
