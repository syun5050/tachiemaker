"""The plan command: build, save and resume a pose x expression plan.

Run: python -m tachiemaker.plan --project examples/original --run-id demo

The plan stage is fingerprinted from the project file, the optional part set
and the output name. A completed plan.jsonl whose hash still matches is
reused; a missing or corrupt file is rebuilt. The state file is
runs/<run_id>/state.json (or the output's folder when --out is used).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .jobs import (
    STATE_SCHEMA,
    Job,
    JobInterrupted,
    JobRecord,
    OutputRef,
    PIPELINE_VERSION,
    ProjectBusyError,
    ProjectLock,
    fingerprint,
    sha256_file,
    sha256_json,
)
from .prompts import Plan, PlanRow, build_plan, write_plan
from .schema import load_partset, load_project, validate_id


@dataclass
class PlanRun:
    plan: Plan
    out: Path
    reused: bool
    repaired_outputs: list[str]
    state_path: Path
    job_status: str = "completed"


def plan_state_path(out: str | Path, run_id: str) -> Path:
    """Output-scoped state for an explicit --out; never dataset/.../state.json."""
    out = Path(out).resolve()
    key = sha256_json({"out": out.as_posix(), "run_id": run_id})[:12]
    return out.parent / f".plan-state-{key}.json"


def _is_state_file(path: str | Path) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        record = JobRecord.model_validate_json(
            path.read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError, ValidationError):
        return False
    return (
        record.schema_version == STATE_SCHEMA
        and record.kind in ("prepare", "plan")
    )


def _project_file(value: str) -> Path:
    path = Path(value)
    if path.is_dir():
        for name in ("project.yaml", "project.yml", "project.json"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"project.yaml / project.yml / project.json がありません: {path}"
        )
    if path.is_file():
        return path
    raise FileNotFoundError(f"設定ファイルがありません: {path}")


def _read_plan_rows(path: Path) -> list[PlanRow]:
    rows: list[PlanRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(PlanRow.model_validate(json.loads(line)))
    return rows


def run_plan(
    project_path: str | Path,
    out: str | Path,
    run_id: str = "plan",
    partset_path: str | Path | None = None,
    command: str | None = None,
    stop_after: str | None = None,
    state_path: str | Path | None = None,
) -> PlanRun:
    project_path = Path(project_path)
    out = Path(out)
    if _is_state_file(out):
        raise ValueError(
            "出力先は工程状態ファイルです。既存の状態を上書きしません: "
            f"{out}"
        )
    state_path = (
        Path(state_path)
        if state_path is not None
        else plan_state_path(out, run_id)
    )
    project = load_project(project_path)
    partset = (
        load_partset(partset_path) if partset_path is not None else None
    )
    if partset is not None:
        project.check_default_parts(partset)

    project_hash = sha256_file(project_path)
    partset_hash = (
        sha256_file(partset_path) if partset_path is not None else None
    )
    stage_input = fingerprint(
        PIPELINE_VERSION,
        "plan",
        project_hash,
        partset_hash,
        out.name,
    )
    settings_hash = sha256_json(project.model_dump(mode="json"))

    with ProjectLock(project_path.parent):
        job = Job.open(
            state_path,
            job_id=f"plan:{run_id}",
            kind="plan",
            command=command or "plan",
        )
        job.start()
        try:
            repaired: list[str] = []
            if (
                job.has_stage("plan")
                and job.stage_input("plan") == stage_input
            ):
                issues = job.invalid_outputs("plan")
                if issues:
                    repaired.extend(issues)
                elif job.stage_status("plan") == "completed":
                    plan = Plan(
                        project=project, rows=_read_plan_rows(out)
                    )
                    job.finish()
                    return PlanRun(
                        plan=plan,
                        out=out,
                        reused=True,
                        repaired_outputs=repaired,
                        state_path=state_path,
                    )

            job.begin_stage("plan", stage_input, settings_hash)
            plan = build_plan(project)
            write_plan(plan, out)
            job.complete_stage(
                "plan", [OutputRef.from_path(out, state_path.parent)]
            )
            job.raise_if_stop(stop_after, "plan")
            job.finish()
            return PlanRun(
                plan=plan,
                out=out,
                reused=False,
                repaired_outputs=repaired,
                state_path=state_path,
            )
        except JobInterrupted:
            raise
        except Exception as exc:
            job.fail_stage("plan", exc)
            raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.plan",
        description="ポーズ×表情の生成計画を作り plan.jsonl に保存します。",
    )
    parser.add_argument(
        "--project", required=True, help="制作フォルダまたは project.yaml/json"
    )
    parser.add_argument(
        "--run-id", default="plan", help="runs/<run_id>/plan.jsonl の名前"
    )
    parser.add_argument(
        "--out", default=None, help="plan.jsonl の出力先（既定 runs/<run_id>/）"
    )
    parser.add_argument(
        "--partset", default=None, help="素材セット JSON（既定の部位を照合する）"
    )
    parser.add_argument(
        "--json", action="store_true", help="計画 JSONL だけを標準出力に出す"
    )
    args = parser.parse_args(argv)

    command = "python -m tachiemaker.plan " + " ".join(argv)
    try:
        validate_id(args.run_id, "run ID")
        project_path = _project_file(args.project)
        out = (
            Path(args.out)
            if args.out is not None
            else project_path.parent / "runs" / args.run_id / "plan.jsonl"
        )
        state_path = (
            None
            if args.out is not None
            else project_path.parent / "runs" / args.run_id / "state.json"
        )
        run = run_plan(
            project_path,
            out,
            run_id=args.run_id,
            partset_path=args.partset,
            command=command,
            state_path=state_path,
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError) as exc:
        print(f"計画できません: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(run.plan.jsonl(), end="")
        return 0

    if run.reused:
        print("再利用: plan.jsonl")
    if run.repaired_outputs:
        print("前回の出力異常を検出: " + "、".join(run.repaired_outputs))
    print(f"{'variant_id':<24} {'seed':>10} {'base':<4} prompt")
    print(f"{'-' * 24} {'-' * 10} {'-' * 4} {'-' * 6}")
    for row in run.plan.rows:
        prompt = row.prompt
        if len(prompt) > 100:
            prompt = prompt[:99] + "…"
        base = "*" if row.variant_id == row.base_variant_id else ""
        print(f"{row.variant_id:<24} {row.seed:>10} {base:<4} {prompt}")
    print()
    print(f"行数: {len(run.plan.rows)}")
    print(f"plan.jsonl: {run.out}")
    print(f"状態: {run.state_path}")
    if run.plan.rows and run.plan.rows[0].lora is not None:
        lora = run.plan.rows[0].lora
        print(f"LoRA: {lora.name} / {lora.strength} / {lora.fingerprint_status}")
    else:
        print("LoRA: なし（取り込み計画）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
