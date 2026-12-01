"""Task 3: captions, train.jsonl and the trainer handoff document.

Run: python -m tachiemaker.prepare --project <dir> --dataset-id <id> --trigger <word>

The flow reuses task 2's convert_project(), then reads the provenance.jsonl
that run wrote:

1. format every caption: the trigger word plus the description (or the
   normalised tags). The trigger is removed from the body as an independent
   word and inserted exactly once at the front;
2. fill caption_before / caption_after in every provenance row and rewrite
   the file;
3. take only the latest rows with status accepted and split train, with a
   non-empty caption and an existing image;
4. write train.jsonl as one UTF-8 JSON object per line, with image paths
   relative to the dataset folder;
5. write training.md with the Base revision, trainer commit, trigger,
   dataset fingerprint, inspection/training/registration commands and the
   holdout examples.

Rows left on disk by older conversions are never enumerated; provenance is
the source of truth. If no training row remains, train.jsonl and training.md
are not written (stale ones are removed) and the reason is returned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .dataset import (
    ConversionRecord,
    ConversionResult,
    ConversionSettings,
    add_conversion_arguments,
    atomic_write_text,
    convert_project,
    format_validation_error,
    load_records,
    parse_tags,
    raw_caption_text,
    read_captions,
    settings_from_args,
    write_provenance,
)
from .jobs import (
    Job,
    JobInterrupted,
    OutputRef,
    PIPELINE_VERSION,
    ProjectBusyError,
    ProjectLock,
    fingerprint,
    hash_sidecars,
    hash_tree,
    sha256_json,
    utc_now,
)
from .schema import validate_id

DEFAULT_BASE_REPO = "OpenMOSS-Team/MOSS-Image-Base"
DEFAULT_TRAINER_REPO = "KohakuBlueleaf/KohakuMossTrainer"
TRAIN_CAPTION_FIELD = "caption"


@dataclass
class TrainRow:
    source_id: str
    image: str
    caption: str
    tags: list[str]

    def as_json(self) -> dict[str, Any]:
        return {"image": self.image, "caption": self.caption, "tags": list(self.tags)}

    def as_line(self) -> str:
        return json.dumps(self.as_json(), ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class FormattedCaption:
    caption: str | None
    status: Literal["ok", "missing", "trigger-only"]
    tags: list[str]


@dataclass
class PrepareResult:
    project_dir: Path
    dataset_dir: Path
    sources_dir: Path
    provenance_path: Path
    train_path: Path
    trigger: str
    records: list[ConversionRecord]
    rows: list[TrainRow]
    skipped: list[tuple[ConversionRecord, str]]
    reason: str | None = None
    stale_train_removed: bool = False
    training_path: Path | None = None
    fingerprint: str | None = None
    stale_training_removed: bool = False
    base_repo: str = DEFAULT_BASE_REPO
    base_revision: str | None = None
    trainer_repo: str = DEFAULT_TRAINER_REPO
    trainer_commit: str | None = None
    reused_stages: list[str] = field(default_factory=list)
    repaired_outputs: list[str] = field(default_factory=list)
    state_path: Path | None = None
    job_status: str | None = None

    @property
    def written(self) -> bool:
        return self.train_path.is_file()

    def counts(self) -> dict[str, int]:
        return {
            status: sum(1 for record in self.records if record.status == status)
            for status in ("accepted", "held", "excluded")
        }

    def summary(self) -> str:
        if not self.rows:
            return self.reason or "学習行が 0 件です"
        counts = self.counts()
        accepted = [record for record in self.records if record.status == "accepted"]
        holdout = sum(1 for record in accepted if record.split == "holdout")
        return (
            f"train.jsonl {len(self.rows)} 行（採用 {len(accepted)} 件: "
            f"holdout {holdout} 件を除く、保留 {counts['held']} 件、"
            f"除外 {counts['excluded']} 件）"
        )


def _trigger_pattern(trigger: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(trigger)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def count_trigger(text: str, trigger: str) -> int:
    """Standalone, case-insensitive occurrences of the character trigger."""
    trigger = trigger.strip()
    if not trigger:
        return 0
    return len(_trigger_pattern(trigger).findall(text))


def _strip_trigger(text: str, trigger: str) -> str:
    stripped = _trigger_pattern(trigger).sub(" ", text)
    stripped = " ".join(stripped.split())
    stripped = re.sub(r"\s*,\s*", ", ", stripped)
    return stripped.strip(" ,")


def format_caption(captions: dict[str, str], trigger: str) -> FormattedCaption:
    """Build trigger + body, with the trigger exactly once (R2.1)."""
    trigger = trigger.strip()
    if not trigger:
        raise ValueError("識別語が空です")
    tags = parse_tags(captions.get(".tags", ""))
    description = captions.get(".txt", "").strip()
    body = _strip_trigger(description, trigger) if description else ""
    if not body and tags:
        body = _strip_trigger(", ".join(tags), trigger)
    if not body:
        status: Literal["missing", "trigger-only"] = (
            "trigger-only" if (description or tags) else "missing"
        )
        return FormattedCaption(caption=None, status=status, tags=tags)
    caption = f"{trigger}, {body}"
    if count_trigger(caption, trigger) != 1:
        raise ValueError(f"識別語 '{trigger}' を 1 回にできませんでした: {caption}")
    return FormattedCaption(caption=caption, status="ok", tags=tags)


def _with_captions(
    record: ConversionRecord, sources_dir: Path, trigger: str
) -> tuple[ConversionRecord, FormattedCaption]:
    if record.source_path is None:
        return record, FormattedCaption(caption=None, status="missing", tags=[])
    captions = read_captions(sources_dir, record.source_path)
    before = raw_caption_text(captions)
    formatted = format_caption(captions, trigger)
    updated = record.model_copy(
        update={"caption_before": before, "caption_after": formatted.caption}
    )
    return updated, formatted


def _train_rows(
    dataset_dir: Path,
    records: list[ConversionRecord],
    formatted_by_source: dict[str, FormattedCaption],
) -> tuple[list[TrainRow], list[tuple[ConversionRecord, str]]]:
    rows: list[TrainRow] = []
    skipped: list[tuple[ConversionRecord, str]] = []
    for record in records:
        if record.status != "accepted" or record.split != "train":
            continue
        formatted = formatted_by_source.get(record.source_id or "")
        if formatted is None or formatted.status == "missing":
            skipped.append((record, "説明文もタグもないため要入力です"))
            continue
        if formatted.status == "trigger-only":
            skipped.append((record, "識別語だけの行のため学習から除外します"))
            continue
        if not formatted.caption:
            skipped.append((record, "キャプションを作れませんでした"))
            continue
        if not record.image:
            skipped.append((record, "画像パスがありません"))
            continue
        if not (dataset_dir / record.image).is_file():
            skipped.append((record, "画像ファイルが見つかりません"))
            continue
        rows.append(
            TrainRow(
                source_id=record.source_id or "",
                image=record.image,
                caption=formatted.caption,
                tags=formatted.tags,
            )
        )
    return rows, skipped


def dataset_fingerprint(rows: list[TrainRow], records: list[ConversionRecord]) -> str:
    """SHA-256 over the train rows and their converted image hashes (R2.2)."""
    image_hashes = {
        record.image: record.image_sha256 or ""
        for record in records
        if record.image is not None
    }
    digest = hashlib.sha256()
    digest.update(b"tachiemaker/dataset/v1\x00")
    for row in sorted(rows, key=lambda item: item.image):
        digest.update(row.image.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(row.caption.encode("utf-8"))
        digest.update(b"\x00")
        digest.update("\x1f".join(row.tags).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(image_hashes.get(row.image, "").encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _no_rows_reason(
    records: list[ConversionRecord],
    skipped: list[tuple[ConversionRecord, str]],
) -> str:
    accepted = [record for record in records if record.status == "accepted"]
    train = [record for record in accepted if record.split == "train"]
    held = [record for record in records if record.status == "held"]
    excluded = [record for record in records if record.status == "excluded"]
    parts = [
        f"学習行が 0 件です（採用 {len(accepted)} 件: train {len(train)} / "
        f"holdout {len(accepted) - len(train)}、保留 {len(held)} 件、"
        f"除外 {len(excluded)} 件）"
    ]
    if skipped:
        detail = "、".join(f"'{record.source_id}': {why}" for record, why in skipped)
        parts.append(f"採用済み train 行の内訳: {detail}")
    reasons = Counter(record.reason_label for record in held)
    if reasons:
        parts.append(
            "保留の内訳: "
            + "、".join(f"{label} {count}" for label, count in reasons.most_common())
        )
    if any(record.reason_code == "duplicate-caption-conflict" for record in held):
        parts.append("同じ画素の説明文をそろえて再実行すると保留を解除できます")
    parts.append("train.jsonl は作成していません")
    return "。".join(parts) + "。"


def render_training_md(
    dataset_id: str,
    trigger: str,
    rows: list[TrainRow],
    records: list[ConversionRecord],
    skipped: list[tuple[ConversionRecord, str]],
    fingerprint: str,
    base_repo: str,
    base_revision: str | None,
    trainer_repo: str,
    trainer_commit: str | None,
) -> str:
    accepted = [record for record in records if record.status == "accepted"]
    holdout = [record for record in accepted if record.split == "holdout"]
    holdout_groups = sorted({record.group for record in holdout if record.group})
    holdout_sources = sorted(
        {record.source_id for record in holdout if record.source_id}
    )
    missing_versions = []
    if not base_revision:
        missing_versions.append("Base の revision")
    if not trainer_commit:
        missing_versions.append("トレーナーの commit")
    warning = ""
    if missing_versions:
        warning = (
            "> **未固定の値**: "
            + "、".join(missing_versions)
            + "。この文書は下書きです。実学習の受入前に値を固定し、"
            "同じ設定で prepare を再実行してください。\n\n"
        )
    base_revision_arg = base_revision or "<commit>"
    trainer_commit_arg = trainer_commit or "<commit>"
    trainer_url = (
        trainer_repo
        if "://" in trainer_repo
        else f"https://github.com/{trainer_repo}.git"
    )
    datasets_entry = (
        '{"source": "jsonl", "path": "dataset/'
        + dataset_id
        + '/train.jsonl", "root": None}'
    )
    config_snippet = (
        "    # configs/user/<name>_data.py の DATASETS に加える"
        "（トレーナー側では実際のパスに合わせる）\n"
        "    DATASETS = [\n"
        "        " + datasets_entry + ",\n"
        "    ]\n"
        '    CAPTION = {"template": "nl"}   # jsonl の caption を最終キャプションに使う\n'
    )
    caption_examples = (
        "\n".join("    " + row.as_line() for row in rows[:3]) or "    なし"
    )
    skipped_text = (
        "\n".join(
            "    " + (record.source_id or "(台帳外)") + ": " + why
            for record, why in skipped
        )
        or "    なし"
    )
    holdout_groups_text = "、".join(holdout_groups) if holdout_groups else "なし"
    holdout_sources_text = "、".join(holdout_sources) if holdout_sources else "なし"
    base_revision_text = base_revision or "未指定（実学習前に固定）"
    trainer_commit_text = trainer_commit or "未指定（実学習前に固定）"
    text = f"""# 学習引き渡し手順（{dataset_id}）

{warning}## 固定条件

- 対象 Base: {base_repo} @ {base_revision_text}
- 外部トレーナー: {trainer_repo} @ {trainer_commit_text}
- キャラ識別語: {trigger}（全学習キャプションにちょうど 1 回）
- キャプション列: {TRAIN_CAPTION_FIELD}（jsonl の caption を最終キャプションに使う）
- テキストエンコーダー: 固定（LoRA の対象は DiT。{trainer_repo} の設定に従う）
- データセット指紋: {fingerprint}
- 学習行: {len(rows)} 件 / holdout として除外: {len(holdout)} 件

## ファイル

- dataset/{dataset_id}/train.jsonl: 1 行 1 JSON（image / caption / tags）
- dataset/{dataset_id}/images/: train.jsonl の image が指す RGB 画像
- dataset/{dataset_id}/provenance.jsonl: 原画・変換・権利・クロップの台帳
- dataset/{dataset_id}/training.md: この文書

## キャプション

- 識別語は独立した語として扱い、本文に含まれる識別語を除いてから先頭に 1 回だけ置く。
- タグは Unicode NFC・前後空白・大小文字の比較で重複を除き、最初の表記と順序を残す。
- 説明文もタグもない行は要入力、識別語だけの行は学習から除外する（下記）。
- 構図・ポーズ・背景の違いはキャプションで区別する（例: portrait, wave, plain gray background）。
- キャラクターと画風は 1 本の LoRA に学習し、ポーズ・表情・背景は文で変える。

## データ設定（KohakuMossTrainer）

{config_snippet}
## 手順

    1. Base とトレーナーを固定する
       hf download {base_repo} --revision {base_revision_arg} --local-dir <models>/MOSS-Image-Base
       git clone {trainer_url} <trainer>
       cd <trainer> && git checkout {trainer_commit_arg}
       kohakumoss-config new train --weights <models> --data dataset/{dataset_id}/train.jsonl --source jsonl --name <name>

    2. データ検査（行数・読まれたキャプション・予定クロップ）
       kogine run scripts/data/inspect_data.py --config configs/user/<name>_data.py

    3. テキストと潜在のキャッシュ（任意。中断しても再開できる）
       kogine run scripts/data/cache_text.py --config configs/user/<name>_data.py
       kogine run scripts/data/cache_latents.py --config configs/user/<name>_data.py

    4. 学習
       kogine run scripts/train/moss.py --config configs/user/<name>.py

    5. アダプターの取得
       runs/moss/<name>/export/<name>-comfy.safetensors
       runs/moss/<name>/export/<name>-lycoris.safetensors

    6. アダプターの登録
       kohakumoss-config new sample --weights <models> --adapter runs/moss/<name>/export/<name>-comfy.safetensors --name <name>-sample
       # ComfyUI では LoRA ローダーから同じファイルを読み込む

## 学習元 revision の登録

- Base の revision（commit hash）を学習設定とアダプターの記録に同じ値で残す。
- 学習設定に revision 欄がない場合は、取得コマンドと学習ログの先頭に記録し、
  LoRA 登録時の base_model に同じ revision を書く。
- 版が変わったら LoRA の互換性を再確認し、データセット指紋とともに台帳へ残す。

## 検証用（holdout）

train.jsonl から除外した holdout: {len(holdout)} 件
- 原画グループ: {holdout_groups_text}
- source_id: {holdout_sources_text}

別ポーズ・別背景の原画グループを --holdout-group に指定して prepare を再実行すると、
同じ手順で検証用に回せる。holdout は画像として images/ に残るが、train.jsonl には入らない。

## キャプション例

{caption_examples}

## 要入力・除外

{skipped_text}

## 受入時の確認

- inspect_data の行数が train.jsonl の行数（{len(rows)}）と一致すること。
- inspect_data が表示するサンプルキャプションが上の「キャプション例」と一致すること。
- 画像パスが dataset/{dataset_id}/ から解決できること。
- 予定クロップと出力寸法は provenance.jsonl の crop / output_size と照合すること。
"""
    return text


def _conversion_fingerprint(
    sources_dir: Path,
    settings: ConversionSettings,
    rights_name: str,
) -> tuple[str, str]:
    # Captions decide duplicate holds and the representative, so they are
    # conversion inputs even though they do not change the rendered pixels.
    source_hashes = hash_tree(sources_dir)
    settings_hash = sha256_json(settings.model_dump(mode="json"))
    input_hash = fingerprint(
        PIPELINE_VERSION,
        "convert",
        source_hashes,
        rights_name,
        settings_hash,
    )
    return input_hash, settings_hash


def _prepare_fingerprint(
    convert_input_hash: str,
    sources_dir: Path,
    trigger: str,
    base_repo: str,
    base_revision: str | None,
    trainer_repo: str,
    trainer_commit: str | None,
) -> tuple[str, str]:
    sidecars = hash_sidecars(sources_dir)
    settings_hash = sha256_json(
        {
            "trigger": trigger,
            "base_repo": base_repo,
            "base_revision": base_revision,
            "trainer_repo": trainer_repo,
            "trainer_commit": trainer_commit,
        }
    )
    input_hash = fingerprint(
        PIPELINE_VERSION,
        "prepare",
        convert_input_hash,
        sidecars,
        settings_hash,
    )
    return input_hash, settings_hash


def _conversion_outputs(
    dataset_dir: Path, records: list[ConversionRecord]
) -> list[OutputRef]:
    refs: list[OutputRef] = []
    provenance = dataset_dir / "provenance.jsonl"
    if provenance.is_file():
        refs.append(OutputRef.from_path(provenance, dataset_dir))
    for record in records:
        if record.status == "accepted" and record.image:
            path = dataset_dir / record.image
            if path.is_file():
                refs.append(OutputRef.from_path(path, dataset_dir))
    return refs


def _prepare_outputs(
    dataset_dir: Path,
    provenance_path: Path,
    train_path: Path,
    training_path: Path,
) -> tuple[list[OutputRef], list[str]]:
    refs = [OutputRef.from_path(provenance_path, dataset_dir)]
    absent: list[str] = []
    for path in (train_path, training_path):
        if path.is_file():
            refs.append(OutputRef.from_path(path, dataset_dir))
        else:
            absent.append(path.relative_to(dataset_dir).as_posix())
    return refs, absent


def prepare_dataset(
    project_dir: str | Path,
    dataset_id: str,
    settings: ConversionSettings | None = None,
    rights_name: str = "rights.jsonl",
    conversion: ConversionResult | None = None,
    trigger: str | None = None,
    base_repo: str = DEFAULT_BASE_REPO,
    base_revision: str | None = None,
    trainer_repo: str = DEFAULT_TRAINER_REPO,
    trainer_commit: str | None = None,
    stop_after: str | None = None,
    command: str | None = None,
) -> PrepareResult:
    """Prepare train.jsonl and training.md, reusing a verified conversion.

    The state lives at dataset/<id>/state.json. A completed conversion whose
    source/settings fingerprint and output hashes still match is reused; an
    interrupted or corrupt conversion is rerun. The prepare stage itself is
    idempotent and always runs, repairing missing or corrupt train/training
    outputs. stop_after is for tests and acceptance: it leaves the state
    resumable instead of finishing the job.
    """
    project_dir = Path(project_dir)
    validate_id(dataset_id, "データセット ID")
    trigger = (trigger or "").strip()
    if not trigger:
        raise ValueError("識別語（--trigger）を指定してください")
    sources_dir = project_dir / "sources"
    dataset_dir = (
        conversion.dataset_dir
        if conversion is not None
        else project_dir / "dataset" / dataset_id
    )
    provenance_path = (
        conversion.provenance_path
        if conversion is not None
        else dataset_dir / "provenance.jsonl"
    )
    effective_settings = (
        conversion.settings
        if conversion is not None
        else (settings or ConversionSettings())
    )
    train_path = dataset_dir / "train.jsonl"
    training_path = dataset_dir / "training.md"
    state_path = dataset_dir / "state.json"
    reused: list[str] = []
    repaired: list[str] = []
    records: list[ConversionRecord] = []
    updated: list[ConversionRecord] = []
    rows: list[TrainRow] = []
    skipped: list[tuple[ConversionRecord, str]] = []
    fingerprint_value: str | None = None
    stale_train_removed = False
    stale_training_removed = False
    written_training: Path | None = None

    with ProjectLock(project_dir):
        convert_input, convert_settings = _conversion_fingerprint(
            sources_dir, effective_settings, rights_name
        )
        prepare_input, prepare_settings = _prepare_fingerprint(
            convert_input,
            sources_dir,
            trigger,
            base_repo,
            base_revision,
            trainer_repo,
            trainer_commit,
        )
        job = Job.open(
            state_path,
            job_id=f"prepare:{dataset_id}",
            kind="prepare",
            command=command or "prepare_dataset",
        )
        job.start()
        current_stage: str | None = None
        try:
            if (
                job.has_stage("convert")
                and job.stage_input("convert") == convert_input
            ):
                issues = job.invalid_outputs("convert")
                if issues:
                    repaired.extend("convert: " + issue for issue in issues)
                elif job.stage_status("convert") == "completed":
                    reused.append("convert")

            if conversion is None and "convert" in reused:
                records = load_records(provenance_path)
            else:
                current_stage = "convert"
                job.begin_stage("convert", convert_input, convert_settings)
                if conversion is None:
                    conversion = convert_project(
                        project_dir, dataset_id, settings, rights_name
                    )
                records = load_records(provenance_path)
                job.complete_stage(
                    "convert", _conversion_outputs(dataset_dir, records)
                )
                job.raise_if_stop(stop_after, "convert")
                current_stage = None

            current_stage = "prepare"
            if (
                job.has_stage("prepare")
                and job.stage_input("prepare") == prepare_input
            ):
                issues = job.invalid_outputs("prepare")
                if issues:
                    repaired.extend("prepare: " + issue for issue in issues)
            job.begin_stage("prepare", prepare_input, prepare_settings)
            records = load_records(provenance_path)
            updated = []
            formatted_by_source: dict[str, FormattedCaption] = {}
            for record in records:
                updated_record, formatted = _with_captions(
                    record, sources_dir, trigger
                )
                updated.append(updated_record)
                if record.source_id is not None:
                    formatted_by_source[record.source_id] = formatted
            write_provenance(provenance_path, updated)
            job.update_output(
                "convert",
                OutputRef.from_path(provenance_path, dataset_dir),
            )

            rows, skipped = _train_rows(
                dataset_dir, updated, formatted_by_source
            )
            fingerprint_value = (
                dataset_fingerprint(rows, updated) if rows else None
            )
            if rows:
                atomic_write_text(
                    train_path,
                    "".join(row.as_line() + "\n" for row in rows),
                )
                assert fingerprint_value is not None
                atomic_write_text(
                    training_path,
                    render_training_md(
                        dataset_id=dataset_id,
                        trigger=trigger,
                        rows=rows,
                        records=updated,
                        skipped=skipped,
                        fingerprint=fingerprint_value,
                        base_repo=base_repo,
                        base_revision=base_revision,
                        trainer_repo=trainer_repo,
                        trainer_commit=trainer_commit,
                    ),
                )
                written_training = training_path
            else:
                if train_path.exists():
                    train_path.unlink()
                    stale_train_removed = True
                if training_path.exists():
                    training_path.unlink()
                    stale_training_removed = True

            outputs, absent = _prepare_outputs(
                dataset_dir, provenance_path, train_path, training_path
            )
            job.complete_stage("prepare", outputs, absent)
            job.raise_if_stop(stop_after, "prepare")
            current_stage = None
            job.finish()
        except JobInterrupted:
            raise
        except Exception as exc:
            if current_stage is not None:
                job.fail_stage(current_stage, exc)
            else:
                job.record.status = "failed"
                job.record.finished_at = utc_now()
                job.save()
            raise

    reason = None if rows else _no_rows_reason(updated, skipped)
    return PrepareResult(
        project_dir=project_dir,
        dataset_dir=dataset_dir,
        sources_dir=sources_dir,
        provenance_path=provenance_path,
        train_path=train_path,
        trigger=trigger,
        records=updated,
        rows=rows,
        skipped=skipped,
        reason=reason,
        stale_train_removed=stale_train_removed,
        training_path=written_training,
        fingerprint=fingerprint_value,
        stale_training_removed=stale_training_removed,
        base_repo=base_repo,
        base_revision=base_revision,
        trainer_repo=trainer_repo,
        trainer_commit=trainer_commit,
        reused_stages=reused,
        repaired_outputs=repaired,
        state_path=state_path,
        job_status="completed",
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.prepare",
        description="最新の変換記録から train.jsonl と training.md を作ります。",
    )
    parser.add_argument("--project", required=True, help="制作フォルダ（sources/ を持つ）")
    parser.add_argument("--dataset-id", required=True, help="dataset/<dataset_id>/ の名前")
    parser.add_argument(
        "--rights-name",
        default="rights.jsonl",
        help="sources 内の素材台帳ファイル名（既定 rights.jsonl）",
    )
    parser.add_argument(
        "--trigger",
        required=True,
        help="キャラ識別語（全学習キャプションに 1 回だけ入れる）",
    )
    parser.add_argument(
        "--base-repo", default=DEFAULT_BASE_REPO, help="対象 Base のリポジトリ"
    )
    parser.add_argument(
        "--base-revision", default=None, help="対象 Base の revision（commit hash）"
    )
    parser.add_argument(
        "--trainer-repo", default=DEFAULT_TRAINER_REPO, help="外部トレーナーのリポジトリ"
    )
    parser.add_argument(
        "--trainer-commit", default=None, help="外部トレーナーの commit hash"
    )
    add_conversion_arguments(parser)
    args = parser.parse_args(argv)

    try:
        settings = settings_from_args(args)
    except ValidationError as exc:
        print(f"設定が不正です: {format_validation_error(exc)}", file=sys.stderr)
        return 1

    command = "python -m tachiemaker.prepare " + " ".join(argv)
    try:
        result = prepare_dataset(
            args.project,
            args.dataset_id,
            settings=settings,
            rights_name=args.rights_name,
            trigger=args.trigger,
            base_repo=args.base_repo,
            base_revision=args.base_revision,
            trainer_repo=args.trainer_repo,
            trainer_commit=args.trainer_commit,
            command=command,
        )
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    except (FileNotFoundError, ValueError) as exc:
        print(f"prepare できません: {exc}", file=sys.stderr)
        return 1

    if result.rows:
        print(f"train.jsonl: {result.train_path}（{len(result.rows)} 行）")
        for row in result.rows:
            print(row.as_line())
        for record, why in result.skipped:
            print(f"[要入力] {record.source_id}: {why}")
        print(result.summary())
        if result.training_path is not None:
            print(f"training.md: {result.training_path}")
        if result.fingerprint is not None:
            print(f"データセット指紋: {result.fingerprint}")
        print(f"変換記録: {result.provenance_path}")
        if result.reused_stages:
            print("再利用: " + ", ".join(result.reused_stages))
        if result.repaired_outputs:
            print("前回の出力異常を検出: " + "、".join(result.repaired_outputs))
        if result.state_path is not None:
            print(f"状態: {result.state_path}")
        return 0

    print(result.reason)
    if result.stale_train_removed:
        print(f"古い train.jsonl を削除しました: {result.train_path}")
    if result.stale_training_removed:
        print(f"古い training.md を削除しました: {result.dataset_dir / 'training.md'}")
    if result.reused_stages:
        print("再利用: " + ", ".join(result.reused_stages))
    if result.repaired_outputs:
        print("前回の出力異常を検出: " + "、".join(result.repaired_outputs))
    if result.state_path is not None:
        print(f"状態: {result.state_path}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
