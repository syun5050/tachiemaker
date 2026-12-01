"""Check the dataset a KohakuMossTrainer jsonl run will read.

The real inspection needs the trainer environment (kogine, kohakumoss,
torch). This module reads the same train.jsonl fields and the provenance
ledger on a CPU-only machine, so the handoff can be checked before the
trainer is set up.

Run: python -m tachiemaker.trainer_check --project <dir> --dataset-id <id> --trigger <word>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .dataset import load_records
from .prepare import count_trigger


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def read_train_rows(path: str | Path) -> list[dict]:
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("train.jsonl に BOM があります")
    rows = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{number} 行目が JSON オブジェクトではありません")
        rows.append(value)
    return rows


def check_dataset(
    dataset_dir: str | Path,
    provenance_path: str | Path,
    trigger: str,
) -> list[Check]:
    dataset_dir = Path(dataset_dir)
    train_path = dataset_dir / "train.jsonl"
    if not train_path.is_file():
        return [Check("train.jsonl", False, f"{train_path} がありません")]
    try:
        rows = read_train_rows(train_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [Check("train.jsonl", False, f"読めません: {exc}")]

    records = load_records(provenance_path)
    by_image = {
        record.image: record for record in records if record.image is not None
    }

    checks: list[Check] = [Check("行数", True, f"{len(rows)} 行")]

    broken = [
        str(number)
        for number, row in enumerate(rows, 1)
        if not {"image", "caption", "tags"} <= set(row)
    ]
    checks.append(
        Check("必須キー", not broken, "image / caption / tags がそろっています"
              if not broken else f"不足: {', '.join(broken)} 行目")
    )

    bad_caption = [
        row.get("image", "?")
        for row in rows
        if not isinstance(row.get("caption"), str)
        or count_trigger(row["caption"], trigger) != 1
    ]
    checks.append(
        Check(
            "識別語",
            not bad_caption,
            f"全行に '{trigger}' が 1 回"
            if not bad_caption
            else f"識別語が 1 回でない行: {', '.join(bad_caption)}",
        )
    )

    expected = [
        record
        for record in records
        if record.status == "accepted"
        and record.split == "train"
        and record.caption_after
        and record.image
        and (dataset_dir / record.image).is_file()
    ]
    checks.append(
        Check(
            "採用件数",
            len(rows) == len(expected),
            f"train.jsonl {len(rows)} 行 / 採用済み train 記録 {len(expected)} 件",
        )
    )

    problems: list[str] = []
    planned: list[str] = []
    for row in rows:
        image = row.get("image")
        record = by_image.get(image)
        if record is None:
            problems.append(f"{image}: provenance にありません")
            continue
        if record.status != "accepted" or record.split != "train":
            problems.append(
                f"{image}: status={record.status} / split={record.split} が混入"
            )
        if record.caption_after and row.get("caption") != record.caption_after:
            problems.append(f"{image}: caption が provenance と違います")
        path = dataset_dir / str(image)
        if not path.is_file():
            problems.append(f"{image}: 画像ファイルがありません")
            continue
        try:
            with Image.open(path) as image_file:
                if image_file.mode != "RGB":
                    problems.append(f"{image}: mode={image_file.mode}")
                if record.output_size and image_file.size != tuple(record.output_size):
                    problems.append(
                        f"{image}: 寸法 {image_file.size} != {tuple(record.output_size)}"
                    )
        except OSError as exc:
            problems.append(f"{image}: 読み込めません: {exc}")
            continue
        planned.append(
            f"{image}: crop={record.crop} output={record.output_size}"
        )
    checks.append(
        Check(
            "画像・キャプション・予定クロップ",
            not problems,
            "; ".join(problems) if problems else "; ".join(planned),
        )
    )

    samples = [str(row.get("caption", "")) for row in rows[:3]]
    checks.append(
        Check("サンプルキャプション", bool(samples), " | ".join(samples))
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m tachiemaker.trainer_check",
        description="トレーナーが読む train.jsonl と provenance を照合します。",
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--trigger", required=True)
    args = parser.parse_args(argv)

    dataset_dir = Path(args.project) / "dataset" / args.dataset_id
    provenance = dataset_dir / "provenance.jsonl"
    if not provenance.is_file():
        print(f"provenance.jsonl がありません: {provenance}", file=sys.stderr)
        return 1
    checks = check_dataset(dataset_dir, provenance, args.trigger)
    for check in checks:
        print(f"[{'OK' if check.ok else 'NG'}] {check.name}: {check.detail}")
    return 0 if all(check.ok for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
