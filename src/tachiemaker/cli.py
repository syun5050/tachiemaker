"""Command dispatcher for the tachiemaker CLI.

Run: python -m tachiemaker.cli <command> [options]
"""

from __future__ import annotations

import sys

from .combos import main as combos_main
from .dataset import main as convert_main
from .generate import main as generate_main
from .importer import main as import_main
from .matte import main as matte_main
from .plan import main as plan_main
from .review import main as review_main
from .sets import main as export_main
from .prepare import main as prepare_main
from .trainer_check import main as trainer_check_main

COMMANDS = {
    "plan": plan_main,
    "generate": generate_main,
    "import": import_main,
    "matte": matte_main,
    "review": review_main,
    "combos": combos_main,
    "export": export_main,
    "prepare": prepare_main,
    "convert": convert_main,
    "trainer-check": trainer_check_main,
}

USAGE = """usage: tachiemaker <command> [options]

commands:
  plan           pose x expression の生成計画を plan.jsonl に書く
  generate       固定runnerで候補を生成する
  import         対応表の差分 ID で既存画像を取り込む
  matte          CPU で背景を分離しアルファを検品する
  review         共通キャンバスに交換用パーツを登録する
  combos         48組の合成と採否
  export         完成PSD・PNG・対応表を確定する
  prepare        原画を変換し train.jsonl / training.md を作る
  convert        原画を学習用 RGB 画像へ変換する
  trainer-check  train.jsonl と provenance を照合する
"""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0 if argv else 2
    command = argv[0]
    handler = COMMANDS.get(command)
    if handler is None:
        print(f"不明なコマンド: {command}", file=sys.stderr)
        print(USAGE, end="", file=sys.stderr)
        return 2
    return handler(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
