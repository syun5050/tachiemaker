# structure.md

構成は `.kiro/specs/tachie-mvp/design.md` の「モジュール構成」に従う。

```text
src/tachiemaker/
  project.py     project.yaml、スロット、バリエーション、状態の読み書き
  compose.py     マスクのぼかし、貼り戻し、スロット範囲、重なり検査、組み合わせ合成
  backends/
    base.py      EditBackend インターフェース
    mock.py      GPU なしの決定的なダミー描き直し
    comfyui.py   ComfyUI クライアント（差し込み表どおりに値を入れて API へ送る）
    workflows/   同梱の MOSS ワークフローと injection_table.json
  schema.py      流用: ID 検証（validate_id）
  export.py      流用: PSD 書き込みと読み戻し
  sets.py        改修: 任意スロットの書き出し
  combos.py      改修: 全組チェック
  matte.py       流用: 背景分離
  importer.py    流用: 画像取り込み
  jobs.py        流用: ロック・原子的書き込み・指紋
  ui.py          Gradio 4 タブ
  cli.py         check / export を残す
  legacy/        凍結した旧コード（削除しない）
tests/           pytest。凍結モジュール向けは legacy として対象から外す
examples/sample-project/   モックで動く見本
```

## プロジェクトフォルダ

```text
my-chara/
  project.yaml
  base/       base.png  base_rgba.png  base.json
  slots/<slot_id>/<variant_id>/  mask.png candidate.png full.png layer.png meta.json
  jobs/<job_id>/
  exports/<set_id>/  character.psd  manifest.json
  state.json
```

## 依存の向き

`ui.py` / `cli.py` → `project.py` / `compose.py` / `backends` / `export.py` → `schema.py`。逆向きの import はしない。
