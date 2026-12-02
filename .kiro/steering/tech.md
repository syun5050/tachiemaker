# tech.md

## 環境

- Python 3.11 以上（作業環境は `.venv` の 3.12）。テストは `.venv\Scripts\python.exe -m pytest -q`。
- Web UI: Gradio（localhost のみ）。
- 画像: Pillow、NumPy。背景分離: ONNX Runtime（CPU、anime-seg）。
- PSD: `psd-tools==1.27.0` 固定。`export.py` が内部属性に触れるので、バージョンを変えない。
- 設定: PyYAML、検証: pydantic v2。
- テスト: pytest。GPU を使う確認は自動テストに入れない。

## 規約

- 型ヒントを付け、`from __future__ import annotations` を使う。
- ID は小文字英数字と単一ハイフン（`schema.validate_id`）。Windows 予約名は不可。
- 画像は全キャンバス寸の RGBA（ストレートアルファ）で持つ。
- 書き込みは一時ファイル → `os.replace` の原子的な方式。
- 合成と比較は float で行い、丸めは最後に 1 回だけ。
- 表示文言は日本語。
- 禁止: ファイル削除、変更する Git 操作、外部送信、psd-tools の更新。
