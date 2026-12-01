# 学習引き渡し手順（demo）

> **未固定の値**: Base の revision、トレーナーの commit。この文書は下書きです。実学習の受入前に値を固定し、同じ設定で prepare を再実行してください。

## 固定条件

- 対象 Base: OpenMOSS-Team/MOSS-Image-Base @ 未指定（実学習前に固定）
- 外部トレーナー: KohakuBlueleaf/KohakuMossTrainer @ 未指定（実学習前に固定）
- キャラ識別語: demochar（全学習キャプションにちょうど 1 回）
- キャプション列: caption（jsonl の caption を最終キャプションに使う）
- テキストエンコーダー: 固定（LoRA の対象は DiT。KohakuBlueleaf/KohakuMossTrainer の設定に従う）
- データセット指紋: c159aa208c9731bb55f8dbd6c9910fe8cc6b9de22c0316674a0b527a86e887df
- 学習行: 1 件 / holdout として除外: 1 件

## ファイル

- dataset/demo/train.jsonl: 1 行 1 JSON（image / caption / tags）
- dataset/demo/images/: train.jsonl の image が指す RGB 画像
- dataset/demo/provenance.jsonl: 原画・変換・権利・クロップの台帳
- dataset/demo/training.md: この文書

## キャプション

- 識別語は独立した語として扱い、本文に含まれる識別語を除いてから先頭に 1 回だけ置く。
- タグは Unicode NFC・前後空白・大小文字の比較で重複を除き、最初の表記と順序を残す。
- 説明文もタグもない行は要入力、識別語だけの行は学習から除外する（下記）。
- 構図・ポーズ・背景の違いはキャプションで区別する（例: portrait, wave, plain gray background）。
- キャラクターと画風は 1 本の LoRA に学習し、ポーズ・表情・背景は文で変える。

## データ設定（KohakuMossTrainer）

    # configs/user/<name>_data.py の DATASETS に加える（トレーナー側では実際のパスに合わせる）
    DATASETS = [
        {"source": "jsonl", "path": "dataset/demo/train.jsonl", "root": None},
    ]
    CAPTION = {"template": "nl"}   # jsonl の caption を最終キャプションに使う

## 手順

    1. Base とトレーナーを固定する
       hf download OpenMOSS-Team/MOSS-Image-Base --revision <commit> --local-dir <models>/MOSS-Image-Base
       git clone https://github.com/KohakuBlueleaf/KohakuMossTrainer.git <trainer>
       cd <trainer> && git checkout <commit>
       kohakumoss-config new train --weights <models> --data dataset/demo/train.jsonl --source jsonl --name <name>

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

train.jsonl から除外した holdout: 1 件
- 原画グループ: demo-portrait
- source_id: portrait

別ポーズ・別背景の原画グループを --holdout-group に指定して prepare を再実行すると、
同じ手順で検証用に回せる。holdout は画像として images/ に残るが、train.jsonl には入らない。

## キャプション例

    {"image":"images/figure-palette.png","caption":"demochar, パレット透過の立ち絵見本","tags":[]}

## 要入力・除外

    なし

## 受入時の確認

- inspect_data の行数が train.jsonl の行数（1）と一致すること。
- inspect_data が表示するサンプルキャプションが上の「キャプション例」と一致すること。
- 画像パスが dataset/demo/ から解決できること。
- 予定クロップと出力寸法は provenance.jsonl の crop / output_size と照合すること。
