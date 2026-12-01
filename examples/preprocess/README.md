# 原画の前処理と引き渡しの見本（タスク2→3）

タスク2の変換とタスク3の prepare を、そのまま再実行できる形で置いた見本です。
図形はすべてコードで描いた自作のため、MIT-0 で公開できます（素材台帳の
origin / terms も同じ）。

## 作り直す

リポジトリのルートで次を実行します（src を PYTHONPATH に通すか、pip install -e . 済みの環境）。

    python -m tachiemaker.dataset_sample examples/preprocess

見本の生成時に convert_project() と prepare_dataset() を続けて実行し、
dataset/demo/train.jsonl まで更新します。

## 何を混ぜているか

- portrait.jpg: 縦長の絵を横向きに保存し、EXIF の向き 6（90 度回転）を付けた JPEG
- figure-palette.png: 背景が透明なパレット PNG（tRNS）
- figure-palette-alias.png: 同じ画素・説明なしの別名ファイル
- figure-palette-alias2.png: 同じ画素・同じ説明文の別名ファイル（重複として除外）
- damaged.jpg: デコードできないファイル
- unclear.png: 学習利用が未確認（保留）
- forbidden.png: 学習利用が不可（除外）
- empty.png: 完全に透明（除外）
- edge.png: 範囲外のクロップを指定（除外）
- stray.png: 台帳に載っていないファイル（保留）

## 設定

- 背景色: #fff6e0（余白と透明部分の両方をこの色で埋める）
- 許可寸法: 832x1216 と 1024x1024（クロップの縦横比に近い方を選ぶ）
- 補間: lanczos
- キャラ識別語: demochar（各学習キャプションにちょうど 1 回）

## 素材台帳（rights.jsonl）

1 行 1 画像の JSONL です。必須は source_id、path（sources からの相対）、
rights_id、origin（出所）、terms（利用条件）。learning_use は
allowed / denied / unconfirmed で、省略すると unconfirmed（保留）に
なります。publishable は true / false / null（未確認）、crop は向き補正後の
x, y, width, height、group は原画グループ、holdout は検証用の印です。
見本の publishable はすべて true です。

## 入力ごとの判定

    source_id              状態  出力                       理由
    ---------------------  ----  -------------------------  ------------------------------------------------------------------------------------
    damaged                除外  -                          デコードできません: UnidentifiedImageError: cannot identify image file 'damaged.jpg'
    edge                   除外  -                          x 80-120, y 80-120 が 向き補正後の 90×90 の外に出ています
    empty                  除外  -                          画像全体が完全に透明です
    figure-palette         採用  images/figure-palette.png  変換済み（832×1216、背景 #fff6e0）
    figure-palette-alias   除外  -                          'figure-palette' と同じ画素の重複です
    figure-palette-alias2  除外  -                          'figure-palette' と同じ画素の重複です
    forbidden              除外  -                          素材台帳で学習利用が不可になっています
    portrait               採用  images/portrait.png        変換済み（832×1216、背景 #fff6e0）
    unclear                保留  -                          学習利用が未確認です。素材台帳で可否を確認してください
    (台帳外)               保留  -                          素材台帳に登録がないため、学習利用を確認できません

## train.jsonl（タスク3）

採用済みかつ split=train の行だけを使い、説明文のある行を 1 行 1 JSON で
書きます。識別語 demochar を本文から除いたうえで先頭に 1 回だけ置き、
説明文（なければ NFC 正規化したタグ）を続けます。画像パスは dataset
フォルダからの相対パスです。

    {"image":"images/figure-palette.png","caption":"demochar, パレット透過の立ち絵見本","tags":[]}

採用済み train 行から 1 行を書き出しました。

## 学習引き渡し（training.md）

training.md に Base、外部トレーナーの commit、識別語、データセット指紋、
inspect_data・キャッシュ・学習・アダプター登録の手順を書きます。見本では
Base の revision とトレーナーの commit が未指定のため、実学習前に固定して
再実行してください。

単独で prepare を試す場合:

    python -m tachiemaker.prepare --project examples/preprocess --dataset-id demo --trigger demochar --background "#fff6e0"

## 出力

    dataset/demo/images/portrait.png
    dataset/demo/images/figure-palette.png
    dataset/demo/provenance.jsonl
    dataset/demo/train.jsonl
    dataset/demo/training.md

provenance.jsonl は 1 入力 1 行で、採用・保留・除外と理由、原画と変換後の
SHA-256、向き補正後のクロップ、出力寸法、余白、背景色、原画グループ、
train/holdout、権利台帳 ID を持ちます。prepare は sidecar の原文を
caption_before、整形後のキャプションを caption_after に記録します。

## 比較画像

- preview/portrait-before-after.png
- preview/figure-palette-before-after.png
