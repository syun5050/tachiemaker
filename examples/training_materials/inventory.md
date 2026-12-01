# sora 学習素材インベントリ

## 結論（3点）

### 1. 今ある独立した原画

- sora として使える 832×1216 の有効な全身原画は **1枚**（O1 idle__neutral）。
- O2〜O6（idle smile / surprise、wave neutral / smile / surprise）は、ベタ塗り背景に縦線だけの**プレースホルダカード**で、キャラクターの絵ではない。学習にも比較にも使えない。
- examples/review の3枚は 320×480 の **compat review 別デザイン**（ボブ、星ピン）。sora 832 の原画ではない。48枚は共通パーツの合成で独立原画ではない。
- 手描き・第三者の独立原画は **0枚**。現状はプロシージャルなプレースホルダ。

したがって「今ある独立した原画」は、**有効な sora 原画1枚**。832のファイルは6枚あるが、うち5枚はプレースホルダ。

### 2. 検証用に分けられる原画

- **正式な holdout はない**。有効な sora 原画が1枚しかなく、同一キャラの別背景・別ポーズ原画がない。
- 5枚のプレースホルダを holdout に流用することはできない。
- review の3枚/48枚は sora と別デザインなので、sora の検証用にも使えない。
- 現状で可能なのは、O1 を学習用の見本1枚として使い、検証は新しい実原画を追加してから行うこと。

### 3. 追加で用意する絵

sora のデザインを先に確定する。現状は設定と実画が一致していない。

- sora 832 実画（長いツインテール、青目、赤リボン）を採用する場合:
  - 832×1216 の独立した全身原画を **8〜12枚**。
  - 背景を3種以上（白、室内、屋外）。同じ部屋背景への過学習を避ける。
  - ポーズを2〜3種追加（3/4、手を腰に、腕を変える、など）。全身・足先まで。
  - 表情は neutral / smile / surprise を含める。
  - 衣装は ivory jacket + navy skirt を基本に、別衣装を1種。
  - 赤い首リボンが見える上半身/バストアップを1〜2枚。
  - 学習に入れない **別背景・別ポーズの holdout を2枚**。
- ボブ+星ピンの設定を採用する場合:
  - 既存の832実画（長いツインテール）は使わず、同じボブ+星ピンで832の原画を作り直す。
  - 320 review の3枚/48枚を拡大して代用しない。
- 48枚の合成、matte、sleeve after は学習枚数に数えない。共通パーツ・背景の水増しになる。
- 各画像に 原画ID、作者、権利/許諾、生成元、背景、ポーズ、表情、衣装、トリミング を記録する。

## 原画一覧

| ID | ファイル | 寸法 | 内容 | 生成元 | 学習利用 |
| --- | --- | --- | --- | --- | --- |
| O1 | examples/original/imports/full/idle__neutral.png | 832x1216 | 有効な sora 全身（長いツインテール、青目、赤リボン、ivory jacket + navy skirt、星ピンなし） | make_original.py（再生成可） | 見本候補 |
| O2 | examples/original/imports/full/idle__smile.png | 832x1216 | オレンジのベタ背景+縦線。キャラクターなし | 現行スクリプト外 | 使用不可（プレースホルダ） |
| O3 | examples/original/imports/full/idle__surprise.png | 832x1216 | 緑のベタ背景+縦線。キャラクターなし | 現行スクリプト外 | 使用不可（プレースホルダ） |
| O4 | examples/original/imports/full/wave__neutral.png | 832x1216 | 青のベタ背景+縦線。キャラクターなし | 現行スクリプト外 | 使用不可（プレースホルダ） |
| O5 | examples/original/imports/full/wave__smile.png | 832x1216 | 紫のベタ背景+縦線。キャラクターなし | 現行スクリプト外 | 使用不可（プレースホルダ） |
| O6 | examples/original/imports/full/wave__surprise.png | 832x1216 | ピンクのベタ背景+縦線。キャラクターなし | 現行スクリプト外 | 使用不可（プレースホルダ） |

O2〜O6 のファイル名は smile/surprise/wave だが、画素はキャラクターではない。ファイル名や import 台帳だけで学習候補にしない。

## review / derived

| ID | ファイル | 寸法 | 生成元 | 扱い |
| --- | --- | --- | --- | --- |
| R1 | examples/review/candidates/idle.png | 320x480 | make_sample.py -> compat_sample | sora ではない review 用 |
| R2 | examples/review/candidates/wave-smile.png | 320x480 | 同上 | sora ではない review 用 |
| R3 | examples/review/candidates/wave-surprise.png | 320x480 | 同上 | sora ではない review 用 |
| D1 | examples/original/runs/demo/matte/idle__neutral.png | 832x1216 | O1 のアルファ分離 | 派生 |
| D2 | examples/original/runs/demo/review/acceptance/sleeve_after_white.png | 832x1216 | O1 の袖修正 | 派生 |
| D3 | examples/review/runs/review/review/combos/standard__down__up__smile__none.png | 320x480 | 共通パーツ合成 | 派生 |

- review 48組: examples/review/runs/review/review/combos/ に48枚。review12 に12枚の部分集合。review_export に48枚の複製。
- review 3枚は 832 sora の縮小・別背景・別クロップではない。O1 を 320 に縮小した画像との平均絶対差は約172/255で、別デザイン。
- 同一画素の完全重複は、選択した sora/review/derived の12件にはない。raw は imports/full のコピーとして別に存在する。

## 同一原画・別背景・別クロップ・共通パーツ

- O1 のみ有効な sora 原画。sora 832 の別背景・別クロップは存在しない。
- O2〜O6 は別ポーズ/表情ではなく、プレースホルダカード。同一原画の変種として数えない。
- review 3枚は compat デザインの別キャンバス。sora の別背景/別クロップではない。
- review 48枚は同一の body / arms / face / fixed hair を差し替えた合成。独立原画ではない。
- matte idle と sleeve after は O1 の派生。新しい原画ではない。
- review_export は review 48 の複製。独立枚数に数えない。

## sora 設定と実画の不一致

| 項目 | sora 設定 | O1 実画 832 | compat review 320 |
| --- | --- | --- | --- |
| 髪 | short navy bob | long navy twin-tail + straight bangs | short navy bob |
| 目 | amber eyes | blue eyes | blue eyes |
| 衣装 | ivory jacket, two dark buttons | ivory jacket, 3 buttons, navy skirt | ivory jacket, navy skirt |
| 飾り | brass star pin on left collar | red neck ribbon, no star pin | brass star pin option (hair) |

- 設定は review 320 に近く、O1 sora 実画とは一致しない。
- 星ピンは O1 に存在しない。review のピンは髪上のオプションで、設定の「左襟」とも違う。
- 赤リボンは O1 に実在し、全学習画像で再現しやすい。
- 設定と実画を同じデザインに揃えるまで、本番LoRAを学習しない。

## 固定特徴の提案（O1 sora を採用する場合）

- **固定**: 長い navy ツインテール + straight bangs、blue eyes、ivory jacket + navy skirt、red neck ribbon。
- **半固定**: ivory jacket のボタン/襟。別衣装を入れるなら832の実原画を追加する。
- **可変**: 背景、ポーズ、表情、腕の位置、カメラ距離、トリミング。
- **保留**: brass star pin。固定するなら O1 を含む全学習画像に一貫して追加し、上半身の近景を用意する。現状は red ribbon を固定する方が再現性が高い。
- 設定修正の候補:
  - short navy bob -> long navy twin-tail
  - amber eyes -> blue eyes
  - ivory jacket with two dark buttons -> ivory jacket with three dark buttons, navy skirt, red neck ribbon
  - brass star pin on her left collar -> red neck ribbon（または実画に星ピンを追加）

## プレースホルダと権利

- O2〜O6 は色背景+縦線のプレースホルダ。キャラクターの学習素材ではない。
- O1 は make_original.py が生成するプロシージャル見本。review 3/48 は compat_sample の共通パーツ合成。
- examples/original と examples/review に rights / ライセンス台帳はない。外部素材は確認されないが、学習利用の作者・許諾・配布条件の記録が必要。
- 実キャラLoRAの本番学習には、確定デザインの実原画と権利記録を用意する。

## 成果物

- comparison_sheet.png — sora 832 6枚（O1有効、O2〜O6プレースホルダ）、review 320 3枚、派生3枚
- feature_sheet.png — O1 と compat review の髪・目・衣装・飾りの比較
- inventory.json — 全エントリのSHA-256、寸法、生成元、出所、学習利用
- review 48組の一覧: examples/review/runs/review/review/combos/sheet_white.png
- review の顔・腕の比較: examples/review/runs/review/acceptance/face_shared_sheet.png
- review のピンあり: examples/review/runs/review/acceptance/ornament_pin_white.png

## まとめ

今ある有効な sora 原画は **1枚**。検証用 holdout は **ない**。最初の実キャラLoRAには、sora のデザインを確定したうえで、832×1216 の独立全身原画を **8〜12枚**、別背景・別ポーズ・上半身・holdout を追加する必要がある。現状の O2〜O6、review 3/48、matte/sleeve を独立原画として数えない。
