# Tachiemaker

**1枚の絵をレイヤーに分けて、違和感のない表情・ポーズ差分を作り、PSDで書き出すツール**

> **English summary**
> Tachiemaker turns one character picture into a layered PSD with expression and pose variants.
> You paint a mask over a part (arm, face, legs, item), and an image-edit model redraws only that area; every pixel outside the mask stays identical to the base picture.
> Because slot masks never overlap, any combination of variants lines up perfectly, and the export is checked by reading the PSD back.
> It bridges existing tools: a ComfyUI image-edit workflow (MOSS-Image) on one side and PSD-based avatar tools such as YMM4 on the other (Kiroween 2026, Frankenstein category).
> Built with Kiro using specs, steering and task-driven development. Code is MIT-0; model weights are not bundled.

<!-- TODO: デモ画像を置く（例: docs/demo_base.png, docs/demo_grid.png） -->
<!-- ![基準絵と差分の組み合わせ](docs/demo_grid.png) -->

---

## これは何？

ゆっくりMovieMaker4（YMM4）などの「PSD立ち絵」は、腕・表情・足などのパーツをレイヤーで切り替えて使います。AI画像生成で立ち絵を作ろうとすると、ポーズや表情を変えるたびに絵全体が少しずつ変わってしまい、パーツを組み替えたときに境目がずれます。

Tachiemaker は、**確定した1枚の基準絵だけを土台にして、変えたい部分だけを描き直す**ことでこの問題を避けます。

1. 基準絵を1枚読み込む
2. 「右腕」「表情」などの部位ごとに、描き直す範囲を赤く塗る
3. 指示文（例:「右腕を上げる」「笑顔にする」）を書いて描き直す
4. 候補から気に入ったものを採用し、組み合わせを確認して PSD に書き出す

### 違和感が出ない理由

- **マスクの外は基準絵と1画素も変わりません。** モデルが絵全体を描き直しても、使うのはマスクの内側だけです。貼り戻しのぼかしもマスクの内側にだけかけます。
- **部位の範囲は互いに重なりません。** 1画素でも重なっていれば書き出しを止めます。だから、どの差分をどう組み合わせても隣の部位を壊しません。
- **PSD は「部位をくり抜いた土台」＋「部位ごとのグループ」です。** 各グループは常に1枚だけ表示されます。
- **書き出した PSD を読み戻して、全組み合わせを合成結果と比べます。** 差は各チャンネル最大 1/255 以内です。

### デモ

デモの基準絵は MOSS-Image で生成したオリジナルの1枚です。そこから表情3種 × 腕2種の差分を作り、PSD に書き出して YMM4 で切り替えています。

<!-- TODO: YouTube デモ動画のリンク -->

---

## Kiro での作り方

このリポジトリはハッカソン「Kiroween 2026」向けに、Kiro で開発しました。ルートの `.kiro/` にそのまま残しています。

| 場所 | 中身 |
| --- | --- |
| `.kiro/steering/product.md` | 目的と「4つの保証」、進め方の決まり（GPU はモックで開発、ファイルを消さない、Git は読むだけ など） |
| `.kiro/steering/tech.md` | 使う技術と規約（psd-tools のバージョン固定、原子的な書き込み、表示文言は日本語 など） |
| `.kiro/steering/structure.md` | モジュール構成とプロジェクトフォルダの形、import の向き |
| `.kiro/specs/tachie-mvp/requirements.md` | 要件（R1〜R8）。各要件に受け入れ条件 |
| `.kiro/specs/tachie-mvp/design.md` | 設計。貼り戻しの式、重なり検査、PSD の構造、ComfyUI 連携 |
| `.kiro/specs/tachie-mvp/tasks.md` | 日ごとのタスク。各タスクに担当・完了条件・対応する要件番号 |
| `.kiro/specs/tachie-mvp/old/` | 方針転換する前の旧 spec（残してあります） |

**進め方**

- steering に「守ること」を書き、Kiro は毎回それを前提に動きます。たとえば「マスク外はバイト一致」「重なれば書き出し停止」は steering と requirements の両方にあり、テストで確かめています。
- タスクは tasks.md の1行ずつ Kiro に渡し、完了条件（テストが通る、全組が読み戻し差 1/255 以内 など）を満たしたらチェックを付けました。
- **途中で方針を変えました。** 最初の spec（`old/`）は「キャラ LoRA で毎回絵を生成し直す」方式でしたが、差分ごとに絵がずれる問題が解けず、「基準絵のマスク内だけ描き直す」方式に spec を書き直しました。旧版を `old/` に残し、steering に「旧版には従わない」と書いて、Kiro が古い前提に戻らないようにしています。
- GPU を使う作業は別の PC で行い、Kiro 側はモックの描き直し（`backends/mock.py`）で UI と書き出しまでを最後まで作りました。

---

## 必要なもの

- Python 3.11 以上
- Windows（YMM4 で使う場合）。Linux でも UI と書き出しは動きます
- 実際に描き直すには:
  - [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（MOSS-Image に対応した版。`TextEncodeMOSSImageEdit` ノードが使えること）
  - NVIDIA GPU（メイン PC で 1 枚約 20 秒でした）
  - 下の「ComfyUI の設定」にあるモデル一式
- GPU が無くても、**モック**（決まった模様を描くダミーの描き直し）で全部の操作を試せます

---

## インストール

```bat
git clone https://github.com/syun5050/tachiemaker
cd tachiemaker
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[ui]"
```

Linux / macOS:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ui]"
```

テストも動かす場合は `".[ui,dev]"` を入れて `python -m pytest -q`。

### 背景透過モデル（任意）

基準絵の背景を透過したいときは、`isnetis.onnx` を別途ダウンロードして `models/anime-seg/isnetis.onnx` に置きます（リポジトリには含めていません）。

- https://huggingface.co/skytnt/anime-seg （revision `976cbb9ba61600e0993d1ee2a8a247ae05d183ee`）
- 直リンク: https://huggingface.co/skytnt/anime-seg/resolve/976cbb9ba61600e0993d1ee2a8a247ae05d183ee/isnetis.onnx?download=true

SHA-256 とサイズは [THIRD_PARTY.md](THIRD_PARTY.md) にあります。読み込み時に SHA-256 を確かめます。置かなくても、透過以外の機能は使えます。

この場所はリポジトリ直下から見た位置です（どのフォルダから起動しても見つけます）。見つからないときは「背景を透過する」を押すと、探した場所を画面に出します。

---

## 起動

**いちばん簡単: `start.bat` をダブルクリック**します。プロジェクト名を聞かれるので入力すると、`projects\<名前>` を開きます（無ければ作ります）。

- `.venv` の python を直接使うので、`activate` は要りません（PowerShell の「スクリプトの実行が無効」エラーも出ません）。
- 7860 番が使用中なら、空いているポート（7861, 7862 …）を自動で選び、ブラウザを自動で開きます。
- 新しいプロジェクトは、ComfyUI が起動していれば描き直しエンジンを `comfyui` にします（無ければ `mock`）。
- 基準絵の大きさは自由です。パーツを作る前なら、取り込んだ絵の大きさ（例: 1024×1536）にキャンバスを合わせます。

コマンドで起動する場合（`activate` は不要です）:

```bat
.venv\Scripts\python -m tachiemaker.ui projects\my-chara --create my-chara --open
```

2回目からはフォルダを指定するだけです（`--create` を付けたままでも、既にあればそのまま開きます）:

```bat
.venv\Scripts\python -m tachiemaker.ui projects\my-chara --open
```

起動すると、使うアドレス（例: http://127.0.0.1:7861 ）が表示されます。`--port 7870` のように決めることもできます（使用中なら理由を出して止まり、ファイルは何も作りません）。localhost のみで待ち受けます。

---

## ComfyUI の設定

1. ComfyUI を起動します（既定の URL は `http://127.0.0.1:8188`）。**ComfyUI Desktop 版は既定のポートが 8000** なので、URL は `http://127.0.0.1:8000` にします。
2. 次のモデルを ComfyUI の各フォルダに置きます。ファイル名は同梱ワークフローの既定値です。本体（int8 版）は [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) にあります。テキストエンコーダと VAE も同じページの導入手順を参照してください。編集 LoRA は [chinoll/Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit) から入手します。

   | 種類 | ファイル名 | 置き場所 |
   | --- | --- | --- |
   | 本体（MOSS-Image SFT） | `moss_image_sft_int8_convrot.safetensors` | `models/diffusion_models` |
   | テキストエンコーダ | `qwen3.5_9b_w4a8_gptq.safetensors` | `models/text_encoders` |
   | VAE | `flux2-vae_small.safetensors` | `models/vae` |
   | 編集 LoRA（chinoll/Moss-Image-Edit） | `moss_image_edit_lora_rank_64_bf16.safetensors` | `models/loras` |

3. Tachiemaker の「基準絵」タブで、描き直しエンジンを `comfyui` にし、URL を入れて「エンジンを設定」を押します。

`project.yaml` に直接書くこともできます:

```yaml
backend:
  kind: comfyui
  url: "http://127.0.0.1:8188"
  # 自分のワークフローを使う場合（プロジェクトフォルダからの相対パス）
  # edit_workflow: workflows/my_edit.json
  # injection_table: workflows/my_table.json
  timeout_s: 600
```

同梱のワークフローは `src/tachiemaker/backends/workflows/` にあります。

| ファイル | 用途 |
| --- | --- |
| `moss_edit_api.json` | 描き直し（MOSS-Image SFT ＋ 編集 LoRA） |
| `moss_base_api.json` | 基準絵の生成 |
| `injection_table.json` | 指示文・ネガティブ・シード・LoRA・強さ・画像・マスクを、ワークフローのどのノードに入れるかの表 |

ワークフロー JSON と差し込み表を差し替えれば、別のモデルでも使えます（アプリ側はモデルを決め打ちしていません）。

### 画風 LoRA

対応するモデル系（MOSS-Image）の LoRA を ComfyUI の `models/loras` に置くと、「基準絵」タブの「画風 LoRA」に出てきます。選んで強さを決め、「LoRA を設定」を押します。「なし」を選ぶと LoRA の枠をワークフローから外して動かします（その LoRA のファイルが ComfyUI に無くても動きます）。LoRA の学習はこのツールの対象外です。

### パーツ分け（Ming-Image 0.2 Design-Layer、任意）

「基準絵」タブの「🧩 パーツに分ける」で、透過済みの基準絵をレイヤーに分けます（既定は BF16 版の 10 レイヤー、下の「Ming の種類」）。背景レイヤーは使いません。

- モデルの入手元: [inclusionAI/Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)（元のモデル）。ComfyUI 用のファイルは [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) にあります。
- ライセンス: どちらも MIT です。
- 必要なファイル（3つ）:

  | 種類 | ファイル名 | 置き場所 |
  | --- | --- | --- |
  | 本体 | `ming_image_0.2_design_layer_int8_convrot.safetensors` | `models/diffusion_models` |
  | テキストエンコーダ | `ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors` | `models/text_encoders` |
  | VAE | `ming_image_vae_bf16.safetensors` | `models/vae` |

- 使うワークフローは同梱の `ming_layer_api.json` です（ComfyUI の標準ノードだけ。12 ステップ・CFG 2.0）。カスタムノードは要りません。絵の大きさは自由です。Ming には、絵と同じ縦横比で約 832×1216 画素分の大きさ（16 の倍数。1024×1536 なら 816×1232）にして送り、結果を元の大きさに戻します。
- 描き直しエンジンが `mock` でも、「パーツに分ける」は設定の ComfyUI の URL に送ります。使えないときは理由（接続できない・ノードやモデルが無い・透過していない・ComfyUI 側で止められた など）を画面に出し、何も変えません。
- 目安（RTX 5090 Laptop 24GB で計測）: VRAM 約 22GB、処理時間 約 280 秒（832×1216 で 280.1 秒、1024×1536 の絵で 280.5 秒）。
- **顔パス**（int8 版の既定はオン、BF16 版の既定はオフ。「パーツ分けの設定」で切り替え）: 1 回目の結果から顔の箱（頭・目・眉・口の外接矩形を上下左右 20% 広げたもの）を出し、基準絵からその箱を切り出して長辺 1024 前後に大きくし、6 レイヤー（前髪・目・眉・口・顔の肌・背景）で Ming にもう一度かけます。目安は 1 回目に加えて約 75 秒（RTX 5090 Laptop）。目・眉・顔（肌）は箱の中を 2 回目で差し替え、前髪は 1 回目と 2 回目の和にします。箱の縁 8 画素はなめらかに混ぜ、箱の外は 1 回目のままです。2 回目で空になった部位は差し替えません。口は、1 回目の口がほぼ空のときだけ 2 回目の口を使い、顔の肌色に近い画素（顎の肌など）は除きます（除いた数は `ming/<run>/run.json` の `face_pass.mouth_skin_removed`）。2 回目が失敗したときは、1 回目の結果だけを保存して理由を表示します。結果は `ming/<run>/face/`（raw = Ming の出力、pass1 = 1 回目、box.json）に残ります。
- 顔パスに何を渡すかは `project.yaml` の `ming.face_pass_backdrop` で切り替えます。`rgb`（既定）は透明の下の RGB をそのまま渡します（試した絵では眉が細い線で取れ、肌に後ろ髪が混ざりませんでした）。`white` は白の上に貼って渡します（全身の 1 回目はいつも白です）。絵によって向き不向きがあるので、眉が胴を拾う・肌が崩れるときは切り替えてください。
- **Ming 用 LoRA**（任意）: 「パーツ分けの設定」で LoRA（ComfyUI の `models/loras`）と強さを選びます。強さ 0（既定）または未指定のときは、LoRA を使わない今までと同じワークフローを送ります。試した LoRA（`ming_tachie_lora_comfyui.safetensors`）は、今の量子化版の本体で読み込めて（キー名の警告なし）、強さ 1.0 で結果が変わりました。0.5 は 0 とほぼ同じでした。LoRA は 1 回目と顔パスの両方に使います。
- 分けたあと、部位は Ming のパーツと同じになります: 前髪・目・眉・口・顔（肌）・上着・右腕・左腕・スカート・脚・後ろ髪（と、塗って作る小物）。どの部位も Ming のパーツの形から範囲を作るので、塗らなくて描き直せます。眉は上下に広げた範囲を使い、前髪の下の眉も眉の範囲です。口のレイヤーがほぼ空のときは、今までどおり塗ったマスクを使います。腕は Ming の腕の形を少し広げて使い、手の周りは Ming の透明度をそのまま使います。
- 範囲を持つのは、差分を作った部位（使っている部位）だけです。範囲は形を少し広げたもので、広げた所は他の使っている部位の形には入りません。広げる量は `project.yaml` の `slot_grow_px`（1024 画素幅の絵での値）で変えられます。塗った範囲は足せます（塗り足し）。他の使っている部位の範囲とぶつかると、理由を出して止まります。
- **注意**: 「腕を胴の前に出す」差分は、上着を使っていない間は作れます。上着も使うと、腕の範囲は上着の形に入れないので、塗り足した所がぶつかって止まります。
- パーツ作成タブでは、部位を選ぶと範囲が赤で出ます（読み込みボタンは要りません）。「範囲の広さ」スライダーで広さを変えるとすぐ描き直されます。自分で塗るときは「塗り足す」を開きます。差分のある部位には ● が付きます。
- **パーツの手直し**（基準絵タブの折りたたみ）: 色分け表示で、どの画素がどのパーツになったかを見られます。間違い（脚にスカートの布、など）は、右で塗ってパーツを選び「この色の所を ○○ にする」で直せます。直した内容は `ming/fixes.json` と `ming/fixes/` に保存され、同じ基準絵ならパーツ分けをやり直しても使います。範囲・PSD・全組チェックはすべて手直し後の分け方を使います。
- 前に作った「表情」「足」に差分があれば、そのまま塗る方式で残ります（「足」は「足（旧）」になります）。差分が無ければ「表情」は外し、「足」は Ming の「脚」になります。
- PSD はパーツごとのレイヤー（後ろ髪が一番下、前髪が一番上）と、使っている部位のフォルダで書き出します。使っていない部位はパーツ 1 枚のままです。
- **Ming の種類**（`project.yaml` の `ming.preset`、「パーツ分けの設定」で選ぶ）:

  | 値 | 中身 | 目安 |
  | --- | --- | --- |
  | `bf16-10`（既定） | BF16 版の本体 `ming_image_0.2_design_layer_bf16.safetensors` ＋ Tachie LoRA `ming_tachie_lora_comfyui.safetensors`（強さ 1.0）、10 レイヤー（飾り・前髪・眉・目・口・頭・腕・服と脚・後ろ髪・背景）。ワークフローは `ming_layer_bf16_api.json`。顔パスは既定でオフ（`ming.face_pass: true` でオン。試した 2 枚とも、顔パスで顔の分け方が悪くなったため） | VRAM 約 23 GB、1 回 約 8 分半 |
  | `int8-11` | 今までの int8 版、11 レイヤー（`ming_layer_api.json`） | 約 4〜5 分 |

  BF16 版のモデルや LoRA が ComfyUI に無いときは「〇〇が見つかりません」と出して止まります（int8 版には切り替えません）。分けた結果は作ったときの種類のまま使います（`ming/<run>/run.json` の `preset`）。10 レイヤー版では上着・スカート・脚が 1 つ（服）なので、部位は「服」になります。
- **点々の掃除**（`clean_specks`、既定 `true`）: 土台を読むときに、透明度 8 以下の画素と、本体から離れた小さい島（1024 画素幅で 64 画素未満。絵の大きさに合わせて増減）を透明にします。`base_rgba.png` は書き換えません。消した画素数は全組チェックの「土台のゴミ」に出ます。
- **まだらの掃除**: パーツの小さな島（1024 画素幅で 150 画素未満）は、いちばん長く接しているとなりのパーツに付けます（目・眉・口は付け替えません。手直しはこの後に当てるので、手で塗った所が勝ちます）。どのパーツにもならなかった画素は、いちばん近いパーツに付けるので「その他」レイヤーはありません。さらに、パーツのいちばん大きい島（本体）の 5% より小さい島（面積が大きくても）と、太さ 3 画素以下（1024 画素幅で）で本体の太い所とつながらない細い線も、となりのパーツに付けます（右腕・左腕はそれぞれで本体を決めます）。
- **腕のポーズの差分**: 描き直した腕の候補は、背景消しの透明度に加えて「白に近く、絵の外の透明な所から白い画素だけを通ってつながる所」を透明にします（線画で止まります）。モデルが無いときはこの決まりだけで決めます。どちらを使ったかは差分の meta.json の `alpha` に書きます。候補ごとに「新しく描かれた腕らしいかたまり（元の腕の 20% 以上）」を調べ、無ければ「腕が描けていないかもしれません」と出します。腕のレイヤーには、元の腕につながる変化と大きなかたまりだけ入れ、離れた細かい点は入れません。
  - 元の絵で透明だった所（新しく腕が描かれる所）では、白い画素でも背景消しのモデルが前景と言う所（白い袖・白い手袋）は消しません。元の腕があった所は今まで通り白を消します（腕の跡）。モデルが無いときは白の決まりだけです。
  - 消した白のうち、残した画素のすぐ横（幅 1024 の絵で 2 画素、幅に比例）は、白からどれだけ離れているかで半透明に戻します（白抜き。白の上に置くと元の色）。腕のレイヤーを服の途中で切ったふち（元の腕の範囲の外）は 1 画素（比例）を半透明にします。
- **パーツのまとめ方**（書き出しタブ、`ming.part_layout`）: `simple`（シンプル、既定）は、腕より下の差し替えない服・脚などを「体」1 枚にまとめます。前髪と後ろ髪（横の髪も入る）は「髪」1 枚に、飾り（髪飾り・チョーカーなど）は「髪飾り」1 枚にします（小さくてもまとめません。飾りが無い絵では出ません）。並びは下から 体 → 右腕・左腕 → 顔（肌）→ 口・眉・目 → 小物 → 髪 → 髪飾り。前髪に差分があるときは前髪は自分の位置に別に出て、「髪」は後ろ髪だけになります。「顔（肌）」は顔の肌の 1 枚で、目・眉・口の下の肌（下地）も入っているので、目・眉・口を全部消しても穴が開きません。差分のある部位はまとめずに自分の位置に出ます。`detailed`（細かく）はパーツごとに出します（「顔（肌）」は同じ）。どちらでも、キャラ全体の 1% 未満の固定パーツは、同じ側（腕より下どうし・上どうし）でいちばん長く接するパーツにまとめます（細かくでは名前を「顔（肌）・口」のようにつなげます。シンプルでは体・髪・髪飾り・顔（肌）はそのまま残し、まとめた先の名前のままにします）。
- 差分の名前の頭に「*」を付ける設定（`radio_names`）はやめました。YMM4 は名前の「*」で 1 つだけ選ぶ形にならず、「*笑い」のように表示されるだけでした（確認済み）。古い project.yaml に残っていても読めます。
- **Ming が使えないとき**（エンジンが mock、ComfyUI に Ming のノードやファイルが無い、など）は、理由を表示して何も変えません。今までどおりマスクを塗る方法で、PSD も今までの形（土台＋部位フォルダ）で動きます。

---

## 使い方（4つのタブ）

### 1. 基準絵

- 基準絵（PNG / JPEG）を読み込みます。全身・正面・無地の背景で、手足が見えている絵が向いています。
- **基準絵の差し替え:** パーツ分けや差分がある絵を差し替えると、先に確認が出ます。「⚠ 差し替える」を押すと、前の絵・透過版・パーツ分け・差分をプロジェクトの `replaced/<日時>/` にしまい（消しません）、差分は空に戻ります。透過版だけのときは確認なしでしまいます。差し替えた後は、もう一度「背景を透過する」→「パーツに分ける」を押してください。
- 「✂ 背景を透過する」で透過版を作れます（背景透過モデルが必要）。**読み込んだらすぐ、描き直しの前に** 押してください。パーツを1つでも採用したあとは、作ったパーツと基準絵がずれるため、透過版は作れません。
- 描き直しエンジン（`mock` / `comfyui`）と画風 LoRA をここで設定します。

### 2. パーツ作成

① 部位を選ぶ → ② 赤い筆で描き直す範囲を塗る → ③ 指示文を書いて描き直す

- 「🖼 基準絵をエディタに読み込む」で、塗るための絵を出します。
- 部位は最初から 右腕・左腕・表情・足・小物 があります。「追加」で増やせます（ID は小文字英数字とハイフン）。
- 候補の枚数とシードを決めて「✨ 描き直す」。候補をクリックして選び、差分の ID と表示名（例: `up` / 上げる）を付けて「✔ 選んだ候補を採用」。
- 他の部位と範囲が重なっていると、重なりが赤く表示されます。

### 3. 組み合わせ

- 部位ごとに差分を選ぶと、重ねた結果がすぐ出ます。
- 「🔍 全組チェック」で、すべての組み合わせを合成して確かめます。

### 4. 書き出し

- 全組チェックに合格すると「📦 PSD を書き出す」で PSD と `manifest.json`（使った LoRA 名・強さ入り）が出ます。
- 出力先は `exports/<セットID>/character.psd` です。YMM4 の立ち絵にそのまま登録できます。

---

## マスクの塗り方（大事）

MOSS は **絵全体** を描き直します。Tachiemaker はそのうち **マスクの内側だけ** を使い、外側は基準絵のまま残します。マスクの外にモデルが描いたものは捨てられます。

なので、マスクは **今パーツがある場所** だけでなく、**変えたあとにパーツが来る場所** まで塗ってください。

- **腕を上げる:** 今の腕 **と**、上げた腕・手が届く範囲まで塗る。塗らないと新しい腕がマスクの端で切れます。
- **足を引く:** 今の足と、動かした足・つま先が来る場所の両方を塗る。
- **表情:** 目・眉・口を囲むように。髪の毛先まで広げすぎないほうが安定します。
- その範囲が他の部位と重なる場合（たとえば顔の前に手を持ってくる）は、重なり検査で書き出しが止まります。マスクを小さくするか、2つの部位を1つにまとめてください。
- 手に持つ小物は「小物」ではなく、その腕の部位に入れてください。

---

## 制限事項

- 描き直しの品質は使うモデルしだいです。指が崩れる・服の柄が変わるなどは、マスクと指示文を変えて候補を出し直してください。
- 部位どうしが重なる差分（顔の前の手、顔に重なる小物）は作れません。
- 胴体・衣装の差分、別アングル、口パク・目パチ用の分割、マスクの自動作成には対応していません。
- 画風 LoRA は1本まで。LoRA の学習機能はありません。
- 描き直しはローカルの ComfyUI のみです（クラウド実行には対応していません）。
- 確認したのは YMM4 での PSD 読み込みと切り替えです。他のソフトでの表示は未確認です。

---

## ライセンス

- **Tachiemaker 本体（コードと文書）: MIT No Attribution (MIT-0)。** [LICENSE](LICENSE) を見てください。
- モデルの重みはリポジトリに **含めていません**。各自で入手し、それぞれの配布条件に従ってください。

| 使うもの | ライセンス | 同梱 |
| --- | --- | --- |
| [MOSS-Image-SFT（OpenMOSS）](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)。int8 版は [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | Apache-2.0 | しない |
| 編集 LoRA [chinoll/Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit) | コードは GPLv3。**重みのライセンスは配布元に明記がありません** | しない |
| [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) `isnetis.onnx` | Apache-2.0 | しない |
| ONNX Runtime | MIT | pip で入る |
| [Ming-Image-0.2-Design-Layer（inclusionAI）](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)。ComfyUI 用は [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) | MIT | しない |

詳しくは [THIRD_PARTY.md](THIRD_PARTY.md) を見てください。

デモの基準絵は MOSS-Image で生成したオリジナルの絵です。既存のキャラクターや他人の絵は使っていません。`examples/original/` の見本画像はこのリポジトリのオリジナル素材（MIT-0）です。
