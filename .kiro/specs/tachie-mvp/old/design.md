# 立ち絵生成ハーネス MVP 設計

ドラフト 0.4 · 2026-11-27 · [要件定義](requirements.md) · [実装タスク](tasks.md)

## 編集から逆算した設計

1 キャラ・同じ視点につき 1 組の共通原画を用意する。MOSS は全身の作画候補を出し、編集者はそこから必要な腕や顔を採り、隠れていた部分を補う。動画に出す立ち絵は、共通の座標・縮尺・描画順で採用パーツを重ねて作る。左右の腕、胴体、顔、髪飾りはそれぞれ独立して選ぶ。

| 工程 | 編集者が決めるもの | 次の工程に渡すもの |
| --- | --- | --- |
| 学習準備 | 使用できる原画、クロップ、タグ・説明文、検証用グループ | RGB 画像、train.jsonl、変換台帳、トレーナーへの引き渡し手順 |
| 外部学習 | 基準モデル、GPU に合う学習設定、採用するチェックポイント | Base 版を記録したキャラ LoRA |
| 差分生成 | キャラ固定要素、ポーズ、表情、ポーズ単位の seed | 差分計画、各候補の生画像と実行記録 |
| パーツ制作 | 共通原画、首・肩・顔・飾りの位置、部位マスク、描き足しと採否 | 部位別の RGBA、登録位置、出所、組み合わせの検品結果 |
| 書き出し | 各グループの既定パーツ | 1 キャラ 1 PSD、各組の透過 PNG、対応表 |

### 今回の変更と実装タスク

| 設計上の決定 | 対象の要件 | tasks.md の変更箇所 |
| --- | --- | --- |
| 全身候補から使う腕・顔を選び、交換用部品を作る | R3.3、R5.4、R5.6 | 4、7、9。14 で実 GPU の素材を使う |
| 共通座標、独立した左右腕と顔・髪飾り、全組検品 | R5.2、R5.3、R6.3〜R6.5 | 1.1 で早期実機検証、9.1、10、12、14 |
| 共通顔マスクと出所別の対応点を保持 | R5.5 | 5、9、12。自動検出は将来 F4 |
| キャラ LoRA 1 本を照合し、強度の違いを比較 | R2.3、R4.4 | 1 で本数検証、3 で学習手順、6 で適用の実 GPU 受入、14 で演技・背景を確認。複数掛けは将来 F3 |

## 構成と使用ライブラリ

```text
Tachiemaker/
  .kiro/specs/tachie-mvp/   requirements.md, design.md, tasks.md
  src/tachiemaker/
    schema.py              設定・台帳・差分 ID の形式
    dataset.py             取り込み、画像変換、トレーナー用データ生成
    prompts.py             固定設定と差分の展開、生成計画
    jobs.py                工程の実行、状態保存、再開
    backends/
      kohaku.py            外部の MOSS 推論環境への引き渡し
      anime_seg.py         ローカル ONNX によるアルファ推定
    finishing.py           部位の切り出し・位置合わせ、組み合わせ合成と検品
    export.py              PSD と透過 PNG の組み立て、対応表の生成
    cli.py                 コマンド引数、結果表示、終了コード
    ui.py                  ローカル WebUI、プレビュー、編集
  examples/original/       公開可能な小さな原画、設定、デモ用の生成済み候補
  tests/                   対応関係、再開、画像の不変条件を確認
  pyproject.toml           Python 3.11、依存グループ、CLI の入口
  LICENSE                  自作コード・文書の MIT-0
  THIRD_PARTY.md           依存・モデル・見本素材の出所と条件
```

上は実装時の構成案。入口は Typer（CLI）と Gradio Blocks（WebUI、localhost 限定）。Pydantic v2 と PyYAML の safe_load で設定と入出力を検証し、Pillow と NumPy で画像を加工する。CPU 上の ONNX Runtime が背景分離を担当する。PSD は psd-tools でレイヤーグループと透過ピクセルレイヤーを作成し、保存後に読み戻す。採用版は小さな PSD の検証で固定する。テストには pytest を使う。モデル推論に必要な PyTorch / KohakuMossTrainer は別の Python 環境に置き、アプリの標準インストールに CUDA を要求しない。[psd-tools のレイヤー作成 API](https://psd-tools.readthedocs.io/en/latest/reference/psd_tools.api.layers.html)

CLI は `prepare / plan / generate / import / matte / review / export` を提供する。プロジェクトのパスを全コマンド共通の引数とする。CLI の review は部位 ID・素材・マスク・配置・組ごとの採否を設定ファイルで受け取り、比較プレビューを保存する。学習は prepare の成果物を使って外部トレーナーで起動する。WebUI は「素材」「差分計画」「生成・取り込み」「比較・書き出し」の 4 画面。各画面は共通の Python 関数を直接呼び、CLI の表示文を解析しない。エラーは工程・対象 ID・理由を含む同じ記録から表示する。

## 制作プロジェクトとデータ契約

```text
my-character/                              # 利用者が指定する制作フォルダ
  project.yaml                             # 固定キャラ設定、差分、モデルの参照先
  sources/                                 # 原画、同名 .txt と .tags、素材台帳 rights.jsonl
  dataset/<dataset_id>/
    images/  train.jsonl  provenance.jsonl  # 検証用原画は train.jsonl から除外
    training.md                            # このデータと Base 用の実行手順
  runs/<run_id>/
    plan.jsonl  state.json  review.json
    raw/  matte/  parts/  finished/         # 生成原画、透過、部位素材、合成結果
    parts.json                             # 共通座標・部位・選択肢・既定値・素材の指紋
  exports/<set_id>/
    sora.psd                               # YMM4 に登録するレイヤー付き立ち絵
    png/                                   # シンプル立ち絵・他ソフト用の完成画像
      vest__down__wave__smile__pin.png      # 胴体、左腕、右腕、顔、飾りの順。全 48 通りのうちの 1 枚
    manifest.json                          # ハッシュ、ID、日本語表示名、由来
```

**データセット。** 同じベース名の .txt は自然文、.tags はカンマ区切りタグと定める。UTF-8（BOM も可）で読み、タグは Unicode NFC・前後空白・大小文字の比較で重複を除き、最初の表記と順序を残す。自由記述の句読点は維持する。キャプションは「識別語＋説明文」を優先し、説明文が空のときは整理したタグを使う。識別語は独立した語として重複を除く。入力の原文と編集後の値を台帳に残す。タグとキャプションの自動推定は後続機能とし、MVP の整形はローカルで完結する。

train.jsonl の 1 行は下記の形式。トレーナーの JSONL ソースで読み、最終 caption を使う設定を明示して、検査時に出力された文を照合する。provenance.jsonl は source_id、元画像・変換後の SHA-256、権利台帳 ID、原画グループ、train/holdout、原寸、向き補正後のクロップ座標、出力寸法、余白・背景色、整形前後の説明文を持つ。同一原画由来のトリミング・連番は同じグループに置く。[トレーナーのデータセット仕様](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/guides/datasets.md)

```json
{"image":"images/sora_001.png","caption":"sorachar, standing upright with arms relaxed, neutral expression","tags":["standing","arms relaxed","neutral expression"]}
```

**プロンプト。** project.yaml 内の固定設定、ポーズ、表情は別フィールドにする。下記は編集用設定の抜粋。固定設定・ポーズ・表情の順に連結した自然文をモデルへ渡す。UI の日本語表示名とモデル入力を別に保持する。矛盾した自由記述は展開プレビューで確認する。定義済みフィールド以外は拒否する。[MOSS-Image の対応プロンプト形式](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md)

```yaml
character_id: sora
trigger: sorachar
identity: "short navy bob, amber eyes, brass star pin on her left collar"
outfit: "ivory jacket with two dark buttons"
framing: "one full-body figure, front view, both feet visible, level camera, plain gray background"
style: "flat cel shading, clean dark outlines"
negative: "cropped feet, extra people, text, watermark"
canvas: {width: 832, height: 1216}
anchor: {x: 416, y: 1152}
default_parts: {body: vest, left_arm: down, right_arm: down, face: neutral, ornament: none}
poses:
  idle: {prompt: "standing upright, arms relaxed", seed: 4137, base_expression: neutral}
  wave: {prompt: "standing upright, waving with her right hand", seed: 8231, base_expression: neutral}
expressions:
  neutral:  {label: 通常, prompt: "relaxed eyebrows and closed mouth"}
  smile:    {label: 笑顔, prompt: "cheerful eyes and a small open smile"}
  surprise: {label: 驚き, prompt: "raised eyebrows, wide eyes and rounded mouth"}
```

例えば `idle__smile` は識別語、髪・服、画角、絵柄、直立の句に、最後の笑顔の句を足した 1 行になる。笑顔を驚きに変更しても他の句と seed は同じである。計画は 1 差分 1 行。再生成の候補には別の attempt ID を付け、試行用 seed を変更した場合はその明示値を記録する。製品上の寸法は一貫して width, height、座標は左上原点のピクセルとする。

計画上の希望値と実行記録の実測値は別に保存する。取り込み専用モードではモデルや LoRA が手元になくても計画を作れる。対応表の必須列は variant_id と image。生成元が裏付けた値だけを実行記録へ移し、たとえば計画に seed があっても出所が不明な画像の実測欄は null とする。

## MOSS 学習・推論との境界

- **学習。** 対象は OpenMOSS-Team/MOSS-Image-Base と、同じ Base の版で学習した LoRA 1 本。キャプションに識別語と可変のポーズ・表情を含める。原画をむやみに正方形化せず、学習用は指定クロップを縦横比の近い許可サイズに収める。初期バケットは 832×1216 と 1024×1024、学習時の二重クロップはトレーナーの検査出力で確かめる。テキストエンコーダーは固定し、LoRA の対象は DiT とする。引き渡し手順には `--source jsonl`、データ検査、必要なキャッシュ、学習、アダプター取得を含める。[OpenMOSS の学習指針](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) · [KohakuMossTrainer の学習手順](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/guides/first-lora.md)
- **推論。** 初期案は同トレーナーの `scripts/sample/sample.py` を別環境から起動する。1 候補ごとに専用の空の出力先を割り当て、版を固定したランナーに引数配列とプロンプトファイルで渡す。1 件ごとに成功と実出力を確認する分、モデル起動時間は増える。まとめて推論する最適化は実測後とする。上流の JSON には `prompt / negative / seed / size` を渡す。`size` の順序は **[高さ, 幅]** なので、832×1216 は `[1216, 832]` になる。学習用の再開ファイルと推論用にエクスポートしたアダプターを区別する。[推論 CLI の入出力](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/guides/inference.md) · [アダプターの形式](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/concepts/adapters.md)
- **初期条件。** Base の試作は Euler、50 steps、CFG 3.0、shift 5.0、縦長の約 1 MP を起点とする。steps・CFG・shift・ガイダンス設定・精度・Base の revision・LoRA の指紋と強度・ランナーの commit を記録し、環境差を含むビット単位の再現性は受入基準から外す。学習の rank、学習率、step 数は画風と素材数に依存するため、固定の合格値を設けず、同一テストプロンプトでチェックポイントを比較する。[Base 推論ガイド](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md)

### ポーズを増やす判断（R3.3）

「人物の右手を上げる」と指示して全身候補を生成し、指・袖・向きのよい右腕を採取する。肩から先を共通原画の肩に合わせると、すでに採用した胴体・顔・左腕・飾りと組み合わせられる。生成時の pose_id は出所の記録、編集時のポーズは選んだパーツの組である。既存の腕を選ぶだけなら GPU の再実行は不要。

| 制御方式 | 一次資料で確認できた経路（2026-11-27） | MVP の判断 |
| --- | --- | --- |
| OpenPose / DWPose | thedeoxen の公開物は **SFT 向け**の骨格制御 LoRA。ComfyUI の専用テキストエンコードで骨格画像と文章を条件にする。Base＋今回の MossPipeline で使用できる専用の重みと実行経路の組み合わせは未確認。[作者のモデルカード・ワークフロー](https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora) | 骨格指定は見送り。将来 SFT 経路を評価する際は SFT と組み合わせるキャラ LoRA も明示して試す。 |
| 指示による画像編集 | chinoll/Moss-Image-Edit は作者が Base・SFT で参照絵を使う経路を公開。今回使う Kohaku の generate はテキスト条件から画像を生成する。参照画像を与える処理、キャラ LoRA との併用、顔外画素の保存はこの経路では未確認。[Edit モデルカード](https://huggingface.co/chinoll/Moss-Image-Edit) · [Kohaku の実装](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/src/kohakumoss/inference/pipeline.py) | 将来は A を参照して得た編集結果を候補 B として後工程に渡す。現時点でも外部で作った B を取り込み可能。 |
| マスク付き部分再生成 | MOSS AnyPaint は Base 用の任意マスク編集を公開。作者指定の専用ランタイムまたは ComfyUI ノードが必要。選定キャラ LoRA との併用・対象絵での品質は未確認。[AnyPaint モデルカード](https://huggingface.co/yijunwang2/moss-anypaint) | 将来拡張。どの編集方式でも最終納品は元の A にマスク内だけ戻す。マスク外の最終 RGBA 差分画素数が 0 であることを検査する。 |

### LoRA の本数と強度（R2.3、R4.4）

MVP の通常生成はキャラ LoRA 1 本。原画には目標の画風と全身の構図を含めつつ、腕・表情・背景を変え、各原画の可変要素を caption に書く。単色背景ばかりだと背景色までキャラに結び付く可能性がある。別背景・別ポーズ・別表情の検証プロンプトを固定し、識別性と指示への追従を人が別々に評価する。学習責務は外部トレーナー、構図・背景・絵柄の指定は project.yaml にも残す。

実生成用 LoRA は学習時の記録（または利用者が用意する出所記録）で Base の revision と照合し、実ファイルの SHA-256 を記録する。推論用エクスポートのキー・形状を対象 DiT と照合し、想定した対象へ適用できたかを確認する。Base と SFT の版違い、別系統向けのファイル、未対応形式、対象層ゼロ、一部のみの不明な対応は対象を示して保留する。拡張子だけで互換と判定しない。既存画像の取り込みには R4.3 を適用する。

複数掛け自体は Kohaku の API にある。将来は `MossPipeline.from_pretrained(..., adapters=[(char_path, w_char), (pose_path, w_pose), (style_path, w_style)])` の形で、同じ Base で使える通常の LoRA を順序付きで渡せる。ここで pose_path は立ち絵の構図を学習した通常の LoRA を指す。骨格入力・画像編集には表の専用経路が別途必要。重みは合計を 1 に正規化する比率ではなく、各アダプターの個別の倍率。順序、指紋、倍率、量子化・精度、要求した merge / bypass と実効モードを記録する。量子化・ストリーミング時は merge 指定でも bypass に切り替わる場合がある。[推論 API](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/guides/inference.md) · [適用形式・倍率・スタックの仕様](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/concepts/adapters.md)

強度調整は seed・文・生成設定を固定し、「全部 0 → キャラだけ → 補助各 1 本だけ → キャラ＋補助 1 本 → 必要なら 3 本」で比較する。補助を 0 から小刻みに上げ、キャラの目・髪・衣装・線や色、ポーズ追従、背景の混入を同じ見本で採点する。干渉時は直前に足した強度を下げて再比較する。この素材で適切な倍率と併用効果は未確認。MVP はこのうちキャラ 1 本と強度 0 の対照を実 GPU で検証する。

## 作業例 ── 同じ笑顔のまま、右手と髪飾りを替える

1. 学習データを準備してキャラ LoRA を登録する。正面の原画を選び、キャンバス、頭・首・左右の肩、飾りの取り付け位置、接地点、光源と線幅を決める。手元に部位分け済み原画があれば、同一キャンバスの RGBA PNG として取り込める。
2. 胴体は両腕を外した状態で完成させ、衣装 2 種でも首・肩の接合と袖のデザインを共有する。腕に隠れていた服や、飾りの下の髪が欠ける場合は、外部のペイントソフトで描き足し、差し替えて確認する。腕の影を胴体に焼き込むと交換時に残るため、デモでは部品単位で完結する陰影を使う。[素材分けの制作例](https://docs.live2d.com/cubism-editor-manual/divide-the-material/)
3. MOSS で右手を上げた全身絵と表情候補を生成する。右腕は肩から先、笑顔は共通の顔の内側を採る。部位を採取するたびに全身を作り直す必要はなく、手描きの部品も同じ形式で登録できる。
4. 右腕を「下ろす／上げる」、髪飾りを「なし／あり」と順に切り替える。肩に穴が開いたら胴体・腕の接合、髪飾りの跡が残ったら素の髪を直す。修正が済んだ部品を再取り込みし、それを使う組を再確認する。

## 透過、位置合わせ、顔の合成

1. 素材の色空間を sRGB に統一し、既存アルファの有無・範囲を調べる。全面不透明なら CPU で `skytnt/anime-seg` の `isnetis.onnx` を実行する。実モデルから入力形状を読み、アスペクト比維持で余白を加え、推定後に余白を除き元の座標に戻す。1 バッチ内では同じセッションを共有する。モデルを初回に手動取得できるよう、取得先、revision、SHA-256 を示す。[採用候補の ONNX と指紋](https://huggingface.co/skytnt/anime-seg/blob/976cbb9ba61600e0993d1ee2a8a247ae05d183ee/isnetis.onnx) · [前後処理の参照](https://github.com/SkyTNT/anime-segmentation/blob/main/inference.py)
2. 同じ素材セット内の部品は共通キャンバスの RGBA とする。小さく切り出した部品は変換を保存して原寸キャンバスに戻す。腕は肩の付け根、顔は首・頭部、飾りは髪上の基準点を使う。生成画像の外接矩形で部品を個別に拡大しない。
3. マスクで採取する場合は、入力と同寸の 0〜255 のマスクを受け取り、部位のアルファを「元のアルファ × マスク / 255」で作る。背景分離の前景マスクはキャラ全体を覆うので、腕・顔・飾り用のマスクは編集者が用意する。既に描き足し済みの RGBA はアルファを維持して取り込む。
4. 表情素材は共通の通常顔を複製し、対応点 2 組で位置を合わせた B の眉・目・口をその内側のマスクで合成する。顔周辺の肌で縁をなじませ、前髪を上の固定レイヤーでかぶせる。各表情を顔一枚として登録し、全胴体・全腕で同じ顔レイヤーを参照する。固定髪や胴体に通常の目・口を重複して残さない。
5. パーツと固定レイヤーを通常のアルファ合成で重ねる。全部品は塗り足し、首・肩の接合、色・線幅・影を白黒背景で確認する。切り替えた部品の旧・新アルファの和集合の外に差分が出たら自動検査で失敗とする。同じ選択と入力から PSD と PNG を作る。


**自動検出の候補。** OpenCV の lbpcascade_animeface はアニメ顔の矩形を返す。hysts/anime-face-detector は正面に近いアニメ顔の検出と HRNetV2 による 28 点のランドマーク推定に対応する。前者は顔を探す補助、後者は範囲と対応点の初期候補に使える。いずれも前髪や眼鏡を保護する画素マスクは別に作る必要がある。横顔、閉じ目、手で隠れた顔、全身絵で顔が小さいケースでの本キャラの精度は未確認。将来は検出失敗・低信頼時に手動指定へ戻し、正面・横顔・閉じ目・遮蔽ごとの手修正率と手作業時間を比較する。MVP の手動経路は検出器の導入を必要としない。[顔矩形の検出例](https://github.com/nagadomi/lbpcascade_animeface) · [28 点の検出器](https://github.com/hysts/anime-face-detector)

## 実行状態と編集ソフトへの引き渡し

各工程の指紋を入力ハッシュ・設定・処理版から作り、候補の処理状態と組み合わせの採否を別に保存する。部品 1 件の修正では、その部品を含む組だけが再検品対象になる。共通キャンバス、接合座標、描画順、共通の髪など全組で使う素材の変更では全組の採用を解除する。既存の生画像は引き続き利用する。

単一プロジェクトへの書き込みは OS のファイルロックで直列化する（filelock）。途中結果は一時ファイル、状態は同一ボリュームでの置換で確定する。起動し直したらロック取得後に running の実体を照合して再開する。外部ランナーの試行フォルダは試行ごとに分ける。書き出しは一時フォルダを検品してから新しい set_id で確定する。同じ確定セットは再利用し、既存セットは YMM4 から参照中でも使い続けられる。

### 同じ素材セットで全組を成立させる（R5.6、R6.5）

parts.json は共通原画の ID・指紋、キャンバス、接合座標、固定レイヤー、描画順、部位別の選択肢と既定値を持つ。各素材は部位 ID・選択肢 ID・元候補 ID または取り込み元・マスク・配置・画像の指紋を持つ。髪飾りの none は表示する画像が 0 枚の選択肢とする。

例は標準／ベストの胴体 2、下ろす／手を添える左腕 2、下ろす／手を上げる右腕 2、通常／笑顔／驚きの顔 3、髪飾りなし／あり 2。共通の髪などを除き用意する選択画像は 10 枚で、完成状態は 48 通り。全組を CPU で列挙して一覧と原寸拡大を用意する。自動検査は寸法、配置、画像差分、レイヤー状態を担当し、担当者は肩・首の穴や二重線、前髪と装飾の前後、腕や飾りを外した跡、光の向きを判定する。失敗した組は修正対象とし、禁止リストで回避しない。

### YMM4 用の PSD と透過 PNG

```text
sora.psd                       # レイヤー一覧の上から下へ。固定視点のデモ例
  髪飾り／星ピン                # なし＝全 OFF
  前髪                         # 固定、単独で完成した髪
  顔／通常・笑顔・驚き          # いずれか 1 枚
  右腕／下ろす・上げる
  左腕／下ろす・手を添える
  胴体／標準・ベスト
  後ろ髪                       # 固定
```

部位ごとに PSD グループを作り、各選択肢は通常合成のピクセルレイヤーにする。デモは両腕を胴体の前、顔の後ろに置いて全姿勢が成立する原画にする。この固定順で成立しない遠近・遮蔽は原画を修正する。自動で別グループを切り替えるスクリプトや特殊なレイヤー名には依存しない。出力は 8 bit RGB・透過レイヤー付き。manifest.json で組 ID、各部品 ID、日本語名、表示するレイヤーと PNG を対応付ける。

YMM4 ではキャラクター編集で立ち絵の種類「PSDファイル」を選んで登録し、立ち絵・表情アイテムのレイヤー設定で使う選択肢を有効にする。笑顔と髪飾りを保持したまま右腕グループの旧腕を OFF、新腕を ON にして確認する。髪飾りなしは飾りグループ内をすべて OFF にする。[YMM4 の PSD 設定](https://manjubox.net/ymm4/faq/立ち絵機能/psd/)

併せて `png/` に同じ状態を合成したフルキャンバス PNG を書く。「シンプル立ち絵」を選ぶ場合はこのフォルダを指定する。読み戻した PSD の全状態を白黒背景に重ね、PNG と比較する。完全透明画素の不可視な RGB はこの比較に影響しない。YMM4 では初期表示・選択・プロジェクト再オープンを実機で別途確認する。[YMM4 の PNG 素材設定](https://manjubox.net/ymm4/faq/立ち絵機能/シンプル立ち絵の設定方法/)

## エッジケースと運用時の判断

| 症状 | 検出・対処 |
| --- | --- |
| 学習したキャラが毎回笑う、同じ背景が付く | 表情・背景・ポーズの偏りを採用台帳で確認する。背景や演技は caption に明記し、被りの少ない素材を足す。元絵単位の holdout と固定した試し絵でチェックポイントを選ぶ。 |
| 反転でピンや髪分けが逆になる | 非対称の特徴は人物の左右で記述する。学習用の左右反転は既定で無効にし、反転済み原画も同じグループで扱う。 |
| 手先が切れる、足だけ黒くなる | クロップと余白を先に確認する。パレット透過を RGBA に展開し、学習用 RGB は指定色にアルファ合成してから保存する。単なる RGB 変換で透明画素の下地を露出させない。 |
| LoRA が効かない、強すぎて表情が崩れる | 学習した Base の版・重み形式・適用層数を照合。固定 seed で強度 0 と有効値を比較し、髪・服と表情の両方を見る。強度はキャラ設定に保存する。 |
| 顔だけが動くはずなのに目が二重になる | 顔領域と重ね表示で位置を調整し、角度が違いすぎる候補は再生成する。範囲外の不変性は画素比較、範囲内の自然さは人が確かめる。 |
| 眼鏡、リボン、薄い後れ毛が消える | 半透明を保存し、白黒背景で確認する。必要な候補だけマスク補正済みの RGBA を取り込む。RGB に焼き付いた市松模様は不透明な背景として処理する。 |
| GPU メモリ不足、キャッシュと説明文が食い違う | 失敗 ID と実効精度を表示する。低メモリ設定は別条件として明示し、変更後の解像度・クロップ・説明文に応じたキャッシュを使う。CPU でも計画と既存画像の編集を進められる。[トレーナーのキャッシュ条件](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/guides/datasets.md) |
| Windows で名前が衝突する、別画像を上書きする | 表示名は日本語可。ID は小文字 ASCII の英数字と単一ハイフンに限定し、予約デバイス名・パス区切り・空 ID を検証して拒否する。組の区切りを二重アンダースコアに固定する。 |

## 公開・提出時の境界

自作コードと文書に MIT-0、公開デモは権利台帳で配布可能なオリジナルキャラを選ぶ。Base はモデルカード上 Apache-2.0。採用候補の背景分離モデルは作者が重みの Apache-2.0 を明示している。モデル・LoRA・編集ソフト・音声・既存キャラ素材それぞれに固有の利用条件があるため、第三者の取得先・版・条件を THIRD_PARTY.md に記録し、重みは利用者が別途用意する。公開対象は許可した見本だけに絞り、制作フォルダや個人の絶対パスを含む実行記録は公開物から除く。[MIT-0 原文](https://opensource.org/license/mit-0) · [Base モデルカード](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) · [背景分離モデル作者の確認](https://huggingface.co/skytnt/anime-seg/discussions/4)

Frankenstein 部門のデモは「手元の一枚絵と説明文 → キャラ LoRA による差分 → 共通原画で腕・顔・飾りを組み替え → YMM4 のタイムラインで切り替え」の流れを実機で見せる。学習に時間がかかる部分は事前に作成したことを明示し、使用した版と実行記録を示す。提出準備には公開 GitHub とルートの .kiro、動作を試せる URL、英語または英訳付きの提出物・試用手順、公開 YouTube デモ（3 分未満を目標）、Kiro の活用実績を含める。公式締切は日本時間 2026-12-05 07:00（太平洋時間 12-04 14:00）。[Kiroween 2026 公式規約](https://kiroween.devpost.com/rules)
