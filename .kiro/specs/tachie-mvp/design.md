# Tachiemaker 設計

v1.0 · 2026-12-01 · [要件](requirements.md) · [タスク](tasks.md)

## 全体の流れ

```text
基準絵（取り込み or ComfyUI で生成）
  └─ 背景分離で透過版（既存 matte.py）
スロットごとに
  マスクを塗る → 指示文＋画風LoRA で描き直し（ComfyUI / モック）
  → マスク内だけ基準絵に貼り戻す → 候補から採用
組み合わせプレビュー ＋ 全組チェック（重なり・マスク外一致・PSD読み戻し）
  → PSD（土台＋スロット別グループ）＋ manifest.json（＋任意で全組PNG）
  → YMM4 に登録
```

## 「どう組み替えても違和感がない」の仕組み

3 つの決まりだけで保証する。

1. **描き直しは常に基準絵から。** 差分の上に差分を重ねない。各バリエーション V は `V = 基準絵 × (1 − m) + 候補 × m`。m はマスクを**内側にだけ**ぼかした値（`m = min(mask, blur(mask, r))`、既定 r=4px）。マスク外では m=0 なので V は基準絵と完全一致する。
2. **スロット範囲は互いに重ならない。** スロット範囲 R_s ＝そのスロットの全マスクの和。R_s ∩ R_t ＝ ∅ を全組チェックで確認し、重なれば書き出しを止める。
3. **PSD は「くり抜いた土台」＋「各スロット 1 枚」。** 土台は基準絵から全スロット範囲を透明にしたもの。各スロットのレイヤーは自分の範囲 R_s の中だけ画素を持つ。既定バリエーションは基準絵の R_s 部分そのもの。

この 3 つから、どの組み合わせでも各スロットの境目の外側は基準絵そのものになり、境目のずれ・二重線・取り残しが構造上起きない。残るのは「範囲の中の絵が自然か」だけで、それはユーザーが候補を選ぶ時に見る。

実用上の注意:
- 腕を上げると元の腕があった場所に胴体が見える。右腕のマスクは「元の腕＋新しい腕の位置」を両方囲む。
- 手に持つ小物（マイク等）は「右腕」のバリエーションにする。頭・胸元など腕と離れた小物だけを「小物」スロットにする。
- 腕を頭の上まで上げるなど、範囲が表情や他スロットとどうしても重なる場合は、そのバリエーションを諦めるか、2 スロットを 1 スロットに統合する（例: 「右腕＋表情」）。

### 透明度（アルファ）

基準絵は不透明（白背景）で描き直す。背景分離（anime-seg ONNX、既存 matte.py）を基準絵と各 V にかける。レイヤーのアルファは `α = α_基準 × (1 − m) + α_V × m` とし、範囲の境目で基準絵のアルファと一致させる。

## モジュール構成

```text
src/tachiemaker/
  project.py     新規  project.yaml、スロット、バリエーション、状態の読み書き（schema.py・jobs.py を流用）
  compose.py     新規  マスクのぼかし、貼り戻し、スロット範囲、重なり検査、組み合わせ合成
  backends/
    base.py      新規  EditBackend インターフェース
    mock.py      新規  GPU なしの決定的なダミー描き直し
    comfyui.py   新規  ComfyUI HTTP API クライアント（ワークフロー JSON に値を差し込む）
  matte.py       流用  背景分離
  importer.py    流用  画像取り込み（基準絵・外部編集画像）
  export.py      流用  PSD 書き込み（psd-tools==1.27.0 固定、YMM4 実機で確認済み）
  sets.py        流用→改修  固定 5 部位 → 任意スロットに一般化
  combos.py      流用→改修  全組チェックを新しい保証（重なり・マスク外一致）に合わせる
  ui.py          新規  Gradio Blocks、4 タブ
  cli.py         改修  check / export を残し、旧コマンドを外す
  legacy/        凍結  generate, moss_runner, plan, prompts, prepare, dataset*, trainer_check（削除しない・CLI から外す）
workflows/                 ComfyUI API 形式の JSON と差し込み表（メイン PC が作成）
examples/sample-project/   公開してよい見本（モックで動く）
```

## プロジェクトフォルダ

```text
my-chara/
  project.yaml
  base/       base.png（取り込んだ元）  base_rgba.png  base.json（寸法・SHA-256）
  slots/<slot_id>/<variant_id>/
              mask.png  candidate.png（採用した生の候補）  full.png（貼り戻し後の全身）
              layer.png（R_s 内だけの RGBA、全キャンバス寸）  meta.json
  jobs/<job_id>/  候補画像と実行記録（不採用分もここ）
  exports/<set_id>/  character.psd  manifest.json  png/（任意）
  state.json
```

```yaml
# project.yaml の例
name: sample
canvas: {width: 832, height: 1216}
backend: {kind: comfyui, url: "http://127.0.0.1:8188", edit_workflow: workflows/edit.json, t2i_workflow: workflows/t2i.json}
style: {lora: null, strength: 0.0, base_prompt: "1girl, full body, front view, white background"}   # LoRA を使う例: lora: "some_style.safetensors", strength: 0.8
feather_px: 4
slots:   # 上から下（PSD の並び順）
  - {id: accessory, label: 小物}
  - {id: face,      label: 表情}
  - {id: right_arm, label: 右腕}
  - {id: left_arm,  label: 左腕}
  - {id: legs,      label: 足}
```

ID は小文字英数字とハイフン（既存の Windows 名前衝突対策を流用）。表示名は日本語可。

## バックエンド

```python
class EditBackend(Protocol):
    def list_loras(self) -> list[str]: ...
    def txt2img(self, req: T2IRequest) -> list[Image]: ...          # 基準絵の候補（P1）
    def edit(self, req: EditRequest) -> list[Image]: ...            # base, mask, prompt, negative, lora, strength, seed, n, denoise
```

- **ComfyUI。** メイン PC で動いている ComfyUI の標準 HTTP API を使う。`POST /upload/image` で基準絵とマスクを送り、`POST /prompt` でワークフローを実行、`GET /history/{id}` で完了を待ち、`GET /view` で画像を受け取る。LoRA 一覧は `GET /object_info/LoraLoader`。ワークフローは ComfyUI の「API 形式で保存」した JSON をそのまま使い、別ファイルの差し込み表（`edit.map.json`: 例 `{"prompt": ["6", "text"], "lora_name": ["10", "lora_name"], ...}`）で値を入れる。**どのモデルで描き直すかはワークフロー JSON 側の問題にし、アプリはモデルを知らない。** これでメイン PC の実験結果を待たずに実装できる。
- **モック。** マスク内を基準絵の色相をずらした画像＋指示文の文字で埋める。決定的（同じ入力なら同じ出力）。テスト・UI 開発・審査員の GPU なし試用に使う。
- サブ PC から LAN 越しにメイン PC の ComfyUI（`--listen`）へつなげる場合は便利だが、必須にしない。本番の差分づくりとデモはアプリをメイン PC で動かす。

### 描き直しモデルの選定（メイン PC の実験で 12/2 12:00 JST までに決める）

| 候補 | 内容 | 気にする点 |
| --- | --- | --- |
| A. MOSS-Image 系 | 既存環境。マスク編集は MOSS AnyPaint 等 | 画風 LoRA と併用できるか、ComfyUI で動くか未確認 |
| B. SDXL 系アニメモデル＋インペイント | ComfyUI 標準のインペイント手順と通常の LoRA | モデルのライセンスが公開デモに使えるか |

判定基準: ①腕を上げる・表情を変える指示で、マスク内が自然に描き直せる ②LoRA なしで基準絵の画風になじむ（LoRA を足せる構成であること） ③1 候補 60 秒以内 ④公開デモに使えるライセンス。両方だめなら「外部で描き直した画像の取り込み（R3.4）」で進める。

### 画風 LoRA

アプリは LoRA を選んで（または「なし」で）ワークフローに渡すだけ。ワークフローには LoRA ローダーを入れておき、「なし」のときは強度 0 で通す。LoRA の学習は MVP 外。デモは LoRA なし、または配布条件が明確な公開 LoRA で行い、使ったものを THIRD_PARTY.md と manifest に記録する。

## PSD の構成

```text
character.psd（上から下）
  小物/   なし ・ 星ピン          ← グループ内で常に 1 枚表示
  表情/   通常 ・ 笑顔 ・ 驚き
  右腕/   下ろす ・ 上げる ・ マイク
  左腕/   下ろす ・ 腰に手
  足/     そろえる ・ 片足を引く
  土台                            ← 基準絵からスロット範囲をくり抜いたもの（常に表示）
```

既存の export.py の書き込み方式（YMM4 で切り替え・保存・再オープンの保持を確認済み）をそのまま使い、固定 5 部位をスロット一覧に置き換える。スロット範囲が重ならないので、グループの順番は見た目に影響しない。

## UI（Gradio、localhost）

| タブ | できること |
| --- | --- |
| 基準絵 | 画像の取り込み／（P1）プロンプト＋LoRA で生成して採用。透過版を白黒背景で確認。バックエンドと LoRA の選択。 |
| パーツ作成 | スロットを選び、基準絵の上にマスクを塗る（ImageEditor）。指示文・seed・枚数で描き直し、候補を並べて採用。重なりがあれば赤で表示。 |
| 組み合わせ | スロットごとのドロップダウンで即時プレビュー。全組チェックの実行と結果一覧。 |
| 書き出し | PSD・manifest・任意で全組 PNG。読み戻し比較の結果。出力フォルダを開く。 |

UI の処理は project.py / compose.py / backends の関数を直接呼ぶ。CLI と同じ状態ファイルを使う。

## テスト

- マスク外一致: 任意の候補で、貼り戻し後の V のマスク外が基準絵とバイト一致。
- 重なり検出: 重なるマスクで書き出しが止まり、重なり画素数が返る。
- 組み合わせ: 全組み合わせで、PSD 読み戻し合成と compose の合成の差が 1/255 以内（既存の比較を流用）。
- モック E2E: 見本プロジェクトで 取り込み → 3 スロット描き直し → チェック → 書き出し が通る。
- GPU を使う確認はメイン PC での実行記録で受け入れる（自動テストに入れない）。

旧版の 189 件のテストのうち、凍結したモジュール向けのものは legacy として実行対象から外す（削除しない）。

## 公開の境界

MIT-0（自作コード・文書）。第三者のモデル・LoRA・背景分離モデルは THIRD_PARTY.md に取得先と条件を書き、重みはリポジトリに入れない。見本プロジェクトは公開してよい絵だけで作る（ユーザー確認）。個人の絶対パスを含む実行記録は公開物から除く。
