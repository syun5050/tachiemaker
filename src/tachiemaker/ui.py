"""Gradio Web UI with 4 tabs (task 11, R7.1). Opens on localhost only.

This module only wires widgets to ``workspace.Workspace``; the behaviour is
tested through that class. Nothing else in the package imports this module, so
the rest works without Gradio.

Layout: every tab is "left = controls, right = a big picture". Gradio 6 takes
the theme and CSS in ``launch()``, so ``main`` passes ``THEME`` and ``CSS``.

Run:  python -m tachiemaker.ui <project-folder> [--create NAME WIDTH HEIGHT]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import gradio as gr  # module level: Gradio resolves the SelectData hint by name
from pydantic import ValidationError

from .backends.base import BackendError
from .compose import OverlapError
from .parts import PartsError
from .project import PROJECT_FILE
from .sets import ExportError
from . import mingarms, mingparts, parts
from .mingparts import default_prompt as default_ming_prompt
from .workspace import BACKGROUNDS, NeedsConfirm, Workspace, mask_from_editor, on_background

_EXPECTED = (BackendError, OverlapError, PartsError, ExportError, ValueError, KeyError, OSError)
_NO_LORA = "（なし）"
_CHECK_HEADERS = ["項目", "結果", "内容"]
MAX_SLOTS = 16  # dropdowns prepared on the 組み合わせ tab

THEME = gr.themes.Soft(
    primary_hue="pink",
    secondary_hue="violet",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("M PLUS Rounded 1c"), "Meiryo", "sans-serif"],
).set(
    body_background_fill="#faf7fb",
    block_border_width="0px",
    block_shadow="0 1px 3px rgba(60,30,80,.08)",
    button_primary_background_fill="linear-gradient(90deg,#ec4899,#8b5cf6)",
    button_primary_background_fill_hover="linear-gradient(90deg,#db2777,#7c3aed)",
    button_primary_text_color="white",
    button_primary_border_color="transparent",
    button_primary_background_fill_dark="linear-gradient(90deg,#ec4899,#8b5cf6)",
    button_primary_background_fill_hover_dark="linear-gradient(90deg,#db2777,#7c3aed)",
    button_primary_text_color_dark="white",
    button_primary_border_color_dark="transparent",
    block_border_width_dark="0px",
    block_label_background_fill="transparent",
    block_label_text_color="*neutral_500",
    block_title_text_color="*neutral_600",
    block_title_background_fill="transparent",
)

CSS = """
html {overflow-y: scroll; scrollbar-gutter: stable;}
.gradio-container {max-width: 1320px !important; width: 100% !important; margin: 0 auto !important;}
#tm-hero {padding: 18px 24px; border-radius: 16px; color: white;
  background: linear-gradient(120deg,#ec4899 0%,#8b5cf6 100%);}
#tm-hero h1 {margin: 0; font-size: 28px; color: white;}
#tm-hero p {margin: 4px 0 0; color: white; opacity: .95;}
.tm-steps {display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap;}
.tm-steps span {background: rgba(255,255,255,.22); padding: 2px 12px; border-radius: 999px; font-size: 13px;}
#tm-status {padding: 0 !important; box-shadow: none !important; background: transparent !important;}
#tm-status textarea {background: #f3eefa !important; font-size: 14px; padding: 6px 12px !important;
  min-height: 0 !important;}
#tm-status textarea::placeholder {color: #a99fbb;}
.tm-hint {color: #6b6280; font-size: 13px;}
.tm-row {flex-wrap: nowrap !important;}
.tm-left {min-width: 360px !important;}
.tm-right {min-width: 480px !important;}
#tm-export {min-height: 60px; font-size: 18px;}
#tm-open {min-height: 60px; white-space: nowrap;}
footer {display: none !important;}
"""

# The pale-pink look is a light theme. A browser in dark mode would switch
# Gradio to dark colours, so open the page in light mode (Gradio's ?__theme=light).
HEAD = """
<script>
(() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get("__theme") !== "light") {
    u.searchParams.set("__theme", "light");
    window.location.replace(u.toString());
  }
})();
</script>
"""

HERO = """
<div id="tm-hero">
  <h1>🎨 Tachiemaker</h1>
  <p>1枚の絵をパーツに分けて、違和感のない表情・ポーズ差分を作り、PSD に書き出します。</p>
  <div class="tm-steps"><span>① 基準絵</span><span>② パーツ作成</span><span>③ 組み合わせ</span><span>④ 書き出し</span></div>
</div>
"""


def _msg(exc: BaseException) -> str:
    """One readable Japanese line; pydantic's English wrapper is dropped."""
    if isinstance(exc, ValidationError):
        text = "; ".join(str(e.get("msg", "")).removeprefix("Value error, ") for e in exc.errors())
    elif isinstance(exc, KeyError) and exc.args:
        text = str(exc.args[0])
    else:
        text = str(exc)
    return f"できません: {text}"


def _two_columns():
    """A row that never wraps, so the left/right split stays put on every tab."""
    return gr.Row(equal_height=False, elem_classes="tm-row")


def build_app(ws: Workspace) -> gr.Blocks:
    size = (ws.project.canvas.width, ws.project.canvas.height)

    def slot_choices() -> list[tuple[str, str]]:
        return [(f"{'● ' if ws.is_used(s.id) else ''}{s.label}（{s.id}）", s.id) for s in ws.project.slots]

    advice = set(ws.rebuild_advice())  # variants made with a narrower range than now: 作り直し推奨 (kept, not removed)

    def variant_choices(slot_id: str | None) -> list[tuple[str, str]]:
        if not slot_id:
            return []
        return [(v.label + ("（作り直し推奨）" if f"{slot_id}/{v.id}" in advice else ""), v.id)
                for v in ws.project.slot(slot_id).variants]

    def lora_choices() -> list[str]:
        try:
            return [_NO_LORA, *ws.list_loras()]
        except _EXPECTED:
            return [_NO_LORA]

    def base_or_none(bg: str):
        return ws.base_preview(bg) if ws.has_base() else None

    def check_rows(items) -> list[list[str]]:
        return [[i.name, "OK" if i.ok else "NG", i.detail] for i in items]

    def canvas_note() -> str:
        w, h = ws.canvas_size()
        now = ""
        sha = ws.current_base_sha()
        if sha:
            made = ws.base_results()
            now = f"　今の基準絵: `{sha[:8]}`" + (f"（{'・'.join(made)} あり）" if made else "")
        return (f"**キャンバス {w} × {h}**{now}　PNG / JPEG を選んでください。"
                "パーツを作る前なら、違う大きさの絵に合わせてキャンバスを変えます。"
                "パーツ分けや差分がある絵を差し替えるときは、先に確認を出します。")

    with gr.Blocks(title="Tachiemaker") as app:
        gr.HTML(HERO)
        status = gr.Textbox(show_label=False, interactive=False, elem_id="tm-status", lines=1, max_lines=2,
                            placeholder="ここに操作の結果が出ます", container=False,
                            value=("範囲が変わったので、作り直しをおすすめする差分: " + "、".join(sorted(advice))
                                   + "（消してはいません）") if advice else "")

        # ------------------------------------------------------------ 基準絵
        with gr.Tab("基準絵"):
            with _two_columns():
                with gr.Column(scale=2, elem_classes="tm-left"):
                    canvas_md = gr.Markdown(canvas_note(), elem_classes="tm-hint")
                    base_file = gr.File(label="基準絵（PNG / JPEG）", file_types=[".png", ".jpg", ".jpeg"],
                                        type="filepath", height=160)
                    btn_replace = gr.Button("⚠ 差し替える（前の結果は replaced にしまう）", variant="stop",
                                            visible=False)
                    pending = gr.State(None)
                    bg1 = gr.Radio(list(BACKGROUNDS), value="白", label="プレビューの背景")
                    btn_cut = gr.Button("✂ 背景を透過する", variant="primary", size="lg")
                    btn_split = gr.Button("🧩 パーツに分ける", size="lg")
                    split_note = gr.Markdown(mingparts.preset_of(ws.project.ming.preset).note, elem_classes="tm-hint")
                    with gr.Accordion("⚙ パーツ分けの設定（Ming-Image 0.2 Design-Layer・ComfyUI）", open=False):
                        gr.Markdown("透過済みの基準絵をレイヤーに分けます（背景は使いません）。"
                                    "ComfyUI に Ming のモデルが無いときは、今までどおりの動きのままです。",
                                    elem_classes="tm-hint")
                        ming_preset = gr.Radio(
                            choices=[("BF16 版 + Tachie LoRA（10 レイヤー）", "bf16-10"), ("int8 版（11 レイヤー）", "int8-11")],
                            value=ws.project.ming.preset, label="Ming の種類",
                            info="BF16 版は VRAM 約 23 GB・1 回 約 8 分半。モデルが無いときは止まります（int8 には切り替えません）")
                        ming_prompt = gr.Textbox(value=default_ming_prompt(None, ws.project.ming.preset),
                                                 label="Ming への指示文（レイヤーの説明）", lines=6)
                        ming_seed = gr.Number(value=42, precision=0, minimum=0, label="シード（乱数）")
                        ming_face = gr.Checkbox(value=ws.face_pass_on(),
                                                label="顔パス（顔を切り出して大きくし、もう一度分ける。目・眉・口が取れやすい。"
                                                      "時間は 1〜5 分ふえます。既定は int8 版でオン、BF16 版でオフ）")
                        ming_lora = gr.Dropdown(choices=lora_choices(), value=ws.project.ming.lora or _NO_LORA,
                                                label="Ming 用 LoRA（パーツ分けだけに使う。なし = BF16 版は Tachie LoRA 1.0）",
                                                allow_custom_value=True)
                        ming_lora_strength = gr.Slider(0, 2, value=ws.project.ming.lora_strength, step=0.05,
                                                       label="Ming 用 LoRA の強さ（0 = LoRA なし）")
                        ming_swap = gr.Dropdown(
                            choices=[("自動（目が眉より上なら入れ替える）", "auto"), ("入れ替える", "on"),
                                     ("入れ替えない", "off")],
                            value=ws.project.ming.swap_eyes_brows, label="目と眉の入れ替え",
                            info="Ming が目と眉のレイヤーを逆に出したとき用。保存したファイルは変えません")
                    with gr.Accordion("⚙ 詳細設定（描き直しエンジン・画風 LoRA）", open=False):
                        backend_kind = gr.Radio(["mock", "comfyui"], value=ws.project.backend.kind,
                                                label="描き直しエンジン（mock = GPUなしの試し用）")
                        backend_url = gr.Textbox(value=ws.project.backend.url, label="ComfyUI の URL",
                                                 placeholder="例: http://127.0.0.1:8188")
                        btn_backend = gr.Button("エンジンを設定", size="sm")
                        first_loras = lora_choices()
                        saved_lora = ws.project.style.lora or _NO_LORA
                        if saved_lora not in first_loras:  # server offline or LoRA removed: still show it
                            first_loras.append(saved_lora)
                        lora_dd = gr.Dropdown(choices=first_loras, value=saved_lora, label="画風 LoRA")
                        lora_strength = gr.Slider(0, 2, value=ws.project.style.strength, step=0.05, label="強さ")
                        btn_style = gr.Button("LoRA を設定", size="sm")
                with gr.Column(scale=3, elem_classes="tm-right"):
                    base_img = gr.Image(label="基準絵", interactive=False, type="pil", height=620, format="png")
            with gr.Accordion("🖌 パーツの手直し（パーツ分けの間違いを直す）", open=False):
                gr.Markdown("左はどの画素がどのパーツになったかの色分けです。間違いを見つけたら、右で塗って"
                            "パーツを選び「この色の所を ○○ にする」を押します。直した内容は保存され、"
                            "パーツ分けをやり直しても（同じ基準絵なら）使い続けます。",
                            elem_classes="tm-hint")
                gr.HTML(mingparts.overlay_legend(ws.project.ming.preset))
                with gr.Row(equal_height=False):
                    fix_view = gr.Image(label="色分け表示", interactive=False, type="pil", height=520,
                                        format="png")
                    fix_editor = gr.ImageEditor(
                        label="直す所を塗る", type="pil", image_mode="RGBA", canvas_size=size,
                        brush=gr.Brush(colors=[("#000000", 0.7)], color_mode="fixed", default_size=12),
                        layers=False, height=520)
                with gr.Row():
                    fix_list = mingparts.fix_parts(ws.project.ming.preset)
                    fix_part = gr.Dropdown(choices=[(mingparts.fix_label(p), p) for p in fix_list],
                                           value=fix_list[0], label="パーツ")
                    btn_fix = gr.Button(f"この色の所を「{mingparts.fix_label(fix_list[0])}」にする",
                                        variant="primary")
                    btn_fix_clear = gr.Button("手直しを全部消す", variant="stop")

            def import_message(info) -> str:
                if info.get("same"):
                    return "同じ絵なので、そのまま使います（何も変えていません）"
                msg = f"基準絵を取り込みました（{info['width']}x{info['height']}）"
                if info.get("moved"):
                    msg += (f"。前の {'・'.join(info['moved'])} は replaced フォルダにしまいました"
                            f"（{Path(info['archive']).name}）。差分は空に戻りました")
                if info.get("canvas_changed"):
                    old = info["old_canvas"]
                    msg += f"。キャンバスを {old[0]}x{old[1]} から {info['width']}x{info['height']} に変えました"
                if info["width"] % 16 or info["height"] % 16:
                    msg += "。注意: 幅と高さが16の倍数でないので、ComfyUI では描き直せません"
                return msg + "。次は「✂ 背景を透過する」を押してください"

            def imported(info, bg):
                msg = import_message(info)
                gr.Info(msg)
                return (ws.base_preview(bg), canvas_note(), msg, None, gr.update(visible=False))

            def do_import(path, bg):
                if not path:
                    return gr.update(), gr.update(), "", None, gr.update(visible=False)
                try:
                    return imported(ws.import_base(path), bg)
                except NeedsConfirm as e:  # results from the old picture exist: ask first
                    gr.Warning(str(e))
                    return (base_or_none(bg), gr.update(), str(e), path,
                            gr.update(visible=True))
                except _EXPECTED as e:
                    gr.Warning(_msg(e))
                    return base_or_none(bg), gr.update(), _msg(e), None, gr.update(visible=False)

            def do_replace(path, bg):
                if not path:
                    return gr.update(), gr.update(), "先に基準絵を選んでください", None, gr.update(visible=False)
                try:
                    return imported(ws.import_base(path, replace=True), bg)
                except _EXPECTED as e:
                    gr.Warning(_msg(e))
                    return base_or_none(bg), gr.update(), _msg(e), None, gr.update(visible=False)

            def do_bg(bg):
                return base_or_none(bg)

            def do_cut(bg):
                try:
                    if not ws.has_base():
                        raise ValueError("先に基準絵を取り込んでください")
                    msg = ws.cut_background()
                    gr.Info(msg)
                    return ws.base_preview("市松"), msg, gr.update(value="市松")
                except _EXPECTED as e:
                    gr.Warning(_msg(e))
                    return base_or_none(bg), _msg(e), gr.update()

            def do_backend(kind, url):
                try:
                    msg = ws.switch_backend(kind, (url or "").strip() or None)
                    return gr.update(), gr.update(choices=lora_choices(), value=_NO_LORA), msg
                except _EXPECTED as e:  # unreachable server: keep the old backend
                    return (gr.update(value=ws.project.backend.kind), gr.update(),
                            _msg(e) + "（バックエンドは変えていません）")

            def do_style(lora, strength):
                lora = None if lora in (None, "", _NO_LORA) else lora
                try:
                    ws.set_style(lora, strength)
                    return f"LoRA を設定しました: {lora or 'なし'}（強さ {strength}）"
                except _EXPECTED as e:
                    return _msg(e)

            base_changed = base_file.upload(do_import, [base_file, bg1],
                                            [base_img, canvas_md, status, pending, btn_replace])
            base_replaced = btn_replace.click(do_replace, [pending, bg1],
                                              [base_img, canvas_md, status, pending, btn_replace])
            bg1.change(do_bg, bg1, base_img)
            btn_cut.click(do_cut, bg1, [base_img, status, bg1])
            btn_backend.click(do_backend, [backend_kind, backend_url], [backend_kind, lora_dd, status]).then(
                lambda: gr.update(choices=lora_choices()), None, ming_lora)
            btn_style.click(do_style, [lora_dd, lora_strength], status)

            def fix_images():
                """(色分け表示, editor value) or Nones without a split."""
                if not ws.has_base() or ws.ming() is None:
                    return None, None
                view = ws.part_overlay()
                return view, gr.update(value={"background": view, "layers": [], "composite": None},
                                       canvas_size=ws.canvas_size())

            def do_fix_refresh():
                view, ed = fix_images()
                return view, (ed if ed is not None else gr.update())

            def do_fix(part_id, ed):
                try:
                    mask = mask_from_editor(ed, size=ws.canvas_size())
                    msg = ws.fix_parts(part_id, mask)
                    view, ed2 = fix_images()
                    return view, ed2, msg
                except _EXPECTED as e:
                    return gr.update(), gr.update(), _msg(e)

            def do_fix_clear():
                try:
                    msg = ws.clear_fixes()
                    view, ed2 = fix_images()
                    return view, ed2, msg
                except _EXPECTED as e:
                    return gr.update(), gr.update(), _msg(e)

            def fix_button_label(part_id):
                return gr.update(value=f"この色の所を「{mingparts.fix_label(part_id)}」にする")

            base_changed.then(do_fix_refresh, None, [fix_view, fix_editor])
            base_replaced.then(do_fix_refresh, None, [fix_view, fix_editor])
            fixed = btn_fix.click(do_fix, [fix_part, fix_editor], [fix_view, fix_editor, status])
            fix_cleared = btn_fix_clear.click(do_fix_clear, None, [fix_view, fix_editor, status])
            fix_part.change(fix_button_label, fix_part, btn_fix)

        # ------------------------------------------------------------ パーツ作成
        with gr.Tab("パーツ作成"):
            with _two_columns():
                with gr.Column(scale=3, elem_classes="tm-right"):
                    gr.Markdown("**① 部位を選ぶ → ② 範囲を確かめる → ③ 指示文を書いて描き直す**　"
                                "「パーツに分ける」をした後は、部位を選ぶと Ming のパーツから作った範囲が赤で出ます"
                                "（塗らなくて描き直せます）。足りない所は「塗り足す」で塗ります。"
                                "分けていないときや小物は、「塗り足す」で描き直す範囲を塗ります"
                                "（腕を上げるときは、元の腕と新しい腕の位置を両方）。", elem_classes="tm-hint")
                    range_img = gr.Image(label="範囲（赤）", interactive=False, type="pil", height=560,
                                         format="png")
                    with gr.Accordion("✏ 塗り足す（自分で範囲を塗る）", open=False) as paint_box:
                        btn_load = gr.Button("🖼 基準絵をエディタに読み込む")
                        editor = gr.ImageEditor(
                            label="描き直す範囲（赤で塗る）", type="pil", image_mode="RGBA", canvas_size=size,
                            brush=gr.Brush(colors=[("#ff0000", 0.6)], color_mode="fixed", default_size=24),
                            layers=False, height=620,
                        )
                with gr.Column(scale=2, elem_classes="tm-left"):
                    slot_dd = gr.Dropdown(choices=slot_choices(), value=ws.project.slots[0].id,
                                          label="部位（スロット）　● = 差分あり")
                    first_grow = ws.slot_grow(ws.project.slots[0].id) if ws.has_base() else None
                    grow_slider = gr.Slider(0, 64, step=1, value=first_grow or 0, visible=first_grow is not None,
                                            label="範囲の広さ（画素、1024 幅の絵での値）")
                    pose_cb = gr.Checkbox(
                        value=False, label="ポーズを変える（範囲を広げる）",
                        info="腕を上げる・腰に当てるなど、腕が今ない所に描くときにオン。絵の上端〜スカートの下端、"
                             "絵の端〜体の中心線の箱の中を描き直します（顔の肌・目・眉・口と前髪の内側は除く）。"
                             "PSD では元の腕の所だけ抜き、新しい腕は服の上に重ねます。候補は 3 枚作って選べます",
                        visible=(bool(ws.has_base() and ws.is_arm(ws.project.slots[0].id))))
                    arm_pose = gr.Dropdown(
                        choices=[(label, pid) for pid, (label, _) in parts.ARM_POSES.items()], value=None,
                        label="腕のポーズ（指示文の下書きを入れる）",
                        info="選ぶと英語の指示文が入ります。書き換えてもかまいません",
                        visible=(bool(ws.has_base() and ws.is_arm(ws.project.slots[0].id))))
                    prompt = gr.Textbox(label="指示文", placeholder="例: 右腕を上げる / 笑顔にする", lines=2)
                    with gr.Row():
                        count = gr.Number(value=3, precision=0, minimum=1, maximum=16, label="候補の枚数")
                        seed = gr.Number(value=0, precision=0, minimum=0, label="シード（乱数）")
                    btn_run = gr.Button("✨ 描き直す", variant="primary", size="lg")
                    arm_ming_md = gr.Markdown("", visible=False)
                    btn_arm_ming = gr.Button("🧩 この腕のポーズを Ming で分ける（GPU）", visible=False)
                    with gr.Accordion("＋ 部位（スロット）を追加", open=False):
                        new_slot_id = gr.Textbox(label="部位の ID（小文字英数字とハイフン）", placeholder="例: hat")
                        new_slot_label = gr.Textbox(label="部位の表示名", placeholder="例: 帽子")
                        btn_slot = gr.Button("追加", size="sm")
            gallery = gr.Gallery(label="候補（クリックで選ぶ）", columns=4, type="pil", height=360,
                                 format="png", object_fit="contain")
            job_state = gr.State(None)
            pick_state = gr.State(0)
            with gr.Row(equal_height=True):
                picked = gr.Markdown("選んだ候補: 1 枚目")
                variant_id = gr.Textbox(label="差分の ID", placeholder="例: up")
                variant_label = gr.Textbox(label="差分の表示名", placeholder="例: 上げる")
                btn_adopt = gr.Button("✔ 選んだ候補を採用")
            with gr.Accordion("部位どうしの重なりチェック", open=False):
                with gr.Row():
                    overlap_img = gr.Image(label="重なり（赤）", interactive=False, type="pil", height=360,
                                           format="png")
                    overlap_txt = gr.Textbox(label="重なりの内容", interactive=False, lines=6)

            def do_add_slot(sid, label):
                try:
                    if len(ws.project.slots) >= MAX_SLOTS:
                        raise ValueError(f"部位は {MAX_SLOTS} 個までです")
                    ws.add_slot((sid or "").strip(), (label or "").strip())
                    return gr.update(choices=slot_choices(), value=sid.strip()), "部位を追加しました"
                except _EXPECTED as e:
                    return gr.update(), _msg(e)

            def do_load_base():
                if not ws.has_base():
                    return gr.update(), "先に基準絵を取り込んでください"
                return (gr.update(value={"background": ws.base_preview("白"), "layers": [], "composite": None},
                                  canvas_size=ws.canvas_size()), "基準絵を読み込みました")

            def do_run(slot_id, ed, text, sd, n):
                try:
                    if not slot_id:
                        raise ValueError("部位を選んでください")
                    if not (text or "").strip():
                        raise ValueError("指示文を書いてください")
                    try:
                        mask = mask_from_editor(ed, size=ws.canvas_size())
                    except ValueError:
                        if not ws.ming_handles(slot_id):
                            raise
                        mask = None  # 目・眉・口・腕: the Ming shape is the mask
                    res = ws.redraw(slot_id, mask, text.strip(), seed=int(sd or 0), n=int(n or 1))
                    shown = [(on_background(p, "白"), f"{i + 1} 枚目" + (f": {c}" if c else ""))
                             for i, (p, c) in enumerate(zip(res.previews, res.notes))]
                    note = f"（{ws.last_mask_note}）" if ws.last_mask_note else ""
                    bad = [str(i + 1) for i, c in enumerate(res.notes) if c]
                    warn = (f" {res.note}" if res.note
                            else f" {'・'.join(bad)} 枚目は{parts.NO_ARM_NOTE}" if bad else "")
                    return (shown, res.job_id, 0, "選んだ候補: 1 枚目",
                            f"候補を {len(res.previews)} 枚作りました{note}{warn}")
                except _EXPECTED as e:
                    return gr.update(), gr.update(), gr.update(), gr.update(), _msg(e)

            def do_slot_select(slot_id):
                """Choosing a slot shows its range at once (no load button needed)."""
                if not slot_id or not ws.has_base():
                    return None, gr.update(visible=False), gr.update(), ""
                try:
                    img, note = ws.range_view(slot_id)
                    grow = ws.slot_grow(slot_id)
                    return (img, gr.update(value=grow or 0, visible=grow is not None),
                            gr.update(open=grow is None), note)
                except _EXPECTED as e:
                    return None, gr.update(visible=False), gr.update(), _msg(e)

            def do_grow(slot_id, px):
                try:
                    ws.set_slot_grow(slot_id, int(px or 0))
                    img, note = ws.range_view(slot_id)
                    return img, f"範囲の広さを {int(px or 0)} にしました。{note}"
                except _EXPECTED as e:
                    return gr.update(), _msg(e)

            def do_pose_select(slot_id):
                if not slot_id or not ws.has_base():
                    return gr.update(visible=False)
                return gr.update(visible=ws.is_arm(slot_id), value=ws.slot_pose(slot_id))

            def do_arm_pose_select(slot_id):
                if not slot_id or not ws.has_base():
                    return gr.update(visible=False, value=None)
                return gr.update(visible=ws.is_arm(slot_id), value=None)

            def do_arm_pose(slot_id, pose):
                if not pose or slot_id not in mingparts.ARM_SLOTS:
                    return gr.update()
                return gr.update(value=parts.arm_prompt(slot_id, pose))

            def do_pose(slot_id, on):
                try:
                    ws.set_slot_pose(slot_id, bool(on))
                    img, note = ws.range_view(slot_id)
                    return img, f"「ポーズを変える」を{'オン' if on else 'オフ'}にしました。{note}"
                except _EXPECTED as e:
                    return gr.update(), _msg(e)

            def do_arm_ming_select(slot_id):
                """腕: 「この腕はまだ Ming で分けていません（約 8 分半）」 and the button, while a pose needs it."""
                note = ws.arm_ming_note(slot_id) if slot_id and ws.has_base() else ""
                return gr.update(value=note, visible=bool(note)), gr.update(visible=bool(note))

            def do_arm_ming_warn():
                gr.Info(f"{mingarms.GPU_NOTE}。終わるまで待ってください")

            def do_arm_ming(slot_id):
                try:
                    msg = ws.split_arm_poses(slot_id)
                    gr.Info(msg)
                    return msg
                except _EXPECTED as e:
                    msg = _msg(e) + "（何も変えていません。差から推定するやり方のままです）"
                    gr.Warning(msg)
                    return msg

            def do_slot_marks(slot_id):
                ids = [s.id for s in ws.project.slots]
                return gr.update(choices=slot_choices(), value=slot_id if slot_id in ids else ids[0])

            def do_pick(evt: gr.SelectData):
                return evt.index, f"選んだ候補: {evt.index + 1} 枚目"

            def do_adopt(slot_id, vid, label, job, idx):
                try:
                    if not job:
                        raise ValueError("先に描き直してください")
                    vid, label = (vid or "").strip(), (label or "").strip()
                    if not vid or not label:
                        raise ValueError("差分の ID と差分の表示名を入れてください")
                    ws.adopt(slot_id, vid, label, job, int(idx))
                    img, texts = ws.overlap_view()
                    note = "重なりがあります。マスクを直してください" if texts else ""
                    return (img, "\n".join(texts) or "重なりなし",
                            f"{label} を採用しました。{note}")
                except _EXPECTED as e:
                    return gr.update(), gr.update(), _msg(e)

            def do_split(text, sd, face, lora, strength, swap, preset):
                try:
                    lora = None if lora in (None, "", _NO_LORA) else lora
                    ws.set_ming_options(lora, float(strength or 0.0), bool(face), swap, preset)
                    sheet, msg = ws.split_parts(text, int(sd or 0))
                    gr.Info(msg)
                    return sheet, gr.update(choices=slot_choices()), msg
                except _EXPECTED as e:  # no Ming: nothing changed, the old way still works
                    msg = _msg(e) + "（何も変えていません。マスクを塗る今までの方法は使えます）"
                    gr.Warning(msg)
                    return gr.update(), gr.update(), msg

            slot_added = btn_slot.click(do_add_slot, [new_slot_id, new_slot_label], [slot_dd, status])
            split_done = btn_split.click(do_split, [ming_prompt, ming_seed, ming_face, ming_lora,
                                                    ming_lora_strength, ming_swap, ming_preset],
                                         [base_img, slot_dd, status])

            def do_preset(preset):
                """Another Ming setup: its instruction, its note by the button and its face pass default
                (saved on 「パーツに分ける」)."""
                p = mingparts.preset_of(preset)
                return (gr.update(value=default_ming_prompt(None, p.id)), gr.update(value=p.note),
                        gr.update(value=p.face_pass))

            ming_preset.change(do_preset, ming_preset, [ming_prompt, split_note, ming_face])
            split_done.then(do_fix_refresh, None, [fix_view, fix_editor])
            btn_load.click(do_load_base, None, [editor, status])
            btn_run.click(do_run, [slot_dd, editor, prompt, seed, count],
                          [gallery, job_state, pick_state, picked, status])
            gallery.select(do_pick, None, [pick_state, picked])
            adopted = btn_adopt.click(do_adopt, [slot_dd, variant_id, variant_label, job_state, pick_state],
                                      [overlap_img, overlap_txt, status])
            select_outputs = [range_img, grow_slider, paint_box, status]
            slot_dd.change(do_slot_select, slot_dd, select_outputs)
            grow_slider.release(do_grow, [slot_dd, grow_slider], [range_img, status])
            slot_dd.change(do_pose_select, slot_dd, pose_cb)
            slot_dd.change(do_arm_pose_select, slot_dd, arm_pose)
            arm_pose.input(do_arm_pose, [slot_dd, arm_pose], prompt)
            pose_cb.input(do_pose, [slot_dd, pose_cb], [range_img, status])
            adopted.then(do_slot_marks, slot_dd, slot_dd)
            slot_dd.change(do_arm_ming_select, slot_dd, [arm_ming_md, btn_arm_ming])
            adopted.then(do_arm_ming_select, slot_dd, [arm_ming_md, btn_arm_ming])
            btn_arm_ming.click(do_arm_ming_warn, None, None).then(do_arm_ming, slot_dd, status).then(
                do_arm_ming_select, slot_dd, [arm_ming_md, btn_arm_ming])
            slot_added.then(do_slot_select, slot_dd, select_outputs)
            split_done.then(do_slot_marks, slot_dd, slot_dd).then(do_slot_select, slot_dd, select_outputs)

        # ------------------------------------------------------------ 組み合わせ
        with gr.Tab("組み合わせ") as combo_tab:
            with _two_columns():
                with gr.Column(scale=2, elem_classes="tm-left"):
                    gr.Markdown("部位ごとに差分を選ぶと、右に重ねた結果が出ます。", elem_classes="tm-hint")
                    # A fixed pool of dropdowns; slot i uses dropdown i, the rest stay hidden.
                    combo_dds: list[Any] = []
                    for i in range(MAX_SLOTS):
                        s = ws.project.slots[i] if i < len(ws.project.slots) else None
                        combo_dds.append(gr.Dropdown(
                            choices=variant_choices(s.id) if s else [], value="default" if s else None,
                            label=s.label if s else f"部位 {i + 1}", visible=s is not None,
                            interactive=True))
                    bg3 = gr.Radio(list(BACKGROUNDS), value="白", label="プレビューの背景")
                    btn_check = gr.Button("🔍 全組チェック", variant="primary", size="lg")
                    check_table = gr.Dataframe(headers=_CHECK_HEADERS, interactive=False, wrap=True)
                with gr.Column(scale=3, elem_classes="tm-right"):
                    combo_img = gr.Image(label="プレビュー", interactive=False, type="pil", height=640,
                                         format="png")

            def selection_of(vals) -> dict[str, str]:
                return {s.id: (v or "default") for s, v in zip(ws.project.slots, vals)}

            def do_preview(bg, *vals):
                try:
                    if not ws.has_base():
                        return None, "先に基準絵を取り込んでください"
                    return ws.preview(selection_of(vals), bg), ""
                except _EXPECTED as e:
                    return None, _msg(e)

            def do_layout(*vals):
                """Refresh dropdowns after slots or variants changed; keep valid picks."""
                out = []
                for i in range(MAX_SLOTS):
                    if i < len(ws.project.slots):
                        s = ws.project.slots[i]
                        ids = [v.id for v in s.variants]
                        keep = vals[i] if vals[i] in ids else "default"
                        out.append(gr.update(choices=variant_choices(s.id), value=keep,
                                             label=s.label, visible=True))
                    else:
                        out.append(gr.update(visible=False, value=None))
                return out

            def do_check():
                try:
                    r = ws.run_check()
                    verdict = "合格" if r.ok else "不合格"
                    return check_rows(r.items), f"全組チェック: {r.combinations} 組、{verdict}"
                except _EXPECTED as e:
                    return [], _msg(e)

            preview_inputs = [bg3, *combo_dds]
            for dd in combo_dds:
                dd.input(do_preview, preview_inputs, [combo_img, status])
            bg3.change(do_preview, preview_inputs, [combo_img, status])
            # Opening the tab refreshes the choices first, then draws the preview.
            combo_tab.select(do_layout, combo_dds, combo_dds, api_name="refresh_combos").then(
                do_preview, preview_inputs, [combo_img, status])
            adopted.then(do_layout, combo_dds, combo_dds)
            slot_added.then(do_layout, combo_dds, combo_dds)
            split_done.then(do_layout, combo_dds, combo_dds)
            btn_check.click(do_check, None, [check_table, status])

        # ------------------------------------------------------------ 書き出し
        with gr.Tab("書き出し") as export_tab:
            with _two_columns():
                with gr.Column(scale=2, elem_classes="tm-left"):
                    gr.Markdown("全組チェックに合格すると、**PSD**（YMM4 でそのまま使える）と manifest.json を"
                                "書き出します。部位どうしが重なっていると止まります。", elem_classes="tm-hint")
                    part_layout = gr.Radio(
                        choices=[("シンプル", "simple"), ("細かく", "detailed")], value=ws.project.ming.part_layout,
                        label="パーツのまとめ方",
                        info="シンプル＝差し替えない服や脚を「体」1枚に、前髪と後ろ髪を「髪」1枚にまとめる"
                             "（髪飾りは別の 1 枚でいちばん上）。"
                             "顔の肌は「顔（肌）」1枚で、目・眉・口を消しても穴は開かない。"
                             "細かく＝パーツごとに分ける（とても小さいパーツはとなりにまとめる）")
                    with gr.Row():
                        btn_export = gr.Button("📦 PSD を書き出す", variant="primary", size="lg", scale=1,
                                               elem_id="tm-export")
                        btn_open = gr.Button("📂 出力フォルダを開く", size="md", scale=1, elem_id="tm-open")
                    out_folder = gr.Textbox(label="出力フォルダ", interactive=False)
                    out_files = gr.File(label="書き出したファイル", file_count="multiple", interactive=False,
                                        height=120)
                    out_checks = gr.Dataframe(headers=_CHECK_HEADERS, interactive=False, wrap=True)
                with gr.Column(scale=3, elem_classes="tm-right"):
                    export_img = gr.Image(label="PSD の初期表示（各部位の既定）", interactive=False, type="pil",
                                          height=640, format="png")

            def do_export(layout=None):
                try:
                    ws.set_part_layout(layout)
                    r = ws.export()
                    rows = [[c["name"], "OK" if c["ok"] else "NG", c["detail"]] for c in r.record["checks"]]
                    files = [str(r.set_dir / "character.psd"), str(r.set_dir / "manifest.json")]
                    diff = max(r.record["max_rgb_diff"].values())
                    msg = (f"書き出しました: {r.record['combo_count']} 組、読み戻しの最大差 {diff}/255"
                           + ("（同じ内容の既存セットを再利用）" if r.reused else ""))
                    # 依頼 13 K3: 描き直した絵が PSD に出ない画素の警告も、書き出しのメッセージに出す
                    msg += "".join(f"。{w}" for w in r.warnings)
                    return str(r.set_dir), files, rows, msg
                except _EXPECTED as e:
                    report = ws.run_check() if ws.has_base() else None
                    rows = check_rows(report.failed()) if report else []
                    return "", None, rows, _msg(e)

            def do_open(path):
                if not path:
                    return "先に書き出してください"
                if hasattr(os, "startfile"):
                    os.startfile(path)  # type: ignore[attr-defined]  # local Explorer window
                    return f"開きました: {path}"
                return f"出力フォルダ: {path}"

            def export_preview():
                """Display only: the picture YMM4 shows first (every part at its default)."""
                try:
                    return ws.preview(None, "市松") if ws.has_base() else None
                except _EXPECTED:
                    return None

            btn_export.click(do_export, part_layout, [out_folder, out_files, out_checks, status])
            btn_open.click(do_open, out_folder, status)
            export_tab.select(export_preview, None, export_img)

        # R7.2: reopening the page shows what the folder already holds
        app.load(lambda bg: base_or_none(bg), bg1, base_img)
        app.load(do_fix_refresh, None, [fix_view, fix_editor])
        # Slots added after start (目・眉・口 from パーツに分ける) must be selectable after a page reload.
        for ev in (base_changed, base_replaced):  # the old ranges belong to the old picture
            ev.then(do_slot_marks, slot_dd, slot_dd).then(do_slot_select, slot_dd, select_outputs)
        for ev in (fixed, fix_cleared):  # ranges follow the fixes (the fix message stays)
            ev.then(lambda sid: do_slot_select(sid)[0], slot_dd, range_img)
        app.load(lambda: gr.update(choices=slot_choices()), None, slot_dd).then(
            do_slot_select, slot_dd, select_outputs)
    return app


REPO_ROOT = Path(__file__).resolve().parents[2]  # src/tachiemaker/ui.py -> repository
DEFAULT_MATTE = "models/anime-seg/isnetis.onnx"
PORT_RANGE = range(7860, 7960)


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(wanted: int | None) -> int:
    """``wanted`` when given (error if busy); otherwise the first free port from 7860."""
    if wanted is not None:
        if not port_free(wanted):
            raise OSError(f"ポート {wanted} は使用中です（前に開いた画面が残っていませんか）。"
                          "--port を外すと空いているポートを自動で選びます")
        return wanted
    for port in PORT_RANGE:
        if port_free(port):
            return port
    raise OSError(f"ポート {PORT_RANGE.start}〜{PORT_RANGE.stop - 1} がすべて使用中です")


def matte_path(arg: str) -> Path:
    """The matte model: as given, else next to the repository (works from any folder)."""
    p = Path(arg)
    if p.is_file() or p.is_absolute():
        return p
    return REPO_ROOT / p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="python -m tachiemaker.ui")
    p.add_argument("folder")
    p.add_argument("--create", nargs="+", metavar="NAME [WIDTH HEIGHT]",
                   help="プロジェクトを作る（幅・高さは省略可。基準絵を取り込むと絵の大きさに合わせます）")
    p.add_argument("--port", type=int, default=None, help="省略すると 7860 から空いているポートを選ぶ")
    p.add_argument("--open", action="store_true", help="ブラウザを自動で開く")
    p.add_argument("--matte-model", default=DEFAULT_MATTE,
                   help="背景分離モデル（無ければ透過版は作らない）")
    args = p.parse_args(argv)
    folder = Path(args.folder)
    try:
        port = pick_port(args.port)  # before creating anything, so a failed start leaves no files
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.create:
        if len(args.create) not in (1, 3):
            print("--create は NAME か NAME WIDTH HEIGHT で指定してください", file=sys.stderr)
            return 1
        name = args.create[0]
        w, h = (int(args.create[1]), int(args.create[2])) if len(args.create) == 3 else (832, 1216)
        if (folder / PROJECT_FILE).is_file():
            print(f"{folder} には既にプロジェクトがあるので、それを開きます", file=sys.stderr)
            ws = Workspace.open(folder)
        else:
            ws = Workspace.create(folder, name, w, h)
            try:  # a new project uses ComfyUI when it is running and ready; else the mock
                print(ws.switch_backend("comfyui"))
            except Exception as exc:
                print(f"描き直しエンジンはモックにしました（ComfyUI を使えません: {exc}）", file=sys.stderr)
    elif (folder / PROJECT_FILE).is_file():
        ws = Workspace.open(folder)
    else:
        print(f"{folder} に {PROJECT_FILE} がありません。--create NAME で作ってください", file=sys.stderr)
        return 1
    model = matte_path(args.matte_model)
    ws.matte_hint = str(model)
    if model.is_file():
        try:
            from .matte import OnnxAlphaEstimator

            ws.estimator = OnnxAlphaEstimator(model)
        except Exception as exc:  # keep the opaque base; the button says why
            print(f"背景分離モデルを使えません: {exc}", file=sys.stderr)
    else:
        print(f"背景分離モデルがありません: {model}（「背景を透過する」は使えません）", file=sys.stderr)
    print(f"Tachiemaker: http://127.0.0.1:{port}  （プロジェクト: {folder.resolve()}）", flush=True)
    build_app(ws).launch(server_name="127.0.0.1", server_port=port, allowed_paths=[str(folder.resolve())],
                         theme=THEME, css=CSS, head=HEAD, inbrowser=args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
