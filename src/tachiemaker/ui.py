"""Gradio Web UI with 4 tabs (task 11, R7.1). Opens on localhost only.

This module only wires widgets to ``workspace.Workspace``; the behaviour is
tested through that class. Nothing else in the package imports this module, so
the rest works without Gradio.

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
from .workspace import BACKGROUNDS, Workspace, mask_from_editor, on_background

_EXPECTED = (BackendError, OverlapError, PartsError, ExportError, ValueError, KeyError, OSError)
_NO_LORA = "（なし）"
_CHECK_HEADERS = ["項目", "結果", "内容"]
MAX_SLOTS = 12  # dropdowns prepared on the 組み合わせ tab


def _msg(exc: BaseException) -> str:
    """One readable Japanese line; pydantic's English wrapper is dropped."""
    if isinstance(exc, ValidationError):
        text = "; ".join(str(e.get("msg", "")).removeprefix("Value error, ") for e in exc.errors())
    elif isinstance(exc, KeyError) and exc.args:
        text = str(exc.args[0])
    else:
        text = str(exc)
    return f"できません: {text}"


def build_app(ws: Workspace) -> gr.Blocks:
    size = (ws.project.canvas.width, ws.project.canvas.height)

    def slot_choices() -> list[tuple[str, str]]:
        return [(f"{s.label}（{s.id}）", s.id) for s in ws.project.slots]

    def variant_choices(slot_id: str | None) -> list[tuple[str, str]]:
        if not slot_id:
            return []
        return [(v.label, v.id) for v in ws.project.slot(slot_id).variants]

    def lora_choices() -> list[str]:
        try:
            return [_NO_LORA, *ws.list_loras()]
        except _EXPECTED:
            return [_NO_LORA]

    def base_or_none(bg: str):
        return ws.base_preview(bg) if ws.has_base() else None

    def check_rows(items) -> list[list[str]]:
        return [[i.name, "OK" if i.ok else "NG", i.detail] for i in items]

    with gr.Blocks(title="Tachiemaker") as app:
        gr.Markdown("# Tachiemaker\n基準絵 → パーツ作成 → 組み合わせ → 書き出し の順に進めます。")
        status = gr.Textbox(label="状態", interactive=False)

        # ------------------------------------------------------------ 基準絵
        with gr.Tab("基準絵"):
            gr.Markdown(f"キャンバス: {size[0]} x {size[1]}。同じ寸法の PNG / JPEG を選んでください。")
            base_file = gr.File(label="基準絵（PNG / JPEG）", file_types=[".png", ".jpg", ".jpeg"], type="filepath")
            with gr.Row():
                bg1 = gr.Radio(list(BACKGROUNDS), value="白", label="背景")
                btn_cut = gr.Button("透過版を作る")
            base_img = gr.Image(label="基準絵", interactive=False, type="pil", height=480, format="png")
            with gr.Row():
                backend_kind = gr.Radio(["mock", "comfyui"], value=ws.project.backend.kind, label="バックエンド")
                backend_url = gr.Textbox(value=ws.project.backend.url, label="ComfyUI の URL")
                btn_backend = gr.Button("バックエンドを設定")
            with gr.Row():
                first_loras = lora_choices()
                saved_lora = ws.project.style.lora or _NO_LORA
                if saved_lora not in first_loras:  # server offline or LoRA removed: still show it
                    first_loras.append(saved_lora)
                lora_dd = gr.Dropdown(choices=first_loras, value=saved_lora, label="画風 LoRA")
                lora_strength = gr.Slider(0, 2, value=ws.project.style.strength, step=0.05, label="強度")
                btn_style = gr.Button("LoRA を設定")

            def do_import(path, bg):
                if not path:
                    return gr.update(), ""
                try:
                    info = ws.import_base(path)
                    return ws.base_preview(bg), f"基準絵を取り込みました（{info['width']}x{info['height']}）"
                except _EXPECTED as e:
                    return base_or_none(bg), _msg(e)

            def do_bg(bg):
                return base_or_none(bg)

            def do_cut(bg):
                try:
                    return ws.base_preview(bg), ws.cut_background()
                except _EXPECTED as e:
                    return base_or_none(bg), _msg(e)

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
                    return f"LoRA を設定しました: {lora or 'なし'}（強度 {strength}）"
                except _EXPECTED as e:
                    return _msg(e)

            base_file.upload(do_import, [base_file, bg1], [base_img, status])
            bg1.change(do_bg, bg1, base_img)
            btn_cut.click(do_cut, bg1, [base_img, status])
            btn_backend.click(do_backend, [backend_kind, backend_url], [backend_kind, lora_dd, status])
            btn_style.click(do_style, [lora_dd, lora_strength], status)

        # ------------------------------------------------------------ パーツ作成
        with gr.Tab("パーツ作成"):
            with gr.Row():
                slot_dd = gr.Dropdown(choices=slot_choices(), value=ws.project.slots[0].id, label="スロット")
                with gr.Accordion("スロットを追加", open=False):
                    new_slot_id = gr.Textbox(label="スロット ID（小文字英数字とハイフン）")
                    new_slot_label = gr.Textbox(label="表示名")
                    btn_slot = gr.Button("追加")
            gr.Markdown("赤い筆で、描き直す範囲を塗ります。腕を上げるときは、元の腕と新しい腕の位置を両方塗ります。")
            btn_load = gr.Button("基準絵をエディタに読み込む")
            editor = gr.ImageEditor(
                label="マスク", type="pil", image_mode="RGBA", canvas_size=size,
                brush=gr.Brush(colors=[("#ff0000", 0.6)], color_mode="fixed", default_size=24),
                layers=False, height=640,
            )
            prompt = gr.Textbox(label="指示文（例: 右腕を上げる）")
            with gr.Row():
                seed = gr.Number(value=0, precision=0, label="seed")
                count = gr.Number(value=3, precision=0, minimum=1, maximum=16, label="枚数")
                btn_run = gr.Button("描き直す", variant="primary")
            gallery = gr.Gallery(label="候補（クリックで選ぶ・白背景）", columns=3, type="pil", height=420,
                                 format="png")
            job_state = gr.State(None)
            pick_state = gr.State(0)
            picked = gr.Markdown("選んだ候補: 1 枚目")
            with gr.Row():
                variant_id = gr.Textbox(label="バリエーション ID（例: up）")
                variant_label = gr.Textbox(label="表示名（例: 上げる）")
                btn_adopt = gr.Button("選んだ候補を採用", variant="primary")
            overlap_img = gr.Image(label="スロット範囲の重なり（赤）", interactive=False, type="pil", height=480,
                                   format="png")
            overlap_txt = gr.Textbox(label="重なりの内容", interactive=False)

            def do_add_slot(sid, label):
                try:
                    if len(ws.project.slots) >= MAX_SLOTS:
                        raise ValueError(f"スロットは {MAX_SLOTS} 個までです")
                    ws.add_slot((sid or "").strip(), (label or "").strip())
                    return gr.update(choices=slot_choices(), value=sid.strip()), "スロットを追加しました"
                except _EXPECTED as e:
                    return gr.update(), _msg(e)

            def do_load_base():
                if not ws.has_base():
                    return gr.update(), "先に基準絵を取り込んでください"
                return {"background": ws.base_preview("白"), "layers": [], "composite": None}, "基準絵を読み込みました"

            def do_run(slot_id, ed, text, sd, n):
                try:
                    if not slot_id:
                        raise ValueError("スロットを選んでください")
                    if not (text or "").strip():
                        raise ValueError("指示文を書いてください")
                    mask = mask_from_editor(ed, size=size)
                    res = ws.redraw(slot_id, mask, text.strip(), seed=int(sd or 0), n=int(n or 1))
                    shown = [on_background(p, "白") for p in res.previews]
                    return (shown, res.job_id, 0, "選んだ候補: 1 枚目",
                            f"候補を {len(res.previews)} 枚作りました")
                except _EXPECTED as e:
                    return gr.update(), gr.update(), gr.update(), gr.update(), _msg(e)

            def do_pick(evt: gr.SelectData):
                return evt.index, f"選んだ候補: {evt.index + 1} 枚目"

            def do_adopt(slot_id, vid, label, job, idx):
                try:
                    if not job:
                        raise ValueError("先に描き直してください")
                    vid, label = (vid or "").strip(), (label or "").strip()
                    if not vid or not label:
                        raise ValueError("バリエーション ID と表示名を入れてください")
                    ws.adopt(slot_id, vid, label, job, int(idx))
                    img, texts = ws.overlap_view()
                    note = "重なりがあります。マスクを直してください" if texts else ""
                    return (img, "\n".join(texts) or "重なりなし",
                            f"{label} を採用しました。{note}")
                except _EXPECTED as e:
                    return gr.update(), gr.update(), _msg(e)

            slot_added = btn_slot.click(do_add_slot, [new_slot_id, new_slot_label], [slot_dd, status])
            btn_load.click(do_load_base, None, [editor, status])
            btn_run.click(do_run, [slot_dd, editor, prompt, seed, count],
                          [gallery, job_state, pick_state, picked, status])
            gallery.select(do_pick, None, [pick_state, picked])
            adopted = btn_adopt.click(do_adopt, [slot_dd, variant_id, variant_label, job_state, pick_state],
                                      [overlap_img, overlap_txt, status])

        # ------------------------------------------------------------ 組み合わせ
        with gr.Tab("組み合わせ") as combo_tab:
            bg3 = gr.Radio(list(BACKGROUNDS), value="白", label="背景")
            # A fixed pool of dropdowns; slot i uses dropdown i, the rest stay hidden.
            combo_dds: list[Any] = []
            with gr.Row():
                for i in range(MAX_SLOTS):
                    s = ws.project.slots[i] if i < len(ws.project.slots) else None
                    combo_dds.append(gr.Dropdown(
                        choices=variant_choices(s.id) if s else [], value="default" if s else None,
                        label=s.label if s else f"スロット {i + 1}", visible=s is not None,
                        interactive=True, min_width=120))
            combo_img = gr.Image(label="プレビュー", interactive=False, type="pil", height=560, format="png")
            btn_check = gr.Button("全組チェック", variant="primary")
            check_table = gr.Dataframe(headers=_CHECK_HEADERS, interactive=False, wrap=True)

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
            btn_check.click(do_check, None, [check_table, status])

        # ------------------------------------------------------------ 書き出し
        with gr.Tab("書き出し"):
            gr.Markdown("全組チェックに合格すると、PSD と manifest.json を書き出します。重なりがあると止まります。")
            with gr.Row():
                btn_export = gr.Button("PSD と manifest を書き出す", variant="primary")
                btn_open = gr.Button("出力フォルダを開く")
            out_folder = gr.Textbox(label="出力フォルダ", interactive=False)
            out_files = gr.File(label="書き出したファイル", file_count="multiple", interactive=False)
            out_checks = gr.Dataframe(headers=_CHECK_HEADERS, interactive=False, wrap=True)

            def do_export():
                try:
                    r = ws.export()
                    rows = [[c["name"], "OK" if c["ok"] else "NG", c["detail"]] for c in r.record["checks"]]
                    files = [str(r.set_dir / "character.psd"), str(r.set_dir / "manifest.json")]
                    diff = max(r.record["max_rgb_diff"].values())
                    msg = (f"書き出しました: {r.record['combo_count']} 組、読み戻しの最大差 {diff}/255"
                           + ("（同じ内容の既存セットを再利用）" if r.reused else ""))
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

            btn_export.click(do_export, None, [out_folder, out_files, out_checks, status])
            btn_open.click(do_open, out_folder, status)

        # R7.2: reopening the page shows what the folder already holds
        app.load(lambda bg: base_or_none(bg), bg1, base_img)
    return app


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="python -m tachiemaker.ui")
    p.add_argument("folder")
    p.add_argument("--create", nargs=3, metavar=("NAME", "WIDTH", "HEIGHT"))
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--matte-model", default="models/anime-seg/isnetis.onnx",
                   help="背景分離モデル（無ければ透過版は作らない）")
    args = p.parse_args(argv)
    folder = Path(args.folder)
    if args.create:
        if (folder / PROJECT_FILE).is_file():
            print(f"{folder} には既に {PROJECT_FILE} があります。--create を外して開いてください", file=sys.stderr)
            return 1
        name, w, h = args.create
        ws = Workspace.create(folder, name, int(w), int(h))
    elif (folder / PROJECT_FILE).is_file():
        ws = Workspace.open(folder)
    else:
        print(f"{folder} に {PROJECT_FILE} がありません。--create NAME WIDTH HEIGHT で作ってください", file=sys.stderr)
        return 1
    model = Path(args.matte_model)
    if model.is_file():
        try:
            from .matte import OnnxAlphaEstimator

            ws.estimator = OnnxAlphaEstimator(model)
        except Exception as exc:  # keep the opaque base; the button says why
            print(f"背景分離モデルを使えません: {exc}", file=sys.stderr)
    build_app(ws).launch(server_name="127.0.0.1", server_port=args.port, allowed_paths=[str(folder.resolve())])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
