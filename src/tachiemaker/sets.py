"""Task 10: publish a complete PSD/PNG/mapping set, read it back and verify.

A set is committed only after every part combination is accepted, every
accepted fingerprint matches the current part set, the PSD passes its
structural checks, and all PSD-rendered states match the transparent PNGs on
both white and black backgrounds within 1/255 per RGB channel.

The set is written in a temporary directory and renamed to sets/<set_id> at
the end. A failed or interrupted export never touches an existing set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.composite import composite as _psd_composite

from .combos import Manifest, Reviews, combo_fingerprint
from .export import (
    BACKGROUNDS, MAX_CHANNEL_DIFF, PartAssets, compose, inspect_psd,
    max_diff_on_backgrounds, write_psd,
)
from .jobs import (
    PIPELINE_VERSION, PartsSnapshot, ProjectBusyError, ProjectLock,
    atomic_write_json, fingerprint, sha256_file, sha256_json, utc_now,
)
from .review import PartsManifest, load_reviewed_assets
from .schema import NONE_OPTION, SLOT_ORDER, PartSet, load_partset, validate_id

SET_VERSION = "set-v1"
SETS_DIR = "sets"
SET_RECORD = "set.json"
PSD_NAME = "character.psd"
PNG_DIR = "png"


class ExportError(ValueError):
    pass


class ExportInterrupted(RuntimeError):
    pass


@dataclass
class ExportResult:
    set_id: str
    set_dir: Path
    record: dict[str, Any]
    reused: bool
    warnings: list[str] = field(default_factory=list)  # 依頼 13 K3: notes that do not stop the export


def _run_paths(project: Path, run_id: str) -> tuple[Path, Path, Path]:
    run_dir = project / "runs" / run_id
    review_dir = run_dir / "review"
    return run_dir, review_dir, review_dir / "combos.json"


def _load_inputs(project: Path, run_id: str, partset_path: Path, parts_path: Path | None):
    run_dir, review_dir, combos_path = _run_paths(project, run_id)
    if not combos_path.is_file():
        raise ExportError(f"combos.json がありません: {combos_path}")
    combos = Manifest.model_validate_json(combos_path.read_text(encoding="utf-8-sig"))
    review_path = review_dir / "review.json"
    if not review_path.is_file():
        raise ExportError(f"review.json がありません: {review_path}")
    reviews = Reviews.model_validate_json(review_path.read_text(encoding="utf-8-sig"))
    partset = load_partset(partset_path)
    selected_parts = Path(parts_path) if parts_path is not None else Path(combos.parts_manifest)
    if not selected_parts.is_file():
        raise ExportError(f"parts.json がありません: {selected_parts}")
    if combos.set_id != partset.set_id:
        raise ExportError(f"組み合わせの set_id が違います: {combos.set_id}")
    parts = PartsManifest.model_validate_json(selected_parts.read_text(encoding="utf-8-sig"))
    if parts.set_id != partset.set_id or tuple(parts.canvas) != (
        partset.canvas.width, partset.canvas.height
    ):
        raise ExportError("parts.json と部位セットの set_id/キャンバスが違います")
    return combos, reviews, partset, parts, selected_parts


def _current_snapshot(
    partset: PartSet, parts: PartsManifest, parts_path: Path
) -> PartsSnapshot:
    """Snapshot from the actual material files, not merely the manifest hashes."""
    run_dir = parts_path.parent.parent
    option_materials: dict[str, str] = {}
    for key, record in parts.options.items():
        path = run_dir / record.image
        if not path.is_file():
            raise ExportError(f"素材がありません: {path}")
        option_materials[key] = sha256_file(path)
    fixed_materials: dict[str, str] = {}
    for key, record in parts.fixed.items():
        path = run_dir / record.image
        if not path.is_file():
            raise ExportError(f"固定素材がありません: {path}")
        fixed_materials[key] = sha256_file(path)
    base = PartsSnapshot.model_validate(parts.snapshot) if parts.snapshot else None
    return PartsSnapshot.from_partset(
        partset, option_materials, fixed_materials,
        join=base.join if base else "",
    )


def _visible_layers(partset: PartSet, selection: Mapping[str, str]) -> list[str]:
    visible: list[str] = []
    for layer_id in partset.draw_order:
        if partset.is_slot(layer_id):
            chosen = selection[layer_id]
            if chosen != NONE_OPTION:
                visible.append(f"slot:{layer_id}:{chosen}")
        else:
            fixed = partset.fixed_layer(layer_id)
            if fixed.visible:
                visible.append(f"fixed:{fixed.id}")
    return visible


def _layer_table(partset: PartSet) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    layers: dict[str, Any] = {}
    for slot in partset.slots:
        options = []
        for opt in slot.image_options():
            layer_id = f"slot:{slot.id}:{opt.id}"
            options.append({
                "id": opt.id, "label": opt.label, "name": opt.label, "layer": layer_id,
                "visible_default": opt.id == slot.default,
            })
            layers[layer_id] = {
                "kind": "slot", "slot": slot.id, "option": opt.id,
                "name": opt.label, "group": slot.label,
            }
        slots.append({
            "id": slot.id, "label": slot.label, "group": slot.label,
            "default": slot.default, "options": options,
        })
    for fx in partset.fixed:
        layer_id = f"fixed:{fx.id}"
        fixed.append({
            "id": fx.id, "label": fx.label, "name": fx.label, "layer": layer_id,
            "visible_default": fx.visible,
        })
        layers[layer_id] = {"kind": "fixed", "name": fx.label}
    return slots, fixed, layers


def _render_from_table(psd: PSDImage, record: dict[str, Any], visible_layers: list[str]) -> Image.Image:
    visible = set(visible_layers)
    saved = [(layer, layer.visible) for layer in psd.descendants()]
    try:
        top = {layer.name: layer for layer in psd}
        for slot in record["slots"]:
            group = top[slot["group"]]
            group.visible = True
            for opt in slot["options"]:
                child = next(c for c in group if c.name == opt["name"])
                child.visible = opt["layer"] in visible
        for fx in record["fixed"]:
            layer = top[fx["name"]]
            layer.visible = fx["layer"] in visible
        color, _, alpha = _psd_composite(psd, force=True)
    finally:
        for layer, was_visible in saved:
            layer.visible = was_visible
    rgba = np.concatenate([np.where(alpha > 0, color, 0.0), alpha], axis=2)
    return Image.fromarray(np.rint(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA")


def _accepted_gate(
    partset: PartSet, combos: Manifest, reviews: Reviews,
    current_fps: dict[str, str],
) -> None:
    expected = {partset.combo_id(s): s for s in partset.combinations()}
    missing = sorted(set(expected) - set(combos.combos))
    extra = sorted(set(combos.combos) - set(expected))
    if missing or extra:
        raise ExportError(
            "組み合わせが部位セットと一致しません: "
            f"欠落 {missing[:8]}{'...' if len(missing) > 8 else ''} "
            f"余分 {extra[:8]}{'...' if len(extra) > 8 else ''}"
        )
    not_accepted = sorted(
        cid for cid in expected
        if reviews.decisions.get(cid) is None
        or reviews.decisions[cid].status != "accepted"
    )
    if not_accepted:
        listing = ", ".join(not_accepted[:24])
        raise ExportError(
            f"未採用の組が {len(not_accepted)} 件あるため完成セットを確定できません: {listing}"
        )
    mismatch = sorted(
        cid for cid in expected
        if reviews.decisions[cid].combo_fingerprint != current_fps[cid]
    )
    if mismatch:
        raise ExportError(
            "採用時の組指紋が現在の素材・描画順と違うため完成セットを確定できません: "
            f"{len(mismatch)} 件 {', '.join(mismatch[:24])}"
        )


def _write_png(image: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return sha256_file(path)


def _build_record(
    partset: PartSet, combos: Manifest, reviews: Reviews, set_id: str,
    set_fingerprint: str, png_hashes: dict[str, str], psd_hash: str,
    checks: list[Any], max_diff: dict[str, int], state_count: int,
) -> dict[str, Any]:
    slots, fixed, layers = _layer_table(partset)
    combos_table: list[dict[str, Any]] = []
    for selection in partset.combinations():
        cid = partset.combo_id(selection)
        visible = _visible_layers(partset, selection)
        combos_table.append({
            "combo_id": cid,
            "selection": dict(selection),
            "visible_layers": visible,
            "png": f"{PNG_DIR}/{cid}.png",
            "png_sha256": png_hashes[cid],
        })
    combos_table.sort(key=lambda entry: entry["combo_id"])
    default_selection = partset.default_selection()
    return {
        "schema": 1,
        "version": SET_VERSION,
        "set_id": set_id,
        "set_fingerprint": set_fingerprint,
        "partset_set_id": partset.set_id,
        "canvas": [partset.canvas.width, partset.canvas.height],
        "draw_order": list(partset.draw_order),
        "default_selection": default_selection,
        "default_visible_layers": _visible_layers(partset, default_selection),
        "slots": slots,
        "fixed": fixed,
        "layers": layers,
        "combos": combos_table,
        "combo_count": len(combos_table),
        "psd": PSD_NAME,
        "psd_sha256": psd_hash,
        "png_count": len(combos_table),
        "checks": [
            {"name": c.name, "ok": bool(c.ok), "detail": c.detail} for c in checks
        ],
        "max_rgb_diff": max_diff,
        "state_count": state_count,
        "created_at": utc_now(),
    }


def _validate_existing_set(
    set_dir: Path, set_id: str, partset: PartSet, assets: PartAssets
) -> dict[str, Any]:
    record_path = set_dir / SET_RECORD
    if not record_path.is_file():
        raise ExportError("set.json がありません")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExportError(f"set.json を読めません: {exc}") from exc
    if record.get("set_id") != set_id:
        raise ExportError("set.json の set_id が一致しません")
    expected = {partset.combo_id(s) for s in partset.combinations()}
    entries = record.get("combos")
    if not isinstance(entries, list):
        raise ExportError("set.json に対応表がありません")
    entry_ids = [entry.get("combo_id") for entry in entries]
    if len(entry_ids) != len(set(entry_ids)):
        duplicate = next(
            cid for cid in entry_ids
            if entry_ids.count(cid) > 1
        )
        raise ExportError(f"set.json に重複した組IDがあります: {duplicate}")
    by_id = {entry.get("combo_id"): entry for entry in entries}
    if set(by_id) != expected or len(entries) != len(expected):
        raise ExportError(
            f"対応表の組数が部位セットと違います: {len(by_id)} / {len(expected)}"
        )
    if record.get("png_count") != len(expected) or record.get("state_count") != len(expected):
        raise ExportError("set.json の PNG/状態数が部位セットと違います")
    psd_path = set_dir / str(record.get("psd"))
    if not psd_path.is_file():
        raise ExportError(f"PSD がありません: {psd_path.name}")
    if sha256_file(psd_path) != record.get("psd_sha256"):
        raise ExportError("PSD の内容が set.json と一致しません")
    png_dir = set_dir / PNG_DIR
    actual_pngs = {p.name for p in png_dir.glob("*.png")} if png_dir.is_dir() else set()
    expected_pngs = {f"{cid}.png" for cid in expected}
    if actual_pngs != expected_pngs:
        missing = sorted(expected_pngs - actual_pngs)
        extra = sorted(actual_pngs - expected_pngs)
        raise ExportError(f"PNG の欠落/余分があります: 欠落 {missing[:5]} 余分 {extra[:5]}")
    csv_path = set_dir / "layers.csv"
    if not csv_path.is_file():
        raise ExportError("対応表 layers.csv がありません")
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            row_list = list(csv.DictReader(stream))
    except (OSError, KeyError, ValueError) as exc:
        raise ExportError(f"対応表を読めません: {exc}") from exc
    seen: set[str] = set()
    for row in row_list:
        cid = row.get("combo_id") or ""
        if cid in seen:
            raise ExportError(f"layers.csv に重複した組IDがあります: {cid}")
        if not cid:
            raise ExportError("layers.csv に組IDのない行があります")
        seen.add(cid)
    if seen != expected or len(row_list) != len(expected):
        raise ExportError(
            f"layers.csv の組数が部位セットと違います: {len(seen)} / {len(expected)}"
        )
    rows = {row["combo_id"]: row for row in row_list}
    try:
        psd = PSDImage.open(psd_path)
    except Exception as exc:
        raise ExportError(f"PSD を開けません: {exc}") from exc
    worst = {name: 0 for name in BACKGROUNDS}
    for cid in sorted(expected):
        entry = by_id[cid]
        expected_png_ref = f"{PNG_DIR}/{cid}.png"
        if entry.get("png") != expected_png_ref:
            raise ExportError(
                f"set.json のPNG参照が違います: {cid} "
                f"{entry.get('png')!r} != {expected_png_ref!r}"
            )
        if rows[cid].get("png") != expected_png_ref:
            raise ExportError(
                f"layers.csv のPNG参照が違います: {cid} "
                f"{rows[cid].get('png')!r} != {expected_png_ref!r}"
            )
        png_path = set_dir / expected_png_ref
        if not png_path.is_file():
            raise ExportError(f"PNG がありません: {cid}")
        if sha256_file(png_path) != entry.get("png_sha256"):
            raise ExportError(f"PNG の内容が set.json と一致しません: {cid}")
        if rows[cid].get("visible_layers") != "|".join(entry.get("visible_layers", [])):
            raise ExportError(f"対応表の表示レイヤーが set.json と違います: {cid}")
        expected_img = Image.open(png_path).convert("RGBA")
        try:
            rendered = _render_from_table(psd, record, entry.get("visible_layers", []))
        except Exception as exc:
            raise ExportError(f"対応表から状態を再現できません: {cid}: {exc}") from exc
        diff = max_diff_on_backgrounds(rendered, expected_img)
        for name, value in diff.items():
            worst[name] = max(worst[name], value)
        if max(diff.values()) > MAX_CHANNEL_DIFF:
            raise ExportError(
                f"対応表の表示レイヤーと PNG が一致しません: {cid} {diff}"
            )
    if any(worst.values()):
        # 1/255 is allowed, but this is worth recording; zero is the sample target.
        pass
    return record


def export_set(
    project: str | Path,
    run_id: str,
    partset_path: str | Path,
    parts_path: str | Path | None = None,
    set_id: str | None = None,
    stop_after: str | None = None,
    command: str | None = None,
) -> ExportResult:
    project = Path(project).resolve()
    validate_id(run_id, "run ID")
    partset_path = Path(partset_path)
    sets_dir = project / SETS_DIR
    with ProjectLock(project):
        combos, reviews, partset, parts, parts_path = _load_inputs(
            project, run_id, partset_path, Path(parts_path) if parts_path else None
        )
        try:
            assets, _ = load_reviewed_assets(parts_path, partset)
            current_snapshot = _current_snapshot(partset, parts, parts_path)
            current_fps = {
                partset.combo_id(selection): combo_fingerprint(
                    partset, current_snapshot, selection
                )
                for selection in partset.combinations()
            }
            _accepted_gate(partset, combos, reviews, current_fps)
            assets.check(partset)
        except ExportError:
            raise
        except (OSError, ValueError, KeyError) as exc:
            raise ExportError(f"素材が欠損しています: {exc}") from exc
        decisions = [
            (cid, d.status, d.combo_fingerprint or "", d.reason)
            for cid, d in sorted(reviews.decisions.items())
            if cid in combos.combos
        ]
        set_fingerprint = fingerprint(
            PIPELINE_VERSION, SET_VERSION,
            sha256_file(partset_path), sha256_file(parts_path),
            sorted(current_fps.items()),
            combos.fingerprint, combos.verification.model_dump(mode="json"),
            decisions,
        )
        set_id = set_id or f"{partset.set_id}-{set_fingerprint[:12]}"
        validate_id(set_id, "set ID")
        final_dir = sets_dir / set_id
        sets_dir.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            record = None
            record_path = final_dir / SET_RECORD
            if record_path.is_file():
                try:
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    record = None
            if record is not None and record.get("set_fingerprint") == set_fingerprint:
                try:
                    record = _validate_existing_set(final_dir, set_id, partset, assets)
                except ExportError as exc:
                    raise ExportError(
                        f"既存セットが不正なため再利用できません（上書きしません）: {exc}"
                    ) from exc
                return ExportResult(set_id, final_dir, record, True)
            raise ExportError(f"出力先が衝突しています（既存セットは保持）: {final_dir}")
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{set_id}.", dir=sets_dir))
        try:
            psd_path = temp_dir / PSD_NAME
            write_psd(psd_path, partset, assets)
            if stop_after == "psd":
                raise ExportInterrupted("PSD 書き込み後の中断テスト")
            png_hashes: dict[str, str] = {}
            for selection in partset.combinations():
                cid = partset.combo_id(selection)
                image = compose(partset, assets, selection)
                png_hashes[cid] = _write_png(image, temp_dir / PNG_DIR / f"{cid}.png")
            if stop_after == "png":
                raise ExportInterrupted("PNG 書き込み後の中断テスト")
            checks = inspect_psd(psd_path, partset, assets)
            failed = [f"{c.name}: {c.detail}" for c in checks if not c.ok]
            if failed:
                raise ExportError("PSD 検品に失敗: " + "; ".join(failed))
            record = _build_record(
                partset, combos, reviews, set_id, set_fingerprint,
                png_hashes, sha256_file(psd_path), checks,
                {name: 0 for name in BACKGROUNDS}, len(png_hashes),
            )
            psd = PSDImage.open(psd_path)
            max_diff: dict[str, int] = {name: 0 for name in BACKGROUNDS}
            bad: list[str] = []
            for entry in record["combos"]:
                cid = entry["combo_id"]
                expected = Image.open(temp_dir / entry["png"]).convert("RGBA")
                rendered = _render_from_table(psd, record, entry["visible_layers"])
                diff = max_diff_on_backgrounds(rendered, expected)
                for name, value in diff.items():
                    max_diff[name] = max(max_diff[name], value)
                if max(diff.values()) > MAX_CHANNEL_DIFF:
                    bad.append(f"{cid} {diff}")
            if bad:
                raise ExportError(
                    "PSD 読み戻しと PNG の差が 1/255 を超えました: " + "; ".join(bad[:8])
                )
            record["max_rgb_diff"] = max_diff
            record["state_count"] = len(record["combos"])
            if stop_after == "verify":
                raise ExportInterrupted("読み戻し検証後の中断テスト")
            atomic_write_json(temp_dir / SET_RECORD, record)
            with (temp_dir / "layers.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["combo_id", "visible_layers", "png"])
                for entry in record["combos"]:
                    writer.writerow([entry["combo_id"], "|".join(entry["visible_layers"]), entry["png"]])
            if stop_after == "set":
                raise ExportInterrupted("対応表書き込み後の中断テスト")
            if final_dir.exists():
                raise ExportError(f"出力先が衝突しています（既存セットは保持）: {final_dir}")
            os.replace(temp_dir, final_dir)
            return ExportResult(set_id, final_dir, record, False)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m tachiemaker.cli export")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", default="review")
    parser.add_argument("--partset", required=True)
    parser.add_argument("--parts", default=None)
    parser.add_argument("--set-id", default=None)
    parser.add_argument("--stop-after", choices=("psd", "png", "verify", "set"), default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    command = "python -m tachiemaker.cli export " + " ".join(argv)
    try:
        result = export_set(
            args.project, args.run_id, args.partset, args.parts,
            args.set_id, args.stop_after, command,
        )
    except ExportError as exc:
        print(f"書き出しできません: {exc}", file=sys.stderr)
        return 1
    except ExportInterrupted as exc:
        print(f"中断しました（完成セットは未確定）: {exc}", file=sys.stderr)
        return 2
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(result.record, ensure_ascii=False, indent=2))
        return 0
    print(f"set: {result.set_id} -> {result.set_dir}")
    print(f"再利用: {'はい' if result.reused else 'いいえ'}")
    print(f"PSD: {result.set_dir / PSD_NAME}")
    print(f"PNG: {result.record['png_count']} 枚")
    print(f"状態数: {result.record['state_count']}")
    print(f"最大RGB差: {result.record['max_rgb_diff']}")
    print(f"対応表: {result.set_dir / 'layers.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# =============================================================================
# v1.0 export (task 7): any slots, "hollowed base + one visible layer per group"
# =============================================================================
def build_export_spec(folder: str | Path, project) -> "ExportSpec":
    """Build layers (stops on overlap), then collect them into an ExportSpec."""
    from . import compose as cp
    from . import parts as pt
    from .export import ExportSpec, SlotSpec, VariantSpec

    from . import halo

    folder = Path(folder)
    ranges = pt.rebuild_layers(folder, project)  # raises OverlapError
    base = pt.load_base(folder)
    # 白い縁を消す: the base once (every layer cut from it takes these pixels, so they still lay
    # over each other byte for byte), each redrawn layer on its own; outer rim only
    clear = base[:, :, 3] == 0
    bg = pt.old_backdrop(folder, base)
    clean = dehaloed_base(folder, project, base)

    def from_base(img: np.ndarray) -> np.ndarray:
        return np.where((img[:, :, 3] > 0)[:, :, None], clean, np.uint8(0)).astype(np.uint8)

    hollow = cp.to_image(from_base(cp.hollow_base(base, ranges)))
    from . import mingarms
    from . import mingparts as mp

    run = mp.load_current(folder, project.ming.swap_eyes_brows)
    slots = []
    for s in project.slots:
        variants = []
        # 「基準絵のまま」 of an arm made the "ming" way has Ming's rim: it is not cut from the base
        ming_arm = mingarms.uses_ming(folder, project, run, s.id)
        for v in s.variants:
            layer = cp.to_rgba(Image.open(pt.variant_dir(folder, s.id, v.id) / "layer.png"))
            layer = from_base(layer) if v.id == "default" and not ming_arm else halo.dehalo(layer, clear, bg)
            variants.append(VariantSpec(v.id, v.label, cp.to_image(layer)))
        slots.append(SlotSpec(s.id, s.label, variants, "default"))
    stack = ming_stack(folder, project, np.asarray(hollow))
    if stack is not None:  # parts PSD: a slot without variants stays inside its part layer (R2.1)
        used = set(pt.used_slots(project))
        slots = [s for s in slots if s.id in used]
    return ExportSpec((base.shape[1], base.shape[0]), hollow, slots, stack)


def dehaloed_base(folder: Path, project, base: np.ndarray) -> np.ndarray:
    """The base with the white rim taken out (``halo.dehalo``, outer rim only), as the PSD uses it."""
    from . import halo
    from . import mingparts as mp
    from . import parts as pt

    run = mp.load_current(folder, project.ming.swap_eyes_brows)
    return halo.dehalo(base, base[:, :, 3] == 0, pt.old_backdrop(folder, base),
                       None if run is None else mp.owners(run, base[:, :, 3]))


def ming_stack(folder: Path, project, hollow: np.ndarray, layout: str | None = None):
    """With a current Ming split: part layers (back hair at the bottom, front hair on
    top), each slot's group just above its part, merged by ``layout`` (default the
    project's ``ming.part_layout``). None without a split (usual PSD)."""
    from . import compose as cp
    from . import mingparts as mp
    from .export import StackItem

    from . import parts as pt

    run = mp.load_current(folder, project.ming.swap_eyes_brows)
    if run is None:
        return None
    used = set(pt.used_slots(project))
    exported = [s for s in project.slots if s.id in used]
    slot_labels = {s.label for s in exported}
    keep = {mp.SLOT_PART.get(s.id) for s in exported} - {None}
    underlay = face_underlay(folder, project, run, hollow)
    if underlay is not None:
        keep.add("head")  # the 肌の下地 is put into 顔（肌）: that layer must stay where it is
    # what the hollowed base keeps inside an old arm range (parts.kept_under) is not an arm part
    ranges = pt.slot_ranges(folder, project)
    not_arm = np.zeros(np.asarray(hollow).shape[:2], bool)
    for sid in mp.ARM_SLOTS:
        if sid in ranges:
            not_arm |= ranges[sid]
    not_arm |= arm_left(folder, project, run)  # 依頼 12: what Ming gives the arm but is not the arm stays in the body
    split = mp.part_layers(run, hollow, not_arm)
    fill = arm_fill(folder, project, run)
    if fill:  # 腕の下: the base's Ming clothes fill the cut-out arm ranges ("ming" way) in their part's layer
        split = [(pid, label, np.where((fill[pid][:, :, 3] > 0)[:, :, None], fill[pid], img).astype(np.uint8))
                 if pid in fill else (pid, label, img) for pid, label, img in split]
    pieces = mp.layout_layers(split, layout or project.ming.part_layout, keep)
    present = {pid for pid, _, _ in pieces}
    placed: dict[str, list[str]] = {}
    for s in exported:
        part = mp.SLOT_PART.get(s.id)
        # 右腕・左腕 are layers of their own; a part this split lacks goes under the front hair
        placed.setdefault(part if part in present else "", []).append(s.id)
    stack: list[StackItem] = []
    for part_id, label, img in pieces:  # bottom to top
        if part_id == "front-hair" or (part_id == mp.HAIR_ID and "front-hair" not in present):
            # slots with no part (小物 …) go just under the front hair (or 髪 holding it)
            stack.extend(StackItem("slot", sid) for sid in reversed(placed.pop("", [])))
        if part_id == "head":  # 「頭」 is the face skin: named like the slot 顔（肌）, with the underlay in it
            label = label.replace(mp.PART_BY_ID["head"].label, mp.HEAD_LAYER_LABEL, 1)
            if underlay is not None:  # the underlay only fills the 目・眉・口 holes: it never overlaps 頭
                img = np.where((underlay[:, :, 3] > 0)[:, :, None], underlay, img).astype(np.uint8)
        empty = not (img[:, :, 3] > 0).any()
        if label in slot_labels:  # e.g. part 目 and folder 目
            if empty:
                label = ""
            else:
                label = f"{label}（固定）"
        if label:
            stack.append(StackItem("pixel", label, cp.to_image(img)))
        # first slot in project order ends up on top
        stack.extend(StackItem("slot", sid) for sid in reversed(placed.get(part_id, [])))
    stack.extend(StackItem("slot", sid) for sid in reversed(placed.get("", [])))
    return stack


def arm_left(folder: Path, project, run) -> np.ndarray:
    """依頼 12: base pixels Ming gives to an arm that are not the arm (bool): an arm made the "ming"
    way, its ``ArmPlan.left``; any other arm (no pose: its own part layer; the "diff" way),
    ``mingarms.not_arm`` on its side. They go to the part under the arms (``mp.part_layers``)."""
    from . import mingarms
    from . import mingparts as mp
    from . import parts as pt

    base = pt.load_base(folder)
    out = np.zeros(base.shape[:2], bool)
    if run is None or "arms" not in run.order:
        return out
    plans = pt.arm_plans(folder, project, pt.slot_ranges(folder, project), base)
    rest = [sid for sid in mp.ARM_SLOTS if sid not in plans]
    for p in plans.values():
        if p.left is not None:
            out |= p.left
        if p.kept is not None:  # 依頼 13 K1: sleeve pieces left in their place stay in the body
            out |= p.kept
    if rest:
        wrong = mingarms.not_arm(folder, project, run, base)
        sides = mp.arm_sides(run)
        for sid in rest:
            out |= wrong & sides[mp.ARM_SLOTS[sid]]
    return out & (mp.owners(run, base[:, :, 3]) == mp.PART_INDEX["arms"])


def arm_fill(folder: Path, project, run) -> dict[str, np.ndarray]:
    """腕の下の描き足し (``mingarms.fill``) of the arms made the "ming" way, per part: what the PSD
    shows under them when they are switched off or moved. Empty without such an arm."""
    from . import mingarms
    from . import parts as pt

    if run is None:
        return {}
    base = pt.load_base(folder)
    plans = pt.arm_plans(folder, project, pt.slot_ranges(folder, project), base)
    if not plans:
        return {}
    return mingarms.fill(run, base, mingarms.fill_where(plans, base.shape[:2]))


def face_underlay(folder: Path, project, run, hollow: np.ndarray) -> np.ndarray | None:
    """肌の下地 (RGBA) for the used 目・眉・口 ranges: what shows when every one of their layers is
    switched off. It goes into 顔（肌） (``ming_stack``). None when no face slot is used or it is empty."""
    from . import mingparts as mp
    from . import parts as pt

    used = set(pt.used_slots(project))
    face_used = [sid for sid in mp.FACE_SLOTS if sid in used]
    if not face_used:
        return None
    ranges = pt.slot_ranges(folder, project)
    target = np.zeros(hollow.shape[:2], dtype=bool)
    for sid in face_used:
        target |= ranges[sid]
    img = mp.skin_underlay(run, pt.load_base(folder), target)
    return img if (img[:, :, 3] > 0).any() else None


def _ming_run_id(folder: Path, project) -> str:
    from . import mingparts as mp

    run = mp.load_current(folder, project.ming.swap_eyes_brows)
    return run.run_id if run else ""


def _variant_meta(folder: Path, slot_id: str, variant_id: str) -> dict[str, Any]:
    p = folder / "slots" / slot_id / variant_id / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def build_manifest(folder: Path, project, spec, set_id: str, psd_hash: str, readback) -> dict[str, Any]:
    from .export import BASE_LAYER_LABEL

    slots = []
    for ss in spec.slots:
        s = project.slot(ss.id)
        variants = []
        for v in s.variants:
            meta = _variant_meta(folder, s.id, v.id)
            variants.append({
                "id": v.id, "label": v.label, "layer_name": v.label,
                "default": v.id == ss.default,
                "prompt": meta.get("prompt"), "seed": meta.get("seed"),
                "lora": meta.get("lora"), "lora_strength": meta.get("strength"),
                "model": meta.get("model"), "workflow": meta.get("workflow"),
                "backend": meta.get("backend"),
                "layer_sha256": sha256_file(folder / "slots" / s.id / v.id / "layer.png"),
            })
        slots.append({"id": s.id, "label": s.label, "group_name": s.label, "variants": variants})
    extra: dict[str, Any] = {}
    if spec.stack is not None:
        from . import mingparts as mp

        run = mp.load_current(folder, project.ming.swap_eyes_brows)
        extra = {
            "layout": "ming-parts", "part_layout": project.ming.part_layout,
            "layers_bottom_to_top": [
                {"kind": "group", "slot": it.label, "name": project.slot(it.label).label} if it.kind == "slot"
                else {"kind": "pixel", "name": it.label} for it in spec.stack],
            "ming": {k: run.meta.get(k) for k in (
                "run_id", "workflow", "workflow_sha256", "models", "seed", "seconds", "ming_size", "preset",
                "mouth_almost_empty", "alignment_iou")} if run else None,
        }
    return {
        "schema": 2, "set_id": set_id, "project": project.name,
        "canvas": list(spec.canvas), "base_layer": None if spec.stack is not None else BASE_LAYER_LABEL,
        **extra,
        "style": {"lora": project.style.lora, "strength": project.style.strength},
        "slots": slots, "combo_count": readback.states,
        "psd": PSD_NAME, "psd_sha256": psd_hash,
        "max_rgb_diff": readback.max_diff,
        "checks": [{"name": c.name, "ok": bool(c.ok), "detail": c.detail} for c in readback.checks],
        "created_at": utc_now(),
    }


def export_project(folder: str | Path, project, out_dir: str | Path | None = None) -> ExportResult:
    """Check, write the PSD, read it back for every combination, write manifest.json.

    Stops (writes nothing final) when ranges overlap or any check fails.
    The result goes to ``exports/<set_id>/``; an existing identical set is reused.
    """
    from . import combos as cb
    from . import compose as cp
    from .export import inspect_spec_psd, write_spec_psd

    folder = Path(folder).resolve()
    report = cb.check_project(folder, project)
    if not report.ok:
        raise ExportError("全組チェックに失敗しました: " + "; ".join(
            f"{i.name}: {i.detail}" for i in report.failed()))
    warnings = [i.detail for i in report.items if i.name == cb.LOST_CHECK and i.detail.startswith("注意")]
    with ProjectLock(folder):
        try:
            spec = build_export_spec(folder, project)
        except cp.OverlapError as exc:
            raise ExportError(str(exc)) from exc
        fp = fingerprint(
            PIPELINE_VERSION, "set-v3", project.name,  # v3: 白い縁を消す (halo) at export
            [(s.id, s.label, [(v.id, v.label, sha256_file(folder / "slots" / s.id / v.id / "layer.png"))
                              for v in s.variants]) for s in project.slots],
            project.style.model_dump(mode="json"),
            # parts PSD: the split and the layer order change the file (old IDs stay as they were)
            *([("ming-parts", _ming_run_id(folder, project), [
                (it.kind, it.label,
                 hashlib.sha256(it.image.tobytes()).hexdigest() if it.image is not None else "")
                for it in spec.stack])]
              if spec.stack is not None else []),
        )
        set_id = f"set-{fp[:12]}"
        exports = Path(out_dir) if out_dir else folder / "exports"
        final_dir = exports / set_id
        if final_dir.is_dir() and (final_dir / "manifest.json").is_file():
            record = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
            return ExportResult(set_id, final_dir, record, True, warnings)
        exports.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{set_id}.", dir=exports))
        try:
            psd_path = write_spec_psd(temp_dir / PSD_NAME, spec)
            readback = inspect_spec_psd(psd_path, spec)
            if not readback.ok:
                raise ExportError("PSD 読み戻しに失敗: " + "; ".join(
                    f"{c.name}: {c.detail}" for c in readback.checks if not c.ok))
            record = build_manifest(folder, project, spec, set_id, sha256_file(psd_path), readback)
            atomic_write_json(temp_dir / "manifest.json", record)
            os.replace(temp_dir, final_dir)
            return ExportResult(set_id, final_dir, record, False, warnings)
        except Exception:
            failed = exports / f".failed-{set_id}"
            n = 0
            while failed.exists():
                n += 1
                failed = exports / f".failed-{set_id}-{n}"
            if temp_dir.exists():
                os.replace(temp_dir, failed)  # keep for inspection; nothing is deleted
            raise
