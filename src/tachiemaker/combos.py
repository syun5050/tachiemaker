"""Task 9.1: compose 48 combinations, verify swaps, store decisions."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from .export import PartAssets, compose
from .jobs import (
    Job, JobInterrupted, OutputRef, PIPELINE_VERSION, PartsSnapshot,
    ProjectBusyError, ProjectLock, affected_combinations, all_combinations,
    atomic_write_json, fingerprint, sha256_file, sha256_json, utc_now,
)
from .review import REVIEW_DIR, PartsManifest, load_reviewed_assets
from .schema import SLOT_ORDER, PartSet, load_partset, validate_id

VERSION = "combos-v1"
STATE = "combos.state.json"
MANIFEST = "combos.json"
REVIEWS = "review.json"
DIR = "combos"
BG = {"white": (255, 255, 255), "black": (0, 0, 0)}
LOST_CHECK = "描き直した絵が PSD に出ない画素"  # 依頼 13 K3（警告だけ。書き出しは止めない）
Status = Literal["unreviewed", "accepted", "rejected", "needs_review"]


class CombosError(ValueError):
    pass


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    combo_id: str
    selection: dict[str, str]
    image: str
    white: str
    black: str
    fingerprint: str


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    total_pairs: int
    pairs_by_slot: dict[str, int]
    failures: list[str]
    max_diff_outside: dict[str, int]
    accepted_fingerprint_mismatches: list[str] = Field(default_factory=list)


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema: int = 1
    set_id: str
    canvas: tuple[int, int]
    partset: str
    parts_manifest: str
    parts_snapshot: dict[str, Any]
    parts_fingerprint: str
    combos: dict[str, Entry]
    verification: Verification
    created_at: str
    fingerprint: str


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status = "unreviewed"
    reason: str = ""
    combo_fingerprint: str | None = None
    updated_at: str | None = None


class Reviews(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema: int = 1
    set_id: str
    parts_fingerprint: str
    decisions: dict[str, Decision] = Field(default_factory=dict)
    updated_at: str = ""


@dataclass
class Result:
    manifest: Manifest
    reviews: Reviews
    manifest_path: Path
    review_path: Path
    state_path: Path
    reused: bool
    affected: list[str]


def _manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8-sig"))


def _reviews(path: Path, set_id: str, parts_fp: str) -> Reviews:
    if path.is_file():
        r = Reviews.model_validate_json(path.read_text(encoding="utf-8-sig"))
        if r.set_id != set_id:
            raise CombosError(f"採否記録の set_id が違います: {r.set_id}")
        return r
    return Reviews(set_id=set_id, parts_fingerprint=parts_fp, updated_at=utc_now())


def _save(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        image.save(tmp, format="PNG")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _on(rgba: Image.Image, colour) -> Image.Image:
    base = Image.new("RGBA", rgba.size, colour + (255,))
    base.alpha_composite(rgba)
    return base.convert("RGB")


def _font(size: int):
    for name in ("C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _sheet(order, composites, reviews, path, colour) -> None:
    cols, rows, cw, ch, lh, gap = 8, 6, 166, 252, 38, 8
    sheet = Image.new("RGB", (cols * (cw + gap) + gap, rows * (ch + lh + gap) + gap), (235, 235, 235))
    draw = ImageDraw.Draw(sheet)
    font = _font(9)
    for i, cid in enumerate(order):
        img = _on(composites[cid], colour)
        img.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        x = gap + (i % cols) * (cw + gap)
        y = gap + (i // cols) * (ch + lh + gap)
        sheet.paste(img, (x + (cw - img.width) // 2, y))
        parts = cid.split("__")
        draw.text((x + 3, y + ch + 2), f"#{i + 1:02d} {reviews.decisions[cid].status}", fill=(0, 0, 0), font=font)
        draw.text((x + 3, y + ch + 14), "__".join(parts[:2]), fill=(30, 30, 30), font=font)
        draw.text((x + 3, y + ch + 25), "__".join(parts[2:]), fill=(30, 30, 30), font=font)
    _save(sheet, path)


def combo_fingerprint(partset: PartSet, snapshot: PartsSnapshot, selection: dict[str, str]) -> str:
    common = {
        "set_id": snapshot.set_id,
        "canvas": list(snapshot.canvas),
        "join": snapshot.join,
        "draw_order": list(snapshot.draw_order),
        "fixed": {key: snapshot.fixed[key] for key in sorted(snapshot.fixed)},
    }
    used = {
        slot: snapshot.options.get(f"{slot}:{selection[slot]}", "")
        for slot in SLOT_ORDER
    }
    return sha256_json({
        "common": common,
        "selection": {slot: selection[slot] for slot in SLOT_ORDER},
        "materials": used,
    })


def _alpha(partset: PartSet, assets: PartAssets, slot: str, option: str) -> np.ndarray:
    image = assets.options.get((slot, option))
    if image is None:
        return np.zeros((partset.canvas.height, partset.canvas.width), dtype=np.uint8)
    return np.asarray(image.convert("RGBA"), dtype=np.uint8)[..., 3]


def _verify(partset: PartSet, assets: PartAssets, composites: dict[str, Image.Image]) -> Verification:
    by_slot: dict[str, int] = {}
    failures: list[str] = []
    max_diff: dict[str, int] = {}
    for slot in SLOT_ORDER:
        options = [o.id for o in partset.slot(slot).options]
        count = 0
        slot_max = 0
        others = [s for s in SLOT_ORDER if s != slot]
        for i in range(len(options)):
            for j in range(i + 1, len(options)):
                for values in itertools.product(*[partset.slot(s).options for s in others]):
                    sel = {s: o.id for s, o in zip(others, values)}
                    sel[slot] = options[i]
                    a_id = partset.combo_id(sel)
                    sel[slot] = options[j]
                    b_id = partset.combo_id(sel)
                    a = np.asarray(composites[a_id], dtype=np.uint8)
                    b = np.asarray(composites[b_id], dtype=np.uint8)
                    aa = _alpha(partset, assets, slot, options[i])
                    ab = _alpha(partset, assets, slot, options[j])
                    outside = (aa == 0) & (ab == 0)
                    diff = int(np.abs(a[outside].astype(np.int16) - b[outside].astype(np.int16)).max()) if outside.any() else 0
                    count += 1
                    slot_max = max(slot_max, diff)
                    if diff:
                        failures.append(f"{slot}: {a_id} vs {b_id} max={diff}")
        by_slot[slot] = count
        max_diff[slot] = slot_max
    return Verification(total_pairs=sum(by_slot.values()), pairs_by_slot=by_slot, failures=failures, max_diff_outside=max_diff)


def build(project, run_id, partset_path, parts_path=None, stop_after=None, command=None) -> Result:
    project = Path(project).resolve()
    validate_id(run_id, "run ID")
    partset_path = Path(partset_path)
    partset = load_partset(partset_path)
    run_dir = project / "runs" / run_id
    review_dir = run_dir / REVIEW_DIR
    parts_path = Path(parts_path) if parts_path else review_dir / "parts.json"
    if not parts_path.is_file():
        raise CombosError(f"parts.json がありません: {parts_path}")
    parts = PartsManifest.model_validate_json(parts_path.read_text(encoding="utf-8-sig"))
    if parts.set_id != partset.set_id or parts.canvas != (partset.canvas.width, partset.canvas.height):
        raise CombosError("parts.json と部位セットの set_id/キャンバスが違います")
    assets, _ = load_reviewed_assets(parts_path, partset)
    selections = {partset.combo_id(s): s for s in partset.combinations()}
    order = sorted(selections)
    snapshot = PartsSnapshot.model_validate(parts.snapshot)
    parts_fp = sha256_json(snapshot.model_dump(mode="json"))
    manifest_path = review_dir / MANIFEST
    review_path = review_dir / REVIEWS
    state_path = run_dir / STATE
    state_input = fingerprint(PIPELINE_VERSION, VERSION, sha256_file(partset_path), sha256_file(parts_path), parts_fp)
    settings = sha256_json({"version": VERSION, "run_id": run_id})

    with ProjectLock(project):
        job = Job.open(state_path, job_id=f"combos:{run_id}", kind="combos", command=command or "combos build")
        job.start()
        try:
            previous = _manifest(manifest_path) if manifest_path.is_file() else None
            reviews = _reviews(review_path, partset.set_id, parts_fp)
            affected: set[str] = set()
            if previous is not None and previous.parts_snapshot != snapshot.model_dump(mode="json"):
                old = PartsSnapshot.model_validate(previous.parts_snapshot)
                affected = affected_combinations(old, snapshot, all_combinations(partset))
            for cid in selections:
                reviews.decisions.setdefault(cid, Decision())
            for cid in list(reviews.decisions):
                if cid not in selections:
                    del reviews.decisions[cid]
            current_fps = {
                cid: combo_fingerprint(partset, snapshot, selections[cid])
                for cid in selections
            }
            for cid in affected:
                d = reviews.decisions.get(cid)
                if d and d.status in ("accepted", "rejected", "needs_review"):
                    d.status = "needs_review"
                    d.combo_fingerprint = None
                    d.updated_at = utc_now()
            for cid, d in reviews.decisions.items():
                if d.status in ("accepted", "rejected") and d.combo_fingerprint != current_fps.get(cid):
                    d.status = "needs_review"
                    d.combo_fingerprint = None
                    d.updated_at = utc_now()
            reviews.parts_fingerprint = parts_fp
            reviews.updated_at = utc_now()

            if job.stage_valid("combos", state_input) and manifest_path.is_file():
                m = _manifest(manifest_path)
                job.finish()
                return Result(m, reviews, manifest_path, review_path, state_path, True, sorted(affected))

            job.begin_stage("combos", state_input, settings)
            combos_dir = review_dir / DIR
            composites = {}
            entries = {}
            for cid in order:
                image = compose(partset, assets, selections[cid])
                composites[cid] = image
                image_rel = f"{REVIEW_DIR}/{DIR}/{cid}.png"
                white_rel = f"{REVIEW_DIR}/{DIR}/states/{cid}__white.png"
                black_rel = f"{REVIEW_DIR}/{DIR}/states/{cid}__black.png"
                _save(image, run_dir / image_rel)
                _save(_on(image, BG["white"]), run_dir / white_rel)
                _save(_on(image, BG["black"]), run_dir / black_rel)
                entries[cid] = Entry(
                    combo_id=cid, selection=selections[cid], image=image_rel,
                    white=white_rel, black=black_rel,
                    fingerprint=current_fps[cid],
                )
            verification = _verify(partset, assets, composites)
            verification = verification.model_copy(update={
                "accepted_fingerprint_mismatches": sorted(
                    cid for cid, d in reviews.decisions.items()
                    if d.status in ("accepted", "rejected")
                    and d.combo_fingerprint != current_fps.get(cid)
                )
            })
            if verification.failures:
                raise CombosError("部品範囲外の差分: " + "; ".join(verification.failures[:5]))
            _sheet(order, composites, reviews, combos_dir / "sheet_white.png", BG["white"])
            _sheet(order, composites, reviews, combos_dir / "sheet_black.png", BG["black"])
            lines = ["# 48組一覧", "", "| # | 組ID | 状態 | 理由 | 白 | 黒 |", "| ---: | --- | --- | --- | --- | --- |"]
            for i, cid in enumerate(order):
                d = reviews.decisions[cid]
                lines.append(f"| {i + 1:02d} | {cid} | {d.status} | {d.reason.replace('|', '/')} | {cid}__white.png | {cid}__black.png |")
            (combos_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            m = Manifest(
                set_id=partset.set_id, canvas=(partset.canvas.width, partset.canvas.height),
                partset=str(partset_path), parts_manifest=str(parts_path),
                parts_snapshot=snapshot.model_dump(mode="json"), parts_fingerprint=parts_fp,
                combos=entries, verification=verification, created_at=utc_now(),
                fingerprint=fingerprint(PIPELINE_VERSION, VERSION, parts_fp, {c: e.fingerprint for c, e in sorted(entries.items())}),
            )
            atomic_write_json(manifest_path, m.model_dump(mode="json"))
            atomic_write_json(review_path, reviews.model_dump(mode="json"))
            outputs = [OutputRef.from_path(manifest_path, run_dir), OutputRef.from_path(review_path, run_dir)]
            for e in entries.values():
                outputs += [OutputRef.from_path(run_dir / e.image, run_dir), OutputRef.from_path(run_dir / e.white, run_dir), OutputRef.from_path(run_dir / e.black, run_dir)]
            for name in ("sheet_white.png", "sheet_black.png", "index.md"):
                outputs.append(OutputRef.from_path(combos_dir / name, run_dir))
            job.complete_stage("combos", outputs)
            job.raise_if_stop(stop_after, "combos")
            job.finish()
            return Result(m, reviews, manifest_path, review_path, state_path, False, sorted(affected))
        except JobInterrupted:
            raise
        except Exception as exc:
            if job.has_stage("combos") and job.stage_status("combos") == "running":
                job.fail_stage("combos", exc)
            else:
                job.begin_stage("combos", state_input, settings)
                job.fail_stage("combos", exc)
            raise


def decide(project, run_id, combo_id, status, reason, command=None) -> Decision:
    project = Path(project).resolve()
    validate_id(run_id, "run ID")
    reason = reason.strip()
    if status == "rejected" and not reason:
        raise CombosError("却下には理由が必要です")
    if status == "accepted" and not reason:
        reason = "採用"
    run_dir = project / "runs" / run_id
    manifest_path = run_dir / REVIEW_DIR / MANIFEST
    review_path = run_dir / REVIEW_DIR / REVIEWS
    if not manifest_path.is_file():
        raise CombosError("combos.json がありません。先に build してください")
    with ProjectLock(project):
        m = _manifest(manifest_path)
        if combo_id not in m.combos:
            raise CombosError(f"未知の組IDです: {combo_id}")
        r = _reviews(review_path, m.set_id, m.parts_fingerprint)
        d = Decision(status=status, reason=reason, combo_fingerprint=m.combos[combo_id].fingerprint, updated_at=utc_now())
        r.decisions[combo_id] = d
        r.updated_at = utc_now()
        atomic_write_json(review_path, r.model_dump(mode="json"))
        return d


def listing(project, run_id):
    run_dir = Path(project) / "runs" / run_id
    m = _manifest(run_dir / REVIEW_DIR / MANIFEST)
    r = _reviews(run_dir / REVIEW_DIR / REVIEWS, m.set_id, m.parts_fingerprint)
    return m, r


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="python -m tachiemaker.combos")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--project", required=True)
    b.add_argument("--run-id", default="review")
    b.add_argument("--partset", required=True)
    b.add_argument("--parts", default=None)
    b.add_argument("--json", action="store_true")
    d = sub.add_parser("decide")
    d.add_argument("--project", required=True)
    d.add_argument("--run-id", default="review")
    d.add_argument("--combo", required=True)
    d.add_argument("--status", choices=("accepted", "rejected"), required=True)
    d.add_argument("--reason", default="")
    l = sub.add_parser("list")
    l.add_argument("--project", required=True)
    l.add_argument("--run-id", default="review")
    l.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    cmd = "python -m tachiemaker.cli combos " + " ".join(argv)
    try:
        if args.command == "build":
            r = build(args.project, args.run_id, args.partset, args.parts, command=cmd)
            if args.json:
                print(r.manifest_path.read_text(encoding="utf-8"), end="")
                return 0
            if r.reused:
                print("再利用: combos")
            print(f"組数: {len(r.manifest.combos)}")
            print(f"検証: {r.manifest.verification.total_pairs} ペア / 失敗 {len(r.manifest.verification.failures)}")
            print(f"再検品: {len(r.affected)} 組")
            print(f"combos.json: {r.manifest_path}")
            print(f"状態: {r.state_path}")
            return 0
        if args.command == "decide":
            d = decide(args.project, args.run_id, args.combo, args.status, args.reason, command=cmd)
            print(f"{args.combo}: {d.status} / {d.reason}")
            return 0
        m, r = listing(args.project, args.run_id)
        if args.json:
            print(json.dumps({"manifest": m.model_dump(mode="json"), "reviews": r.model_dump(mode="json")}, ensure_ascii=False, indent=2))
            return 0
        for cid in sorted(m.combos):
            dec = r.decisions.get(cid, Decision())
            print(f"{cid}\t{dec.status}\t{dec.reason}\t{m.combos[cid].white}")
        return 0
    except CombosError as exc:
        print(f"combos できません: {exc}", file=sys.stderr)
        return 1
    except ProjectBusyError as exc:
        print(f"実行中です: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())


# =============================================================================
# v1.0 all-combination check (task 7). Replaces the old pairwise check with the
# new guarantees: ranges do not overlap, the outside of every mask equals the
# base, and every combination composes exactly.
# =============================================================================
@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str


@dataclass
class ProjectCheck:
    items: list[CheckItem]
    combinations: int
    overlaps: list[Any]  # compose.Overlap

    @property
    def ok(self) -> bool:
        return all(i.ok for i in self.items)

    def failed(self) -> list[CheckItem]:
        return [i for i in self.items if not i.ok]


def check_project(folder, project) -> ProjectCheck:
    """R5.2: stale base, sizes, range overlaps, outside-of-mask identity, all combinations."""
    from . import compose as cp
    from . import parts as pt

    folder = Path(folder)
    items: list[CheckItem] = []
    try:
        base = pt.load_base(folder)
    except pt.PartsError as exc:
        return ProjectCheck([CheckItem("基準絵", False, str(exc))], 0, [])
    h, w = base.shape[:2]
    items.append(CheckItem("基準絵の寸法", (w, h) == (project.canvas.width, project.canvas.height),
                           f"{w}x{h}"))
    # The checks compare with the cleaned base (parts.load_base). A variant made before the
    # cleaning still holds the specks outside its mask: those pixels are not counted against it.
    specks = pt.base_specks(folder)
    speck_px = pt.speck_mask(folder) if specks else np.zeros((h, w), bool)
    items.append(CheckItem("土台のゴミ", True,
                           "掃除しない設定です" if specks is None
                           else f"土台のゴミ {specks} 画素を消しました" if specks else "土台のゴミはありません"))
    stale = pt.stale_variants(folder)
    items.append(CheckItem("基準絵の差し替え", not stale,
                           ("基準絵を差し替えたので作り直しが必要: " + ", ".join(stale)) if stale
                           else "問題なし"))

    problems: list[str] = []
    masks: dict[tuple[str, str], Any] = {}
    fulls: dict[tuple[str, str], Any] = {}
    for s in project.slots:
        for v in s.variants:
            if v.id == "default":
                continue
            vdir = pt.variant_dir(folder, s.id, v.id)
            try:
                m = cp.to_mask(Image.open(vdir / "mask.png"))
                f = cp.to_rgba(Image.open(vdir / "full.png"))
            except OSError as exc:
                problems.append(f"{s.id}/{v.id}: {exc}")
                continue
            if m.shape != (h, w) or f.shape[:2] != (h, w):
                problems.append(f"{s.id}/{v.id}: 寸法が基準絵と違います")
                continue
            masks[(s.id, v.id)], fulls[(s.id, v.id)] = m, f
    items.append(CheckItem("寸法", not problems, "; ".join(problems) or f"バリエーション {len(masks)} 件"))
    if problems:
        return ProjectCheck(items, 0, [])

    from . import mingparts as mp

    ming = mp.load_current(folder, project.ming.swap_eyes_brows)
    ranges = pt.slot_ranges(folder, project)  # the same ranges the PSD uses
    overlaps = cp.find_overlaps(ranges)
    # the layers are cut by these (an arm's range without the clothes it was grown over: kept_under)
    lr = ranges if overlaps else pt.layer_ranges(folder, project, ranges, base, fulls)
    layers, extents = ({}, {}) if overlaps else pt.variant_layers(folder, project, ranges, base, fulls, masks, cut=lr)
    # the arms are laid over the clothes: what they cover is compared after stacking (below);
    # only 右腕 and 左腕 covering each other stops here
    overlaps = overlaps or pt.extent_overlaps(project, extents)
    items.append(CheckItem("スロット範囲の重なり", not overlaps,
                           "; ".join(o.describe() for o in overlaps) or "重なりなし"))

    bad = [f"{sid}/{vid}" for (sid, vid), m in masks.items()
           if not cp.outside_identical(fulls[(sid, vid)], base, m)
           and not (specks is not None
                    and cp.outside_identical(fulls[(sid, vid)], base, np.maximum(m, np.where(speck_px, 255, 0).astype(np.uint8))))]
    items.append(CheckItem("マスク外の一致", not bad,
                           "基準絵と違う: " + ", ".join(bad) if bad else f"{len(masks)} 件すべてバイト一致"))

    # Warnings only (they do not stop an export): what the PSD or the redraw may have cut.
    clipped = pt.cut_variants(folder, project, ranges)
    items.append(CheckItem("書き出しで切れる差分", True, "注意: " + "; ".join(clipped) if clipped else "切れる差分なし"))
    from . import mingarms

    lost = mingarms.lost_notes(pt.arm_plans(folder, project, ranges, base), project, w)
    items.append(CheckItem(LOST_CHECK, True, "注意: " + "; ".join(lost) if lost else "描き直した絵はどのポーズでも PSD に出ます"))
    edge = pt.edge_variants(folder, project)
    items.append(CheckItem("描き直しが縁で切れていないか", True,
                           "注意: " + "; ".join(edge) if edge else "縁やキャンバスの端で切れた差分なし"))
    again = pt.range_changed_variants(folder, project, ranges)
    if again:
        items.append(CheckItem("作り直し推奨", True, "範囲が変わりました。作り直してください: " + ", ".join(again)))
    if ming is not None and ming.swapped:
        items.append(CheckItem("目と眉の入れ替え", True, mp.SWAP_NOTE))

    total = 1
    for s in project.slots:
        total *= len(s.variants)
    if overlaps:
        items.append(CheckItem("全組の合成", False, "重なりがあるため合成できません"))
        return ProjectCheck(items, total, overlaps)

    hollow = cp.hollow_base(base, lr)
    cut0 = np.zeros((h, w), dtype=bool)
    for r in lr.values():
        cut0 |= r
    on_top = [s.id for s in project.slots if pt.is_on_top(s.id)]
    fails: list[str] = []
    n = 0
    pools = [[v.id for v in s.variants] for s in project.slots]
    for ids in itertools.product(*pools):
        n += 1
        sel = {s.id: i for s, i in zip(project.slots, ids)}
        out = cp.compose_combination(hollow, lr, {sid: layers[sid][vid] for sid, vid in sel.items()}, on_top)
        cut = cut0.copy()
        for sid in on_top:  # an arm laid over the clothes changes them where it lies
            cut |= extents[(sid, sel[sid])]
        if out[~cut].tobytes() != base[~cut].tobytes():
            fails.append("__".join(ids))
    items.append(CheckItem(f"全 {n} 組の合成", not fails,
                           ("基準絵の範囲外が変わる組: " + ", ".join(fails[:8])) if fails
                           else "どの組でも範囲外は基準絵と一致"))
    if ming is not None:
        from . import sets as st

        mouth = "（口はほぼ空なので塗ったマスク）" if ming.meta.get("mouth_almost_empty") else ""
        # the PSD's fixed layers come from the base with the white rim taken out (halo): the same here
        clean = st.dehaloed_base(folder, project, base)
        hollow = np.where((hollow[:, :, 3] > 0)[:, :, None], clean, np.uint8(0)).astype(np.uint8)
        # 顔（肌） also holds the 肌の下地, which only fills the cut-out 目・眉・口 ranges
        under = st.face_underlay(folder, project, ming, hollow)
        want = hollow.copy()
        under_ok = True
        if under is not None:
            fill = under[:, :, 3] > 0
            under_ok = not (fill & (hollow[:, :, 3] > 0)).any()
            want[fill] = under[fill]
        # 腕の下の描き足し (arms made the "ming" way) also only fills cut-out pixels
        arm_fill = st.arm_fill(folder, project, ming)
        if arm_fill:
            from . import mingarms

            af = mingarms.fill_layer(arm_fill, (h, w))
            on = af[:, :, 3] > 0
            under_ok = under_ok and not (on & (want[:, :, 3] > 0)).any()
            want[on] = af[on]
        seen = want[:, :, 3] > 0  # fully transparent pixels carry no colour
        for layout, name in (("simple", "シンプル"), ("detailed", "細かく")):
            stack = st.ming_stack(folder, project, hollow, layout) or []
            pieces = [np.asarray(it.image) for it in stack if it.kind == "pixel"]
            stacked = np.zeros_like(hollow)
            claimed = np.zeros((h, w), dtype=np.int32)
            for img in pieces:
                on = img[:, :, 3] > 0
                claimed += on
                stacked[on] = img[on]
            exact = (under_ok and np.array_equal(stacked[seen], want[seen])
                     and np.array_equal(stacked[:, :, 3], want[:, :, 3])
                     and int(claimed.max(initial=0)) <= 1)
            items.append(CheckItem(f"パーツ分け（Ming・{name}）", exact,
                                   f"{len(pieces)} 枚に分けて重ねると土台と一致{mouth}" if exact
                                   else "パーツを重ねても土台と一致しません"))
        items.append(CheckItem("パーツの手直し", True, f"{mp.fixed_pixels(ming)} 画素"))
        fp = ming.meta.get("face_pass")
        items.append(CheckItem("顔パス", True,
                               f"あり（口 {fp.get('mouth_pixels', 0)} 画素）" if isinstance(fp, dict) else "なし"))
    return ProjectCheck(items, n, overlaps)
