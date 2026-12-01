"""Build 48 combos, demonstrate a shoulder-hole rejection and arm fix.

Run from the repository root:
    python examples/review/make_combos.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from PIL import Image, ImageDraw

from tachiemaker.combos import Manifest, Reviews, build, combo_fingerprint, decide
from tachiemaker.jobs import PartsSnapshot
from tachiemaker.review import PartsManifest
from tachiemaker.schema import load_partset

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT
RUN = ROOT / "runs" / "review"
REVIEW = RUN / "review"
PARTSET = ROOT / "partset.json"
GOOD = REVIEW / "parts.json"
HOLE = REVIEW / "parts_hole.json"
SELECTED = "standard__down__up__neutral__none"


def make_hole_manifest() -> Path:
    data = json.loads(GOOD.read_text(encoding="utf-8"))
    good_image = RUN / data["options"]["right_arm:up"]["image"]
    hole_image = REVIEW / "parts" / "right_arm" / "up_hole.png"
    hole_image.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(good_image).convert("RGBA")
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 150, 90, 170), fill=(0, 0, 0, 0))
    image.save(hole_image)
    hole_rel = "review/parts/right_arm/up_hole.png"
    data["options"]["right_arm:up"]["image"] = hole_rel
    data["options"]["right_arm:up"]["sha256"] = __import__("hashlib").sha256(hole_image.read_bytes()).hexdigest()
    data["options"]["right_arm:up"]["width"] = image.width
    data["options"]["right_arm:up"]["height"] = image.height
    data["snapshot"]["options"]["right_arm:up"] = data["options"]["right_arm:up"]["sha256"]
    HOLE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return HOLE


def copy_state(name: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "__white", "__black"):
        src = REVIEW / "combos" / f"{SELECTED}{suffix}.png"
        if suffix:
            src = REVIEW / "combos" / "states" / f"{SELECTED}{suffix}.png"
        if src.is_file():
            Image.open(src).save(target / f"{name}{suffix}.png")


def main() -> int:
    partset = load_partset(PARTSET)
    before_mismatch = 0
    if (REVIEW / "combos.json").is_file() and (REVIEW / "review.json").is_file():
        old_manifest = Manifest.model_validate_json((REVIEW / "combos.json").read_text(encoding="utf-8"))
        old_parts = PartsManifest.model_validate_json(GOOD.read_text(encoding="utf-8"))
        old_snapshot = PartsSnapshot.model_validate(old_parts.snapshot)
        old_reviews = Reviews.model_validate_json((REVIEW / "review.json").read_text(encoding="utf-8"))
        before_mismatch = sum(
            1 for cid, d in old_reviews.decisions.items()
            if d.status == "accepted"
            and d.combo_fingerprint != combo_fingerprint(partset, old_snapshot, old_manifest.combos[cid].selection)
        )
    hole = make_hole_manifest()
    hole_result = build(PROJECT, "review", PARTSET, hole)
    print("hole build", len(hole_result.manifest.combos), "pairs", hole_result.manifest.verification.total_pairs)
    for cid in sorted(hole_result.manifest.combos):
        if cid == SELECTED:
            decide(PROJECT, "review", cid, "rejected", "肩に穴（右上腕の付け根）")
        else:
            decide(PROJECT, "review", cid, "accepted", "見本確認")
    copy_state("hole", REVIEW / "defect")

    fixed = build(PROJECT, "review", PARTSET, GOOD)
    print("fixed build", len(fixed.manifest.combos), "affected", len(fixed.affected))
    copy_state("fixed", REVIEW / "fixed")
    reviews = json.loads((REVIEW / "review.json").read_text(encoding="utf-8"))
    statuses = {}
    for cid, d in reviews["decisions"].items():
        statuses[d["status"]] = statuses.get(d["status"], 0) + 1
    print("decisions", statuses)
    print("selected", reviews["decisions"][SELECTED])

    compare = Image.new("RGB", (320 * 2, 480 * 2))
    for row, (name, bg) in enumerate((("hole", (255, 255, 255)), ("fixed", (255, 255, 255)))):
        pass
    hole_white = Image.open(REVIEW / "defect" / "hole__white.png").convert("RGB")
    fixed_white = Image.open(REVIEW / "fixed" / "fixed__white.png").convert("RGB")
    hole_black = Image.open(REVIEW / "defect" / "hole__black.png").convert("RGB")
    fixed_black = Image.open(REVIEW / "fixed" / "fixed__black.png").convert("RGB")
    compare.paste(hole_white, (0, 0))
    compare.paste(fixed_white, (320, 0))
    compare.paste(hole_black, (0, 480))
    compare.paste(fixed_black, (320, 480))
    compare.save(REVIEW / "defect" / "shoulder_compare.png")
    summary = {
        "combo_count": len(fixed.manifest.combos),
        "verification": fixed.manifest.verification.model_dump(mode="json"),
        "hole_combo": SELECTED,
        "hole_reason": "肩に穴（右上腕の付け根）",
        "affected_after_fix": len(fixed.affected),
        "decisions_after_fix": statuses,
        "accepted_fingerprint_mismatches_before": before_mismatch,
        "accepted_fingerprint_mismatches_after": len(fixed.manifest.verification.accepted_fingerprint_mismatches),
        "hole_before": "review/defect/hole__white.png",
        "hole_fixed": "review/fixed/fixed__white.png",
        "compare": "review/defect/shoulder_compare.png",
    }
    (REVIEW / "combos_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
