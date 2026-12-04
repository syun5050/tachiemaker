"""Task 9.1: 48 combos, pair isolation, decisions and arm invalidation."""

import json
import math
from pathlib import Path

import pytest

from PIL import Image

from tachiemaker.combos import (
    Manifest,
    Reviews,
    build,
    combo_fingerprint,
    listing,
)
from tachiemaker.jobs import (
    PartsSnapshot,
    affected_combinations,
    all_combinations,
)
from tachiemaker.review import PartsManifest
from tachiemaker.schema import SLOT_ORDER, load_partset

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "review"
RUN = SAMPLE / "runs" / "review"
RUN12 = SAMPLE / "runs" / "review12"
REVIEW = RUN / "review"
PARTSET = SAMPLE / "partset.json"
PARTS = REVIEW / "parts.json"
HOLE_PARTS = REVIEW / "parts_hole.json"
SUMMARY = REVIEW / "combos_summary.json"

def _needs(*paths: Path):
    """Skip (not fail) when a generated sample file is absent (git-ignored, made locally)."""
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        bool(missing),
        reason="必要なファイルがありません（.gitignore で除外された生成物）: "
        + ", ".join(str(p.relative_to(Path(__file__).resolve().parents[1])) for p in missing),
    )



@_needs(PARTS, REVIEW / "combos.json")
def test_48_distinct_combinations_and_draw_order():
    partset = load_partset(PARTSET)
    counts = {slot: len(partset.slot(slot).options) for slot in SLOT_ORDER}
    assert counts == {
        "body": 2,
        "left_arm": 2,
        "right_arm": 2,
        "face": 3,
        "ornament": 2,
    }
    assert math.prod(counts.values()) == 48
    manifest = Manifest.model_validate_json(
        (REVIEW / "combos.json").read_text(encoding="utf-8")
    )
    expected = {partset.combo_id(s) for s in partset.combinations()}
    assert len(expected) == 48
    assert set(manifest.combos) == expected
    assert len(manifest.combos) == 48
    assert all(entry.selection for entry in manifest.combos.values())
    assert any(o.id == "none" for o in partset.slot("ornament").options)
    assert {"back-hair", "bangs"} <= {f.id for f in partset.fixed}
    assert partset.draw_order[0] == "back-hair"
    for combo_id, entry in manifest.combos.items():
        assert (RUN / entry.image).is_file()
        assert (RUN / entry.white).is_file()
        assert (RUN / entry.black).is_file()
    assert (REVIEW / "combos" / "sheet_white.png").is_file()
    assert (REVIEW / "combos" / "sheet_black.png").is_file()
    assert (REVIEW / "combos" / "index.md").is_file()


@_needs(PARTS, REVIEW / "combos.json")
def test_144_one_slot_pairs_have_zero_diff_outside():
    manifest = Manifest.model_validate_json(
        (REVIEW / "combos.json").read_text(encoding="utf-8")
    )
    verification = manifest.verification
    assert verification.total_pairs == 144
    assert verification.pairs_by_slot == {
        "body": 24,
        "left_arm": 24,
        "right_arm": 24,
        "face": 48,
        "ornament": 24,
    }
    assert verification.failures == []
    assert verification.max_diff_outside == {
        "body": 0,
        "left_arm": 0,
        "right_arm": 0,
        "face": 0,
        "ornament": 0,
    }


@_needs(PARTS, REVIEW / "combos.json")
def test_decisions_persist_and_have_reasons():
    reviews = Reviews.model_validate_json(
        (REVIEW / "review.json").read_text(encoding="utf-8")
    )
    assert len(reviews.decisions) == 48
    statuses = {}
    for decision in reviews.decisions.values():
        statuses[decision.status] = statuses.get(decision.status, 0) + 1
    assert statuses == {"accepted": 24, "needs_review": 24}
    selected = reviews.decisions["standard__down__up__neutral__none"]
    assert selected.status == "needs_review"
    assert selected.reason == "肩に穴（右上腕の付け根）"
    assert all(
        d.reason for cid, d in reviews.decisions.items()
        if d.status in ("accepted", "rejected", "needs_review")
    )
    manifest, reloaded = listing(SAMPLE, "review")
    assert reloaded.model_dump(mode="json") == reviews.model_dump(mode="json")
    assert len(manifest.combos) == 48


@_needs(PARTS, REVIEW / "combos.json")
def test_hole_fix_invalidates_only_that_arm():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["combo_count"] == 48
    assert summary["affected_after_fix"] == 24
    assert summary["decisions_after_fix"] == {"accepted": 24, "needs_review": 24}
    assert summary["hole_combo"] == "standard__down__up__neutral__none"
    assert "肩に穴" in summary["hole_reason"]
    partset = load_partset(PARTSET)
    hole_parts = PartsManifest.model_validate_json(
        HOLE_PARTS.read_text(encoding="utf-8")
    )
    good_parts = PartsManifest.model_validate_json(
        PARTS.read_text(encoding="utf-8")
    )
    old = PartsSnapshot.model_validate(hole_parts.snapshot)
    new = PartsSnapshot.model_validate(good_parts.snapshot)
    affected = affected_combinations(old, new, all_combinations(partset))
    assert len(affected) == 24
    assert all(combo.split("__")[2] == "up" for combo in affected)
    for name in ("hole__white.png", "hole__black.png", "fixed__white.png", "fixed__black.png"):
        assert (REVIEW / "defect" / name).is_file() or (REVIEW / "fixed" / name).is_file()
    compare = REVIEW / "defect" / "shoulder_compare.png"
    assert Image.open(compare).size == (640, 960)
    assert (REVIEW / "defect" / "hole__white.png").is_file()
    assert (REVIEW / "fixed" / "fixed__white.png").is_file()


@_needs(PARTS, REVIEW / "combos.json")
def test_combos_state_reuses_same_manifest():
    result = build(SAMPLE, "review", PARTSET, PARTS)
    assert result.reused is True
    assert len(result.manifest.combos) == 48
    assert result.manifest.verification.total_pairs == 144
    reviews = Reviews.model_validate_json(
        (REVIEW / "review.json").read_text(encoding="utf-8")
    )
    assert reviews.decisions["standard__down__up__neutral__none"].reason == (
        "肩に穴（右上腕の付け根）"
    )


@_needs(PARTS, REVIEW / "combos.json")
def test_12_and_48_combination_products_and_outputs():
    twelve = build(
        SAMPLE, "review12", SAMPLE / "partset12.json", PARTS
    )
    assert len(twelve.manifest.combos) == 12
    assert twelve.manifest.verification.total_pairs == 24
    assert twelve.manifest.verification.pairs_by_slot == {
        "body": 0,
        "left_arm": 0,
        "right_arm": 6,
        "face": 12,
        "ornament": 6,
    }
    assert twelve.manifest.verification.failures == []
    for entry in twelve.manifest.combos.values():
        assert (RUN12 / entry.image).is_file()
        assert (RUN12 / entry.white).is_file()
        assert (RUN12 / entry.black).is_file()
    assert len(list((RUN12 / "review" / "combos" / "states").glob("*__white.png"))) == 12
    assert len(list((RUN12 / "review" / "combos" / "states").glob("*__black.png"))) == 12
    forty_eight = Manifest.model_validate_json(
        (REVIEW / "combos.json").read_text(encoding="utf-8")
    )
    assert len(forty_eight.combos) == 48
    assert forty_eight.verification.total_pairs == 144


@_needs(PARTS, REVIEW / "combos.json")
def test_fingerprints_only_change_for_used_materials():
    manifest = Manifest.model_validate_json(
        (REVIEW / "combos.json").read_text(encoding="utf-8")
    )
    reviews = Reviews.model_validate_json(
        (REVIEW / "review.json").read_text(encoding="utf-8")
    )
    accepted = {
        cid: decision for cid, decision in reviews.decisions.items()
        if decision.status == "accepted"
    }
    assert len(accepted) == 24
    assert all(
        decision.combo_fingerprint == manifest.combos[cid].fingerprint
        for cid, decision in accepted.items()
    )
    assert manifest.verification.accepted_fingerprint_mismatches == []
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["accepted_fingerprint_mismatches_before"] == 24
    assert summary["accepted_fingerprint_mismatches_after"] == 0

    partset = load_partset(PARTSET)
    hole = PartsManifest.model_validate_json(HOLE_PARTS.read_text(encoding="utf-8"))
    good = PartsManifest.model_validate_json(PARTS.read_text(encoding="utf-8"))
    old = PartsSnapshot.model_validate(hole.snapshot)
    new = PartsSnapshot.model_validate(good.snapshot)
    selections = {partset.combo_id(s): s for s in partset.combinations()}
    down_equal = 0
    up_changed = 0
    for cid, selection in selections.items():
        before = combo_fingerprint(partset, old, selection)
        after = combo_fingerprint(partset, new, selection)
        if selection["right_arm"] == "down":
            assert before == after
            if cid in accepted:
                down_equal += 1
        else:
            assert before != after
            up_changed += 1
    assert down_equal == 24
    assert up_changed == 24
    assert all(d.reason for d in accepted.values())
