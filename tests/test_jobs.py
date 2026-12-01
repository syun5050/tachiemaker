"""Task 5: project lock, part-change scope and review state."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tachiemaker.jobs import (
    PartsSnapshot,
    ProjectBusyError,
    ProjectLock,
    ReviewState,
    affected_combinations,
    all_combinations,
    atomic_write_json,
    load_reviews,
    save_reviews,
)
from tachiemaker.schema import load_partset

ROOT = Path(__file__).resolve().parents[1]
PARTSET = ROOT / "examples" / "compat" / "partset.json"


def _snapshot():
    partset = load_partset(PARTSET)
    combinations = all_combinations(partset)
    option_materials = {
        f"{slot.id}:{option.id}": f"m-{slot.id}-{option.id}"
        for slot in partset.slots
        for option in slot.options
    }
    fixed_materials = {
        layer.id: f"f-{layer.id}" for layer in partset.fixed
    }
    base = PartsSnapshot.from_partset(
        partset,
        option_materials,
        fixed_materials,
        join="join-v1",
    )
    return partset, combinations, base


def test_right_arm_option_change_rechecks_only_its_combinations():
    partset, combinations, base = _snapshot()
    assert len(combinations) == 8
    changed = dict(base.options)
    changed["right_arm:up"] = "m-right_arm-up-v2"
    after = base.model_copy(update={"options": changed})

    affected = affected_combinations(base, after, combinations)
    expected = {
        combo_id
        for combo_id, selection in combinations.items()
        if selection["right_arm"] == "up"
    }
    assert affected == expected
    assert len(expected) == 4

    reviews = ReviewState.all_accepted(partset.set_id, combinations)
    reviews.invalidate(affected)
    assert reviews.needs_review == expected
    assert reviews.accepted == set(combinations) - expected


def test_canvas_fixed_hair_and_draw_order_affect_all_combinations():
    partset, combinations, base = _snapshot()
    changed_fixed = dict(base.fixed)
    changed_fixed["bangs"] = "f-bangs-v2"
    changes = {
        "canvas": {"canvas": (base.canvas[0] + 16, base.canvas[1])},
        "common hair": {"fixed": changed_fixed},
        "draw order": {
            "draw_order": tuple(reversed(base.draw_order))
        },
        "join": {"join": "join-v2"},
    }
    for label, update in changes.items():
        after = base.model_copy(update=update)
        affected = affected_combinations(base, after, combinations)
        assert affected == set(combinations), label
        reviews = ReviewState.all_accepted(partset.set_id, combinations)
        reviews.invalidate(affected)
        assert reviews.needs_review == set(combinations), label
        assert not reviews.accepted, label


def test_added_option_does_not_affect_existing_combinations():
    partset, combinations, base = _snapshot()
    after = base.model_copy(
        update={
            "options": {
                **base.options,
                "right_arm:wave": "m-right_arm-wave",
            }
        }
    )
    assert affected_combinations(base, after, combinations) == set()


def test_review_state_round_trips(tmp_path):
    partset, combinations, _ = _snapshot()
    reviews = ReviewState.all_accepted(partset.set_id, combinations)
    reviews.invalidate(list(combinations)[:2])
    path = tmp_path / "review.json"
    save_reviews(path, reviews)
    loaded = load_reviews(path, partset.set_id)
    assert loaded == reviews
    assert json.loads(path.read_text(encoding="utf-8"))["set_id"] == partset.set_id


def test_atomic_json_write_replaces_the_whole_state(tmp_path):
    path = tmp_path / "state.json"
    atomic_write_json(path, {"value": "x" * 1000})
    atomic_write_json(path, {"value": "short"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"value": "short"}
    assert not list(tmp_path.glob("state.json.*.tmp"))


def test_same_process_second_lock_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with ProjectLock(project):
        with pytest.raises(ProjectBusyError):
            with ProjectLock(project):
                pass


def _lock_script() -> str:
    return (
        "import sys\n"
        "from tachiemaker.jobs import ProjectLock, ProjectBusyError\n"
        "try:\n"
        "    with ProjectLock(sys.argv[1]):\n"
        "        print('acquired')\n"
        "except ProjectBusyError:\n"
        "    print('busy')\n"
    )


def test_second_process_lock_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(ROOT / "src")
        + os.pathsep
        + environment.get("PYTHONPATH", "")
    )
    command = [sys.executable, "-c", _lock_script(), str(project)]
    with ProjectLock(project):
        busy = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=environment,
            timeout=30,
        )
        assert busy.returncode == 0
        assert "busy" in busy.stdout

    acquired = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )
    assert acquired.returncode == 0
    assert "acquired" in acquired.stdout
