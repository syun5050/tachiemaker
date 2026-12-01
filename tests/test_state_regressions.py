"""Regressions: caption round-trip across state, and safe plan --out states."""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from tachiemaker.jobs import sha256_file
from tachiemaker.plan import main as plan_main, plan_state_path, run_plan
from tachiemaker.prepare import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "original" / "project.yaml"


def _project(tmp_path):
    project = tmp_path / "project"
    sources = project / "sources"
    sources.mkdir(parents=True)
    return project, sources


def _row(source_id, path, **extra):
    row = {
        "source_id": source_id,
        "path": path,
        "rights_id": f"rights-{source_id}",
        "origin": "test (generated)",
        "terms": "test only",
        "learning_use": "allowed",
        "publishable": True,
    }
    row.update(extra)
    return row


def _write_ledger(sources, rows):
    (sources / "rights.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _duplicate_project(tmp_path):
    project, sources = _project(tmp_path)
    image = Image.new("RGB", (60, 80), (10, 120, 30))
    image.save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")
    _write_ledger(
        sources, [_row("a", "a.png"), _row("b", "b.png")]
    )
    return project, sources


def _snapshot(result):
    records = {}
    for record in result.records:
        if record.source_id is None:
            continue
        records[record.source_id] = (
            record.status,
            record.reason_code,
            record.caption_before,
            record.caption_after,
            record.image_sha256,
        )
    rows = [
        (row.image, row.caption, tuple(row.tags)) for row in result.rows
    ]
    return records, rows


@pytest.mark.parametrize(
    ("suffix", "same", "conflict"),
    [
        (".txt", "同じ説明", "違う説明"),
        (".tags", "青, 笑顔", "赤, 怒り"),
    ],
)
def test_caption_conflict_round_trip_matches_fresh(
    tmp_path, suffix, same, conflict
):
    project, sources = _duplicate_project(tmp_path)
    train = project / "dataset" / "demo" / "train.jsonl"
    states = [
        (same, same, 1, 0, 1, 1),
        (same, conflict, 0, 2, 0, 0),
        (same, same, 1, 0, 1, 1),
    ]
    for index, (caption_a, caption_b, accepted, held, excluded, rows) in enumerate(
        states
    ):
        (sources / f"a{suffix}").write_text(
            caption_a + "\n", encoding="utf-8"
        )
        (sources / f"b{suffix}").write_text(
            caption_b + "\n", encoding="utf-8"
        )
        stateful = prepare_dataset(project, "demo", trigger="testchar")
        fresh = prepare_dataset(
            project, f"fresh{index}", trigger="testchar"
        )
        expected = {
            "accepted": accepted,
            "held": held,
            "excluded": excluded,
        }
        assert stateful.counts() == expected
        assert fresh.counts() == expected
        assert len(stateful.rows) == rows
        assert len(fresh.rows) == rows
        assert _snapshot(stateful) == _snapshot(fresh)
        assert train.is_file() is (rows == 1)
        if held:
            assert "重複" in stateful.reason


def _project_with_config(tmp_path):
    project, sources = _project(tmp_path)
    (project / "project.yaml").write_text(
        EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("説明\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])
    return project


def test_plan_out_in_dataset_preserves_prepare_state(tmp_path):
    project = _project_with_config(tmp_path)
    first = prepare_dataset(project, "demo", trigger="testchar")
    assert first.rows
    state_path = project / "dataset" / "demo" / "state.json"
    before_hash = sha256_file(state_path)
    before = json.loads(state_path.read_text(encoding="utf-8"))
    convert_finished = before["stages"]["convert"]["finished_at"]

    out = project / "dataset" / "demo" / "plan.jsonl"
    run = run_plan(project / "project.yaml", out, run_id="demo")
    assert out.is_file()
    assert run.state_path != state_path
    assert run.state_path.name.startswith(".plan-state-")
    assert run.state_path.is_file()
    assert sha256_file(state_path) == before_hash

    second = prepare_dataset(project, "demo", trigger="testchar")
    after = json.loads(state_path.read_text(encoding="utf-8"))
    assert "convert" in second.reused_stages
    assert after["stages"]["convert"]["finished_at"] == convert_finished
    assert after["status"] == "completed"
    assert second.rows
    assert json.loads(state_path.read_text(encoding="utf-8"))["kind"] == "prepare"


def test_plan_out_as_state_file_is_refused(tmp_path, capsys):
    project = _project_with_config(tmp_path)
    prepare_dataset(project, "demo", trigger="testchar")
    state_path = project / "dataset" / "demo" / "state.json"
    before = sha256_file(state_path)

    code = plan_main(
        ["--project", str(project), "--out", str(state_path)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "状態ファイル" in captured.err
    assert sha256_file(state_path) == before
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["kind"] == "prepare"
    assert not list(state_path.parent.glob(".plan-state-*"))


def test_plan_out_does_not_overwrite_another_plan_state(tmp_path):
    project = _project_with_config(tmp_path)
    run_dir = project / "runs" / "shared"
    first_out = run_dir / "a.jsonl"
    second_out = run_dir / "b.jsonl"

    first = run_plan(project / "project.yaml", first_out, run_id="shared")
    first_state_hash = sha256_file(first.state_path)
    first_plan_hash = sha256_file(first_out)

    second = run_plan(project / "project.yaml", second_out, run_id="shared")
    assert second.state_path != first.state_path
    assert sha256_file(first.state_path) == first_state_hash
    assert sha256_file(first_out) == first_plan_hash
    second_state_hash = sha256_file(second.state_path)

    third = run_plan(project / "project.yaml", first_out, run_id="shared")
    assert third.reused
    assert third.state_path == first.state_path
    assert sha256_file(second.state_path) == second_state_hash


def test_plan_state_path_is_per_output(tmp_path):
    first = plan_state_path(tmp_path / "a.jsonl", "run")
    second = plan_state_path(tmp_path / "b.jsonl", "run")
    assert first != second
    assert first != tmp_path / "a.jsonl"
    assert first.name.startswith(".plan-state-")
    assert plan_state_path(tmp_path / "a.jsonl", "run") == first
