"""Task 5: interrupted, corrupt and double-launch recovery for prepare/plan."""

import json
from pathlib import Path

import pytest
from PIL import Image

from tachiemaker.jobs import JobInterrupted, ProjectLock, sha256_file
from tachiemaker.plan import main as plan_main, plan_state_path, run_plan
from tachiemaker.prepare import main as prepare_main, prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "original" / "project.yaml"
PARTSET = ROOT / "examples" / "compat" / "partset.json"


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


def _prepare_project(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("説明\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])
    return project


def test_prepare_resumes_after_convert_stage_stop(tmp_path):
    project = _prepare_project(tmp_path)
    with pytest.raises(JobInterrupted):
        prepare_dataset(
            project, "demo", trigger="testchar", stop_after="convert"
        )

    state_path = project / "dataset" / "demo" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "interrupted"
    assert state["stages"]["convert"]["status"] == "completed"
    assert "prepare" not in state["stages"]
    finished = state["stages"]["convert"]["finished_at"]

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert "convert" in result.reused_stages
    assert [row.caption for row in result.rows] == ["testchar, 説明"]
    assert result.state_path == state_path
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["stages"]["convert"]["finished_at"] == finished
    assert (project / "dataset" / "demo" / "train.jsonl").is_file()


def test_prepare_repairs_corrupt_train_jsonl(tmp_path):
    project = _prepare_project(tmp_path)
    prepare_dataset(project, "demo", trigger="testchar")
    dataset = project / "dataset" / "demo"
    train = dataset / "train.jsonl"
    original = train.read_text(encoding="utf-8")
    train.write_text("broken\n", encoding="utf-8")

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert "convert" in result.reused_stages
    assert any("train.jsonl" in issue for issue in result.repaired_outputs)
    assert train.read_text(encoding="utf-8") == original

    state = json.loads((dataset / "state.json").read_text(encoding="utf-8"))
    outputs = {
        output["path"]: output
        for output in state["stages"]["prepare"]["outputs"]
    }
    assert outputs["train.jsonl"]["sha256"] == sha256_file(train)


def test_plan_resumes_after_plan_stage_stop(tmp_path):
    out = tmp_path / "runs" / "demo" / "plan.jsonl"
    state_path = plan_state_path(out, "demo")
    with pytest.raises(JobInterrupted):
        run_plan(
            EXAMPLE,
            out,
            run_id="demo",
            partset_path=PARTSET,
            stop_after="plan",
        )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "interrupted"
    assert state["stages"]["plan"]["status"] == "completed"
    plan_hash = sha256_file(out)
    finished = state["stages"]["plan"]["finished_at"]

    run = run_plan(
        EXAMPLE, out, run_id="demo", partset_path=PARTSET
    )
    assert run.reused
    assert run.state_path == state_path
    assert sha256_file(out) == plan_hash
    assert len(run.plan.rows) == 6
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["stages"]["plan"]["finished_at"] == finished


def test_plan_repairs_corrupt_plan_jsonl(tmp_path):
    out = tmp_path / "plan.jsonl"
    state_path = plan_state_path(out, "demo")
    first = run_plan(EXAMPLE, out, run_id="demo", partset_path=PARTSET)
    assert not first.reused
    out.write_text("broken\n", encoding="utf-8")

    second = run_plan(EXAMPLE, out, run_id="demo", partset_path=PARTSET)
    assert not second.reused
    assert any("plan.jsonl" in issue for issue in second.repaired_outputs)
    assert len(second.plan.rows) == 6
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["stages"]["plan"]["outputs"][0]["sha256"] == sha256_file(out)


def test_prepare_cli_rejects_double_launch(tmp_path, capsys):
    project = _prepare_project(tmp_path)
    with ProjectLock(project):
        code = prepare_main(
            [
                "--project",
                str(project),
                "--dataset-id",
                "demo",
                "--trigger",
                "testchar",
            ]
        )
        captured = capsys.readouterr()
    assert code == 3
    assert "実行中" in captured.err


def test_plan_cli_rejects_double_launch(tmp_path, capsys):
    out = tmp_path / "plan.jsonl"
    with ProjectLock(EXAMPLE.parent):
        code = plan_main(
            [
                "--project",
                str(EXAMPLE.parent),
                "--out",
                str(out),
            ]
        )
        captured = capsys.readouterr()
    assert code == 3
    assert "実行中" in captured.err
    assert not out.exists()


def test_running_state_from_a_crash_is_recovered(tmp_path):
    project = _prepare_project(tmp_path)
    prepare_dataset(project, "demo", trigger="testchar")
    state_path = project / "dataset" / "demo" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["status"] = "running"
    state["stages"]["convert"]["status"] = "running"
    state_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert result.rows
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["stages"]["convert"]["status"] == "completed"
