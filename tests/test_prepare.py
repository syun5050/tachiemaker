"""Task 3 prepare: trigger captions, NFC tags, training.md and handoff checks."""

import json
import shutil
import unicodedata

from PIL import Image, ImageDraw

from tachiemaker.dataset import parse_tags
from tachiemaker.dataset_sample import run_demo
from tachiemaker.prepare import (
    count_trigger,
    format_caption,
    main as prepare_main,
    prepare_dataset,
)
from tachiemaker.trainer_check import check_dataset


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


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_prepare_writes_only_accepted_train_rows(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (60, 80), (10, 120, 20)).save(sources / "train_ok.png")
    (sources / "train_ok.txt").write_text("学習用の説明\n", encoding="utf-8")
    (sources / "train_ok.tags").write_text("tag1, tag2\n", encoding="utf-8")
    Image.new("RGB", (60, 80), (120, 10, 20)).save(sources / "held.png")
    (sources / "held.txt").write_text("保留の説明\n", encoding="utf-8")
    Image.new("RGB", (60, 80), (10, 20, 120)).save(sources / "holdout.png")
    (sources / "holdout.txt").write_text("検証用の説明\n", encoding="utf-8")
    _write_ledger(
        sources,
        [
            _row("train-ok", "train_ok.png"),
            _row("held", "held.png", learning_use="unconfirmed"),
            _row("holdout", "holdout.png", holdout=True),
        ],
    )

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert len(result.rows) == 1
    row = result.rows[0]
    assert row.image == "images/train-ok.png"
    assert row.caption == "testchar, 学習用の説明"
    assert row.tags == ["tag1", "tag2"]
    assert count_trigger(row.caption, "testchar") == 1
    assert result.written
    assert result.fingerprint is not None and len(result.fingerprint) == 64

    lines = _lines(result.train_path)
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "image": "images/train-ok.png",
        "caption": "testchar, 学習用の説明",
        "tags": ["tag1", "tag2"],
    }
    image_path = project / "dataset" / "demo" / "images" / "train-ok.png"
    assert image_path.is_file()


def test_prepare_fills_caption_columns_in_provenance(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (30, 90, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("  学習用の説明  \n", encoding="utf-8")
    Image.new("RGB", (40, 50), (90, 30, 30)).save(sources / "h.png")
    (sources / "h.txt").write_text("検証用の説明\n", encoding="utf-8")
    _write_ledger(
        sources,
        [_row("a", "a.png"), _row("h", "h.png", holdout=True)],
    )

    result = prepare_dataset(project, "demo", trigger="testchar")
    records = {record.source_id: record for record in result.records}
    assert records["a"].caption_before == "  学習用の説明  \n"
    assert records["a"].caption_after == "testchar, 学習用の説明"
    assert records["h"].caption_before == "検証用の説明\n"
    assert records["h"].caption_after == "testchar, 検証用の説明"


def test_prepare_zero_rows_reports_why_and_removes_stale_outputs(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 60), (200, 10, 10)).save(sources / "portrait.png")
    (sources / "portrait.txt").write_text("検証用\n", encoding="utf-8")
    Image.new("RGB", (40, 60), (10, 200, 10)).save(sources / "a.png")
    shutil.copyfile(sources / "a.png", sources / "b.png")
    (sources / "a.txt").write_text("説明A\n", encoding="utf-8")
    (sources / "b.txt").write_text("説明B\n", encoding="utf-8")
    Image.new("RGB", (40, 60), (10, 10, 200)).save(sources / "unclear.png")
    _write_ledger(
        sources,
        [
            _row("portrait", "portrait.png", holdout=True),
            _row("a", "a.png"),
            _row("b", "b.png"),
            _row("unclear", "unclear.png", learning_use="unconfirmed"),
        ],
    )
    dataset_dir = project / "dataset" / "demo"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (dataset_dir / "training.md").write_text("old\n", encoding="utf-8")

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert result.rows == []
    assert not result.train_path.exists()
    assert result.stale_train_removed
    assert not (dataset_dir / "training.md").exists()
    assert result.stale_training_removed
    assert "学習行が 0 件" in result.reason
    assert "holdout 1" in result.reason
    assert "重複かつキャプション矛盾 2" in result.reason
    assert "説明文をそろえて再実行" in result.reason


def test_prepare_skips_rows_without_a_caption(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "with_caption.png")
    (sources / "with_caption.txt").write_text("説明\n", encoding="utf-8")
    Image.new("RGB", (40, 50), (120, 10, 30)).save(sources / "no_caption.png")
    _write_ledger(
        sources,
        [
            _row("with-caption", "with_caption.png"),
            _row("no-caption", "no_caption.png"),
        ],
    )

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert [row.image for row in result.rows] == ["images/with-caption.png"]
    assert result.rows[0].caption == "testchar, 説明"
    assert len(result.skipped) == 1
    record, why = result.skipped[0]
    assert record.source_id == "no-caption"
    assert "要入力" in why


def test_prepare_all_captionless_is_zero_rows(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    _write_ledger(sources, [_row("a", "a.png")])

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert result.rows == []
    assert "学習行が 0 件" in result.reason
    assert "要入力" in result.reason
    assert not result.train_path.exists()
    assert result.training_path is None


def test_prepare_uses_latest_provenance_and_ignores_stale_images(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "train_ok.png")
    (sources / "train_ok.txt").write_text("説明\n", encoding="utf-8")
    _write_ledger(sources, [_row("train-ok", "train_ok.png")])

    first = prepare_dataset(project, "demo", trigger="testchar")
    assert len(first.rows) == 1
    image_path = project / "dataset" / "demo" / first.rows[0].image
    assert image_path.is_file()

    _write_ledger(
        sources, [_row("train-ok", "train_ok.png", learning_use="denied")]
    )
    second = prepare_dataset(project, "demo", trigger="testchar")
    assert second.rows == []
    assert not second.train_path.exists()
    assert "学習行が 0 件" in second.reason
    # The old image is still on disk; prepare must not enumerate it.
    assert image_path.is_file()


def test_prepare_normalises_bom_and_tags(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (30, 30, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("  relaxed smile \n", encoding="utf-8-sig")
    (sources / "a.tags").write_text(
        " Standing, standing , , arms relaxed\n", encoding="utf-8-sig"
    )
    _write_ledger(sources, [_row("a", "a.png")])

    result = prepare_dataset(project, "demo", trigger="testchar")
    row = result.rows[0]
    assert row.caption == "testchar, relaxed smile"
    assert row.tags == ["Standing", "arms relaxed"]
    assert json.loads(result.train_path.read_text(encoding="utf-8")) == {
        "image": "images/a.png",
        "caption": "testchar, relaxed smile",
        "tags": ["Standing", "arms relaxed"],
    }


def test_trigger_is_inserted_exactly_once():
    formatted = format_caption(
        {".txt": "SORACHAR, standing with arms relaxed, sorachar"}, "sorachar"
    )
    assert formatted.status == "ok"
    assert formatted.caption == "sorachar, standing with arms relaxed"
    assert count_trigger(formatted.caption, "sorachar") == 1

    formatted = format_caption({".txt": "standing quietly"}, "sorachar")
    assert formatted.caption == "sorachar, standing quietly"
    assert count_trigger(formatted.caption, "sorachar") == 1

    # A substring is not an independent word and stays untouched.
    formatted = format_caption({".txt": "a soracharacter cameo"}, "sorachar")
    assert formatted.caption == "sorachar, a soracharacter cameo"


def test_trigger_only_rows_are_excluded(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("testchar\n", encoding="utf-8")
    Image.new("RGB", (40, 50), (120, 10, 30)).save(sources / "b.png")
    (sources / "b.tags").write_text("testchar, \n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png"), _row("b", "b.png")])

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert result.rows == []
    assert len(result.skipped) == 2
    assert all("識別語だけ" in why for _, why in result.skipped)
    assert "識別語だけ" in result.reason
    assert not result.train_path.exists()


def test_tags_are_normalised_to_nfc_and_deduplicated(tmp_path):
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", "café")
    assert parse_tags(f" {nfd}, {nfc}, , CAFÉ ") == [nfc]

    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 30, 120)).save(sources / "a.png")
    (sources / "a.tags").write_text(
        f" {nfd}, {nfc}, , CAFÉ \n", encoding="utf-8"
    )
    _write_ledger(sources, [_row("a", "a.png")])

    result = prepare_dataset(project, "demo", trigger="testchar")
    row = result.rows[0]
    assert row.tags == [nfc]
    assert row.caption == f"testchar, {nfc}"


def test_training_md_lists_versions_fingerprint_and_commands(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "train.png")
    (sources / "train.txt").write_text("学習用の説明\n", encoding="utf-8")
    Image.new("RGB", (40, 50), (120, 10, 30)).save(sources / "held.png")
    (sources / "held.txt").write_text("検証用の説明\n", encoding="utf-8")
    _write_ledger(
        sources,
        [
            _row("train-ok", "train.png"),
            _row("held-out", "held.png", group="held-out", holdout=True),
        ],
    )

    result = prepare_dataset(
        project,
        "demo",
        trigger="testchar",
        base_revision="0123456789abcdef",
        trainer_commit="fedcba9876543210",
    )
    assert result.training_path is not None
    text = result.training_path.read_text(encoding="utf-8")
    assert "OpenMOSS-Team/MOSS-Image-Base @ 0123456789abcdef" in text
    assert "KohakuBlueleaf/KohakuMossTrainer @ fedcba9876543210" in text
    assert "キャラ識別語: testchar" in text
    assert result.fingerprint is not None and result.fingerprint in text
    assert "inspect_data.py" in text
    assert "scripts/train/moss.py" in text
    assert "testchar, 学習用の説明" in text
    assert "held-out" in text
    assert "未固定の値" not in text


def test_training_md_warns_when_versions_are_missing(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("説明\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])

    result = prepare_dataset(project, "demo", trigger="testchar")
    assert result.training_path is not None
    text = result.training_path.read_text(encoding="utf-8")
    assert "未固定の値" in text
    assert "未指定（実学習前に固定）" in text


def test_fingerprint_changes_with_a_caption(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("説明A\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])

    first = prepare_dataset(project, "demo", trigger="testchar")
    fingerprint = first.fingerprint
    assert fingerprint is not None

    (sources / "a.txt").write_text("説明B\n", encoding="utf-8")
    second = prepare_dataset(project, "demo", trigger="testchar")
    assert second.fingerprint is not None
    assert second.fingerprint != fingerprint
    assert second.rows[0].caption == "testchar, 説明B"

    third = prepare_dataset(project, "demo", trigger="testchar")
    assert third.fingerprint == second.fingerprint


def test_holdout_original_never_leaks_into_train_jsonl(tmp_path):
    project, sources = _project(tmp_path)
    image = Image.new("RGB", (100, 100), (200, 20, 20))
    ImageDraw.Draw(image).rectangle((50, 0, 99, 99), fill=(20, 20, 200))
    image.save(sources / "left.png")
    shutil.copyfile(sources / "left.png", sources / "right.png")
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "train.png")
    (sources / "train.txt").write_text("学習用\n", encoding="utf-8")

    rows = [
        _row(
            "holdout-left",
            "left.png",
            group="g-train",
            crop={"x": 0, "y": 0, "width": 50, "height": 100},
        ),
        _row(
            "holdout-right",
            "right.png",
            group="g-holdout",
            holdout=True,
            crop={"x": 50, "y": 0, "width": 50, "height": 100},
        ),
        _row("train-ok", "train.png"),
    ]
    for order in (rows, list(reversed(rows))):
        _write_ledger(sources, order)
        result = prepare_dataset(project, "demo", trigger="testchar")
        assert [row.image for row in result.rows] == ["images/train-ok.png"]
        assert result.rows[0].caption == "testchar, 学習用"
        records = {
            record.source_id: record
            for record in result.records
            if record.source_id is not None
        }
        assert records["holdout-left"].split == "holdout"
        assert records["holdout-right"].split == "holdout"
        lines = result.train_path.read_text(encoding="utf-8")
        assert "images/train-ok.png" in lines
        assert "holdout-left" not in lines
        assert "holdout-right" not in lines


def test_trainer_check_reads_rows_captions_and_crops(tmp_path):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("学習用\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])
    prepare_dataset(project, "demo", trigger="testchar")

    dataset_dir = project / "dataset" / "demo"
    checks = check_dataset(dataset_dir, dataset_dir / "provenance.jsonl", "testchar")
    assert all(check.ok for check in checks), [check for check in checks if not check.ok]
    detail = " | ".join(check.detail for check in checks)
    assert "testchar, 学習用" in detail
    assert "crop=" in detail and "output=" in detail

    train_path = dataset_dir / "train.jsonl"
    row = json.loads(train_path.read_text(encoding="utf-8"))
    row["caption"] = "wrong caption"
    train_path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    checks = check_dataset(dataset_dir, dataset_dir / "provenance.jsonl", "testchar")
    assert any(not check.ok for check in checks)


def test_prepare_cli_prints_line_and_zero_row_reason(tmp_path, capsys):
    project, sources = _project(tmp_path)
    Image.new("RGB", (40, 50), (10, 120, 30)).save(sources / "a.png")
    (sources / "a.txt").write_text("CLI の説明\n", encoding="utf-8")
    _write_ledger(sources, [_row("a", "a.png")])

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
    assert code == 0
    assert "train.jsonl" in captured.out
    assert (
        '{"image":"images/a.png","caption":"testchar, CLI の説明","tags":[]}'
        in captured.out
    )
    assert "training.md" in captured.out
    assert "データセット指紋" in captured.out

    _write_ledger(sources, [_row("a", "a.png", learning_use="denied")])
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
    assert code == 2
    assert "学習行が 0 件" in captured.out


def test_sample_prepare_writes_one_row(tmp_path):
    project = tmp_path / "preprocess"
    conversion = run_demo(project)
    result = prepare_dataset(
        project, "demo", conversion=conversion, trigger="demochar"
    )

    assert len(result.rows) == 1
    row = result.rows[0]
    assert row.image == "images/figure-palette.png"
    assert row.caption == "demochar, パレット透過の立ち絵見本"
    assert row.tags == []
    assert count_trigger(row.caption, "demochar") == 1
    assert json.loads(result.train_path.read_text(encoding="utf-8")) == {
        "image": "images/figure-palette.png",
        "caption": "demochar, パレット透過の立ち絵見本",
        "tags": [],
    }
    assert result.training_path is not None
    assert result.fingerprint is not None

    records = {
        record.source_id: record
        for record in result.records
        if record.source_id is not None
    }
    assert records["figure-palette"].caption_before == "パレット透過の立ち絵見本\n"
    assert (
        records["figure-palette"].caption_after
        == "demochar, パレット透過の立ち絵見本"
    )
    assert records["portrait"].split == "holdout"

    dataset_dir = project / "dataset" / "demo"
    checks = check_dataset(dataset_dir, dataset_dir / "provenance.jsonl", "demochar")
    assert all(check.ok for check in checks), [check for check in checks if not check.ok]
