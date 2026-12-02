from __future__ import annotations

import pytest

from tachiemaker.project import (
    DEFAULT_VARIANT_ID, DEFAULT_VARIANT_LABEL, Project, load_project,
    new_project, save_project,
)


def test_default_slots_and_default_variant():
    p = new_project("sample", 320, 480)
    assert [s.label for s in p.slots] == ["右腕", "左腕", "表情", "足", "小物"]
    for s in p.slots:
        assert s.variants[0].id == DEFAULT_VARIANT_ID
        assert s.variants[0].label == DEFAULT_VARIANT_LABEL


def test_roundtrip(tmp_path):
    p = new_project("sample", 320, 480)
    p.slot("right-arm").add_variant("up", "上げる")
    p.add_slot("hat", "帽子")
    save_project(p, tmp_path)
    q = load_project(tmp_path)
    assert q == p
    assert [v.id for v in q.slot("right-arm").variants] == ["default", "up"]
    assert q.slots[-1].id == "hat"


def test_short_slot_form_gets_default_variant(tmp_path):
    (tmp_path / "project.yaml").write_text(
        "name: x\ncanvas: {width: 10, height: 10}\n"
        "slots:\n  - {id: face, label: 表情}\n  - {id: legs, label: 足}\n",
        encoding="utf-8",
    )
    q = load_project(tmp_path)
    assert all(s.variants[0].id == DEFAULT_VARIANT_ID for s in q.slots)


@pytest.mark.parametrize("bad", ["Up", "a_b", "a--b", "-a", "con", "", "日本語"])
def test_bad_ids_rejected(bad):
    p = new_project("x", 10, 10)
    with pytest.raises(ValueError):
        p.add_slot(bad, "新規")
    with pytest.raises(ValueError):
        p.slot("face").add_variant(bad, "新規案")


def test_duplicates_rejected():
    p = new_project("x", 10, 10)
    with pytest.raises(ValueError):
        p.add_slot("face", "別名")
    with pytest.raises(ValueError):
        p.add_slot("new-slot", "表情")
    p.slot("face").add_variant("smile", "笑顔")
    with pytest.raises(ValueError):
        p.slot("face").add_variant("smile", "別")
    with pytest.raises(ValueError):
        p.slot("face").add_variant("other", "笑顔")
    with pytest.raises(ValueError):
        Project.model_validate({
            "name": "x", "canvas": {"width": 1, "height": 1},
            "slots": [{"id": "a", "label": "A"}, {"id": "a", "label": "B"}],
        })


def test_duplicate_yaml_key_rejected(tmp_path):
    (tmp_path / "project.yaml").write_text(
        "name: x\nname: y\ncanvas: {width: 1, height: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(tmp_path)
