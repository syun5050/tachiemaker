import json

import pytest
from pydantic import ValidationError

from tachiemaker.compat_sample import PARTSET
from tachiemaker.schema import PartSet, dump_partset, load_partset


def _data():
    return json.loads(dump_partset(PARTSET))


def test_round_trip(tmp_path):
    p = tmp_path / "partset.json"
    p.write_text(dump_partset(PARTSET), encoding="utf-8")
    again = load_partset(p)
    assert again == PARTSET
    assert dump_partset(again) == dump_partset(PARTSET)


def test_bom_is_accepted(tmp_path):
    p = tmp_path / "partset.json"
    p.write_text(dump_partset(PARTSET), encoding="utf-8-sig")
    assert load_partset(p) == PARTSET


def test_defaults_and_combo_ids():
    assert PARTSET.default_selection() == {
        "body": "standard", "left_arm": "down", "right_arm": "down",
        "face": "neutral", "ornament": "none",
    }
    ids = [PARTSET.combo_id(s) for s in PARTSET.combinations()]
    assert len(ids) == 8 and len(set(ids)) == 8
    assert ids[0] == "standard__down__down__neutral__none"


def test_duplicate_json_key_is_refused(tmp_path):
    p = tmp_path / "dup.json"
    p.write_text('{"set_id": "a", "set_id": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="重複"):
        load_partset(p)


@pytest.mark.parametrize("bad", ["Up", "up_1", "up--1", "-up", "", "con", "lpt3", "a" * 41])
def test_bad_option_id(bad):
    d = _data()
    d["slots"][2]["options"][1]["id"] = bad
    with pytest.raises(ValidationError):
        PartSet.model_validate(d)


def _expect_error(mutate, match):
    d = _data()
    mutate(d)
    with pytest.raises(ValidationError, match=match):
        PartSet.model_validate(d)


def test_duplicate_option_id():
    _expect_error(lambda d: d["slots"][2]["options"].append({"id": "up", "label": "別"}), "重複")


def test_default_must_exist():
    _expect_error(lambda d: d["slots"][3].update(default="surprise"), "既定値")


def test_none_only_for_ornament():
    _expect_error(lambda d: d["slots"][2]["options"].append({"id": "none", "label": "なし"}), "必須部位")


def test_ornament_needs_none():
    _expect_error(lambda d: d["slots"][4].update(
        options=[{"id": "pin", "label": "星ピン"}], default="pin"), "none")


def test_missing_slot():
    _expect_error(lambda d: d["slots"].pop(1), "5 種類")


def test_unknown_field_is_refused():
    _expect_error(lambda d: d.update(extra=1), "extra")


def test_draw_order_must_cover_everything():
    _expect_error(lambda d: d["draw_order"].remove("bangs"), "描画順")
    _expect_error(lambda d: d["draw_order"].append("body"), "描画順")


def test_fixed_id_cannot_clash():
    _expect_error(lambda d: d["fixed"].append({"id": "none", "label": "x"}), "予約名")


def test_duplicate_labels_in_group():
    _expect_error(lambda d: d["slots"][3]["options"][1].update(label="通常"), "表示名")


def test_models_are_frozen():
    with pytest.raises(ValidationError):
        PARTSET.slots[0].default = "x"
