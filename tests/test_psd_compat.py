"""Task 1.1: write the small sample PSD, read it back, check it."""

import numpy as np
import pytest
from psd_tools import PSDImage

from tachiemaker.compat_sample import PARTSET, build_assets
from tachiemaker.export import PartAssets, inspect_psd, render_psd_state, write_psd


@pytest.fixture(scope="module")
def assets():
    return build_assets()


@pytest.fixture(scope="module")
def psd_path(tmp_path_factory, assets):
    return write_psd(tmp_path_factory.mktemp("psd") / "compat-sample.psd", PARTSET, assets)


def test_all_read_back_checks_pass(psd_path, assets):
    checks = inspect_psd(psd_path, PARTSET, assets)
    failed = [f"{c.name}: {c.detail}" for c in checks if not c.ok]
    assert not failed, failed
    assert len(checks) == 7


def test_japanese_names_survive(psd_path):
    psd = PSDImage.open(psd_path)
    names = [layer.name for layer in psd.descendants()]
    for n in ["胴体", "左腕", "右腕", "顔", "髪飾り", "上げる", "笑顔", "星ピン", "前髪", "後ろ髪"]:
        assert n in names


def test_smile_arm_up_no_pin_state(psd_path, assets):
    """The YMM4 scenario: keep the smile, raise the right arm, drop the pin."""
    psd = PSDImage.open(psd_path)
    with_pin = dict(PARTSET.default_selection(), face="smile", right_arm="up", ornament="pin")
    without = dict(with_pin, ornament="none")
    a = np.asarray(render_psd_state(psd, PARTSET, with_pin), dtype=int)
    b = np.asarray(render_psd_state(psd, PARTSET, without), dtype=int)
    pin_area = np.asarray(assets.options[("ornament", "pin")].getchannel("A")) > 0
    changed = np.abs(a - b).max(axis=2) > 0
    assert changed.any()
    assert not changed[~pin_area].any()
    # Hair is under the pin: nothing turns transparent when the pin goes.
    assert (b[:, :, 3][pin_area] == 255).all()


def test_raised_arm_reveals_finished_body(psd_path, assets):
    psd = PSDImage.open(psd_path)
    up = dict(PARTSET.default_selection(), right_arm="up")
    img = np.asarray(render_psd_state(psd, PARTSET, up))
    down_area = np.asarray(assets.options[("right_arm", "down")].getchannel("A")) > 0
    body_area = np.asarray(assets.options[("body", "standard")].getchannel("A")) == 255
    up_area = np.asarray(assets.options[("right_arm", "up")].getchannel("A")) > 0
    revealed = down_area & body_area & ~up_area
    assert revealed.sum() > 500
    assert (img[:, :, 3][revealed] == 255).all()


def test_missing_or_wrong_image_is_refused(assets):
    broken = PartAssets(options=dict(assets.options), fixed=dict(assets.fixed))
    del broken.options[("face", "smile")]
    broken.options[("body", "standard")] = broken.options[("body", "standard")].resize((10, 10))
    with pytest.raises(ValueError, match="face/smile.*|寸法"):
        broken.check(PARTSET)


def test_write_is_atomic_on_failure(tmp_path, assets):
    target = tmp_path / "x.psd"
    target.write_bytes(b"old")
    broken = PartAssets(options={}, fixed={})
    with pytest.raises(ValueError):
        write_psd(target, PARTSET, broken)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]
