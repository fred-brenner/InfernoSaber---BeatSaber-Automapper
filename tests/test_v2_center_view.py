"""Center-view predicate and decode-mask contracts."""

import numpy as np
import pytest

from map_creation.v2_center_view import (CENTER_CATEGORIES, gap_seconds, has_follower,
                                         is_center, mask_positions, onset_times)
from tools.config import config


def _note(id, time, hand, x, y, d, **extra):
    return {"id": id, "time": time, "hand": hand, "x": x, "y": y, "d": d, **extra}


def test_is_center_cells_hands_dots_and_chain_samples():
    for hand in (0, 1):
        for x in (1, 2):
            assert is_center(_note(0, 1., hand, x, 1, 0))
            assert is_center(_note(0, 1., hand, x, 1, 8))
    for x, y in ((1, 2), (0, 1), (3, 1), (2, 0)):
        assert not is_center(_note(0, 1., 0, x, y, 0))
    assert not is_center(_note(0, 1., 0, 1, 1, 0, kind="chain_sample"))


def test_onset_times_sorts_and_skips_chain_samples():
    notes = [_note(0, 2., 0, 0, 0, 0), _note(1, 1., 1, 0, 0, 0),
             _note(2, 1.5, 0, 0, 0, 0, kind="chain_sample")]
    assert onset_times(notes) == [1., 2.]


def test_has_follower_window_boundaries():
    times = [1., 1.02, 1.4]
    assert has_follower(1., times, .4)
    assert not has_follower(1., [1., 1.02], .4)
    assert not has_follower(1., [1., 1.41], .4)
    assert not has_follower(1., times, 0.)


def test_gap_seconds_gated_and_validated(monkeypatch):
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    monkeypatch.setattr(config, "v2_center_view_gap_seconds", .4, raising=False)
    assert gap_seconds() == 0.
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    assert gap_seconds() == .4
    for value in (-.1, float("nan"), True, "0.4"):
        monkeypatch.setattr(config, "v2_center_view_gap_seconds", value, raising=False)
        with pytest.raises(ValueError, match="v2_center_view_gap_seconds"):
            gap_seconds()


def test_mask_positions_zeroes_center_and_renormalizes():
    red = np.array([[.1, .1, .1, .1, .1, .1, .2, .1, .05, .05, .0, .0, .0]], dtype=np.float32)
    blue = np.array([[.2, .1, .1, .1, .1, .1, .1, .1, .05, .05, .0, .0, .0]], dtype=np.float32)
    masked, fallbacks = mask_positions({"red": red, "blue": blue})
    assert fallbacks == 0
    assert masked["red"][0, list(CENTER_CATEGORIES)].sum() == 0
    assert masked["blue"][0, list(CENTER_CATEGORIES)].sum() == 0
    np.testing.assert_allclose(masked["red"].sum(axis=-1), [1.], rtol=1e-6)
    np.testing.assert_allclose(masked["blue"].sum(axis=-1), [1.], rtol=1e-6)
    assert masked["red"][0, 1] / masked["red"][0, 2] == pytest.approx(red[0, 1] / red[0, 2])


def test_mask_positions_falls_back_per_hand():
    red = np.zeros((1, 13), np.float32)
    red[0, list(CENTER_CATEGORIES)] = [.6, .4]
    blue = np.array([[.2, .1, .1, .1, .1, .1, .1, .1, .05, .05, .0, .0, .0]], dtype=np.float32)
    masked, fallbacks = mask_positions({"red": red, "blue": blue})
    assert fallbacks == 1
    np.testing.assert_array_equal(masked["red"], red)
    assert masked["blue"][0, list(CENTER_CATEGORIES)].sum() == 0
