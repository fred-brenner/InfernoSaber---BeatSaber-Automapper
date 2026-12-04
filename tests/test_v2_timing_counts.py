"""Timing count-margin contracts."""

import numpy as np
import pytest

from map_creation.v2_timing_counts import double_margin, event_counts, fill_count
from tools.config import config


def test_event_counts_margin_zero_matches_argmax():
    p = np.random.default_rng(3).dirichlet([1, 1, 1], size=5000).astype(np.float32)
    np.testing.assert_array_equal(event_counts(p, .3, 0.), (p + [0, .3, .3]).argmax(-1))


def test_event_counts_margin_promotes_close_doubles_only():
    p = np.array([[.5, .3, .2], [.2, .45, .35], [.2, .5, .3], [.9, .05, .05], [.2, .4, .4]], np.float32)
    assert event_counts(p, .3, .15).tolist() == [2, 2, 1, 0, 2]
    assert event_counts(p, .3, 0.).tolist() == [1, 1, 1, 0, 1]


def test_fill_count_uses_same_rule():
    assert fill_count(np.array([.2, .45, .35]), 0.) == 1
    assert fill_count(np.array([.2, .45, .35]), .15) == 2
    assert fill_count(np.array([.2, .4, .4]), 0.) == 1


def test_double_margin_gated_and_validated(monkeypatch):
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_timing_double_margin", .1)
    assert double_margin() == .1
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    assert double_margin() == 0.
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    for value in (-.01, 1., float("nan"), True, "0.1"):
        monkeypatch.setattr(config, "v2_timing_double_margin", value)
        with pytest.raises(ValueError, match="v2_timing_double_margin"):
            double_margin()
