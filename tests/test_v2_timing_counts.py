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


def test_gate_never_demotes_natural_doubles():
    row = np.asarray([.90, .04, .06])
    assert fill_count(row, .2, gate=(.9, .5)) == 2
    assert event_counts(row[None, :], .9, .2, gate=(.9, .5)).tolist() == [2]


def test_gate_filters_noise_level_promotions():
    row = np.asarray([.979, .011, .010])
    assert fill_count(row, .2) == 2
    assert fill_count(row, .2, gate=(0., .2)) == 1
    assert fill_count(row, .2, gate=(0., .005)) == 2
    assert fill_count(row, .2, gate=(.48, 0.)) == 1
    assert fill_count(row, .2, gate=(.47, 0.)) == 2


def test_gate_only_changes_selected_promotion_labels():
    p = np.array([[.979, .011, .010], [.5, .26, .24], [.2, .3, .5], [.7, .16, .14]])
    assert event_counts(p, .5, .05, gate=(0., .2)).tolist() == [0, 2, 2, 0]
    assert event_counts(p, .68, .05, gate=(0., .2)).tolist() == [0, 2, 2, 1]
    assert event_counts(p, .68, 0., gate=(.99, .99)).tolist() == [0, 1, 2, 1]


@pytest.mark.parametrize("setting", ["v2_timing_double_ratio_floor", "v2_timing_double_mass_floor"])
def test_double_gate_validates_only_when_active(monkeypatch, setting):
    from map_creation.v2_timing_counts import double_gate
    monkeypatch.setattr(config, "v2_note_postprocessing_mode", "forward")
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_timing_double_ratio_floor", .1, raising=False)
    monkeypatch.setattr(config, "v2_timing_double_mass_floor", .2, raising=False)
    assert double_gate() == (.1, .2)
    for value in (-.01, 1., float("nan"), float("inf"), True, "0.1"):
        monkeypatch.setattr(config, setting, value)
        with pytest.raises(ValueError, match=setting):
            double_gate()
    monkeypatch.setattr(config, "v2_note_postprocessing_mode", "search")
    assert double_gate() == (0., 0.)
    monkeypatch.setattr(config, "v2_note_postprocessing_mode", "forward")
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    assert double_gate() == (0., 0.)


def test_ratio_gate_requires_nonzero_count_evidence():
    row = np.array([1., 0., 0.])
    assert fill_count(row, .2, gate=(.4, 0.)) == 1
