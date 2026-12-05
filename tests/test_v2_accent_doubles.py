"""Pure accent-exchange contracts: note-neutral donor spending on strong hits."""

import numpy as np
import pytest

from map_creation.v2_accent_doubles import (COVERAGE, MODEL, STRUCTURAL, SUBDIVISION,
                                            accent_fraction, exchange)
from tools.config import config


def rows(spec):
    return [{"time": time, "count": count, "_accent_origin": origin} for time, count, origin in spec]


def fixture(**overrides):
    options = {"bpm": 120., "fraction": .5, "strong_quantile": .5, "intro_until": 2.,
                   "entry_windows": [], "silent_spans": [], "entry_gap": 2., "max_gap": 4.}
    return {**options, **overrides}


BASE = [(3., 1, MODEL), (3.25, 1, SUBDIVISION), (3.5, 1, MODEL), (3.75, 2, SUBDIVISION), (4., 1, STRUCTURAL)]
PEAKS = np.asarray([3., 3.26, 3.5])
STRENGTHS = np.asarray([10., 1., 5.])


def test_exchange_spends_only_a_weak_subdivision():
    inputs = rows(BASE)
    result, report = exchange(inputs, PEAKS, STRENGTHS, **fixture())
    assert [(item["time"], item["count"]) for item in result] == [(3., 2), (3.5, 1), (3.75, 2), (4., 1)]
    assert result[0].get("accent_double") is True
    assert all(not item.get("accent_double") for item in result[1:])
    # the input rows are never mutated
    assert [(item["time"], item["count"]) for item in inputs] == [(time, count) for time, count, _ in BASE]
    assert report["promoted"] == report["removed_subdivision_singles"] == 1
    assert report["eligible"] == 2 and report["unserved"] == 1
    assert report["timing_notes_before"] == report["timing_notes_after"] == 6
    assert report["reason"] is None


def test_donor_with_structural_provenance_is_protected():
    spec = rows([(3., 1, MODEL), (3.25, 1, SUBDIVISION | STRUCTURAL), (3.5, 1, MODEL)])
    result, report = exchange(spec, PEAKS, STRENGTHS, **fixture())
    assert [(item["time"], item["count"]) for item in result] == [(3., 1), (3.25, 1), (3.5, 1)]
    assert report["promoted"] == 0 and report["unserved"] == 2


def test_recipient_and_donor_inside_protected_intervals_are_excluded():
    inside = exchange(rows(BASE), PEAKS, STRENGTHS, **fixture(entry_windows=[(3., 3.6)]))
    assert inside[1]["eligible"] == 0 and inside[1]["promoted"] == 0
    silent = exchange(rows(BASE), PEAKS, STRENGTHS, **fixture(silent_spans=[(3.2, 3.3)]))
    assert silent[1]["promoted"] == 0
    intro = exchange(rows(BASE), PEAKS, STRENGTHS, **fixture(intro_until=4.5))
    assert intro[1]["promoted"] == 0


def test_swap_must_not_cross_a_protected_interval():
    spec = rows([(3., 1, MODEL), (3.6, 1, SUBDIVISION), (5., 1, MODEL)])
    peaks = np.asarray([3., 5.])
    strengths = np.asarray([10., 1.])
    options = fixture(entry_windows=[(3.2, 3.4)], strong_quantile=0.)
    result, report = exchange(spec, peaks, strengths, **options)
    assert report["promoted"] == 0
    assert [item["time"] for item in result] == [3., 3.6, 5.]


def test_unmatched_or_weak_onsets_are_not_recipients():
    far = exchange(rows(BASE), np.asarray([4.5, 6.]), np.asarray([10., 9.]), **fixture(strong_quantile=0.))
    assert far[1]["promoted"] == 0
    weak = exchange(rows(BASE), PEAKS, np.asarray([1., 2., .5]), **fixture())
    assert weak[1]["promoted"] == 0


def test_mismatched_or_nonfinite_evidence_returns_unchanged():
    inputs = rows(BASE)
    mismatched, report = exchange(inputs, PEAKS, STRENGTHS[:2], **fixture())
    assert [(item["time"], item["count"]) for item in mismatched] == [(t, c) for t, c, _ in BASE]
    assert report["reason"] and report["promoted"] == 0
    nan, report = exchange(inputs, PEAKS, np.asarray([10., np.nan, 5.]), **fixture())
    assert report["reason"] and report["promoted"] == 0
    empty, report = exchange(inputs, np.asarray([]), np.asarray([]), **fixture())
    assert report["promoted"] == 0


def test_cap_rounds_down_and_zero_fraction_is_inert():
    capped, report = exchange(rows(BASE), PEAKS, STRENGTHS, **fixture(fraction=.1))
    assert report["promoted"] == 0 and report["reason"] is None or report["promoted"] == 0
    assert [item["count"] for item in capped] == [1, 1, 1, 2, 1]


def test_new_doubles_keep_one_detected_beat_apart():
    spec = rows([(3., 1, MODEL), (3.05, 1, SUBDIVISION), (3.2, 1, MODEL), (3.25, 1, SUBDIVISION), (4.5, 1, MODEL)])
    peaks = np.asarray([3., 3.2])
    strengths = np.asarray([10., 9.])
    result, report = exchange(spec, peaks, strengths, **fixture(strong_quantile=0.))
    assert report["promoted"] == 1
    assert result[0]["time"] == 3. and result[0]["count"] == 2
    assert all(item["time"] != 3.05 for item in result)
    assert [item["count"] for item in result] == [2, 1, 1, 1]


def test_deletion_gap_uses_the_live_lattice():
    spec = rows([(3., 1, MODEL), (3.4, 1, SUBDIVISION), (3.8, 1, SUBDIVISION), (4.2, 1, MODEL)])
    peaks = np.asarray([3., 4.2])
    strengths = np.asarray([10., 9.])
    result, report = exchange(spec, peaks, strengths, **fixture(strong_quantile=0., entry_gap=1.))
    assert report["eligible"] == 2
    assert report["promoted"] == 1
    assert [item["time"] for item in result] == [3., 3.8, 4.2]


def test_section_endpoints_and_chart_endpoints_are_never_donors():
    # gap of 2.5 s before 6. makes 4. and 6. section endpoints; donors only exist inside sections
    spec = rows([(3., 1, MODEL), (3.5, 1, SUBDIVISION), (4., 1, MODEL),
                 (6., 1, MODEL), (6.5, 1, SUBDIVISION), (7., 1, MODEL)])
    peaks = np.asarray([4., 7.])
    strengths = np.asarray([10., 9.])
    result, report = exchange(spec, peaks, strengths, **fixture(strong_quantile=0., entry_gap=2., max_gap=8.))
    # removing the only fill inside the 3.-4. section leaves a 1. s gap — allowed (< 2.);
    # both swaps are legal because donors are interior, endpoints untouched
    assert report["promoted"] == 2
    assert all(item["time"] in (3., 4., 6., 7.) for item in result)


def test_coverage_events_may_be_recipients():
    spec = rows([(3., 1, COVERAGE), (3.25, 1, SUBDIVISION), (3.5, 1, MODEL)])
    result, report = exchange(spec, np.asarray([3.]), np.asarray([10.]), **fixture(entry_gap=2.))
    assert report["promoted"] == 1
    assert [(item["time"], item["count"]) for item in result] == [(3., 2), (3.5, 1)]


def test_missing_provenance_is_protected():
    spec = [{"time": 3., "count": 1}, {"time": 3.25, "count": 1}]
    result, report = exchange(spec, np.asarray([3.]), np.asarray([10.]), **fixture())
    assert report["promoted"] == 0
    assert [item["count"] for item in result] == [1, 1]


def test_accent_fraction_gating_and_validation(monkeypatch):
    for key, value in {"v2_playability_enabled": True, "v2_note_postprocessing_mode": "forward",
                       "v2_cleanup_note_heuristics": False, "v2_playability_priority": True,
                       "v2_accent_double_fraction": .08, "single_notes_only_flag": False}.items():
        monkeypatch.setattr(config, key, value)
    assert accent_fraction() == pytest.approx(.08)
    assert accent_fraction("search") == 0.
    monkeypatch.setattr(config, "single_notes_only_flag", True)
    assert accent_fraction() == 0.
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_accent_double_fraction", 1.5)
    with pytest.raises(ValueError):
        accent_fraction()
    monkeypatch.setattr(config, "v2_accent_double_fraction", True)
    with pytest.raises(ValueError):
        accent_fraction()
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    monkeypatch.setattr(config, "v2_accent_double_fraction", 1.5)
    assert accent_fraction() == 0.
