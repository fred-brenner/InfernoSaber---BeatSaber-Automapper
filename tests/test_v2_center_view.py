"""Center-view predicate and decode-mask contracts."""

import numpy as np
import pytest

from map_creation.v2_center_view import (CENTER_CATEGORIES, gap_seconds, has_follower,
                                         is_center, mask_positions, onset_times)
from tools.config import config


@pytest.fixture(autouse=True)
def forward_defaults(monkeypatch):
    for key, value in {"min_time_diff": .02, "v2_cleanup_swing_window": .15,
                       "v2_cleanup_same_dir_gap": .1, "v2_fast_gap_seconds": .2,
                       "v2_fast_counter_direction": "recut",
                       "v2_cleanup_same_dir_recut": .5,
                       "v2_hard_direction_policy": "repair",
                       "v2_flow_min_turn_steps": 3, "v2_diagonal_max_fraction": 1.,
                       "max_speed": 20., "reaction_time": 1.15,
                       "reaction_time_fact": .013, "cdf": 1.2, "cdf_lr": 1.15,
                       "v2_speed_cap_scale": 2., "v2_speed_cap_start_notes": 0,
                       "v2_speed_cap_start_factor": .35,
                       "v2_playability_priority": True,
                       "v2_pattern_flow": False,
                       "v2_playability_enabled": True,
                       "v2_center_view_gap_seconds": .4}.items():
        monkeypatch.setattr(config, key, value, raising=False)
    yield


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


def _enforce(notes):
    from map_creation.v2_center_view import enforce_center_view
    from map_creation.v2_forward_clearance import LocalNoteIndex
    index = LocalNoteIndex(notes)
    return enforce_center_view(notes, index), index


def test_guard_moves_center_with_other_hand_follower_outward():
    notes = [_note(0, 1., 0, 1, 1, 1), _note(1, 1.2, 1, 3, 0, 1)]
    stats, _ = _enforce(notes)
    assert (notes[0]["x"], notes[0]["y"]) == (0, 1)
    assert (notes[0]["id"], notes[0]["time"], notes[0]["hand"], notes[0]["d"]) == (0, 1., 0, 1)
    assert stats["moved"] == 1 and stats["dropped"] == 0


def test_guard_keeps_terminal_center_note():
    notes = [_note(0, 1., 0, 1, 1, 1), _note(1, 1.5, 1, 3, 0, 1)]
    stats, _ = _enforce(notes)
    assert (notes[0]["x"], notes[0]["y"]) == (1, 1)
    assert stats == {"checked": 0, "moved": 0, "dropped": 0, "dropped_notes": []}


def test_guard_off_side_note_goes_to_bottom_row():
    notes = [_note(0, 1., 0, 2, 1, 1), _note(1, 1.2, 1, 3, 0, 1)]
    stats, _ = _enforce(notes)
    assert (notes[0]["x"], notes[0]["y"]) == (2, 0)
    assert stats["moved"] == 1


def test_guard_up_cut_skips_bottom_row():
    notes = [_note(0, 1., 0, 1, 1, 0), _note(1, 1., 1, 0, 1, 8),
             _note(2, 1.2, 1, 3, 2, 8)]
    stats, _ = _enforce(notes)
    assert [note["id"] for note in notes] == [1, 2]
    assert stats["dropped"] == 1 and stats["moved"] == 0


def test_guard_falls_through_blocked_candidate():
    notes = [_note(0, 1., 0, 1, 1, 1), _note(1, 1., 1, 0, 1, 8),
             _note(2, 1.2, 1, 3, 2, 8)]
    stats, _ = _enforce(notes)
    assert (notes[0]["x"], notes[0]["y"]) == (1, 0)
    assert stats["moved"] == 1 and stats["dropped"] == 0


def test_guard_drop_removes_note_and_index_entry():
    notes = [_note(0, 1., 0, 1, 1, 1),
             _note(1, 1., 1, 0, 1, 8), _note(2, 1., 1, 1, 0, 8),
             _note(3, 1., 1, 0, 0, 8), _note(4, 1.2, 1, 3, 2, 8)]
    stats, index = _enforce(notes)
    assert all(note["id"] != 0 for note in notes)
    assert 0 in index._dropped
    assert stats["dropped"] == 1
    assert stats["dropped_notes"][0]["id"] == 0


def test_guard_center_double_moves_both_without_collision():
    notes = [_note(0, 1., 0, 1, 1, 1), _note(1, 1., 1, 2, 1, 1),
             _note(2, 1.2, 1, 3, 0, 1)]
    stats, _ = _enforce(notes)
    by_id = {note["id"]: note for note in notes}
    assert (by_id[0]["x"], by_id[0]["y"]) == (0, 1)
    assert (by_id[1]["x"], by_id[1]["y"]) == (3, 1)
    assert stats["moved"] == 2 and stats["dropped"] == 0


def test_guard_center_dot_keeps_following_arrow_legal():
    from map_creation.v2_forward_directions import audit_directions
    notes = [_note(0, .74, 0, 0, 0, 0), _note(1, 1., 0, 1, 1, 8),
             _note(2, 1.3, 0, 0, 0, 2)]
    assert audit_directions([notes[0], dict(notes[1], x=0), notes[2]])["flow"] == [2]
    stats, _ = _enforce(notes)
    assert stats["moved"] == 1
    assert (notes[1]["x"], notes[1]["y"]) == (1, 0)
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}


def test_forward_repairs_flow_across_a_center_drop(monkeypatch):
    import random
    from map_creation.v2_forward_directions import audit_directions, audit_overlaps
    from map_creation.v2_forward_postprocessing import repair_notes

    monkeypatch.setattr(config, "v2_pattern_flow", True)
    notes = [_note(0, .46, 0, 0, 1, 1), _note(1, 1.4, 0, 2, 1, 0),
             _note(3, 1.7, 1, 3, 2, 8), _note(2, 1.85, 0, 0, 0, 1)]
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}
    report = repair_notes(notes, rng=random.Random(0))
    assert report["center_view"]["dropped"] == 1
    assert [(note["id"], note["time"], note["hand"]) for note in notes] == [
        (0, .46, 0), (3, 1.7, 1), (2, 1.85, 0)]
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}
    assert audit_overlaps(notes) == {"overlap": []}
    times = onset_times(notes)
    assert not any(is_center(note) and has_follower(note["time"], times, .4) for note in notes)


def test_guard_never_creates_forbidden_or_flow_findings():
    from map_creation.v2_forward_directions import audit_directions
    from map_creation.v2_playability_reach import forbidden_cut
    rng = np.random.default_rng(12)
    notes = []
    for hand in (0, 1):
        times = np.sort(rng.uniform(0., 8., 100))
        for index, time in enumerate(times):
            x, y, d = (int(rng.integers(0, 4)), int(rng.integers(0, 3)),
                       int(rng.integers(0, 9)))
            if (hand == 0 and x == 3 and d in (2, 4, 6)) or (hand == 1 and x == 0 and d in (3, 5, 7)):
                d = 0
            notes.append(_note(len(notes), float(time), hand, x, y, d))
    before = audit_directions(notes)
    stats, _ = _enforce(notes)
    after = audit_directions(notes)
    assert len(after["flow"]) <= len(before["flow"])
    assert len(after["fast_counter"]) <= len(before["fast_counter"])
    assert not any(forbidden_cut(note) for note in notes)
    assert len(stats["dropped_notes"]) <= 20


def test_guard_disabled_when_gap_zero(monkeypatch):
    monkeypatch.setattr(config, "v2_center_view_gap_seconds", 0.)
    notes = [_note(0, 1., 0, 1, 1, 1), _note(1, 1.2, 1, 3, 0, 1)]
    before = [dict(note) for note in notes]
    stats, _ = _enforce(notes)
    assert notes == before
    assert stats == {"checked": 0, "moved": 0, "dropped": 0, "dropped_notes": []}


def test_blocks_view_rejects_center_addition_with_other_hand_follower():
    from map_creation.v2_center_view import blocks_view
    existing = [_note(0, 1.2, 1, 3, 0, 1)]
    proposed = [_note(1, 1., 0, 1, 1, 1, kind="copy", anchor_id=0)]
    assert blocks_view(existing, proposed)


def test_blocks_view_rejects_addition_following_terminal_center_note():
    from map_creation.v2_center_view import blocks_view
    existing = [_note(0, 1., 0, 1, 1, 1)]
    proposed = [_note(1, 1.05, 0, 0, 0, 1, kind="copy", anchor_id=0)]
    assert blocks_view(existing, proposed)


def test_blocks_view_accepts_same_onset_copy_without_follower():
    from map_creation.v2_center_view import blocks_view
    existing = [_note(0, 1., 0, 1, 1, 1)]
    proposed = [_note(1, 1., 0, 0, 0, 1, kind="copy", anchor_id=0)]
    assert not blocks_view(existing, proposed)


def test_blocks_view_ignores_chain_samples_and_far_notes():
    from map_creation.v2_center_view import blocks_view
    existing = [_note(0, 1.2, 1, 3, 0, 1, kind="chain_sample"),
                _note(1, 2., 1, 3, 0, 1)]
    proposed = [_note(2, 1., 0, 1, 1, 1, kind="copy", anchor_id=0)]
    assert not blocks_view(existing, proposed)
