"""Per-chart local swing-density profile contracts."""

import json

import numpy as np
import pytest

from map_creation import v2_fast_horizontal as fh
from tools.config import config


def _note(id, time, hand, x, y, d, **extra):
    return {"id": id, "time": time, "hand": hand, "x": x, "y": y, "d": d, **extra}


@pytest.fixture(autouse=True)
def forward_defaults(monkeypatch):
    for key, value in {"min_time_diff": .02, "v2_cleanup_swing_window": .15,
                       "v2_cleanup_same_dir_gap": .1, "v2_fast_gap_seconds": .2,
                       "v2_fast_counter_direction": "recut",
                       "v2_hard_direction_policy": "repair",
                       "v2_flow_min_turn_steps": 3, "v2_diagonal_max_fraction": 1.,
                       "max_speed": 20., "reaction_time": 1.15,
                       "reaction_time_fact": .013, "cdf": 1.2, "cdf_lr": 1.15,
                       "v2_speed_cap_scale": 2., "v2_speed_cap_start_notes": 0,
                       "v2_speed_cap_start_factor": .35,
                       "v2_playability_priority": True,
                       "v2_pattern_flow": False,
                       "v2_fast_horizontal_bps_percentile": 50.,
                       "v2_shared_fast_swings": False}.items():
        monkeypatch.setattr(config, key, value)
    yield


SPARSE_START = 1.
SPARSE_STEP = .8
SPARSE_COUNT = 24
DENSE_START = 21.
DENSE_STEP = .12
DENSE_COUNT = 12
SPARSE_MID = 10.
DENSE_MID = 21.66


def _repeat_directions(directions, count):
    if isinstance(directions, (list, tuple)):
        return [directions[index % len(directions)] for index in range(count)]
    return [directions] * count


def _dense_sparse_chart(hand0_sparse=1, hand0_dense=1):
    notes = []
    sparse0 = _repeat_directions(hand0_sparse, (SPARSE_COUNT + 1) // 2)
    dense0 = _repeat_directions(hand0_dense, (DENSE_COUNT + 1) // 2)
    for index in range(SPARSE_COUNT):
        hand = index % 2
        direction = sparse0[index // 2] if hand == 0 else (index // 2) % 2
        notes.append(_note(len(notes), SPARSE_START + index * SPARSE_STEP,
                           hand, 0 if hand == 0 else 3, 1, direction))
    for index in range(DENSE_COUNT):
        hand = index % 2
        direction = dense0[index // 2] if hand == 0 else (index // 2) % 2
        notes.append(_note(len(notes), DENSE_START + index * DENSE_STEP,
                           hand, 0 if hand == 0 else 3, 1, direction))
    return notes


def test_percentile_validation(monkeypatch):
    for bad in (True, "50", float("nan"), float("inf"), -.1, 100.1):
        monkeypatch.setattr(config, "v2_fast_horizontal_bps_percentile", bad)
        with pytest.raises(ValueError, match="v2_fast_horizontal_bps_percentile"):
            fh.validated_percentile()
    for good in (0, 50, 62.5, 100):
        monkeypatch.setattr(config, "v2_fast_horizontal_bps_percentile", good)
        assert fh.validated_percentile() == float(good)


def test_swing_events_collapse_same_hand_stacks_only():
    notes = [_note(0, 1., 0, 0, 1, 0), _note(1, 1., 0, 1, 1, 0),
             _note(2, 1.015, 0, 2, 1, 0),
             _note(3, 1., 1, 3, 1, 0),
             _note(4, 1.05, 0, 0, 0, 1)]
    assert fh.swing_event_times(notes).tolist() == [1., 1., 1.05]


def test_uniform_density_marks_nothing_fast():
    notes = [_note(i, .5 * i, i % 2, 0 if i % 2 == 0 else 3, 1, 0) for i in range(40)]
    profile = fh.build_profile(notes, percentile=50.)
    assert profile is not None
    assert not profile.dense_mask([n["time"] for n in notes]).any()


def test_dense_cluster_is_fast_and_sparse_area_is_not():
    notes = _dense_sparse_chart()
    profile = fh.build_profile(notes, percentile=50.)
    assert profile.is_dense(DENSE_MID) and not profile.is_dense(SPARSE_MID)


def test_percentile_100_and_degenerate_charts_build_no_profile():
    notes = _dense_sparse_chart()
    assert fh.build_profile(notes, percentile=100.) is None
    assert fh.build_profile(notes[:1], percentile=50.) is None
    assert fh.build_profile([], percentile=50.) is None
    assert fh.build_profile([_note(0, 1., 0, 0, 1, 0), _note(1, 1., 1, 3, 1, 1)],
                            percentile=50.) is None


def test_dense_horizontal_ids_only_returns_dense_d2_d3():
    notes = _dense_sparse_chart(hand0_sparse=2, hand0_dense=[2, 0, 3, 4, 8, 2])
    profile = fh.build_profile(notes, percentile=50.)
    assert fh.dense_horizontal_ids(notes, profile) == [24, 28, 34]


def test_dense_horizontal_ids_skips_numpy_without_horizontals(monkeypatch):
    profile = fh.build_profile(_dense_sparse_chart(), percentile=50.)
    notes = [_note(0, DENSE_MID, 0, 0, 1, 0), _note(1, DENSE_MID + .1, 1, 3, 1, 4),
             _note(2, DENSE_MID + .2, 0, 0, 1, 8)]

    def forbidden(times):
        pytest.fail("dense_mask queried for a batch without horizontal notes")

    monkeypatch.setattr(fh.DensityProfile, "dense_mask", forbidden)
    assert fh.dense_horizontal_ids(notes, profile) == []


def test_summary_is_json_safe():
    profile = fh.build_profile(_dense_sparse_chart(), percentile=50.)
    data = json.loads(json.dumps(fh.summary(profile, seconds=.01)))
    assert data["active"] and data["percentile"] == 50. and data["events"] > 0
    assert fh.summary(None) == {"active": False}
