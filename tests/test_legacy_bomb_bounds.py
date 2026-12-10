import json
from copy import deepcopy

import numpy as np
import pytest

import map_creation.map_creator as map_creator
import map_creation.map_creator_deprecated as map_creator_deprecated


def _group(x, y, note_type, direction=0):
    return [x, y, note_type, direction]


def _row(*groups):
    return [value for group in groups for value in group]


def _objects(fragment):
    if not fragment:
        return []
    return json.loads(f"[{fragment}]")


def _boundary_chart():
    timings = [2., 4., 6., 8., 10.]
    notes = [
        _row(_group(0, 0, 3)),
        _row(_group(0, 1, 0, 1), _group(1, 1, 3)),
        _row(_group(2, 1, 3)),
        _row(_group(3, 1, 1, 0), _group(0, 0, 3)),
        _row(_group(1, 0, 3)),
    ]
    return notes, timings


def _serialize_v3(notes, timings):
    color_fragment, bomb_fragment = map_creator.notes_to_json(notes, timings)
    return _objects(color_fragment), _objects(bomb_fragment)


def _serialize_deprecated(notes, timings):
    return _objects(map_creator_deprecated.notes_to_json(notes, timings))


def test_v3_writer_trims_bombs_to_colored_note_bounds():
    notes, timings = _boundary_chart()

    color_notes, bombs = _serialize_v3(deepcopy(notes), timings)

    assert color_notes == [
        {"b": 4., "x": 0, "y": 1, "c": 0, "d": 1, "a": 0},
        {"b": 8., "x": 3, "y": 1, "c": 1, "d": 0, "a": 0},
    ]
    assert bombs == [
        {"b": 4., "x": 1, "y": 1},
        {"b": 6., "x": 2, "y": 1},
        {"b": 8., "x": 0, "y": 0},
    ]


def test_deprecated_writer_trims_bombs_to_colored_note_bounds():
    notes, timings = _boundary_chart()

    entries = _serialize_deprecated(deepcopy(notes), timings)

    assert entries == [
        {"_time": 4., "_lineIndex": 0, "_lineLayer": 1, "_type": 0, "_cutDirection": 1},
        {"_time": 4., "_lineIndex": 1, "_lineLayer": 1, "_type": 3, "_cutDirection": 0},
        {"_time": 6., "_lineIndex": 2, "_lineLayer": 1, "_type": 3, "_cutDirection": 0},
        {"_time": 8., "_lineIndex": 3, "_lineLayer": 1, "_type": 1, "_cutDirection": 0},
        {"_time": 8., "_lineIndex": 0, "_lineLayer": 0, "_type": 3, "_cutDirection": 0},
    ]


def test_writers_drop_all_bombs_when_no_colored_notes_exist():
    timings = [2., 4., 6.]
    notes = [
        _row(_group(0, 0, 3)),
        _row(_group(1, 1, 3), _group(2, 1, 3)),
        _row(_group(3, 0, 3)),
    ]

    color_notes, bombs = _serialize_v3(deepcopy(notes), timings)
    deprecated_entries = _serialize_deprecated(deepcopy(notes), timings)

    assert color_notes == []
    assert bombs == []
    assert deprecated_entries == []


def test_writers_keep_only_the_boundary_bomb_in_a_one_note_chart():
    timings = [3., 4., 5.]
    notes = [
        _row(_group(0, 0, 3)),
        _row(_group(2, 1, 0, 4), _group(1, 1, 3)),
        _row(_group(3, 0, 3)),
    ]

    color_notes, bombs = _serialize_v3(deepcopy(notes), timings)
    deprecated_entries = _serialize_deprecated(deepcopy(notes), timings)

    assert color_notes == [
        {"b": 4., "x": 2, "y": 1, "c": 0, "d": 4, "a": 0},
    ]
    assert bombs == [{"b": 4., "x": 1, "y": 1}]
    assert deprecated_entries == [
        {"_time": 4., "_lineIndex": 2, "_lineLayer": 1, "_type": 0, "_cutDirection": 4},
        {"_time": 4., "_lineIndex": 1, "_lineLayer": 1, "_type": 3, "_cutDirection": 0},
    ]


def test_trim_legacy_bombs_returns_aligned_rows_without_mutating_input():
    from map_creation.note_postprocessing import trim_legacy_bombs

    notes, timings = _boundary_chart()
    original = deepcopy(notes)

    trimmed = trim_legacy_bombs(notes, timings)

    assert len(trimmed) == len(timings)
    assert trimmed == [
        [],
        original[1],
        original[2],
        original[3],
        [],
    ]
    assert notes == original


@pytest.mark.parametrize("writer", ["v3", "deprecated"])
def test_writers_leave_obstacle_input_rows_untouched(monkeypatch, writer):
    import map_creation.gen_obstacles as gen_obstacles

    monkeypatch.setattr(gen_obstacles, "randint", lambda low, high: low)
    notes, timings = _boundary_chart()
    obstacles_before = gen_obstacles.calculate_obstacles(notes, timings)

    if writer == "v3":
        map_creator.notes_to_json(notes, timings)
    else:
        map_creator_deprecated.notes_to_json(notes, timings)

    obstacles_after = gen_obstacles.calculate_obstacles(notes, timings)
    np.testing.assert_array_equal(obstacles_before, obstacles_after)
