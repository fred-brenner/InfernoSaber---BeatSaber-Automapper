"""Guarded matching-arrow recuts on fast doubles."""

import pytest

from map_creation.v2_shared_swings import align_fast_doubles


def _note(id_, time, x, y, hand, d):
    return {"id": id_, "time": float(time), "x": x, "y": y, "hand": hand, "d": d,
            "kind": "retained"}


def _fixture(target_left=4, target_right=0, successor_left=1, successor_right=1):
    # simultaneous downs at 1.0, target double at 1.16 (inside the fast gap),
    # following downs at 1.32; columns 0/3, alternating rows
    return [_note(0, 1.0, 0, 0, 0, 1), _note(1, 1.0, 3, 0, 1, 1),
            _note(2, 1.16, 0, 1, 0, target_left), _note(3, 1.16, 3, 1, 1, target_right),
            _note(4, 1.32, 0, 0, 0, successor_left), _note(5, 1.32, 3, 0, 1, successor_right)]


def _frozen(notes):
    return [{key: value for key, value in note.items()} for note in notes]


def test_recut_keeps_legal_matching_double_and_all_other_notes():
    notes = _fixture()
    before = _frozen(notes)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert (notes[2]["d"], notes[3]["d"]) == (0, 0)
    assert report["recut"] == 1
    # the successor pair at 1.32 is itself an eligible fast double (already matching)
    assert report["eligible"] == 2
    for original, note in zip(before, notes):
        for key, value in original.items():
            if key == "d" and note["id"] == 2:
                continue
            assert note[key] == value


def test_exit_regression_blocks_recut_when_successor_turns_only_90():
    # left successor cuts left: 135 degrees from diagonal 4 but only 90 from up 0
    notes = _fixture(successor_left=2)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert notes[2]["d"] == 4
    assert report["recut"] == 0


def test_already_matching_double_counts_without_recut():
    notes = _fixture(target_left=0, target_right=0)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert report["recut"] == 0
    assert report["matched_before"] == 2
    assert report["matched_after_cleanup"] == 2


def test_reversed_phase_double_is_left_alone():
    # predecessor ups instead of downs: a shared down would repeat the incoming
    # up-down reversal into an illegal same-direction edge for the successor
    notes = [_note(0, 1.0, 0, 0, 0, 0), _note(1, 1.0, 3, 0, 1, 0),
             _note(2, 1.16, 0, 1, 0, 4), _note(3, 1.16, 3, 1, 1, 6),
             _note(4, 1.32, 0, 0, 0, 0), _note(5, 1.32, 3, 0, 1, 0)]
    before = _frozen(notes)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert report["recut"] == 0
    assert notes == before


def test_physical_conflict_blocks_recut():
    # an opposite-hand note sits inside the up-swing path of the left column
    notes = _fixture()
    notes.append(_note(6, 1.17, 0, 2, 1, 8))
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert notes[2]["d"] == 4
    assert report["recut"] == 0


def test_dot_successor_group_is_ambiguous_and_rejected():
    notes = _fixture(successor_left=8)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert notes[2]["d"] == 4
    assert report["recut"] == 0


def test_slow_double_is_not_eligible():
    # target at 1.3 and successors at 1.6: every same-hand gap is .3, outside the fast window
    notes = [_note(0, 1.0, 0, 0, 0, 1), _note(1, 1.0, 3, 0, 1, 1),
             _note(2, 1.3, 0, 1, 0, 4), _note(3, 1.3, 3, 1, 1, 0),
             _note(4, 1.6, 0, 0, 0, 1), _note(5, 1.6, 3, 0, 1, 1)]
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert report["eligible"] == 0
    assert notes[2]["d"] == 4


def test_low_cap_blocks_proposal_that_raises_arrival():
    # off-column predecessors: the vertical recut increases hand travel, so the
    # arrival bound binds once the incumbent fallback is exceeded
    notes = [_note(0, 1.0, 1, 0, 0, 1), _note(1, 1.0, 2, 0, 1, 1),
             _note(2, 1.16, 0, 1, 0, 4), _note(3, 1.16, 3, 1, 1, 5),
             _note(4, 1.32, 1, 0, 0, 1), _note(5, 1.32, 2, 0, 1, 1)]
    report = align_fast_doubles(notes, cap=lambda note: 0.01)
    assert notes[2]["d"] == 4
    assert report["recut"] == 0


def test_no_eligible_double_is_a_noop():
    notes = [_note(0, 1.0, 0, 0, 0, 1)]
    before = _frozen(notes)
    report = align_fast_doubles(notes, cap=lambda note: 1000.)
    assert notes == before
    assert report["recut"] == 0
