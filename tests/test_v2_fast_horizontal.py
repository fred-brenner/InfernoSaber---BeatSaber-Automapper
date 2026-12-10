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


@pytest.mark.parametrize("step", [0.5, 0.1, 0.05])
def test_uniform_density_marks_nothing_fast(step):
    notes = [_note(i, step * i, i % 2, 0 if i % 2 == 0 else 3, 1, 0) for i in range(800)]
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


class _ConstantDraw:
    def random(self):
        return .9


def _horizontal_chart():
    notes = _dense_sparse_chart(hand0_sparse=[0, 1], hand0_dense=[3, 2])
    for note in notes:
        if note["hand"] == 0 and note["time"] < DENSE_START:
            note["x"] = 1
    # The dot is flow-exempt; its geometry turns the sparse vertical run into
    # a legal entry direction for the first dense horizontal.
    notes.append(_note(99, 20.5, 0, 0, 2, 8))
    return notes


def test_arrow_order_bans_horizontals_and_prefers_verticals():
    from map_creation.v2_forward_directions import _arrow_order
    note = _note(0, 1., 0, 0, 1, 2)
    pred = (.7, 0, 1, 3)
    assert _arrow_order(note, pred) == [2, 4, 6, 0, 1, 5, 7, 3]
    banned = _arrow_order(note, pred, ban_horizontal=True)
    assert not {2, 3} & set(banned)
    assert [d for d in banned if d in (0, 1)] == banned[:2]


def test_early_pass_recuts_dense_run_to_vertical():
    from map_creation.v2_forward_directions import enforce_directions
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = _horizontal_chart()
    profile = fh.build_profile(notes, percentile=50.)
    stats = enforce_directions(notes, LocalNoteIndex(notes), horizontal_profile=profile,
                               horizontal_only=True)
    dense0 = [n for n in notes if n["hand"] == 0 and profile.is_dense(n["time"])]
    assert stats["dense_horizontal"] == len(dense0) and stats["dropped"] == 0
    assert stats["unresolved"] == 0 and stats["relocated"] == 0
    assert all(n["d"] in (0, 1) for n in dense0)
    assert fh.dense_horizontal_ids(notes, profile) == []


def test_early_pass_never_drops():
    from map_creation.v2_forward_directions import enforce_directions, audit_directions
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = _horizontal_chart()
    profile = fh.build_profile(notes, percentile=50.)
    seeded = len(fh.dense_horizontal_ids(notes, profile))
    stats = enforce_directions(notes, LocalNoteIndex(notes), can_place=lambda trial: False,
                               horizontal_profile=profile, horizontal_only=True)
    assert stats["unresolved"] == seeded and stats["dropped"] == 0
    assert len(notes) == SPARSE_COUNT + DENSE_COUNT + 1
    assert len(fh.dense_horizontal_ids(notes, profile)) == seeded
    stats = enforce_directions(notes, LocalNoteIndex(notes), can_place=lambda trial: False,
                               horizontal_profile=profile)
    assert stats["dropped"] == seeded
    assert len(notes) == SPARSE_COUNT + DENSE_COUNT + 1 - seeded
    assert all(receipt["horizontal_fast"] is True for receipt in stats["dropped_notes"])
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}


def test_early_pass_leaves_unrelated_violations_alone():
    from map_creation.v2_forward_directions import enforce_directions
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = _horizontal_chart()
    unrelated = [_note(100, 2.1, 1, 3, 1, 0), _note(101, 2.6, 1, 3, 1, 0)]
    notes.extend(unrelated)
    profile = fh.build_profile(notes, percentile=50.)
    before = [dict(note) for note in unrelated]
    stats = enforce_directions(notes, LocalNoteIndex(notes), can_place=lambda trial: False,
                               horizontal_profile=profile, horizontal_only=True)
    assert stats["unresolved"] == stats["dense_horizontal"]
    assert unrelated == before


def test_repair_notes_leaves_no_dense_horizontals():
    from map_creation.v2_forward_postprocessing import repair_notes
    from map_creation.v2_forward_directions import audit_directions
    notes = _horizontal_chart()
    profile = fh.build_profile(notes, percentile=50.)
    out = repair_notes(notes, cap=lambda n: 9., rng=_ConstantDraw(), horizontal_profile=profile)
    assert fh.dense_horizontal_ids(notes, profile) == []
    assert len(notes) == SPARSE_COUNT + DENSE_COUNT + 1
    assert out["fast_horizontal"]["dropped"] == 0
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}


def test_slow_horizontal_is_untouched():
    from map_creation.v2_forward_postprocessing import repair_notes
    notes = _dense_sparse_chart(hand0_sparse=[2, 3], hand0_dense=[0, 1])
    for note in notes:
        if note["hand"] == 0 and note["time"] < DENSE_START:
            note["x"] = 0 if note["d"] == 2 else 1
    profile = fh.build_profile(notes, percentile=50.)
    before = [(n["id"], n["time"], n["d"], n["x"], n["y"]) for n in notes
              if n["hand"] == 0 and n["time"] < DENSE_START]
    repair_notes(notes, cap=lambda n: 9., rng=_ConstantDraw(), horizontal_profile=profile)
    after = [(n["id"], n["time"], n["d"], n["x"], n["y"]) for n in notes
             if n["hand"] == 0 and n["time"] < DENSE_START]
    assert after == before


def test_drop_policy_skips_early_pass(monkeypatch):
    from map_creation.v2_forward_directions import enforce_directions
    from map_creation.v2_forward_clearance import LocalNoteIndex
    monkeypatch.setattr(config, "v2_hard_direction_policy", "drop")
    notes = _horizontal_chart()
    profile = fh.build_profile(notes, percentile=50.)
    before = [dict(note) for note in notes]
    stats = enforce_directions(notes, LocalNoteIndex(notes), horizontal_profile=profile,
                               horizontal_only=True)
    assert stats["dropped"] == 0 and notes == before
    stats = enforce_directions(notes, LocalNoteIndex(notes), horizontal_profile=profile)
    seeded = len(fh.dense_horizontal_ids(before, profile))
    assert stats["dropped"] >= seeded
    horizontal_receipts = [r for r in stats["dropped_notes"] if r.get("horizontal_fast")]
    assert len(horizontal_receipts) == seeded


def test_no_profile_keeps_existing_behavior():
    from map_creation.v2_forward_postprocessing import repair_notes
    from map_creation.v2_forward_directions import enforce_directions
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = _horizontal_chart()
    before = [(n["id"], n["d"]) for n in notes if n["hand"] == 0 and n["time"] >= DENSE_START]
    out = repair_notes(notes, cap=lambda n: 9., rng=_ConstantDraw())
    assert "fast_horizontal" not in out
    assert [(n["id"], n["d"]) for n in notes if n["hand"] == 0 and n["time"] >= DENSE_START] == before
    violating = [_note(0, 1., 0, 0, 1, 0), _note(1, 1.5, 0, 0, 1, 0)]
    stats = enforce_directions(violating, LocalNoteIndex(violating), horizontal_profile=None)
    assert stats == {"attempted": 1, "proposals": 2, "changed": 1, "relocated": 0,
                     "dropped": 0, "dropped_notes": []}


def _style_horizontal_wins(monkeypatch):
    from map_creation import v2_forward_flow as flow

    def cost(note, *_args):
        if note["d"] in fh.HORIZONTAL:
            return (0., 0., 0., 0., 0.)
        if note["d"] == 0:
            return (5., 0., 0., 0., 0.)
        return (9., 0., 0., 0., 0.)

    monkeypatch.setattr(flow, "style_cost", cost)


def _single_pattern_note():
    return _note(0, 10., 0, 1, 1, 0)


def test_pattern_local_repair_skips_horizontals_for_dense_notes(monkeypatch):
    monkeypatch.setattr(config, "v2_pattern_flow", True)
    _style_horizontal_wins(monkeypatch)
    from map_creation import v2_forward_flow as flow
    from map_creation import v2_forward_patterns as patterns
    from map_creation.v2_forward_clearance import LocalNoteIndex

    notes = [_single_pattern_note()]
    context = flow.FlowContext(notes)
    note = notes[0]
    base = flow.style_cost(note, None, None, context.group(note))
    report = {"proposals": 0}
    assert patterns._repair_note(context, LocalNoteIndex(notes), lambda n: 99.,
                                 note, context.group(note), base, report)
    assert note["d"] in fh.HORIZONTAL

    notes = [_single_pattern_note()]
    context = flow.FlowContext(notes)
    context.dense_ids = frozenset({0})
    note = notes[0]
    base = flow.style_cost(note, None, None, context.group(note))
    report = {"proposals": 0}
    assert not patterns._repair_note(context, LocalNoteIndex(notes), lambda n: 99.,
                                     note, context.group(note), base, report)
    assert note["d"] == 0


def test_pattern_local_repair_still_allows_slow_horizontals(monkeypatch):
    monkeypatch.setattr(config, "v2_pattern_flow", True)
    _style_horizontal_wins(monkeypatch)
    from map_creation import v2_forward_flow as flow
    from map_creation import v2_forward_patterns as patterns
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = [_single_pattern_note()]
    context = flow.FlowContext(notes)
    context.dense_ids = frozenset({999})
    note = notes[0]
    base = flow.style_cost(note, None, None, context.group(note))
    report = {"proposals": 0}
    assert patterns._repair_note(context, LocalNoteIndex(notes), lambda n: 99.,
                                 note, context.group(note), base, report)
    assert note["d"] in fh.HORIZONTAL


def test_pattern_chunk_rejects_dense_horizontal():
    from map_creation import v2_forward_flow as flow
    from map_creation import v2_forward_patterns as patterns
    from map_creation.v2_forward_clearance import LocalNoteIndex
    notes = [_note(0, 0., 0, 1, 1, 2), _note(1, .3, 0, 1, 1, 3)]
    index = LocalNoteIndex(notes)
    context = flow.FlowContext(notes)
    context.dense_ids = frozenset({0})
    chunk = notes[:1]
    pre = patterns._prepare(context, index, chunk)
    report = {}
    assert patterns._check_chunk(context, index, lambda n: 99., chunk, pre,
                                 [(1, 1, 2)], True, report, "wave") is None
    assert report["rejections"] == {"wave:fast_horizontal": 1}


@pytest.mark.parametrize("pattern_flow", [False, True])
def test_repair_notes_leaves_no_dense_horizontals_both_branches(monkeypatch, pattern_flow):
    from map_creation.v2_forward_postprocessing import repair_notes
    from map_creation.v2_forward_directions import audit_directions
    monkeypatch.setattr(config, "v2_pattern_flow", pattern_flow)
    notes = _horizontal_chart()
    profile = fh.build_profile(notes, percentile=50.)
    count = len(notes)
    repair_notes(notes, cap=lambda n: 9., rng=_ConstantDraw(), horizontal_profile=profile)
    assert fh.dense_horizontal_ids(notes, profile) == []
    assert audit_directions(notes) == {"flow": [], "fast_counter": []}
    assert len(notes) == count


def _expansion_defaults(monkeypatch):
    for key, value in {"v2_playability_enabled": True, "v2_playability_reach": True,
                       "emphasize_beats_3": 1., "emphasize_beats_3_fact": 0.,
                       "emphasize_beats_2": 0., "emphasize_beats_2_fact": 0.,
                       "v2_speed_cap_scale": 0.}.items():
        monkeypatch.setattr(config, key, value)


def _dense_copy_state():
    notes = _horizontal_chart()
    copy = _note(200, 21.25, 0, 1, 0, 2, kind="copy", anchor_id=26)
    return {"notes": notes + [copy], "chains": []}


def test_expansion_rejects_dense_horizontal_copy(monkeypatch):
    _expansion_defaults(monkeypatch)
    from map_creation.v2_forward_expansion import validate_expansions
    valid = _dense_copy_state()
    assert validate_expansions(valid, None)["rejected_copies"] == 0

    state = _dense_copy_state()
    profile = fh.build_profile(state["notes"], percentile=50.)
    state[fh.STATE_KEY] = profile
    out = validate_expansions(state, None)
    assert out["rejected_copies"] == 1 and out["rejected_fast_horizontal"] == 1
    assert 200 not in {note["id"] for note in state["notes"]}


def test_expansion_keeps_slow_horizontal_copy_and_ignores_missing_profile(monkeypatch):
    _expansion_defaults(monkeypatch)
    from map_creation.v2_forward_expansion import validate_expansions

    def slow_state():
        notes = _dense_sparse_chart(hand0_sparse=[2, 3], hand0_dense=[0, 1])
        for note in notes:
            if note["hand"] == 0 and note["time"] < DENSE_START:
                note["x"] = 0 if note["d"] == 2 else 1
        copy = _note(200, 1.01, 0, 1, 0, 2, kind="copy", anchor_id=0)
        return {"notes": notes + [copy], "chains": []}

    state = slow_state()
    profile = fh.build_profile(state["notes"], percentile=50.)
    state[fh.STATE_KEY] = profile
    out = validate_expansions(state, None)
    assert out["rejected_copies"] == 0 and out["rejected_fast_horizontal"] == 0
    assert 200 in {note["id"] for note in state["notes"]}

    state = _dense_copy_state()
    out = validate_expansions(state, None)
    assert out["rejected_copies"] == 0
    assert "rejected_fast_horizontal" not in out
    assert 200 in {note["id"] for note in state["notes"]}


def test_emphasis_gate_rejects_dense_horizontal_copy(monkeypatch):
    _expansion_defaults(monkeypatch)
    from map_creation.v2_forward_expansion import _ForwardGate
    state = _dense_copy_state()
    proposed = [state["notes"].pop()]
    assert _ForwardGate(state, song=None, eps=.02).check(proposed) is None

    state = _dense_copy_state()
    proposed = [state["notes"].pop()]
    state[fh.STATE_KEY] = fh.build_profile(state["notes"], percentile=50.)
    assert _ForwardGate(state, song=None, eps=.02).check(proposed) == "fast_horizontal"


def _cleanup_run(repair, notes=None):
    from types import SimpleNamespace
    return SimpleNamespace(
        postprocessors=SimpleNamespace(repair_notes=repair),
        state={"notes": _horizontal_chart() if notes is None else notes, "chains": []},
        playability_mode="forward", rng=None, logger=None, candidates=[],
        audio_path=None, duration=30., result=SimpleNamespace(diagnostics={}))


def test_note_cleanup_builds_one_profile_and_passes_it(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_notes_onset_snap", True)
    monkeypatch.setattr(config, "v2_map_intro_no_notes_seconds", 1.5)
    seen = {}
    order = []

    def snap(notes, chains, audio_path, duration, logger=None):
        order.append(("snap", len(notes)))
        return {"edited": 0}

    def intro(notes, floor):
        before = len(notes)
        notes[:] = [note for note in notes if note["time"] >= floor]
        order.append(("intro", before - len(notes)))
        return before - len(notes)

    real_build = fh.build_profile

    def build(notes, percentile=None, window=fh.WINDOW_SECONDS):
        order.append(("profile", len(notes)))
        return real_build(notes, percentile=percentile, window=window)

    monkeypatch.setattr(fh, "build_profile", build)

    def repair(notes, *, rng=None, logger=None, horizontal_profile=None):
        order.append(("repair", len(notes)))
        seen["horizontal_profile"] = horizontal_profile
        return {"ok": True}

    run = _cleanup_run(repair)
    run.postprocessors.snap_note_times = snap
    run.postprocessors.apply_intro_floor = intro
    _note_cleanup(run)
    profile = run.state[fh.STATE_KEY]
    assert seen["horizontal_profile"] is profile
    assert [step for step, _count in order] == ["snap", "intro", "profile", "repair"]
    report = run.result.diagnostics["fast_horizontal"]
    assert report["active"] is True and report["percentile"] == 50.
    assert isinstance(report["seconds"], float)


def test_note_cleanup_percentile_100_builds_nothing(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_fast_horizontal_bps_percentile", 100.)

    def forbidden(notes, eps=None):
        raise AssertionError("percentile 100 must not collect swing events")

    monkeypatch.setattr(fh, "swing_event_times", forbidden)
    seen = {}

    def repair(notes, *, rng=None, logger=None, **kwargs):
        seen["kwargs"] = kwargs
        return {"ok": True}

    run = _cleanup_run(repair)
    _note_cleanup(run)
    assert fh.STATE_KEY not in run.state
    assert "horizontal_profile" not in seen["kwargs"]
    assert run.result.diagnostics["fast_horizontal"] == {"active": False}


@pytest.mark.parametrize("playability_enabled", [False, True])
def test_note_cleanup_does_not_scope_profile_into_search(monkeypatch, playability_enabled):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_playability_enabled", playability_enabled)

    def repair(notes, *, rng=None, logger=None, horizontal_profile=None):
        raise AssertionError("search mode must not run forward repair")

    run = _cleanup_run(repair)
    run.playability_mode = "search"
    _note_cleanup(run)
    assert fh.STATE_KEY not in run.state
    assert "fast_horizontal" not in run.result.diagnostics


def _final_dense_state():
    notes = _dense_sparse_chart(hand0_sparse=[0, 1], hand0_dense=[0, 1])
    for note in notes:
        note["kind"] = "retained"
    target = next(note for note in notes if note["id"] == 32)
    target["d"] = 2
    profile = fh.build_profile(notes, percentile=50.)
    direct = _note(200, target["time"] + .01, 0, 1, 2, 8,
                   kind="copy", anchor_id=32)
    transitive = _note(201, target["time"] + .01, 0, 2, 2, 8,
                       kind="copy", anchor_id=200)
    state = {"notes": notes + [direct, transitive],
             "chains": [{"id": 300, "anchor_id": 32, "time": target["time"],
                         "end_time": target["time"] + .3, "hand": 0, "x": 0, "y": 1,
                         "tx": 1, "ty": 1, "d": 2, "slices": 3}],
             "walls": [], "bombs": [],
             "arcs": [{"id": 400, "time": target["time"], "end_time": 22.32,
                       "hand": 0, "endpoint_ids": [32, 34], "gap": .36}],
             "lighting": []}
    if profile is not None:
        state[fh.STATE_KEY] = profile
    return state


def test_final_validation_drops_fast_horizontal_and_dependents():
    from map_creation.v2_pipeline import _validate_state
    state = _final_dense_state()
    findings = _validate_state(state, 30., playability_mode="forward")
    ids = {note["id"] for note in state["notes"]}
    assert not {32, 200, 201} & ids
    assert state["chains"] == [] and state["arcs"] == []
    assert findings["fast_horizontal_residual"] == 1
    assert findings["hard_dropped_final"] == 4


def test_final_validation_keeps_slow_horizontal_and_ignores_missing_profile():
    from map_creation.v2_pipeline import _validate_state

    def slow_state():
        notes = _dense_sparse_chart(hand0_sparse=[2, 3], hand0_dense=[1, 0])
        for note in notes:
            note["kind"] = "retained"
            if note["hand"] == 0 and note["time"] < DENSE_START:
                note["x"] = 1
        notes.append(_note(99, 20.5, 0, 0, 2, 8, kind="retained"))
        return {"notes": notes, "chains": [], "walls": [], "bombs": [],
                "arcs": [], "lighting": []}

    state = slow_state()
    profile = fh.build_profile(state["notes"], percentile=50.)
    state[fh.STATE_KEY] = profile
    findings = _validate_state(state, 30., playability_mode="forward")
    assert 0 in {note["id"] for note in state["notes"]}
    assert findings["fast_horizontal_residual"] == 0

    state = slow_state()
    findings = _validate_state(state, 30., playability_mode="forward")
    assert 0 in {note["id"] for note in state["notes"]}
    assert "fast_horizontal_residual" not in findings


def test_final_validation_uses_frozen_profile(monkeypatch):
    from map_creation.v2_pipeline import _validate_state

    def forbidden(notes, percentile=None, window=fh.WINDOW_SECONDS):
        raise AssertionError("final validation must reuse the frozen profile")

    state = _final_dense_state()
    monkeypatch.setattr(fh, "build_profile", forbidden)
    findings = _validate_state(state, 30., playability_mode="forward")
    assert 32 not in {note["id"] for note in state["notes"]}
    assert findings["fast_horizontal_residual"] == 1
