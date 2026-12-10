"""Production composition contracts with injected predictors, never training."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from map_creation.v2_pipeline import _atomic_expand, generate, infer_beats
from tools.config import config
from training.beat_models.contracts import CORE, FRAME_SECONDS, Song, frame_conditions, timing_window
from training.pipeline_v2.pipeline import dummy_predictors
from training.pipeline_v2.settings import preparation_settings


def audio_song(frames=1100):
    duration = frames / 100
    bins = int(np.ceil(duration))
    return Song("audio-only", {"duration": duration, "bpm": 120.},
                {"features": np.zeros((frames, 82), np.float32),
                 "coarse_features": np.zeros((bins, 82), np.float32),
                 "frame_times": np.arange(frames, dtype=np.float64) / 100,
                 "bin_durations": np.minimum(1., duration - np.arange(bins)).astype(np.float32)})


def vocabulary():
    return {"multiplier": [{"kind": "none"}, {"kind": "copies", "copies": [{"dx": 0, "dy": -1, "dt": .05}]}],
            "walls": [{"kind": "none"}, {"kind": "wall", "x": 0, "y": 0, "width": 1, "height": 3}],
            "lighting": [{"type": 0, "value": 1}, {"type": 1, "value": 2}]}


class Timing:
    status = "dummy"

    def __init__(self):
        self.batches = []

    def __call__(self, inputs):
        batch = len(inputs["audio"])
        self.batches.append(batch)
        values = np.zeros((batch, CORE, 3), np.float32)
        values[..., 0] = 1
        values[:, 50, 0] = 0
        values[:, 50, 2] = 1
        return {"counts": values}


def lighting(times, encoder):
    """Injected retained-lighting boundary; decoder parity has dedicated tests."""
    return ([{"time": float(time), "type": 0, "value": 2000000804} for time in times],
            {"backend": "v1", "queries": len(times)})


def processors():
    def timing(song, beats, audio_path, logger=None):
        return [{"time": float(time), "count": int(beats["counts"][frame])}
                for frame, time in zip(beats["event_frames"], beats["event_times"])], {}

    def notes(values, event_times, logger=None):
        return values, {}

    def validate(state, song, logger=None, **_ignored):
        return {}

    return SimpleNamespace(postprocess_timing=timing, postprocess_notes=notes,
                           validate_expansions=validate, validate_hazards=validate, validate_arcs=validate)


def test_timing_windows_are_target_free_and_batching_preserves_tails():
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    sequential, batched = Timing(), Timing()
    predictors["timing"] = sequential
    first = infer_beats(song, 4., predictors, batch_size=1)
    predictors["timing"] = batched
    second = infer_beats(song, 4., predictors, batch_size=2)
    assert sequential.batches == [1, 1, 1]
    assert batched.batches == [2, 1]
    np.testing.assert_array_equal(first["counts"], second["counts"])
    window, valid = timing_window(song, second["conditions"], 1024)
    assert valid.sum() == 76
    assert window["audio"].shape == (1, 1020, 82)
    assert set(song.arrays) == {"features", "coarse_features", "frame_times", "bin_durations"}


def test_timing_event_bias_adds_borderline_events(monkeypatch):
    # Borderline frames (0.38, 0.32, 0.30) stay silent under pure argmax; a
    # 0.10 bias on the event classes flips class 1 into an event without
    # mutating the probabilities kept for diagnostics.
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)

    class Borderline:
        status = "dummy"

        def __call__(self, inputs):
            batch = len(inputs["audio"])
            values = np.zeros((batch, CORE, 3), np.float32)
            values[...] = [.38, .32, .30]
            return {"counts": values}

    predictors["timing"] = Borderline()
    monkeypatch.setattr(config, "v2_timing_event_bias", 0.)
    silent = infer_beats(song, 4., predictors)
    monkeypatch.setattr(config, "v2_timing_event_bias", .1)
    biased = infer_beats(song, 4., predictors)
    assert not silent["counts"].any()
    assert len(silent["event_frames"]) < len(biased["event_frames"]) == 1100
    np.testing.assert_array_equal(silent["frame_probabilities"], biased["frame_probabilities"])
    assert (biased["frame_probabilities"].argmax(axis=-1) == 0).all()


def test_timing_event_bias_preserves_zero_density(monkeypatch):
    # conditioning_nps == 0 leaves probabilities at (1, 0, 0): any bias < 1
    # keeps class 0 ahead, so zero requested NPS still produces no events.
    monkeypatch.setattr(config, "v2_timing_event_bias", .9)
    predictors = dummy_predictors(vocabulary())
    predictors["timing"] = lambda inputs: pytest.fail("zero density must skip timing")
    beats = infer_beats(audio_song(), 0., predictors)
    assert beats["conditioning_nps"] == 0
    assert len(beats["event_frames"]) == 0


@pytest.mark.parametrize("bias", [-.01, 1., 1.5, float("nan"), True, "0.1"])
def test_timing_event_bias_rejects_out_of_range(monkeypatch, bias):
    monkeypatch.setattr(config, "v2_timing_event_bias", bias)
    with pytest.raises(ValueError, match="v2_timing_event_bias"):
        infer_beats(audio_song(), 4., dummy_predictors(vocabulary()))


def test_production_pipeline_uses_only_audio_and_keeps_all_output_families(monkeypatch):
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_walls_heuristic", False)  # model decode: exercises the hazards stage
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    calls = []
    predictors["lighting"] = lambda inputs: pytest.fail("Production must use v1 lighting")

    def encoder(times):
        calls.append(np.asarray(times).copy())
        return np.zeros((len(times), 16), np.float32)

    settings = preparation_settings()
    settings.pop("stage_policies", None)  # Exercise the retained legacy decoder.
    settings["hazard_feasibility_input"] = False
    settings["schedule"]["arc_max_gap_seconds"] = 6.
    result = generate(song, 4., predictors, encoder, settings, vocab,
                      lighting_generator=lighting, postprocessors=processors(), random_factor=0, logger=lambda message: None)
    assert result.status == "dummy"
    assert result.diagnostics["export_ready"]
    assert result.stages["lighting"]["backend"] == "v1"
    np.testing.assert_array_equal([event["time"] for event in result.state["lighting"]],
                                  result.state["event_times"])
    assert set(result.stages) == {"intensity", "timing", "positions", "arrows", "multiplier", "hazards", "arcs", "lighting"}
    assert all(result.state[family] for family in ("notes", "walls", "bombs", "arcs", "lighting"))
    assert result.stages["multiplier"]["added_notes"] > 0
    assert any(len(query) > 1 for query in calls)
    assert "_tracks" not in result.state and "_occupancy" not in result.state
    assert result.review_stops == []


def test_heuristic_walls_fill_only_note_free_lane_spans():
    from map_creation.v2_pipeline import _heuristic_wall_candidates

    events = np.asarray([0., 1., 2., 6., 7.])
    notes = [{"time": float(time), "x": lane, "y": 1, "hand": 0, "d": 0}
             for time in events for lane in (0, 1)]
    walls = _heuristic_wall_candidates(notes, events)
    assert len(walls) == 1
    wall = walls[0]
    assert wall["kind"] == "wall" and wall["x"] == 0 and wall["width"] == 1
    assert 0 <= wall["y"] <= 2 and 1 <= wall["height"] <= 5
    assert 2. < wall["time"] < wall["end_time"] < 6.
    # Off-grid notes (snapped times, multiplier copies) anchor their own
    # groups: the free span must split around the shifted note instead of
    # spanning across it.
    shifted = notes + [dict(notes[0], time=3.3)]
    walls = _heuristic_wall_candidates(shifted, events)
    assert len(walls) == 2
    assert all(wall["end_time"] <= 3.3 or wall["time"] >= 3.3 for wall in walls)
    assert not any(wall["time"] < 3.3 < wall["end_time"] for wall in walls)
    # Dense streams and empty inputs leave no span for obstacles.
    dense = [{"time": float(time), "x": lane, "y": 1, "hand": 0, "d": 0}
             for time in np.arange(0., 7.) for lane in (0, 1, 2, 3)]
    assert _heuristic_wall_candidates(dense, np.arange(0., 7.)) == []
    assert _heuristic_wall_candidates([], events) == []


def test_validate_hazards_rejects_walls_overlapping_note_swings():
    from map_creation.v2_postprocessing import validate_hazards

    song = audio_song()
    wall = {"kind": "wall", "x": 0, "y": 1, "width": 1, "height": 1,
            "time": 1.8, "end_time": 2.2}
    note = {"time": 2.0, "x": 1, "y": 1, "hand": 0, "d": 3, "id": 0}
    # A horizontal cut sweeps the whole row: the note centre sits outside the
    # wall but its swing crosses it — rejected like the bomb rule.
    state = {"notes": [dict(note)], "chains": [], "walls": [dict(wall)], "bombs": []}
    out = validate_hazards(state, song)
    assert state["walls"] == [] and out["rejected_walls"] == 1
    # A dot at the same cell sweeps nothing — the wall stays.
    state = {"notes": [dict(note, d=8)], "chains": [], "walls": [dict(wall)], "bombs": []}
    validate_hazards(state, song)
    assert len(state["walls"]) == 1
    # A vertical cut sweeps the other column — the wall stays.
    state = {"notes": [dict(note, d=0)], "chains": [], "walls": [dict(wall)], "bombs": []}
    validate_hazards(state, song)
    assert len(state["walls"]) == 1


@pytest.fixture
def pattern_wall_settings(monkeypatch):
    settings = {
        "v2_pattern_obstacles": True, "v2_pattern_flow": True,
        "v2_note_postprocessing_mode": "forward", "v2_playability_enabled": True,
        "v2_playability_priority": True, "v2_playability_reach": True,
        "v2_cleanup_note_heuristics": False, "v2_walls_heuristic": True,
        "add_obstacle_flag": True, "add_bombs_flag": False,
        "min_time_diff": .02, "obstacle_time_gap": [.3, .8],
        "obstacle_min_duration": .1, "sporty_obstacles": False,
        "v2_map_intro_no_hazards_seconds": 1.,
    }
    for key, value in settings.items():
        monkeypatch.setattr(config, key, value, raising=False)


def _pattern_wall_notes(count=8, start=2.):
    return [{"id": i, "time": start + .15 * i, "hand": i % 2, "x": 1,
             "y": 0, "d": 8, "kind": "retained"} for i in range(count)]


def test_pattern_walls_two_regular_pulses_and_anchored_groups(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    notes = _pattern_wall_notes()
    notes.append(dict(notes[0], id=20, hand=1, time=2.015))
    before = deepcopy(notes)
    walls, diag = pattern_wall_candidates(list(reversed(notes)))
    assert diag == {"windows": 1, "proposed": 2}
    assert walls == [
        dict(kind="wall", pattern="flow_edge_accent", x=lane, y=2, width=1,
             height=1, time=time, end_time=time + .125)
        for lane, time in ((0, 2.), (3, 2.6))]
    assert notes == before


def test_pattern_walls_short_and_irregular_streams(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    assert pattern_wall_candidates(_pattern_wall_notes(7)) == (
        [], {"windows": 0, "proposed": 0})
    notes = _pattern_wall_notes()
    notes[4]["time"] += .08
    assert pattern_wall_candidates(notes) == ([], {"windows": 0, "proposed": 0})


def test_pattern_wall_groups_are_anchored_not_transitive(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    notes = _pattern_wall_notes()
    notes.extend([dict(notes[0], id=20, time=2.015),
                  dict(notes[0], id=21, time=2.03)])
    assert pattern_wall_candidates(notes) == ([], {"windows": 0, "proposed": 0})


def test_pattern_wall_duration_respects_configured_minimum(pattern_wall_settings, monkeypatch):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    monkeypatch.setattr(config, "obstacle_min_duration", .3)
    walls, diag = pattern_wall_candidates(_pattern_wall_notes())
    assert diag["proposed"] == 2
    assert all(wall["end_time"] - wall["time"] == pytest.approx(.300001)
               for wall in walls)


def test_pattern_wall_cooldown_allows_exact_four_seconds(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    notes = _pattern_wall_notes()
    notes += [dict(note, id=note["id"] + 10, time=note["time"] + 4.)
              for note in notes]
    walls, diag = pattern_wall_candidates(notes)
    assert diag == {"windows": 2, "proposed": 4}
    assert [wall["time"] for wall in walls] == pytest.approx([2., 2.6, 6., 6.6])


@pytest.mark.parametrize("blocked_lane", [0, 3])
def test_pattern_walls_select_clear_mirrored_side(pattern_wall_settings, blocked_lane):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    notes = _pattern_wall_notes()
    pulse = 0 if blocked_lane == 0 else 4
    notes.append(dict(notes[pulse], id=99, x=blocked_lane, y=2))
    walls, diag = pattern_wall_candidates(notes)
    wall = next(wall for wall in walls if wall["time"] == notes[pulse]["time"])
    assert wall["x"] == 3 - blocked_lane
    assert diag["proposed"] == len(walls)


def test_pattern_wall_clearance_includes_whole_swing(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    from map_creation.v2_postprocessing import _swing_cells, _wall_contains
    notes = _pattern_wall_notes()
    swing = dict(notes[0], id=99, x=1, y=2, d=2)
    notes.append(swing)
    walls, _ = pattern_wall_candidates(notes)
    first = next(wall for wall in walls if wall["time"] == 2.)
    probe = dict(first, x=0)
    assert not _wall_contains(probe, swing)
    assert any(_wall_contains(probe, cell) for cell in _swing_cells(swing))
    assert first["x"] == 3


def test_pattern_wall_cooldown_counts_blocked_windows(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    notes = _pattern_wall_notes(40)
    notes.extend([dict(notes[pulse], id=100 + 4 * pulse + x, x=x, y=2)
                  for pulse in (0, 4) for x in (0, 3)])
    before = deepcopy(notes)
    walls, diag = pattern_wall_candidates(notes)
    assert diag == {"windows": 2, "proposed": 2}
    assert [w["time"] for w in walls] == pytest.approx([6.8, 7.4])
    assert notes == before


@pytest.mark.parametrize(("key", "value"), [
    ("v2_pattern_obstacles", False), ("v2_pattern_flow", False),
    ("v2_note_postprocessing_mode", "search"), ("v2_playability_enabled", False),
    ("v2_walls_heuristic", False), ("add_obstacle_flag", False),
])
def test_pattern_walls_flags_off(pattern_wall_settings, monkeypatch, key, value):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    monkeypatch.setattr(config, key, value)
    assert pattern_wall_candidates(_pattern_wall_notes()) == (
        [], {"windows": 0, "proposed": 0})


def test_pattern_wall_final_validation_chain_and_serialization(pattern_wall_settings):
    from map_creation.v2_forward_obstacles import pattern_wall_candidates
    from map_creation.v2_export import serialize_beatmap
    from map_creation.v2_postprocessing import validate_hazards
    notes = _pattern_wall_notes()
    before = deepcopy(notes)
    walls, _ = pattern_wall_candidates(notes)
    chain = {"id": 50, "anchor_id": 0, "time": 2., "end_time": 2.4,
             "hand": 0, "x": 1, "y": 0, "tx": 0, "ty": 2, "d": 8, "slices": 4}
    state = {"notes": notes, "chains": [chain], "walls": walls, "bombs": []}
    findings = validate_hazards(state, audio_song())
    assert findings["rejected_walls"] == 1
    assert [wall["x"] for wall in state["walls"]] == [3]
    assert notes == before
    serialized, _ = serialize_beatmap(dict(state, chains=[]), bpm=120.)
    assert serialized["obstacles"] == [
        {"b": 5.2, "d": .25, "x": 3, "y": 2, "w": 1, "h": 1}]


def test_pattern_wall_hazard_stage_reports_raw_and_accepted(pattern_wall_settings, monkeypatch):
    from map_creation import v2_postprocessing
    from map_creation.v2_pipeline import _hazards_stage, _heuristic_wall_candidates
    notes = _pattern_wall_notes()
    before = deepcopy(notes)
    times = np.array([note["time"] for note in notes])
    legacy = _heuristic_wall_candidates(notes, times)
    state = {"notes": notes, "chains": [], "walls": [], "bombs": [],
             "event_times": times}
    result = SimpleNamespace(diagnostics={}, stages={})
    run = SimpleNamespace(state=state, song=audio_song(), logger=None,
                          rng=np.random.default_rng(0), raw={}, result=result,
                          postprocessors=v2_postprocessing)
    _hazards_stage(run)
    diag = result.diagnostics["pattern_obstacles"]
    assert diag["windows"] == 1 and diag["proposed"] == 2
    assert run.raw["wall_proposals"] == len(legacy) + diag["proposed"]
    assert diag["accepted"] == sum(
        wall.get("pattern") == "flow_edge_accent" for wall in state["walls"])
    assert diag["accepted"] == 2
    assert notes == before
    monkeypatch.setattr(config, "v2_pattern_obstacles", False)
    run.state = {"notes": deepcopy(notes), "chains": [], "walls": [], "bombs": [],
                 "event_times": times}
    run.raw = {}
    run.result = SimpleNamespace(diagnostics={}, stages={})
    _hazards_stage(run)
    assert run.result.diagnostics["pattern_obstacles"] == {
        "windows": 0, "proposed": 0, "accepted": 0}
    assert run.raw["wall_proposals"] == len(legacy)


def test_heuristic_walls_bypass_the_hazards_predictor(monkeypatch):
    monkeypatch.setattr(config, "v2_walls_heuristic", True)
    monkeypatch.setattr(config, "v2_bombs_prob", 0.)  # no bomb proposals
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    del predictors["hazards"]  # any lookup would raise — proves the model is unused
    settings = preparation_settings()
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      settings, vocab, lighting_generator=lighting, postprocessors=processors(),
                      random_factor=0, logger=lambda message: None)
    assert result.stages["hazards"]["mode"] == "heuristic"
    assert result.state["bombs"] == []
    assert result.diagnostics["raw_decisions"]["wall_proposals"] == len(result.state["walls"])
    assert all(wall["kind"] == "wall" and 0 <= wall["x"] < 4 and 0 <= wall["y"] <= 4
               and wall["width"] >= 1 and wall["height"] >= 1
               and 0 <= wall["time"] < wall["end_time"] for wall in result.state["walls"])
    raw, final = result.diagnostics["raw_decisions"], result.diagnostics["final_counts"]
    assert raw["position_events"] == 3 and raw["position_notes"] == raw["arrow_notes"] == 6
    assert raw["multiplier_non_none"] == final["learned_copies"] == 3
    assert raw["wall_proposals"] == final["walls"]
    assert raw["bomb_proposals"] == final["bombs"]
    assert raw["arc_attachments"] == final["arcs"]
    assert raw["lighting_commands"] == final["lighting_events"]
    assert final["colored_notes"] == 9 and final["unique_onsets"] == 6
    assert result.state["raw_model_notes"].shape == (6, 6)
    assert not result.state["raw_model_notes"].dtype.hasobject


def test_heuristic_arc_candidates_pair_adjacent_same_hand_notes():
    from map_creation.v2_pipeline import _heuristic_arc_candidates

    notes = [{"id": 0, "time": 1., "hand": 0, "x": 0, "y": 0, "d": 8},
             {"id": 1, "time": 2., "hand": 0, "x": 1, "y": 1, "d": 0},
             {"id": 2, "time": 3., "hand": 0, "x": 2, "y": 0, "d": 1},
             {"id": 3, "time": 1.5, "hand": 1, "x": 3, "y": 2, "d": 4},
             {"id": 4, "time": 3., "hand": 1, "x": 0, "y": 2, "d": 5}]
    candidates = _heuristic_arc_candidates(notes, 1.25)
    assert [(c["endpoint_ids"], round(c["gap"], 10)) for c in candidates] == [
        ([0], .7), ([3], 1.05), ([0, 1], 1.), ([3, 4], 1.5), ([1, 2], 1.)]
    turbo = candidates[0]
    assert turbo["synthetic_head"] == {"x": 0, "y": 0, "d": 8}
    assert turbo["time"] == pytest.approx(.3) and turbo["end_time"] == 1.
    assert turbo["anchor_mode"] == 1 and candidates[1]["anchor_mode"] == 1
    assert all(c["kind"] == "arc" and c["mu"] == c["tmu"] == 1.25
               and (c["anchor_mode"] == (1 if "synthetic_head" in c else 0))
               for c in candidates)
    same_time = [{"id": 0, "time": 1., "hand": 0, "x": 0, "y": 0, "d": 8},
                 {"id": 1, "time": 1., "hand": 0, "x": 1, "y": 0, "d": 8}]
    assert _heuristic_arc_candidates(same_time, 1.)[0]["endpoint_ids"] == [0]
    assert all("synthetic_head" in c for c in _heuristic_arc_candidates(same_time, 1.))


def test_heuristic_arcs_skip_the_model_and_validate_with_legacy_gap(monkeypatch):
    monkeypatch.setattr(config, "v2_arcs_heuristic", True)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    predictors["lighting"] = lambda inputs: pytest.fail("Production must use v1 lighting")
    predictors["arcs"] = lambda inputs: pytest.fail("Heuristic arcs never query the model")
    hooks = processors()
    seen = {}

    def validate(state, song, logger=None, settings=None, probability=None):
        seen["settings"] = settings
        return {}

    hooks.validate_arcs = validate
    settings = preparation_settings()
    settings["hazard_feasibility_input"] = False
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      settings, vocab, lighting_generator=lighting, postprocessors=hooks,
                      random_factor=0, logger=lambda message: None)
    assert result.stages["arcs"]["mode"] == "heuristic"
    assert seen["settings"] == {"stage_policies": {}}
    assert result.diagnostics["raw_decisions"]["arc_attachments"] == len(result.state["arcs"])
    assert all(arc["mu"] == arc["tmu"] == config.slider_radius_multiplier
               and len(arc["endpoint_ids"]) == (1 if "synthetic_head" in arc else 2)
               for arc in result.state["arcs"])


@pytest.mark.parametrize("repaired_contract", [False, True])
def test_intensity_adjustment_conditions_timing_and_all_downstream_stages(monkeypatch, repaired_contract):
    from map_creation import v2_pipeline
    from training.pipeline_v2 import contracts

    monkeypatch.setattr(config, "v2_intensity_scale", 1.5)
    monkeypatch.setattr(config, "v2_intensity_adjustment_strength", .8)
    monkeypatch.setattr(config, "v2_arcs_heuristic", False)  # model decode: exercises arcs build_inputs
    monkeypatch.setattr(config, "v2_walls_heuristic", False)  # model decode: exercises hazards build_inputs
    base, vocab = audio_song(), vocabulary()
    predictors, timing = dummy_predictors(vocab), Timing()
    shares = np.arange(1, len(base.arrays["bin_durations"]) + 1, dtype=np.float32)
    shares /= shares.sum()
    predictors["intensity"] = lambda inputs: {"shares": shares[None]}
    windows, stages = [], set()

    def predict_timing(inputs):
        windows.append(inputs["conditions"].copy())
        return timing(inputs)

    original = v2_pipeline.build_inputs

    def build(stage, song, state, candidate, *args, **kwargs):
        inputs = original(stage, song, state, candidate, *args, **kwargs)
        frame = min(int(np.floor(candidate["time"] / FRAME_SECONDS + .5)), len(state["conditions"]) - 1)
        np.testing.assert_allclose(inputs["conditions"][0, 2:], state["conditions"][frame], rtol=1e-6)
        assert state["requested_nps"] == 4.
        assert state["conditioning_nps"] == pytest.approx(5.6)
        stages.add(stage)
        return inputs

    predictors["timing"] = predict_timing
    monkeypatch.setattr(v2_pipeline, "build_inputs", build)
    monkeypatch.setattr(contracts, "build_inputs", build)
    settings = preparation_settings()
    settings["schedule"]["arc_max_gap_seconds"] = 6.
    if repaired_contract:
        settings["stage_policies"]["arcs"]["max_gap_seconds"] = 6.
    else:
        settings.pop("stage_policies", None)
        settings["hazard_feasibility_input"] = False
    result = generate(base, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      settings, vocab, lighting_generator=lighting, postprocessors=processors(),
                      random_factor=0, logger=lambda message: None)
    assert stages == {"positions", "arrows", "multiplier", "hazards", "arcs"}
    np.testing.assert_array_equal(result.state["raw_intensity"], shares)
    expected = frame_conditions(base, result.state["intensity"], 5.6)
    np.testing.assert_allclose(result.state["conditions"], expected, rtol=1e-6)
    np.testing.assert_allclose(windows[0], np.concatenate([timing_window(base, expected, start)[0]["conditions"]
                                                        for start in range(0, 1100, CORE)]), rtol=1e-6)
    assert result.diagnostics["intensity_postprocessing"]["scale"] == 1.5
    assert result.diagnostics["requested_retained_nps"] == 4.


def test_rejected_expansion_is_atomic_and_does_not_mutate_anchor():
    anchor = {"id": 4, "time": 1., "hand": 0, "x": 0, "y": 2, "d": 1, "kind": "retained"}
    state = {"notes": [anchor], "chains": []}
    original, rejected = deepcopy(state), []
    template = {"kind": "copies", "copies": [{"dx": 1, "dy": 0, "dt": 0}, {"dx": -1, "dy": 0, "dt": 0}]}
    assert not _atomic_expand(state, anchor, template, 10., rejected)
    assert state == original and rejected
    assert not _atomic_expand(state, anchor, {"kind": "copies", "copies": [{"dx": 0, "dy": 0, "dt": 0}]}, 10., rejected)
    assert state == original


def test_single_mode_cannot_be_undone_by_multiplier(monkeypatch):
    monkeypatch.setattr(config, "single_notes_only_flag", True)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=processors(), random_factor=0,
                      logger=lambda message: None)
    assert not result.state["chains"]
    assert not any(note["kind"] == "copy" for note in result.state["notes"])
    assert result.diagnostics["raw_decisions"]["multiplier_non_none"] == 3
    assert result.diagnostics["final_counts"]["learned_copies"] == 0


def test_multiplier_histories_record_rejected_outputs_as_none(monkeypatch):
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    seen = []

    class Multiplier:
        status = "dummy"

        def __call__(self, inputs):
            seen.append(inputs["history"][0][inputs["history_mask"][0]].copy())
            return {"red": np.array([[0., 1.]], np.float32), "blue": np.array([[1., 0.]], np.float32)}

    predictors["multiplier"] = Multiplier()
    hooks = processors()

    def reject(state, song, logger=None):
        state["notes"] = [note for note in state["notes"] if note.get("kind") != "copy"]
        return {}

    hooks.validate_expansions = reject
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=hooks, random_factor=0,
                      logger=lambda message: None)
    assert len(seen) == 3
    assert (seen[1][-1] == [0, 0]).all()
    assert not any(note["kind"] == "copy" for note in result.state["notes"])
    assert len(result.diagnostics["rejected_expansions"]) == 3
    assert result.diagnostics["raw_decisions"]["multiplier_non_none"] == 3
    assert result.diagnostics["final_counts"]["learned_copies"] == 0


def test_raw_hazard_and_arc_choices_survive_clearance_rejection_in_diagnostics(monkeypatch):
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_walls_heuristic", False)  # model decode: raw proposals come from predictors
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    settings = preparation_settings()
    settings.pop("stage_policies", None)  # Exercise the retained legacy decoder.
    settings["hazard_feasibility_input"] = False
    settings["schedule"]["arc_max_gap_seconds"] = 6.
    hooks = processors()

    def reject_hazards(state, song, logger=None, **_ignored):
        counts = {"rejected_walls": len(state["walls"]), "rejected_bombs": len(state["bombs"])}
        state["walls"], state["bombs"] = [], []
        return counts

    def reject_arcs(state, song, logger=None, **_ignored):
        count = len(state["arcs"])
        state["arcs"] = []
        return {"rejected_arcs": count}

    hooks.validate_hazards, hooks.validate_arcs = reject_hazards, reject_arcs
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      settings, vocab, lighting_generator=lighting, postprocessors=hooks, random_factor=0, logger=lambda message: None)
    raw, final = result.diagnostics["raw_decisions"], result.diagnostics["final_counts"]
    assert raw["wall_proposals"] > 0 and raw["bomb_proposals"] > 0 and raw["arc_attachments"] > 0
    assert final["walls"] == final["bombs"] == final["arcs"] == 0
    assert result.diagnostics["hazard_clearance"]["rejected_walls"] == raw["wall_proposals"]
    assert result.diagnostics["hazard_clearance"]["rejected_bombs"] == raw["bomb_proposals"]
    assert result.diagnostics["arc_clearance"]["rejected_arcs"] == raw["arc_attachments"]


@pytest.mark.parametrize("nps", [-1., float("nan"), True])
def test_invalid_density_is_rejected(nps):
    with pytest.raises(ValueError, match="NPS"):
        generate(audio_song(), nps, {}, None, preparation_settings(), vocabulary(), lighting_generator=lighting, postprocessors=processors())


def test_sampled_position_decode_preserves_count_and_cells():
    from map_creation.v2_pipeline import _decode_positions_sampled
    outputs = {"red": np.array([[.6, .05, .05, .05, .05, .05, .05, .05, .05, .0, .0, .0, .0]], np.float32),
               "blue": np.array([[.4, .0, .0, .0, .0, .0, .0, .0, .0, .0, .0, .5, .1]], np.float32)}
    rng = np.random.default_rng(5)
    singles = [_decode_positions_sampled(outputs, 1, .9, rng) for _ in range(400)]
    assert all((red == 0) != (blue == 0) for red, blue in singles)
    assert all(1 <= max(red, blue) <= 12 for red, blue in singles)
    assert len(set(singles)) > 2  # non-degenerate sampling explores the tail
    doubles = [_decode_positions_sampled(outputs, 2, .9, rng) for _ in range(200)]
    assert all(1 <= red <= 12 and 1 <= blue <= 12 for red, blue in doubles)
    argmaxed = [_decode_positions_sampled(outputs, 1, 0, rng) for _ in range(10)]
    assert len(set(argmaxed)) == 1  # zero temperature keeps the argmax contract


def test_note_sampling_flows_through_generate():
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    predictors["lighting"] = lambda inputs: pytest.fail("Production must use v1 lighting")
    settings = preparation_settings()
    settings.pop("stage_policies", None)
    settings["hazard_feasibility_input"] = False
    settings["schedule"]["arc_max_gap_seconds"] = 6.
    settings["note_sample_temperature"] = 0.9
    counts = {}
    for seed in range(6):
        result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                          settings, vocab, lighting_generator=lighting, postprocessors=processors(),
                          random_factor=0, rng=np.random.default_rng(seed), logger=lambda message: None)
        assert result.diagnostics["note_sample_temperature"] == 0.9
        retained = [note for note in result.state["notes"] if note.get("kind") == "retained"]
        assert len(retained) == result.diagnostics["raw_decisions"]["position_notes"]
        for note in retained:
            assert 0 <= note["x"] < 4 and 0 <= note["y"] < 3 and 0 <= note["d"] <= 8
        counts[tuple((note["x"], note["y"]) for note in result.state["notes"])] = 1
    assert result.status == "dummy"


def _note(note_id, time, hand, direction, kind="heuristic"):
    return {"id": note_id, "time": time, "hand": hand, "x": 1, "y": 1,
            "d": direction, "kind": kind}


def test_same_direction_recut_flips_repeat():
    from map_creation.v2_postprocessing import recut_same_direction_notes, _step_distance
    notes = [_note(0, 0., 0, 1), _note(1, .2, 0, 1), _note(2, .4, 0, 1),
             _note(3, .2, 1, 0), _note(4, .4, 1, 0)]
    flipped = recut_same_direction_notes(notes)
    assert flipped == 2
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 3
    assert _step_distance(notes[1]["d"], notes[2]["d"]) >= 3
    assert _step_distance(notes[3]["d"], notes[4]["d"]) >= 3


def test_same_direction_recut_handles_near_repeats_and_exemptions(monkeypatch):
    from map_creation.v2_postprocessing import recut_same_direction_notes, _step_distance
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    monkeypatch.setattr(config, "v2_flow_min_turn_steps", 3)
    # 45° neighbour repeats violate the ≥135° rule for far-apart notes
    notes = [_note(0, 0., 0, 1), _note(1, .5, 0, 6)]
    assert recut_same_direction_notes(notes) == 1
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 3
    # 90° changes are still too hectic for separated notes under the strict
    # rule, at one cell or with two-cell travel
    notes = [_note(0, 0., 0, 1), _note(1, .5, 0, 2)]
    assert recut_same_direction_notes(notes) == 1
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 3
    notes = [_note(0, 0., 0, 1), _note(1, .5, 0, 2)]
    notes[1]["x"], notes[1]["y"] = 3, 1
    assert recut_same_direction_notes(notes) == 1
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 3
    # v2_flow_min_turn_steps <= 2 restores the legacy rule: 90° is allowed
    # when the hand travels at least two cells
    monkeypatch.setattr(config, "v2_flow_min_turn_steps", 2)
    notes = [_note(0, 0., 0, 1), _note(1, .5, 0, 2)]
    notes[1]["x"], notes[1]["y"] = 3, 1
    assert recut_same_direction_notes(notes) == 0
    # 135° changes are fine as-is
    notes = [_note(0, 0., 0, 1), _note(1, .5, 0, 4)]
    assert recut_same_direction_notes(notes) == 0
    # near-simultaneous notes share one stroke and keep the direction
    notes = [_note(0, 0., 0, 1), _note(1, .05, 0, 1)]
    assert recut_same_direction_notes(notes) == 0
    # dots may repeat freely
    notes = [_note(0, 0., 0, 8), _note(1, .5, 0, 8)]
    assert recut_same_direction_notes(notes) == 0
    # a same-cell dot is hit by the return swing: down → dot → down is legal
    notes = [_note(0, 0., 0, 1), _note(1, .2, 0, 8), _note(2, .4, 0, 1)]
    assert recut_same_direction_notes(notes) == 0
    assert notes[1]["d"] == 8
    # a dot in the continuation zone continues the stroke: down → dot → down repeats
    notes = [_note(0, 0., 0, 1), _note(1, .2, 0, 8), _note(2, .4, 0, 1)]
    notes[0]["y"], notes[1]["y"] = 2, 0
    assert recut_same_direction_notes(notes) == 1
    assert notes[1]["d"] == 8 and _step_distance(notes[0]["d"], notes[2]["d"]) >= 3


def test_same_direction_recut_protects_retained():
    from map_creation.v2_postprocessing import recut_same_direction_notes, _step_distance
    # retained note preceded by same-direction copy: recut the earlier note
    notes = [_note(0, 0., 0, 4, kind="copy"), _note(1, .2, 0, 4, kind="retained")]
    assert recut_same_direction_notes(notes) == 1
    assert notes[1]["d"] == 4 and _step_distance(notes[0]["d"], 4) >= 3
    # retained/retained pairs are contract-fixed and left alone
    notes = [_note(0, 0., 0, 1, kind="retained"), _note(1, .2, 0, 1, kind="retained")]
    assert recut_same_direction_notes(notes) == 0
    assert notes[1]["d"] == 1
    # unprotected mode recuts the later note unconditionally
    assert recut_same_direction_notes(notes, protect_retained=False) == 1
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 3


def test_same_direction_recut_syncs_chain_heads():
    from map_creation.v2_postprocessing import recut_same_direction_notes
    notes = [_note(0, 0., 0, 2, kind="copy"), _note(1, .2, 0, 2, kind="copy")]
    chain = {"anchor_id": 1, "d": 2}
    assert recut_same_direction_notes(notes, chains=[chain]) == 1
    assert notes[1]["d"] == chain["d"] and notes[1]["d"] != 2


def test_simultaneous_same_cell_is_resolved():
    from map_creation.v2_postprocessing import clearance_violations, enforce_note_flow_and_clearance
    # different-hand notes on one cell at one timestep are physically impossible
    notes = [_note(0, .5, 0, 1), _note(1, .5, 1, 0)]
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes)["same_cell_pairs"] == 0
    assert len(notes) == 2 and stats["cell_relocated"] == 1
    # the same-hand duplicate is dropped outright
    notes = [_note(0, .5, 0, 1), _note(1, .5, 0, 0)]
    stats = enforce_note_flow_and_clearance(notes)
    assert len(notes) == 1 and stats["cell_dropped"] == 1


def test_swing_into_other_hand_is_resolved():
    from map_creation.v2_postprocessing import clearance_violations, enforce_note_flow_and_clearance
    # left cuts into the simultaneous right note's approach cell: recut or relocate
    notes = [_note(0, .5, 0, 2), _note(1, .5, 1, 0)]
    notes[1]["x"], notes[1]["y"] = 2, 1
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes)["swing_into_pairs"] == 0
    assert stats["swing_recut"] + stats["swing_relocated"] >= 1
    # the exported-map violation: right note (2,0) arrow-left exits through the
    # simultaneous left note at (1,0)
    notes = [_note(0, .5, 1, 2), _note(1, .5, 0, 0)]
    notes[0]["x"], notes[0]["y"], notes[1]["x"], notes[1]["y"] = 2, 0, 1, 0
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes) == {"same_cell_pairs": 0, "swing_into_pairs": 0, "flow_repeats": 0}
    assert stats["swing_recut"] + stats["swing_relocated"] + stats["swing_dropped"] >= 1
    # a retained swinger cannot be recut, so the target moves instead
    notes = [_note(0, .5, 0, 2, kind="retained"), _note(1, .5, 1, 0)]
    notes[1]["x"], notes[1]["y"] = 2, 1
    stats = enforce_note_flow_and_clearance(notes)
    assert notes[0]["d"] == 2 and stats["swing_relocated"] == 1
    assert (notes[1]["x"], notes[1]["y"]) != (2, 1)
    assert clearance_violations(notes)["swing_into_pairs"] == 0


def test_swing_into_later_note_is_resolved():
    from map_creation.v2_postprocessing import clearance_violations, enforce_note_flow_and_clearance
    # a later other-hand note still stands in the swept cell when the blade
    # passes through: right (2,0) arrow-left exits where the left note lands .08s later
    notes = [_note(0, .5, 1, 2), _note(1, .58, 0, 0)]
    notes[0]["x"], notes[0]["y"], notes[1]["x"], notes[1]["y"] = 2, 0, 1, 0
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes) == {"same_cell_pairs": 0, "swing_into_pairs": 0, "flow_repeats": 0}
    assert stats["swing_recut"] + stats["swing_relocated"] + stats["swing_dropped"] >= 1
    # a later note standing on the swinger's own cell is a real clash too and
    # can only be relocated/dropped, never recut away
    notes = [_note(0, .5, 1, 1), _note(1, .58, 0, 0)]
    notes[0]["x"], notes[0]["y"], notes[1]["x"], notes[1]["y"] = 2, 0, 2, 0
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes)["swing_into_pairs"] == 0
    assert stats["swing_recut"] == 0
    # notes struck before the swing are already gone: .08s before the exit cell
    # is not a clash
    notes = [_note(0, .42, 0, 0), _note(1, .5, 1, 2)]
    notes[0]["x"], notes[0]["y"], notes[1]["x"], notes[1]["y"] = 1, 0, 2, 0
    stats = enforce_note_flow_and_clearance(notes)
    assert clearance_violations(notes)["swing_into_pairs"] == 0
    assert stats["swing_recut"] + stats["swing_relocated"] + stats["swing_dropped"] == 0


def test_swing_recut_respects_same_hand_flow(monkeypatch):
    from map_creation.v2_postprocessing import (clearance_violations, _step_distance,
                                                enforce_note_flow_and_clearance)
    # legacy rule keeps this pair flow-legal; the strict default would let the
    # flow pass fix it before the swing clash is even checked
    monkeypatch.setattr(config, "v2_flow_min_turn_steps", 2)
    # swinger is flow-legal against its predecessor (90° with 2-cell travel),
    # so the clash fix - not the flow pass - must supply the new direction;
    # any horizontal recut still sweeps the blocked cell, so it must leave the
    # original axis entirely
    notes = [_note(0, 0., 0, 0), _note(1, .5, 0, 2), _note(2, .5, 1, 0)]
    notes[0]["x"], notes[0]["y"] = 0, 0
    notes[2]["x"], notes[2]["y"] = 2, 1
    stats = enforce_note_flow_and_clearance(notes)
    assert stats["flow_recuts"] == 0 and stats["swing_recut"] == 1
    assert notes[1]["d"] == 1  # vertical reversal is the furthest legal family
    assert clearance_violations(notes) == {"same_cell_pairs": 0, "swing_into_pairs": 0, "flow_repeats": 0}
    assert _step_distance(notes[0]["d"], notes[1]["d"]) >= 2


def test_v2_mirroring_also_mirrors_cut_direction(monkeypatch):
    from map_creation.v2_postprocessing import _v2_mirroring
    monkeypatch.setattr(config, "gimme_more_notes_prob", 1.)
    monkeypatch.setattr(config, "max_speed", 4.)
    # single-hand section: mirrored copy must flip lane, hand and horizontal cut
    assert _v2_mirroring([[1, 1, 0, 2]]) == [[1, 1, 0, 2, 2, 1, 1, 3]]
    # vertical cuts and dots survive the mirror unchanged
    assert _v2_mirroring([[0, 0, 0, 1]]) == [[0, 0, 0, 1, 3, 0, 1, 1]]
    assert _v2_mirroring([[2, 2, 0, 8]]) == [[2, 2, 0, 8, 1, 2, 1, 8]]
    # mixed-hand sections are not doubled
    assert _v2_mirroring([[1, 1, 0, 2, 2, 1, 1, 3]]) == [[1, 1, 0, 2, 2, 1, 1, 3]]


def test_dot_bridges_flow_with_implied_direction():
    from map_creation.v2_postprocessing import clearance_violations, enforce_note_flow_and_clearance
    # reported violation: up-right, dot in the return zone, down-left again -
    # the dot already carries the down-left pendulum motion, so the third note
    # repeats it and must be recut back to the up-right family
    notes = [_note(0, 0., 1, 5), _note(1, .25, 1, 8), _note(2, .5, 1, 6)]
    notes[0]["x"], notes[0]["y"] = 2, 0
    notes[1]["x"], notes[1]["y"] = 1, 0
    notes[2]["x"], notes[2]["y"] = 3, 0
    enforce_note_flow_and_clearance(notes)
    assert notes[1]["d"] == 8
    assert notes[2]["d"] == 5
    assert clearance_violations(notes)["flow_repeats"] == 0
    # consecutive dots alternate the implied direction through the run
    notes = [_note(0, 0., 1, 5), _note(1, .25, 1, 8), _note(2, .5, 1, 8), _note(3, .75, 1, 0)]
    notes[0]["x"], notes[0]["y"] = 2, 0
    notes[1]["x"], notes[1]["y"] = 1, 0
    notes[2]["x"], notes[2]["y"] = 0, 0
    notes[3]["x"], notes[3]["y"] = 3, 0
    enforce_note_flow_and_clearance(notes)
    assert notes[3]["d"] == 1
    assert clearance_violations(notes)["flow_repeats"] == 0


def test_optional_emphasis_hook_reports_through_generate():
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    hooks = processors()
    calls = []

    def emphasis(state, song_arg, *, rng=None, logger=None):
        calls.append((state, song_arg))
        return {"applied": True, "added_notes": 0, "doubles": 0, "triples": 0}

    hooks.apply_note_emphasis = emphasis
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=hooks)
    assert len(calls) == 1
    assert result.diagnostics["note_emphasis"]["applied"]
    assert result.stages["emphasis"]["added_notes"] == 0
    assert result.diagnostics["final_counts"]["emphasis_copies"] == 0


def test_processors_without_emphasis_hook_still_generate():
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting,
                      postprocessors=processors())
    assert "note_emphasis" not in result.diagnostics
    assert result.diagnostics["final_counts"]["emphasis_copies"] == 0


def test_forward_generate_finalizes_fast_horizontal_profile(monkeypatch):
    from map_creation import v2_postprocessing as base
    from map_creation import v2_fast_horizontal as fh
    for key, value in {"v2_cleanup_note_heuristics": False,
                       "v2_note_postprocessing_mode": "forward",
                       "v2_playability_enabled": True, "v2_playability_priority": True,
                       "v2_playability_reach": True, "v2_max_note_gap_seconds": 0.,
                       "v2_notes_onset_snap": False, "v2_map_intro_no_notes_seconds": 0.,
                       "v2_map_intro_no_hazards_seconds": 0.,
                       "emphasize_beats_flag": False, "v2_calm_effects": False}.items():
        monkeypatch.setattr(config, key, value)
    monkeypatch.setattr(base, "sanity_check_timing2",
                        lambda name, times, audio_path=None: np.asarray(times))
    monkeypatch.setattr(base, "align_beats_on_bpm", lambda times, bpm: np.asarray(times))
    monkeypatch.setattr(base, "fill_map_times_scale",
                        lambda times, index=5: np.asarray(times))
    monkeypatch.setattr(base, "_legacy_timing_features",
                        lambda audio_path: (np.zeros((2, 2)), np.zeros((2, 2)), np.empty(0)))
    monkeypatch.setattr(base, "remove_silent_times",
                        lambda times, silent: np.asarray(times))
    monkeypatch.setattr(base, "_start_end_times",
                        lambda times, volume, onset: np.asarray(times))
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting)
    assert result.diagnostics["playability_policy"] == "forward"
    assert "fast_horizontal" in result.diagnostics
    assert fh.STATE_KEY not in result.state


def test_default_wrapper_exposes_emphasis_when_legacy_mutators_skipped(monkeypatch):
    from map_creation import v2_postprocessing as base
    monkeypatch.setattr(config, "v2_cleanup_note_heuristics", False)
    monkeypatch.setattr(config, "v2_note_postprocessing_mode", "search")
    monkeypatch.setattr(base, "sanity_check_timing2",
                        lambda name, times, audio_path=None: np.asarray(times))
    monkeypatch.setattr(base, "align_beats_on_bpm", lambda times, bpm: np.asarray(times))
    monkeypatch.setattr(base, "fill_map_times_scale",
                        lambda times, index=5: np.asarray(times))
    monkeypatch.setattr(base, "_legacy_timing_features",
                        lambda audio_path: (np.zeros((2, 2)), np.zeros((2, 2)), np.empty(0)))
    monkeypatch.setattr(base, "remove_silent_times",
                        lambda times, silent: np.asarray(times))
    monkeypatch.setattr(base, "_start_end_times",
                        lambda times, volume, onset: np.asarray(times))
    monkeypatch.setattr(config, "v2_max_note_gap_seconds", 0.)
    calls = []

    def spy(state, song, *, rng=None, logger=None):
        calls.append((state, song, rng))
        return {"applied": False, "added_notes": 0}

    monkeypatch.setattr(base, "apply_note_emphasis", spy)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting)
    assert len(calls) == 1
    assert calls[0][2] is not None
    assert result.diagnostics["note_emphasis"]["added_notes"] == 0
    assert result.diagnostics["final_counts"]["emphasis_copies"] == 0


def test_final_counts_separate_emphasis_from_learned_copies():
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    hooks = processors()

    def emphasis(state, song_arg, *, rng=None, logger=None):
        identity = max([n["id"] for n in state["notes"]]
                       + [c["id"] for c in state["chains"]], default=-1) + 1
        state["notes"].append({"id": identity, "time": 8., "hand": 0, "x": 0, "y": 1,
                               "d": 0, "kind": "copy", "source": "emphasis", "anchor_id": 0})
        return {"applied": True, "added_notes": 1}

    hooks.apply_note_emphasis = emphasis
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=hooks)
    counts = result.diagnostics["final_counts"]
    assert counts["emphasis_copies"] == 1
    assert counts["learned_copies"] == sum(
        n.get("kind") == "copy" and n.get("source") != "emphasis" for n in result.state["notes"])


def _finalize_run(notes, bombs, walls=(), state_extra=None):
    from map_creation.v2_pipeline import _finalize

    state = {"notes": notes, "chains": [], "walls": list(walls), "bombs": bombs,
             "arcs": [], "lighting": []}
    state.update(state_extra or {})
    run = SimpleNamespace(
        state=state,
        retained=deepcopy([note for note in notes if note.get("kind") == "retained"]),
        duration=10., playability_mode="forward",
        encoder=SimpleNamespace(metadata={}),
        result=SimpleNamespace(diagnostics={}))
    return _finalize(run), run


def test_finalize_trims_bombs_to_surviving_notes():
    from map_creation import v2_fast_horizontal as fh
    from map_creation.v2_export import serialize_beatmap

    notes = [_note(0, 2., 0, 2, kind="retained"),
             _note(1, 4., 1, 8, kind="retained"),
             _note(2, 8., 0, 8, kind="retained")]
    # The frozen chart profile makes only the 2-second horizontal note a final
    # fast-horizontal casualty; bomb trimming must happen after that removal.
    profile = fh.DensityProfile(events=np.asarray([1.9, 2.1]), cutoff=1.5,
                                percentile=50., window=1., dense_event_share=1.)
    bombs = [{"time": float(time), "x": 0, "y": 0}
             for time in (1, 3, 4, 6, 8, 9)]
    walls = [{"time": 1., "end_time": 1.5, "x": 0, "y": 0,
              "width": 1, "height": 5},
             {"time": 9., "end_time": 9.5, "x": 3, "y": 2,
              "width": 1, "height": 3}]
    result, run = _finalize_run(notes, bombs, walls, {fh.STATE_KEY: profile})

    assert [note["time"] for note in run.state["notes"]] == [4., 8.]
    assert result.diagnostics["hard_dropped_final"] == 1
    assert [bomb["time"] for bomb in run.state["bombs"]] == [4., 6., 8.]
    assert result.diagnostics["final_counts"]["bombs"] == 3
    assert run.state["walls"] == walls

    v3, _ = serialize_beatmap(run.state, 120.)
    v2, _ = serialize_beatmap(run.state, 120., "v2")
    expected_beats = [8., 12., 16.]
    assert [bomb["b"] for bomb in v3["bombNotes"]] == expected_beats
    assert [note["_time"] for note in v2["_notes"]
            if note["_type"] == 3] == expected_beats

    result, run = _finalize_run(
        [_note(0, 2., 0, 2, kind="retained")],
        [{"time": float(time), "x": 0, "y": 0} for time in (1, 2, 9)],
        state_extra={fh.STATE_KEY: profile})
    assert run.state["notes"] == []
    assert run.state["bombs"] == []
    assert result.diagnostics["hard_dropped_final"] == 1
    assert result.diagnostics["final_counts"]["bombs"] == 0

    result, run = _finalize_run(
        [_note(10, 4., 1, 8, kind="retained")],
        [{"time": float(time), "x": 0, "y": 0} for time in (3, 4, 5)])
    assert [note["time"] for note in run.state["notes"]] == [4.]
    assert [bomb["time"] for bomb in run.state["bombs"]] == [4.]
    assert result.diagnostics["final_counts"]["bombs"] == 1


def test_legacy_cleanup_opt_in_does_not_double_expand(monkeypatch):
    from map_creation import v2_postprocessing as base
    monkeypatch.setattr(config, "v2_cleanup_note_heuristics", True)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    hooks = processors()
    hooks.apply_note_emphasis = base.apply_note_emphasis
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=hooks)
    assert not result.diagnostics["note_emphasis"]["applied"]
    assert result.diagnostics["final_counts"]["emphasis_copies"] == 0


def test_timing_double_margin_promotes_counts_without_new_events(monkeypatch):
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)

    class Borderline:
        status = "dummy"

        def __call__(self, inputs):
            batch = len(inputs["audio"])
            values = np.zeros((batch, CORE, 3), np.float32)
            values[...] = [.2, .45, .35]
            return {"counts": values}

    predictors["timing"] = Borderline()
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_timing_event_bias", .3)
    monkeypatch.setattr(config, "v2_timing_double_margin", 0., raising=False)
    plain = infer_beats(song, 4., predictors)
    monkeypatch.setattr(config, "v2_timing_double_margin", .15, raising=False)
    promoted = infer_beats(song, 4., predictors)
    assert (plain["counts"] == 1).all()
    assert (promoted["counts"] == 2).all()
    np.testing.assert_array_equal(plain["event_frames"], promoted["event_frames"])
    monkeypatch.setattr(config, "v2_note_postprocessing_mode", "forward")
    monkeypatch.setattr(config, "v2_timing_double_mass_floor", .4, raising=False)
    blocked = infer_beats(song, 4., predictors)
    np.testing.assert_array_equal(plain["event_frames"], blocked["event_frames"])
    np.testing.assert_array_equal(plain["counts"], blocked["counts"])


@pytest.mark.parametrize("fallback", [None, "legacy_cleanup", "no_repair", "custom"])
def test_timing_controls_follow_resolved_mode(monkeypatch, fallback):
    from map_creation import v2_postprocessing as base
    from map_creation.v2_pipeline import _beats_stage, variant_run

    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)

    def timing(inputs):
        values = np.zeros((len(inputs["audio"]), CORE, 3), np.float32)
        values[...] = [.2, .45, .35]
        return {"counts": values}

    predictors["timing"] = timing
    for key, value in {"v2_playability_enabled": True, "v2_note_postprocessing_mode": "forward",
                       "v2_cleanup_note_heuristics": fallback == "legacy_cleanup",
                       "v2_playability_priority": fallback != "no_repair",
                       "v2_playability_reach": fallback != "no_repair",
                       "v2_timing_event_bias": .3, "v2_timing_double_margin": .15,
                       "v2_timing_double_mass_floor": .4, "map_filler_iters": 1,
                       "max_speed": 20., "add_silence_flag": False}.items():
        monkeypatch.setattr(config, key, value)
    real_cleanup = base.postprocess_timing

    def cleanup(song, beats, audio_path, logger=None):
        return real_cleanup(song, beats, audio_path, logger=logger,
                            skip=("bpm_alignment", "onset_snap", "start_end_fill", "max_gap_fill", "onset_coverage"))

    monkeypatch.setattr(base, "postprocess_timing", cleanup)
    hooks = SimpleNamespace(postprocess_timing=cleanup) if fallback == "custom" else None
    run = variant_run(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      preparation_settings(), vocab, lighting_generator=lighting, postprocessors=hooks)
    _beats_stage(run)
    forward = fallback is None
    assert run.playability_mode == ("forward" if forward else "search")
    assert (run.state["raw_counts"] == (1 if forward else 2)).all()
    report = run.result.diagnostics["timing_double_margin"]
    events = len(run.state["raw_event_frames"])
    assert report["promoted_events"] == (0 if forward else events)
    assert report["evidence_blocked"] == (events if forward else 0)
    assert bool(run.result.diagnostics["timing_postprocessing"]["subdivision_budget_checks"]) == forward


def test_position_decode_blocks_center_when_next_event_is_close(monkeypatch):
    from map_creation.v2_pipeline import _positions_apply, _positions_begin, _positions_end

    def make_run():
        return SimpleNamespace(candidates=[{"time": 1., "count": 1}, {"time": 1.3, "count": 1}],
                               options={"history_length": 4}, state={"notes": []}, raw={},
                               result=SimpleNamespace(stages={}), sampling=False, factor=0.,
                               rng=np.random.default_rng(0), temperature=0.)

    red = np.array([[.1, 0, 0, 0, 0, 0, .8, 0, .1, 0, 0, 0, 0]], np.float32)
    blue = np.zeros((1, 13), np.float32)
    blue[0, 0] = 1
    output = {"red": red, "blue": blue}
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_center_view_gap_seconds", .4, raising=False)
    run = make_run()
    _positions_begin(run)
    for candidate in run.candidates:
        _positions_apply(run, candidate, output)
    first, second = run.state["notes"]
    assert (first["x"], first["y"]) == (3, 1)
    assert (second["x"], second["y"]) == (1, 1)
    assert run.history[-2]["value"] == (8, 0)
    _positions_end(run)
    assert run.raw["center_view_blocked_events"] == 1

    monkeypatch.setattr(config, "v2_center_view_gap_seconds", 0., raising=False)
    run = make_run()
    _positions_begin(run)
    for candidate in run.candidates:
        _positions_apply(run, candidate, output)
    assert [(note["x"], note["y"]) for note in run.state["notes"]] == [(1, 1), (1, 1)]
    _positions_end(run)
    assert "center_view_blocked_events" not in run.raw


def test_cross_axis_pairs_only_vertical_with_horizontal():
    from map_creation.v2_pipeline import _cross_axis
    assert _cross_axis(0, 2) and _cross_axis(3, 1)
    assert not any(_cross_axis(a, b) for a, b in [(0, 1), (2, 3), (0, 4), (5, 2), (8, 2), (1, 8)])


def test_decode_arrow_pair_downweights_cross_axis():
    from map_creation.v2_pipeline import _cross_axis, _decode_arrow_pair
    red = blue = np.full(9, 1 / 9)
    rng = np.random.default_rng(0)
    pairs = [_decode_arrow_pair(red, blue, .1, .9, rng) for _ in range(3000)]
    weighted_share = sum(_cross_axis(*pair) for pair in pairs) / len(pairs)
    assert 0 < weighted_share < .03
    rng = np.random.default_rng(1)
    pairs = [_decode_arrow_pair(red, blue, 1., .9, rng) for _ in range(3000)]
    plain_share = sum(_cross_axis(*pair) for pair in pairs) / len(pairs)
    assert plain_share == pytest.approx(8 / 81, abs=.02)


def test_weight_cross_axis_single_partner_rules():
    from map_creation.v2_pipeline import _weight_cross_axis
    probabilities = np.array([.2, .1, .3, .15, .05, .05, .05, .05, .05])
    weighted = _weight_cross_axis(probabilities, 0, .5)
    expected = probabilities.copy()
    expected[[2, 3]] *= .5
    expected /= expected.sum()
    np.testing.assert_allclose(weighted, expected)
    assert weighted is not probabilities
    for partner in range(4, 9):
        np.testing.assert_array_equal(_weight_cross_axis(probabilities, partner, .5), probabilities)


def test_arrow_coupling_disabled_master_skips_validation(monkeypatch):
    """A disabled feature must not reject settings it never uses."""
    from map_creation.v2_pipeline import _arrow_coupling
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", -1., raising=False)
    monkeypatch.setattr(config, "v2_arrow_pair_window_seconds", -1., raising=False)
    weight, window = _arrow_coupling()
    assert weight == 1. and window == .25


def test_arrow_coupling_weight_one_keeps_existing_path(monkeypatch):
    import map_creation.v2_pipeline as pipeline
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", 1., raising=False)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (1., 1.), raising=False)
    monkeypatch.setattr(pipeline, "_decode_arrow_pair", lambda *args: pytest.fail("joint decode at weight 1"), raising=False)
    monkeypatch.setattr(pipeline, "_weight_cross_axis", lambda *args: pytest.fail("single weighting at weight 1"), raising=False)
    monkeypatch.setattr(pipeline, "_weight_arrow_families", lambda *args: pytest.fail("family weighting at neutral defaults"), raising=False)
    song, vocab = audio_song(), vocabulary()
    predictors = dummy_predictors(vocab)
    predictors["timing"] = Timing()
    predictors["lighting"] = lambda inputs: pytest.fail("Production must use v1 lighting")
    settings = preparation_settings()
    settings.pop("stage_policies", None)
    settings["hazard_feasibility_input"] = False
    settings["schedule"]["arc_max_gap_seconds"] = 6.
    settings["note_sample_temperature"] = 0.9
    result = generate(song, 4., predictors, lambda times: np.zeros((len(times), 16), np.float32),
                      settings, vocab, lighting_generator=lighting, postprocessors=processors(),
                      random_factor=0, rng=np.random.default_rng(0), logger=lambda message: None)
    assert result.status == "dummy"
    assert "arrow_cross_axis_weighted" not in result.diagnostics["raw_decisions"]


def _arrow_run(notes, candidates):
    return SimpleNamespace(state={"notes": notes}, predictors={}, options={}, length=4,
                           sampling=False, factor=0., rng=np.random.default_rng(0), temperature=0.,
                           raw={}, result=SimpleNamespace(stages={}, diagnostics={}), candidates=candidates,
                           postprocessors=SimpleNamespace(
                               postprocess_notes=lambda values, times, logger=None: (values, {})),
                           recovery_alternatives={}, playability_mode="forward", logger=None)


def _arrow_output(red=None, blue=None):
    red = np.full(9, 1 / 9, dtype=np.float32) if red is None else np.asarray(red, np.float32)
    blue = np.full(9, 1 / 9, dtype=np.float32) if blue is None else np.asarray(blue, np.float32)
    return {"red": red[None], "blue": blue[None]}


def _coupling_notes(second_time):
    return [{"id": 0, "time": 1., "hand": 0, "x": 0, "y": 0, "kind": "retained"},
            {"id": 1, "time": second_time, "hand": 1, "x": 1, "y": 1, "kind": "retained"}]


def _coupling_probabilities():
    probabilities = np.full(9, .1 / 7)
    probabilities[1] = .4
    probabilities[2] = .5
    return probabilities


def test_arrow_coupling_single_uses_recent_partner_and_window(monkeypatch):
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .5, raising=False)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (1., 1.), raising=False)
    monkeypatch.setattr(config, "v2_arrow_pair_window_seconds", .25, raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", 0.)
    def drive(second_time, first_direction=0):
        notes = _coupling_notes(second_time)
        candidates = [{"time": 1.}, {"time": second_time}]
        run = _arrow_run(notes, candidates)
        _arrows_begin(run)
        first_red = np.zeros(9)
        first_red[first_direction] = 1.
        _arrows_apply(run, candidates[0], _arrow_output(red=first_red))
        _arrows_apply(run, candidates[1], _arrow_output(blue=_coupling_probabilities()))
        return run

    run = drive(1.2)
    assert run.state["notes"][0]["d"] == 0
    assert run.state["notes"][1]["d"] == 1
    assert run.coupled_events == 1
    run = drive(1.3)
    assert run.state["notes"][1]["d"] == 2
    assert run.coupled_events == 0
    for partner in (4, 8):
        run = drive(1.2, first_direction=partner)
        assert run.state["notes"][1]["d"] == 2
        assert run.coupled_events == 0


def test_approach_prior_still_overrides_coupled_choice(monkeypatch):
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .5, raising=False)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (1., 1.), raising=False)
    monkeypatch.setattr(config, "v2_arrow_pair_window_seconds", .25, raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", .6)
    notes = [{"id": 0, "time": 1.2, "hand": 1, "x": 1, "y": 1, "kind": "retained"}]
    candidates = [{"time": 1.2}]
    run = _arrow_run(notes, candidates)
    _arrows_begin(run)
    run.last_arrow[0] = (1., 0)
    run.kinematics[1] = (1, 0, 0)
    _arrows_apply(run, candidates[0], _arrow_output(blue=_coupling_probabilities()))
    assert notes[0]["d"] == 0
    assert run.approach_overrides == 1
    assert run.coupled_events == 1


@pytest.mark.parametrize("case, expected", [("double", [0, 0]), ("near", [0]), ("unpaired", [4])])
def test_arrow_family_preference_applies_before_coupling(monkeypatch, case, expected):
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin, _arrows_end
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .8)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (.7, .45), raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", 0.)
    candidates = [{"time": 1.}]
    notes = _coupling_notes(1.) if case == "double" else _coupling_notes(1.)[:1]
    run = _arrow_run(notes, candidates)
    _arrows_begin(run)
    if case == "near":
        run.last_arrow[1] = (.9, 2)
    row = [.3, 0., .36, 0., .34, 0., 0., 0., 0.]
    if case == "unpaired":
        row = [0., 0., .54, 0., .46, 0., 0., 0., 0.]
    _arrows_apply(run, candidates[0], _arrow_output(red=row, blue=row))
    assert [note["d"] for note in notes] == expected
    _arrows_end(run)
    assert run.raw["arrow_direction_family_weights"] == [.7, .45]


def test_arrow_family_preserves_approach_prior_confidence_source(monkeypatch):
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .8)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (.7, .45), raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", .4)
    candidates = [{"time": 1.}]
    notes = _coupling_notes(1.)[:1]
    run = _arrow_run(notes, candidates)
    _arrows_begin(run)
    run.kinematics[0] = (-1, 0, 0)
    row = [.3, 0., .36, 0., .34, 0., 0., 0., 0.]
    _arrows_apply(run, candidates[0], _arrow_output(red=row, blue=row))
    assert notes[0]["d"] == 3
    assert run.approach_overrides == 1


def test_arrow_family_neutral_tuple_skips_weighting(monkeypatch):
    import map_creation.v2_pipeline as pipeline
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin, _arrows_end
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .8)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (1., 1.), raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", 0.)
    monkeypatch.setattr(pipeline, "_weight_arrow_families", lambda *args: pytest.fail("neutral family weights"), raising=False)
    candidates = [{"time": 1.}]
    notes = _coupling_notes(1.)[:1]
    run = _arrow_run(notes, candidates)
    _arrows_begin(run)
    row = [.3, 0., .36, 0., .34, 0., 0., 0., 0.]
    _arrows_apply(run, candidates[0], _arrow_output(red=row, blue=row))
    assert notes[0]["d"] == 2
    _arrows_end(run)
    assert "arrow_direction_family_weights" not in run.raw


def test_arrow_family_preference_leaves_dot_mass_and_unsupported_arrows_unchanged():
    from map_creation.v2_pipeline import _weight_arrow_families
    probabilities = np.array([.15, 0, .25, 0, .35, 0, 0, 0, .25])
    weights = np.array([1., 1., .45, .45, .7, .7, .7, .7])
    weighted = _weight_arrow_families(probabilities, weights)
    assert weighted[8] == .25
    assert weighted.sum() == pytest.approx(1.)
    assert weighted[[1, 3, 5, 6, 7]].tolist() == [0., 0., 0., 0., 0.]
    assert weighted[4] > weighted[0] > weighted[2]
    dots = np.eye(9)[8]
    np.testing.assert_array_equal(_weight_arrow_families(dots, weights), dots)


def test_arrow_family_preference_rejects_an_inverted_effective_order(monkeypatch):
    from map_creation.v2_pipeline import _arrows_begin
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", .6)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (.7, .45), raising=False)
    with pytest.raises(ValueError, match="v2_arrow_direction_family_weights"):
        _arrows_begin(_arrow_run([], []))


@pytest.mark.parametrize("case, single, enabled", [
    ("search", False, True), ("single", True, True), ("disabled", False, False)])
def test_arrow_family_preference_skips_inactive_modes(monkeypatch, case, single, enabled):
    from map_creation.v2_pipeline import _arrows_apply, _arrows_begin, _arrows_end
    monkeypatch.setattr(config, "v2_playability_enabled", enabled)
    monkeypatch.setattr(config, "single_notes_only_flag", single)
    monkeypatch.setattr(config, "v2_arrow_cross_axis_weight", 1.)
    monkeypatch.setattr(config, "v2_arrow_direction_family_weights", (True, .45), raising=False)
    monkeypatch.setattr(config, "v2_arrow_approach_prior", 0.)
    candidates = [{"time": 1.}]
    notes = _coupling_notes(1.)[:1]
    run = _arrow_run(notes, candidates)
    if case == "search":
        run.playability_mode = "search"
    _arrows_begin(run)
    row = [.3, 0., .36, 0., .34, 0., 0., 0., 0.]
    _arrows_apply(run, candidates[0], _arrow_output(red=row, blue=row))
    assert notes[0]["d"] == 2
    _arrows_end(run)
    assert "arrow_direction_family_weights" not in run.raw


def test_position_decode_redraw_keeps_hand(monkeypatch):
    from map_creation.v2_pipeline import _positions_apply, _positions_begin
    run = SimpleNamespace(candidates=[{"time": 1., "count": 1}, {"time": 1.3, "count": 1}],
                          options={"history_length": 4}, state={"notes": []}, raw={},
                          result=SimpleNamespace(stages={}), sampling=False, factor=0.,
                          rng=np.random.default_rng(0), temperature=0.)
    red = np.array([[.1, 0, 0, 0, 0, 0, .8, 0, .1, 0, 0, 0, 0]], np.float32)
    blue = np.zeros((1, 13), np.float32)
    blue[0, 0] = .4
    blue[0, 1] = .6
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_center_view_gap_seconds", .4, raising=False)
    _positions_begin(run)
    _positions_apply(run, run.candidates[0], {"red": red, "blue": blue})
    note = run.state["notes"][0]
    assert note["hand"] == 0
    assert (note["x"], note["y"]) == (3, 1)


def test_position_decode_sampled_never_keeps_center_when_blocked(monkeypatch):
    from map_creation.v2_center_view import CENTER_CATEGORIES
    from map_creation.v2_pipeline import _positions_apply, _positions_begin
    run = SimpleNamespace(candidates=[{"time": 1., "count": 2}, {"time": 1.3, "count": 1}],
                          options={"history_length": 4}, state={"notes": []}, raw={},
                          result=SimpleNamespace(stages={}), sampling=True, factor=0.,
                          rng=np.random.default_rng(4), temperature=.9)
    row = np.array([[.05, 0, 0, 0, 0, 0, .45, .45, .05, 0, 0, 0, 0]], np.float32)
    output = {"red": row, "blue": row.copy()}
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_center_view_gap_seconds", .4, raising=False)
    _positions_begin(run)
    for _ in range(300):
        _positions_apply(run, run.candidates[0], output)
    assert all(category not in CENTER_CATEGORIES for record in run.history for category in record["value"])
    assert all((note["x"], note["y"]) not in ((1, 1), (2, 1)) for note in run.state["notes"])
    assert run.center_stats["redraws"] > 0


def _cleanup_run(notes, candidates, snapper):
    from map_creation import v2_pipeline
    return SimpleNamespace(postprocessors=SimpleNamespace(snap_note_times=snapper),
                           state={"notes": notes, "chains": []}, audio_path="song.egg", duration=60.,
                           result=SimpleNamespace(diagnostics={}), candidates=candidates,
                           logger=lambda message: None, playability_mode="forward", rng=np.random.default_rng(0),
                           speed_cap=None)


def _snap_note(id_, time, x, y, hand, d):
    return {"id": id_, "time": float(time), "x": x, "y": y, "hand": hand, "d": d, "kind": "retained"}


def _dense_onsets(monkeypatch):
    from map_creation import v2_postprocessing
    monkeypatch.setattr(v2_postprocessing, "_detect_onsets",
                        lambda audio_path: np.arange(0., 60., .02))
    monkeypatch.setattr(config, "v2_notes_onset_snap", True)
    return v2_postprocessing.snap_note_times


def test_accent_snap_locks_both_hands_but_not_other_notes(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    snapper = _dense_onsets(monkeypatch)
    notes = [_snap_note(0, 1.011, 0, 0, 0, 0), _snap_note(1, 1.011, 3, 0, 1, 0),
             _snap_note(2, 3.011, 1, 1, 0, 1), _snap_note(3, 5.0, 0, 0, 0, 0), _snap_note(4, 5.5, 3, 0, 1, 1)]
    candidates = [{"time": 1.011, "count": 2, "accent_double": True},
                  {"time": 3.011, "count": 1}, {"time": 5.0, "count": 1}, {"time": 5.5, "count": 1}]
    run = _cleanup_run(notes, candidates, snapper)
    _note_cleanup(run)
    assert (notes[0]["time"], notes[1]["time"]) == (1.011, 1.011)
    assert notes[2]["time"] == pytest.approx(3.02)
    assert run.result.diagnostics["onset_snap"]["locked_notes"] == 2


def test_accent_snap_collapsed_double_is_not_locked(monkeypatch):
    # one hand of the promoted pair was lost downstream; the survivor must snap freely
    from map_creation.v2_pipeline import _note_cleanup
    snapper = _dense_onsets(monkeypatch)
    notes = [_snap_note(0, 1.011, 0, 0, 0, 0), _snap_note(2, 3.011, 1, 1, 0, 1), _snap_note(3, 5.0, 0, 0, 0, 0)]
    candidates = [{"time": 1.011, "count": 2, "accent_double": True},
                  {"time": 3.011, "count": 1}, {"time": 5.0, "count": 1}]
    run = _cleanup_run(notes, candidates, snapper)
    _note_cleanup(run)
    assert notes[0]["time"] == pytest.approx(1.02)
    assert "locked_notes" not in run.result.diagnostics["onset_snap"]


def test_accent_snap_custom_snapper_receives_no_lock_keyword(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_notes_onset_snap", True)
    calls = []

    def custom(notes, chains, audio_path, duration, ratio=None, logger=None):
        calls.append((notes, chains, audio_path, duration))
        return {"moved": 0}

    notes = [_snap_note(0, 1.011, 0, 0, 0, 0), _snap_note(1, 1.011, 3, 0, 1, 0)]
    candidates = [{"time": 1.011, "count": 2, "accent_double": True}]
    run = _cleanup_run(notes, candidates, custom)
    _note_cleanup(run)
    assert len(calls) == 1


def test_shared_swings_pass_runs_before_retained_freeze(monkeypatch):
    from map_creation import v2_shared_swings
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_shared_fast_swings", True)
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "single_notes_only_flag", False)
    monkeypatch.setattr(config, "v2_notes_onset_snap", False)
    notes = [_snap_note(0, 1.0, 0, 0, 0, 1), _snap_note(1, 1.0, 3, 0, 1, 1),
             _snap_note(2, 1.16, 0, 1, 0, 4), _snap_note(3, 1.16, 3, 1, 1, 0),
             _snap_note(4, 1.32, 0, 0, 0, 1), _snap_note(5, 1.32, 3, 0, 1, 1)]
    run = _cleanup_run(notes, [], None)
    _note_cleanup(run)
    assert (notes[2]["d"], notes[3]["d"]) == (0, 0)
    assert run.result.diagnostics["shared_swings"]["recut"] == 1
    assert run.result.diagnostics["shared_swings"]["recut_receipts"][0]["directions"] == [0, 0]


def test_shared_swings_default_off_is_neutral(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_shared_fast_swings", False)
    monkeypatch.setattr(config, "v2_notes_onset_snap", False)
    notes = [_snap_note(0, 1.0, 0, 0, 0, 1), _snap_note(1, 1.0, 3, 0, 1, 1),
             _snap_note(2, 1.16, 0, 1, 0, 4), _snap_note(3, 1.16, 3, 1, 1, 0),
             _snap_note(4, 1.32, 0, 0, 0, 1), _snap_note(5, 1.32, 3, 0, 1, 1)]
    run = _cleanup_run(notes, [], None)
    _note_cleanup(run)
    assert notes[2]["d"] == 4
    assert "shared_swings" not in run.result.diagnostics


def test_shared_swings_never_runs_in_search_mode(monkeypatch):
    from map_creation.v2_pipeline import _note_cleanup
    monkeypatch.setattr(config, "v2_shared_fast_swings", True)
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(config, "v2_notes_onset_snap", False)
    notes = [_snap_note(0, 1.0, 0, 0, 0, 1), _snap_note(1, 1.0, 3, 0, 1, 1),
             _snap_note(2, 1.16, 0, 1, 0, 4), _snap_note(3, 1.16, 3, 1, 1, 0),
             _snap_note(4, 1.32, 0, 0, 0, 1), _snap_note(5, 1.32, 3, 0, 1, 1)]
    run = _cleanup_run(notes, [], None)
    run.playability_mode = "search"
    _note_cleanup(run)
    assert notes[2]["d"] == 4
    assert "shared_swings" not in run.result.diagnostics
