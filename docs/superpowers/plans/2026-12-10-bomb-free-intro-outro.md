# Bomb-free intros and outros: implementation plan

> **For agentic workers:** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` when implementation is requested.

**Goal:** Remove bombs before the first colored note and after the last colored note of each generated difficulty. Keep intro and outro walls eligible under their existing rules.

**Architecture:** Filter bombs at the end of generation, once the surviving colored notes are known. Use the common v2 finalizer for both export versions and a shared filter in the two legacy v1 writers.

**Tech stack:** Python and pytest in the project CPU environment.

**Behavior:** The note window is inclusive; a bomb at exactly the first or last note is still eligible under existing safety rules. A chart with no colored notes has no bombs; a one-note chart has a one-timestamp window. Arc endpoints without a colored note, chain tails, and lighting do not extend the window. No new setting, wall changes, or changes to existing beatmap files.

### Task 1: Filter v2 bombs after the final note audit

- [ ] In `tests/test_v2_generation_pipeline.py`, add `test_finalize_trims_bombs_to_surviving_notes`. Set up colored notes at 2, 4, and 8 seconds and make the final audit remove the 2-second note. With bombs at 1, 3, 4, 6, 8, and 9 seconds, assert that only 4, 6, and 8 remain and `final_counts["bombs"] == 3`. Assert that valid walls at 1 and 9 seconds are unchanged. Also cover no surviving notes and a single note. Where the test serializes the final state, verify the same surviving bombs in v3 `bombNotes` and v2 `_notes` (`_type == 3`).
- [ ] In `map_creation/v2_pipeline.py`, update `_finalize(run)` immediately after `_validate_state(...)` and before `final_counts`. Take the minimum and maximum `time` from the surviving `state["notes"]` and keep only `state["bombs"]` in that inclusive interval; clear bombs if there are no notes. This covers heuristic, learned, and calm-effect bombs in both single and batched generation. Do not modify hazard validation: it runs earlier, including during proposal generation, and is not the final authority on which notes survive.
- [ ] Run `python -m pytest -q tests/test_v2_generation_pipeline.py tests/test_v2_calm_effects.py tests/test_v2_generation_export.py`. In the calm-effects test, assert that a bomb strictly inside a long gap between notes survives; do not use proposal counts alone as proof.
- [ ] Commit the v2 filter and its tests.

### Task 2: Apply the same rule to the legacy v1 writers

- [ ] Add `tests/test_legacy_bomb_bounds.py`. Exercise `notes_to_json` in both `map_creation/map_creator.py` and `map_creation/map_creator_deprecated.py` with colored notes on beats 4 and 8 and bombs on beats 2, 4, 6, 8, and 10. Assert that bombs on beats 4, 6, and 8 and both colored notes are serialized unchanged. Include a bombs-only chart and a one-note chart.
- [ ] Add `trim_legacy_bombs(notes, timings)` to `map_creation/note_postprocessing.py` and call it at the start of both legacy `notes_to_json` functions. Derive the bounds from groups of four values whose type is 0 or 1. Drop only type-3 groups outside the bounds (or all type-3 groups if there are no colored notes). Return aligned rows, including empty rows, so timings stay in place. Both writers already calculate walls before serializing notes; leave that order and their output formats unchanged.
- [ ] Run `python -m pytest -q tests/test_legacy_bomb_bounds.py`. The test should pass for both legacy writers without running model inference.
- [ ] Commit the legacy filter and its tests.
