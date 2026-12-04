# Center view, timing doubles and cut-axis coupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop vision-blocking middle-row center notes, raise the share of
two-handed doubles, and softly couple the two hands' cut axes in v2 maps.

**Architecture:** Two tiny new modules hold the rules:

- `map_creation/v2_timing_counts.py`: the note-count decision.
- `map_creation/v2_center_view.py`: the center predicate, the decode mask, the
  final guard and the additions check.

`map_creation/v2_pipeline.py` calls them at timing, position and arrow decode.
`v2_postprocessing.postprocess_timing` uses the count rule for fills.
`v2_forward_postprocessing.repair_notes` runs the guard last. Learned
expansion and forward emphasis reject additions that would create a block.
The arrow coupling lives in `v2_pipeline.py` next to `_sample_category`.

**Tech Stack:** Python 3.10, numpy, pytest. CPU WSL environment
`/home/frede/.local/share/infernosaber-baseline/env.sh`.

**Spec:** `docs/superpowers/specs/2026-12-04-center-view-doubles-axis-design.md`

## Global Constraints

- Every new behavior is active only with `config.v2_playability_enabled = True`.
- **Settings and neutral values**, which reproduce today's behavior exactly:
  - `v2_center_view_gap_seconds` (`0.` disables the center rule);
  - `v2_timing_double_margin` (`0.`);
  - `v2_arrow_cross_axis_weight` (`1.`);
  - `v2_arrow_pair_window_seconds = .25`.
- **Defaults:** `v2_center_view_gap_seconds = .4`. Ship
  `v2_timing_double_margin = 0.` and `v2_arrow_cross_axis_weight = 1.` until
  Task 6 sets the calibrated values.
- **Center cells:** `(x, y) ∈ {(1, 1), (2, 1)}`, either hand, dots included;
  chain samples are never center notes or followers.
- **Follower:** a note of either hand with
  `time + min_time_diff < t_f <= time + gap` (tolerance `1e-9`).
- **Not in scope:** top-row cells, the ≥135° flow rule, and timing event frames.
- **Excluded paths:** historical experiment `SWITCHES`, search-mode repair and
  the v1 path stay untouched.
- **No hand-load balancing:** a hand's notes are never moved to the other hand.
- **Files:** preserve CRLF line endings in edited files. New files may use LF.
  Keep tracked config clean of user settings.
- **Commits:** one commit per task, message style as in `git log`
  (imperative subject, why-focused body, Devin trailer).
- **Test command prefix (WSL, repo root):**
  `wsl -e bash -lc "cd /mnt/c/Users/frede/Desktop/BS_Automapper/InfernoSaber---BeatSaber-Automapper && source /home/frede/.local/share/infernosaber-baseline/env.sh && python -m pytest -q <targets>"`

## Review Focus

1. A center note whose only follower is the **other** hand's note must leave
   the center. This is the main bug today. Test added in Task 3.
2. A **center double** (both hands in the center at one onset, follower ahead)
   must move both notes out of the center without the two moved notes
   colliding. Test added in Task 3.
3. A **center dot** with a follower must move without creating flow findings
   for the dots that follow it, whose implied directions depend on position.
   Test added in Task 3.
4. A **terminal center note** (last note, or followed by a pause longer than
   `.4` s) stays exactly where it is. Test added in Task 3.
5. A learned-expansion copy delayed by `dt > min_time_diff` after a terminal
   center anchor becomes that anchor's follower, so the batch must be rejected.
   Test added in Task 4.

---

### Task 1: Timing count margin for doubles

**Files:**
- Create: `map_creation/v2_timing_counts.py`
- Modify: `map_creation/v2_pipeline.py:100` (`infer_beats` count line), `map_creation/v2_pipeline.py` `_beats_stage`
- Modify: `map_creation/v2_postprocessing.py:375` (`replace_times` fill count)
- Modify: `tools/config/config.py` (after `v2_timing_event_bias`, ~line 93)
- Test: `tests/test_v2_timing_counts.py` (new), `tests/test_v2_generation_pipeline.py`, `tests/test_v2_generation_postprocessing.py`

**Interfaces:**
- Produces:
  - `double_margin() -> float`. Returns `v2_timing_double_margin` when the
    master is on, else `0.`. Raises `ValueError` matching
    `"v2_timing_double_margin"` unless the value is a finite real (not bool)
    in `[0, 1)`.
  - `event_counts(probabilities: np.ndarray, bias: float, margin: float) -> np.ndarray`.
    Returns an int32 array of shape `(frames,)`.
  - `fill_count(row: np.ndarray, margin: float) -> int`.

- [ ] **Step 1: Write the failing tests** in `tests/test_v2_timing_counts.py`

```python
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
    # master on + .1 -> .1; master off -> 0.
    # each of (-.01, 1., nan, True, "0.1") raises ValueError match "v2_timing_double_margin"
```

In `tests/test_v2_generation_pipeline.py`, add
`test_timing_double_margin_promotes_counts_without_new_events`. Use a
`Borderline`-style timing predictor returning `[.2, .45, .35]` for every frame,
with master on and bias `.3`:

- margin `0.` gives all counts `1`;
- margin `.15` gives all counts `2`;
- `event_frames` are identical in both runs.

In `tests/test_v2_generation_postprocessing.py`, add
`test_filler_count_applies_double_margin`. Copy
`test_filler_uses_strongest_nonzero_class_at_nearest_frame`, but set
`v2_playability_enabled = True` and frame 200 to `[.2, .45, .35]`:

- margin `0.` gives a filled `(2., 1)`;
- margin `.15` gives `(2., 2)`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: prefix + `tests/test_v2_timing_counts.py tests/test_v2_generation_pipeline.py -k "double_margin or event_counts or fill_count" tests/test_v2_generation_postprocessing.py::test_filler_count_applies_double_margin`
Expected: FAIL (`ModuleNotFoundError: map_creation.v2_timing_counts`).

- [ ] **Step 3: Implement**

`event_counts`: `base = (p + [0, bias, bias]).argmax(-1)`; return
`np.where(base > 0, 1 + (p[:, 2] + margin > p[:, 1]), 0).astype(np.int32)`.
`fill_count`: `1 + int(row[2] + margin > row[1])`.

- `infer_beats`: replace the count line with
  `event_counts(probabilities, bias, double_margin())`.
- `replace_times`: replace `1 + int(np.argmax(probabilities[frame, 1:3]))` with
  `fill_count(probabilities[frame], margin)`, where `margin = double_margin()`
  is read once per `postprocess_timing` call.
- `_beats_stage`: record
  `run.result.diagnostics["timing_double_margin"] = {"margin": m, "promoted_events": n}`.
  Here `n` counts frames where `counts == 2` but margin `0.` gives `1`.
- Add `"double_margin_fill_promoted"` to the `postprocess_timing` diagnostics.

In `config.py`, add `v2_timing_double_margin = 0.` with a comment: the event
frame stays as decided; the count becomes 2 when `P2 + margin > P1`; `0`
reproduces the plain argmax.

- [ ] **Step 4: Run the tests to verify they pass**, plus the existing timing tests

Run: prefix + `tests/test_v2_timing_counts.py tests/test_v2_generation_pipeline.py tests/test_v2_generation_postprocessing.py tests/test_v2_intensity_postprocessing.py`
Expected: PASS.

- [ ] **Step 5: Commit** — "Add a timing count margin that turns close singles into doubles"

---

### Task 2: Center predicate and position-decode block

**Files:**
- Create: `map_creation/v2_center_view.py`
- Modify: `map_creation/v2_pipeline.py` `_positions_begin`, `_positions_apply`, `_positions_end` (~lines 597–656)
- Modify: `tools/config/config.py` (after `v2_pattern_obstacles`, ~line 272)
- Test: `tests/test_v2_center_view.py` (new), `tests/test_v2_generation_pipeline.py`

**Interfaces:**
- Produces (in `map_creation/v2_center_view.py`):
  - `CENTER_CELLS = frozenset({(1, 1), (2, 1)})`
  - `CENTER_CATEGORIES = (6, 7)` (`1 + y*4 + x`)
  - `gap_seconds() -> float`. Returns `v2_center_view_gap_seconds` when the
    master is on, else `0.`. Raises `ValueError` matching
    `"v2_center_view_gap_seconds"` unless the value is a finite real (not
    bool) `>= 0`.
  - `is_center(note: dict) -> bool`
  - `onset_times(notes: Iterable[dict]) -> list[float]`: sorted times of the
    non-chain-sample notes.
  - `has_follower(time: float, times: Sequence[float], gap: float) -> bool`:
    bisect over the sorted `times`, using the Global Constraints follower
    window with `eps = config.min_time_diff`.
  - `mask_positions(outputs: dict) -> tuple[dict, int]`. Returns new `red`/`blue`
    arrays of shape `(1, 13)` with categories 6 and 7 zeroed and renormalized.
    A hand whose categories 1–12 would be left with zero mass stays unmasked.
    The int is the number of such fallback hands.

- [ ] **Step 1: Write the failing tests** in `tests/test_v2_center_view.py`
  (note helper `_note(id, time, hand, x, y, d, **extra)`)

```python
def test_is_center_cells_hands_dots_and_chain_samples():
    # (1,1),(2,1) for hand 0 and 1, d=8 included -> True
    # (1,2),(0,1),(3,1),(2,0) -> False; kind="chain_sample" at (1,1) -> False

def test_has_follower_window_boundaries():
    times = [1., 1.02, 1.4]
    assert has_follower(1., times, .4)            # 1.4 inclusive
    assert not has_follower(1., [1., 1.02], .4)   # same onset (<= min_time_diff) excluded
    assert not has_follower(1., [1., 1.41], .4)
    assert not has_follower(1., times, 0.)

def test_gap_seconds_gated_and_validated(monkeypatch):
    # master off -> 0.; bad values (-.1, nan, True, "0.4") raise match "v2_center_view_gap_seconds"

def test_mask_positions_zeroes_center_and_renormalizes():
    # red mass on cats 6/7 removed, sums to 1, other ratios kept; fallback count 0

def test_mask_positions_falls_back_per_hand():
    # red cells only at cats 6/7 -> red unchanged, blue masked, fallback == 1
```

In `tests/test_v2_generation_pipeline.py`, add
`test_position_decode_blocks_center_when_next_event_is_close`. Build
`run = SimpleNamespace(...)` with:

- `candidates=[{"time": 1., "count": 1}, {"time": 1.3, "count": 1}]`
- `options={"history_length": 4}`, `state={"notes": []}`, `raw={}`
- `result=SimpleNamespace(stages={})`, `sampling=False`, `factor=0.`
- `rng=np.random.default_rng(0)`, `temperature=0.`

Call `_positions_begin(run)`. Then call `_positions_apply(run, candidate, output)`
for each candidate with `red = [.1, 0, 0, 0, 0, 0, .8, 0, .1, 0, 0, 0, 0]` and
`blue = [1, 0, ..., 0]`, both shaped `(1, 13)`. Expect:

- the note at `1.0` is at `(x=3, y=1)`, because category 6 is masked;
- the note at `1.3` is at `(1, 1)`, because it is the last candidate;
- `run.history[-2]["value"]` equals the first decoded pair;
- after `_positions_end(run)`, `run.raw["center_view_blocked_events"] == 1`;
- with `v2_center_view_gap_seconds = 0.`, both notes are at `(1, 1)`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: prefix + `tests/test_v2_center_view.py tests/test_v2_generation_pipeline.py -k "center"`
Expected: FAIL (module missing).

- [ ] **Step 3: Implement the module and the pipeline hooks**

**`_positions_begin`:**
- Set `run.center_gap = gap_seconds()` and `times = [c["time"] for c in run.candidates]`.
- Set `run.center_blocked = {t for t in times if run.center_gap > 0 and has_follower(t, times, run.center_gap)}`.
- Set `run.center_stats = {"blocked_events": 0, "fallbacks": 0}`.

**`_positions_apply`:**
- When `candidate["time"] in run.center_blocked`, call `mask_positions` on the
  raw `output` first, so the recovery helpers read the masked values.
- Call it again on the `_biased(...)` result before decoding, because a
  nonzero random factor can re-add center mass.
- Count the event once, and add the fallback counts.

**`_positions_end`:** when `run.center_gap > 0`, set
`run.raw["center_view_blocked_events"]` and
`run.raw["center_view_decode_fallbacks"]`.

**`config.py`:** add `v2_center_view_gap_seconds = .4`, with a comment saying
a middle-row center note needs this much time before the next note of either
hand, and `0` disables.

- [ ] **Step 4: Run the tests to verify they pass**, plus the pipeline suite

Run: prefix + `tests/test_v2_center_view.py tests/test_v2_generation_pipeline.py`
Expected: PASS. Fix tests that compare `raw_decisions` key sets exactly by
adding the new keys, never by removing behavior.

- [ ] **Step 5: Commit** — "Block middle-row center cells at position decode before close follow-ups"

---

### Task 3: Final center-view guard in forward repair

**Files:**
- Modify: `map_creation/v2_center_view.py`
- Modify: `map_creation/v2_forward_postprocessing.py:412-439` (`repair_notes`, both branches)
- Test: `tests/test_v2_center_view.py`, `tests/test_v2_forward_postprocessing.py`

**Interfaces:**
- Consumes:
  - `is_center`, `onset_times`, `has_follower` and `gap_seconds` from Task 2;
  - `LocalNoteIndex.accepts` and `remove_ids` from `v2_forward_clearance`;
  - `_gates`, `_findings` and `_overlap_conflicts` from `v2_forward_directions`;
  - `forbidden_cut` from `v2_playability_reach`.
- Produces: `enforce_center_view(notes: list[dict], index: LocalNoteIndex) -> dict`,
  returning `{"checked": int, "moved": int, "dropped": int, "dropped_notes": list}`.
  `dropped_notes` holds at most 20 entries of `{"id", "time", "hand", "x", "y", "d"}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_v2_center_view.py`
  (forward defaults as in `test_v2_forward_postprocessing.py::forward_defaults`)

```python
def test_guard_moves_center_with_other_hand_follower_outward():
    # L (1,1) d=1 at 1.0; R (3,0) d=1 at 1.2 -> L ends at (0,1); id/time/hand/d unchanged; moved == 1
def test_guard_keeps_terminal_center_note():
    # L (1,1) at 1.0, next note at 1.5 -> unchanged; checked == 0
def test_guard_off_side_note_goes_to_bottom_row():
    # L (2,1) d=1 with follower -> (2,0)
def test_guard_up_cut_skips_bottom_row():
    # L (1,1) d=0, (0,1) occupied by a same-time R note -> not moved to (1,0)/(0,0); dropped == 1
def test_guard_falls_through_blocked_candidate():
    # outward cell blocked by LocalNoteIndex conflict -> bottom row chosen
def test_guard_drop_removes_note_and_index_entry():
    # all candidates blocked -> note absent from list, id in index._dropped, dropped_notes[0]["id"]
def test_guard_center_double_moves_both_without_collision():   # Review Focus 2
    # L (1,1) d=1 and R (2,1) d=1 at 1.0, follower at 1.2 -> L (0,1), R (3,1)
def test_guard_center_dot_keeps_following_dots_legal():         # Review Focus 3
    # L (1,1) d=8 at 1.0 then L dots/arrows at 1.15, 1.3 -> audit_directions(notes) empty for flow/fast_counter
def test_guard_never_creates_forbidden_or_flow_findings():
    # randomized 200-note stream with seed: audit_directions findings after <= before, no forbidden_cut
def test_guard_disabled_when_gap_zero(monkeypatch):
    # v2_center_view_gap_seconds = 0. -> notes unchanged, all counts 0
```

In `tests/test_v2_forward_postprocessing.py`, add
`test_repair_notes_reports_center_view_last`. For both `v2_pattern_flow` False
and True:

- `report["center_view"]` exists;
- no remaining note satisfies `is_center(n) and has_follower(n["time"], onset_times(notes), .4)`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: prefix + `tests/test_v2_center_view.py -k guard tests/test_v2_forward_postprocessing.py::test_repair_notes_reports_center_view_last`
Expected: FAIL (`enforce_center_view` undefined).

- [ ] **Step 3: Implement `enforce_center_view`**

**Order and followers.** Walk the live `notes` list in chronological order
(`(time, id)`). Take the follower times from `onset_times(notes)`, computed
once, because times never change in this pass.

**Candidates.** Each is an `(x, y)` with `out = x - 1` for the left hand and
`x + 1` for the right hand, tried in this order:

1. `(out, 1)`, unless `out` is in `{1, 2}`;
2. `(x, 0)`;
3. `(out, 0)`.

Both bottom-row candidates are skipped when `d ∈ {0, 4, 5}`.

**Acceptance.** Accept the first trial `dict(note, x=, y=)` that passes all of:

- it lies inside `(0, 2)` for the left hand or `(1, 3)` for the right hand;
- `index.accepts(trial)`;
- `not forbidden_cut(trial)`;
- `not _overlap_conflicts(index, trial, dropped | index._dropped, same_hand, cross)`;
- it adds no new id to the `_findings(window, eps, flow_on, eps, fast, counter_on)`
  flow or counter sets, compared with the incumbent.

The window is the live same-hand notes within ±1.0 s, sorted, with the trial
substituted.

**Commit or drop.** On acceptance, mutate `note["x"], note["y"]` in place.
Otherwise drop the note: add it to `dropped`, call `index.remove_ids({id})`,
and record it. At the end, set
`notes[:] = [n for n in notes if n["id"] not in dropped]`.

**`repair_notes`.** Append
`report["center_view"] = center_view.enforce_center_view(notes, index)` as the
last pass of both branches, inside `playability_generation_phase()`. Pass the
live `notes` list, not `view`: hard passes drop from `notes` in place.

- [ ] **Step 4: Run the tests to verify they pass**, plus the forward suites

Run: prefix + `tests/test_v2_center_view.py tests/test_v2_forward_postprocessing.py tests/test_v2_forward_flow.py tests/test_v2_generation_pipeline.py`
Expected: PASS. Existing tests whose input has a fast-followed center note may
now see a moved or dropped note. Update their expectations only where the
guard explains the difference, and name the reason in the test.

- [ ] **Step 5: Commit** — "Guard forward repair output against vision-blocking center notes"

---

### Task 4: Additions cannot create a center block

**Files:**
- Modify: `map_creation/v2_center_view.py`
- Modify: `map_creation/v2_forward_expansion.py:51-99` (`validate_expansions`), `map_creation/v2_forward_expansion.py` `_ForwardGate.check`
- Test: `tests/test_v2_center_view.py`, `tests/test_v2_forward_expansion.py`, `tests/test_v2_note_emphasis.py`

**Interfaces:**
- Consumes: Task 2 predicates.
- Produces: `blocks_view(existing: Sequence[dict], proposed: Sequence[dict]) -> bool`.
  It returns True if either condition holds:
  - a proposed note is center with a follower in `existing + proposed`;
  - an existing center note had no follower in `existing` but has one in the
    merged set.

  Only notes within `gap + min_time_diff` of the proposed time span are
  inspected. Returns False when `gap_seconds() == 0` or `proposed` is empty.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_v2_center_view.py
def test_blocks_view_rejects_center_addition_with_other_hand_follower():
def test_blocks_view_rejects_addition_following_terminal_center_note():
def test_blocks_view_accepts_same_onset_copy_without_follower():
def test_blocks_view_ignores_chain_samples_and_far_notes():

# tests/test_v2_forward_expansion.py
def test_validate_expansions_rejects_delayed_copy_after_center_anchor():   # Review Focus 5
    # retained L (1,1) at 1.0 (terminal), copy kind="copy" anchor_id=it at 1.05 (0,0)
    # -> copy removed, report["rejected_copies"] == 1 and report["center_view_skipped"] == 1
    # also with v2_pattern_flow False (check runs outside the flow gate)

# tests/test_v2_note_emphasis.py
def test_forward_emphasis_rejects_center_stack_with_follower():
    # forward gate: stack proposal into (1,1)/(2,1) with a follower <= .4 s -> diagnostics["rejected"]["center_view"] >= 1
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: prefix + `tests/test_v2_center_view.py -k blocks_view tests/test_v2_forward_expansion.py tests/test_v2_note_emphasis.py -k center`
Expected: FAIL.

- [ ] **Step 3: Implement and hook**

`validate_expansions`:
- `existing = [n for n in notes if n["id"] not in batch_ids]`;
- `center_blocked = blocks_view(existing, batch)`, computed outside the
  `if pattern` block;
- add `not center_blocked` to `clear`;
- add `"center_view_skipped": int(center_blocked)` to both return dicts.

`_ForwardGate.check`: right after the forbidden-cut test, return
`"center_view"` when `blocks_view(self.notes, proposed)`.

- [ ] **Step 4: Run the tests to verify they pass**, plus the expansion and emphasis suites

Run: prefix + `tests/test_v2_center_view.py tests/test_v2_forward_expansion.py tests/test_v2_note_emphasis.py tests/test_v2_generation_pipeline.py`
Expected: PASS.

- [ ] **Step 5: Commit** — "Reject expansions and emphasis stacks that would block the center view"

---

### Task 5: Soft left/right cut-axis coupling at arrow decode

**Files:**
- Modify: `map_creation/v2_pipeline.py` (helpers next to `_sample_category`; `_arrows_begin`, `_arrows_apply`, `_arrows_end` ~lines 668–738)
- Modify: `tools/config/config.py` (after `v2_arrows_variety`, ~line 285)
- Test: `tests/test_v2_generation_pipeline.py`

**Interfaces:**
- Produces (module-private in `v2_pipeline.py`):
  - `_cross_axis(a: int, b: int) -> bool`: one in `(0, 1)`, the other in `(2, 3)`.
  - `_arrow_coupling() -> tuple[float, float]`: returns `(weight, window)`, with
    `weight = 1.` when the master is off. Raises `ValueError` matching
    `"v2_arrow_cross_axis_weight"` unless `0 < weight <= 1` (finite real, not
    bool). Raises one matching `"v2_arrow_pair_window_seconds"` unless the
    window is a finite real `>= 0`.
  - `_weight_cross_axis(probabilities: np.ndarray, partner: int, weight: float) -> np.ndarray`:
    returns a renormalized copy. It is unchanged when `partner` is not in `range(4)`.
  - `_decode_arrow_pair(red: np.ndarray, blue: np.ndarray, weight: float, temperature: float, rng) -> tuple[int, int]`.
    It builds the joint as `np.outer(red, blue)`, with entries where
    `_cross_axis(i, j)` multiplied by `weight`. It returns
    `divmod(_sample_category(joint.ravel(), temperature, rng), 9)` when
    `temperature > 0`, else the joint argmax.

- [ ] **Step 1: Write the failing tests** in `tests/test_v2_generation_pipeline.py`

```python
def test_cross_axis_pairs_only_vertical_with_horizontal():
    assert _cross_axis(0, 2) and _cross_axis(3, 1)
    assert not any(_cross_axis(a, b) for a, b in [(0, 1), (2, 3), (0, 4), (5, 2), (8, 2), (1, 8)])

def test_decode_arrow_pair_downweights_cross_axis():
    red = blue = np.full(9, 1 / 9)
    pairs = [_decode_arrow_pair(red, blue, .1, .9, rng) for _ in range(3000)]
    # cross-axis share < 3% (uniform would be 8/81 ~ 9.9%); never exactly zero over many draws
    # weight 1. -> share within 8/81 +- .02

def test_weight_cross_axis_single_partner_rules():
    # partner 0 scales directions 2,3 only and renormalizes; partners 4..8 -> unchanged

def test_arrow_coupling_weight_one_keeps_existing_path(monkeypatch):
    # monkeypatch _decode_arrow_pair and _weight_cross_axis to pytest.fail; weight 1. ->
    # test_note_sampling_flows_through_generate's setup completes; "arrow_cross_axis_weighted" not in raw

# Drive _arrows_begin/_arrows_apply on SimpleNamespace(state={"notes": [...]}, predictors={},
# options={}, length=4, sampling=False, factor=0., rng=default_rng(0), temperature=0., raw={},
# result=SimpleNamespace(stages={}), candidates=[...]) with v2_arrow_approach_prior = 0.
def test_arrow_coupling_single_uses_recent_partner_and_window(monkeypatch):
    # L note at 1.0 decodes d=0; R note at 1.2 with probabilities d=2:.5, d=1:.4, rest .1/7
    # weight .5, window .25 -> R gets d=1 and run.coupled_events == 1
    # R at 1.3 instead (0.3 s > window) -> R keeps d=2; L partner d=4 or d=8 -> R keeps d=2

def test_approach_prior_still_overrides_coupled_choice(monkeypatch):
    # v2_arrow_approach_prior = .6, unweighted max prob .5 -> direction == _approach_snap prior
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: prefix + `tests/test_v2_generation_pipeline.py -k "cross_axis or arrow_pair or arrow_coupling or approach_prior_still"`
Expected: FAIL (`ImportError` for the helpers).

- [ ] **Step 3: Implement**

**`_arrows_begin`:** set
`run.arrow_weight, run.arrow_window = _arrow_coupling()`, `run.last_arrow = {}`
and `run.coupled_events = 0`.

**`_arrows_apply`:**
- Collect the hands with a note at this time.
- **Only when `run.arrow_weight < 1`:**
  - **Two hands present:** take both directions from `_decode_arrow_pair`,
    passing `run.temperature` when sampling, else `0.`.
  - **One hand present:** let `partner = run.last_arrow.get(1 - hand)`. If
    `0 < time - partner[0] <= window + 1e-9` and `partner[1] in range(4)`,
    replace this hand's probabilities with `_weight_cross_axis(...)`.
  - Count each coupled event.
- Keep today's per-hand loop for everything else, including the approach-prior
  override. Its confidence test uses `output[color][0].max()` (unweighted), and
  the override still wins.
- After assigning, set `run.last_arrow[hand] = (time, final_direction)`.

With `weight == 1` the code path and RNG draws stay exactly as today.

**`_arrows_end`:** when `weight < 1`, set
`run.raw["arrow_cross_axis_weighted"] = run.coupled_events`.

**`config.py`:**
- `v2_arrow_cross_axis_weight = 1.`, with a comment: the weight on
  vertical+horizontal left/right pairs at doubles and at notes within the pair
  window of the other hand's note; `1` disables; must stay `> 0`.
- `v2_arrow_pair_window_seconds = .25`.

- [ ] **Step 4: Run the tests to verify they pass**, plus the pipeline and runtime suites

Run: prefix + `tests/test_v2_generation_pipeline.py tests/test_v2_generation_runtime.py`
Expected: PASS.

- [ ] **Step 5: Commit** — "Softly couple left/right cut axes at arrow decode"

---

### Task 6: Calibration and acceptance (lead-owned measurement)

The lead authors and checks the calibration script and every reported number.
Only the mechanical generation runs may be delegated.

**Files:**
- Create (outside the repo): `../devin-artifacts/vision-hands-20261204/calibrate.py`.
  It reuses `probe.py`'s `map_stats`, `by_band` and `summarize`, and writes
  `runs/<arm>/summary.json`.
- Modify: `tools/config/config.py` (calibrated defaults)

**Recipe (each arm):**

1. Create a fresh `runs/<arm>/input/` and copy the five `.egg` files into it
   (`main_multi` moves processed inputs). The audio is in
   `Data/prediction/new_map/12345_<song>/`:
   - Night raid with a dragon
   - BWB - Break the Horizon
   - BWB - No Sleep
   - Lola Blanc - Angry Too
   - Bunker Machen Laut
2. Set the run paths and flags:
   - `paths.songs_pred = runs/<arm>/input/`
   - `paths.new_map_path = runs/<arm>/output/`
   - `paths.temp_path = runs/<arm>/temp/`
   - `paths.bs_song_path = ""`
   - `config.export_results_to_bs = False`
3. Set the arm's config values and run
   `main_multi_par(3, [5, 6, 7, 8], export_results_to_bs=False)` under a
   `__main__` guard.
4. Record, per NPS band and against the human corpus:
   - probe metrics for every Standard difficulty in `output/`;
   - total note count;
   - guard `checked`/`moved`/`dropped`;
   - `center_view_blocked_events`.

   Read the last two from the saved run report (`report["report_path"]`):
   `results[*]["variants"][*]["diagnostics"]["forward_postprocessing"]["center_view"]`
   and `...["diagnostics"]["raw_decisions"]`.

**Arms:**

| Arm | `v2_center_view_gap_seconds` | `v2_timing_double_margin` | `v2_arrow_cross_axis_weight` |
| --- | --- | --- | --- |
| `control` | 0 | 0 | 1 |
| `center` | .4 | 0 | 1 |
| `m05`, `m10`, `m15`, `m20` | .4 | .05 / .10 / .15 / .20 | 1 |
| `w50`, `w25`, `w10` | .4 | chosen margin | .5 / .25 / .1 |

- [ ] **Step 1: Author `calibrate.py`;** dry-run it on one song with the `control` arm and check the summary by hand against `probe.py` output for that package.
- [ ] **Step 2: Run `control`, `center` and the four margin arms.** Choose the margin that minimizes the largest per-band deviation of the generated map-median doubles share from the human map-medians: 19.9 % (3–5), 17.1 % (5–7) and 15.2 % (7+). All covered bands must lie within ±3 points. If none qualify, report the closest margin and stop for the user.
- [ ] **Step 3: Run the weight arms with the chosen margin.** Choose the largest weight whose pooled vertical+horizontal doubles share is ≤ 2 % in every covered band. Also report the other-hand ≤ .4 s cross-axis share.
- [ ] **Step 4: Check acceptance on the final arm (the chosen margin and weight):**
  - zero exported middle-row center notes with a follower ≤ .4 s;
  - guard drops ≤ 0.5 % of notes;
  - note-count change versus `control` reported;
  - `report["failures"] == []`, and every package in `output/` decodes its
    four difficulties through `decode_package_notes`.

  If guard drops exceed 0.5 %, stop and report before changing defaults.
- [ ] **Step 5: Set the calibrated defaults** in `config.py`. Run prefix + `tests/test_v2_timing_counts.py tests/test_v2_center_view.py tests/test_v2_generation_pipeline.py` and expect PASS. Commit — "Calibrate doubles margin and cut-axis weight against the human corpus".

---

### Task 7: Documentation, goldens and full suite

**Files:**
- Modify: `docs/generation-v2.md`. Add a new subsection "Center view, timing
  doubles and cut-axis coupling (2026-12-04)" under the playability section,
  covering the settings, the rule and the diagnostics keys.
- Modify: `docs/baseline.md`. Add a dated entry with the Task 6 tables, the
  chosen values, the drop rate and the note-count change, and state that
  automated checks are not player approval.
- Modify: `docs/superpowers/specs/2026-11-08-playability-priority-review.md`.
  Append a "2026-12-04 addendum": the cut-axis relation of doubles and near
  pairs is now an active soft preference; hand-load balancing is explicitly
  unwanted; one-hand patterns stay.
- Modify: `AGENTS.md`. Add a short Direction mention of the center-view
  rule, timing doubles and arrow coupling, plus a Context-pointer bullet
  linking the new spec and the `generation-v2.md` subsection.
- Modify, if needed: `tests/fixtures/flow_signature_goldens.json`.

- [ ] **Step 1: Run the opt-in flow-signature gate:** prefix + `tests/test_flow_signature_comparison.py -m comparison`. If it fails only because of the guard's moves or drops, inspect the counter diff and regenerate with `FLOW_SIGNATURE_UPDATE_GOLDENS=1`. The 80 % floors on bottom-down and inner-top fast counters must still hold without lowering them. Record the before/after counters in the commit body.
- [ ] **Step 2: Write the documentation changes listed above.**
- [ ] **Step 3: Run the full CPU suite once:** prefix + `-m 'not comparison'`. Expect all tests to pass, and record the count.
- [ ] **Step 4: Commit** — "Document center view, timing doubles and cut-axis coupling"
