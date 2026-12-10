# Fast Horizontal Ban in Dense v2 Patterns — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hard-remove horizontal colored-note arrows (`d` 2/3) from locally dense, chart-relative fast areas in forward v2 generation, recutting them early enough for later repositioning, while keeping paired note count/NPS within 3% of the current production output.

**Architecture:** A new helper module builds one frozen, vectorized local-BPS profile per chart. Note cleanup builds it once after the onset snap and intro floor, passes it to forward note repair and stores it under a private state key for the copy gates and the final net. Forward hard-direction enforcement gains an optional profile: a drop-free, horizontal-only early pass before positioning, then horizontal exclusion in every later hard pass. Pattern repair reads the dense note ids from its flow context; expansion/emphasis admission and the final net consult the same profile. Without a profile every function behaves exactly as today, including its report keys.

**Tech Stack:** Python, NumPy, pytest; WSL CPU environment (`source /home/frede/.local/share/infernosaber-baseline/env.sh`, run from the repository root).

**Spec:** `docs/superpowers/specs/2026-12-09-fast-horizontal-density-design.md` — read it first. The swing-event definition (stack tolerance `min_time_diff`), fixed-width moving average, strict percentile cutoff, frozen profile, drop-free early pass, mutation surface and 3% gate are contractual.

## Baseline Evidence

Read-only probe (`../devin-artifacts/vision-hands-20261204/fast_horizontal_probe.py`, spec classifier implemented inline) on the 20 installed AX playtest charts (`CustomLevels/ax_*`, settings 5-8, the closest available packages to current production):

| percentile | dense horizontals | share of all 23480 notes | worst chart |
|---|---:|---:|---|
| 50 | 615 of 1277 horizontals | 2.62% | BWB - No Sleep/Easy, 7.3% |
| 60 | 475 | 2.02% | BWB - No Sleep/Easy, 7.3% |
| 75 | 278 | 1.18% | BWB - No Sleep/Easy, 3.2% |

At percentile 50, 8 of 20 charts have more than 3% of their notes as dense horizontals, and the mean dense share of swing events is 0.40 (ties keep it below the nominal 0.50). The 3% gate is therefore reachable only when most dense horizontals are recut, not dropped: the worst chart needs at least ~59% recut success. That is why the early pass is drop-free and Task 6 reports recut success per chart.

## Global Constraints

- Horizontal means only directed colored notes with `d in (2, 3)`. Dots, chains, arcs, walls, bombs and lighting are out of scope.
- One profile per generated chart (one variant run), built once; no consumer recomputes density. Batch work is vectorized; callers filter to horizontal notes before any profile query, so batches without horizontals cost no NumPy call.
- `v2_fast_horizontal_bps_percentile = 50` default; finite number in `[0, 100]`, booleans rejected; `100` disables (no profile built).
- No profile ⇒ identical behavior and identical report dicts (no new keys). Direct test callers, search mode, v1 and playability-off paths must not change.
- Naming: in the touched modules `fast` already means the fixed `v2_fast_gap_seconds` same-hand gap (`_fast_ids`, the `fast_ids` local in `enforce_directions`, `fast_member`, the `fast` returned by `_gates()`). New code uses `dense` for the density rule (`dense_ids`, `is_dense`, `ban_horizontal`) and must never reuse or shadow those locals. User-facing names (config, diagnostics keys, rejection reasons, docs) keep `fast_horizontal`, the player's term.
- The early pass never drops notes.
- Do not change timing, density targets, difficulty labels, hand assignment, models, dot mass, AX arrow weights, accent doubles, shared swings or package formats.
- Preserve CRLF line endings in the CRLF files touched here (`map_creation/*.py`, `tests/*.py`, `tools/config/config.py`, docs). New files: CRLF, matching neighbors.
- Do not push, install playtest maps, bump versions or release. Commit locally per task.
- Generation evidence is append-only: new arm names under `../devin-artifacts/vision-hands-20261204/runs/`; never overwrite existing arms. The Beat Saber library is read-only input for the probe.

## Review Focus

1. A uniform chart has no fast areas, including its first and last notes — `test_uniform_density_marks_nothing_fast` (Task 1).
2. Same-hand notes within `.02 s` collapse to one swing; red/blue doubles count twice — `test_swing_events_collapse_same_hand_stacks_only` (Task 1).
3. The early pass recuts a dense horizontal ping-pong run to vertical and never drops; the normal pass is the only repair-time drop site — `test_early_pass_recuts_dense_run_to_vertical`, `test_early_pass_never_drops` (Task 2).
4. No profile means no behavior change and no new report keys — `test_no_profile_keeps_existing_behavior` (Task 2), the no-profile halves of the Task 4 tests.
5. Final validation uses the frozen profile — `test_final_validation_uses_frozen_profile` (Task 5).
6. The paired gate is read only on seeded pairs with identical pre-repair decode counts (Task 6, Step 3).

---

### Task 1: Density profile helper and config

**Files:**
- Create: `map_creation/v2_fast_horizontal.py`
- Modify: `tools/config/config.py` (next to `v2_arrow_cross_axis_weight`, line 307)
- Create: `tests/test_v2_fast_horizontal.py`

**Interfaces (produced, used by all later tasks):**

```python
STATE_KEY = "_fast_horizontal_profile"
HORIZONTAL = (2, 3)
WINDOW_SECONDS = 1.

def validated_percentile() -> float
    # reads config.v2_fast_horizontal_bps_percentile; ValueError naming the setting
    # for bool, non-numeric, NaN/inf, < 0 or > 100

@dataclass(frozen=True)
class DensityProfile:
    events: np.ndarray       # sorted swing-event times (float64)
    cutoff: float            # percentile of per-event local BPS
    percentile: float
    window: float
    def local_bps(self, times) -> np.ndarray   # vectorized moving average
    def dense_mask(self, times) -> np.ndarray  # local_bps(times) > cutoff + 1e-9
    def is_dense(self, time) -> bool

def swing_event_times(notes, eps=None) -> np.ndarray
    # eps defaults to config.min_time_diff (.02). Per hand: sorted times; a note starts a
    # new event when its gap to the previous same-hand time exceeds eps + 1e-9 (vectorized
    # np.diff mask, first time always kept). Chain samples (kind == "chain_sample") ignored.
    # Both hands concatenated and sorted, so red/blue doubles stay two events.

def build_profile(notes, percentile=None, window=WINDOW_SECONDS) -> DensityProfile | None
    # percentile None -> validated_percentile(); None when percentile >= 100,
    # fewer than 2 events, or zero event span

def dense_ids(notes, profile) -> set
    # ids of notes at dense times; one dense_mask call; empty set if profile is None

def dense_horizontal_ids(notes, profile) -> list
    # filters d in HORIZONTAL first and returns [] before any NumPy work when none remain
    # or profile is None; otherwise one dense_mask call; chronological (time, id) order

def summary(profile, seconds=0.) -> dict
    # builtin Python types only (goes into the JSON run report):
    # {"active": True, "percentile", "cutoff_bps", "events", "dense_event_share", "seconds"};
    # {"active": False} for None
```

`local_bps(times)`: half-open window `[t - w/2, t + w/2)`, `count = searchsorted(events, t + w/2, "left") - searchsorted(events, t - w/2, "left")`, divided by `w` (fixed width, per spec). Half-open keeps evenly spaced swings at their true rate (an inclusive window counts 3 swings per second at a .5 s spacing). Per-event values come from `local_bps(events)`; `cutoff = float(np.percentile(per_event, percentile))`.

Why the stack tolerance: the frozen multiplier vocabulary places learned copies at `dt ∈ {0, .005, .01, .015, .02}` after their anchor. Exact-time matching would count each copy as an extra swing, breaking "same-hand stacks count once" in any profile taken after expansion (the Task 6 drift audit). Consecutive-gap clustering matches the project's `min_time_diff` stack semantics.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_v2_fast_horizontal.py` (import the module as `from map_creation import v2_fast_horizontal as fh`) with an autouse fixture copying `forward_defaults` from `tests/test_v2_forward_postprocessing.py` (same keys/values, plus `v2_fast_horizontal_bps_percentile = 50.` and `v2_shared_fast_swings = False`), the same `_note` helper, and:

```python
def test_percentile_validation(monkeypatch):
    for bad in (True, "50", float("nan"), float("inf"), -.1, 100.1):
        monkeypatch.setattr(config, "v2_fast_horizontal_bps_percentile", bad)
        with pytest.raises(ValueError, match="v2_fast_horizontal_bps_percentile"):
            fh.validated_percentile()
    for good in (0, 50, 62.5, 100):
        monkeypatch.setattr(config, "v2_fast_horizontal_bps_percentile", good)
        assert fh.validated_percentile() == float(good)

def test_swing_events_collapse_same_hand_stacks_only():
    notes = [_note(0, 1., 0, 0, 1, 0), _note(1, 1., 0, 1, 1, 0),      # same-hand stack
             _note(2, 1.015, 0, 2, 1, 0),                              # copy offset: same event
             _note(3, 1., 1, 3, 1, 0),                                 # opposite hand counts
             _note(4, 1.05, 0, 0, 0, 1)]                               # beyond .02 s: new event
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

def test_dense_horizontal_ids_only_returns_dense_d2_d3():
    # _dense_sparse_chart with horizontals, a vertical, a diagonal and a dot inside the
    # dense area plus one horizontal in the sparse area; only the dense horizontals return,
    # in chronological order

def test_dense_horizontal_ids_skips_numpy_without_horizontals(monkeypatch):
    # monkeypatch fh.DensityProfile.dense_mask to raise; a batch of verticals/diagonals/dots
    # returns [] (the filter-first contract the copy gates rely on)

def test_summary_is_json_safe():
    profile = fh.build_profile(_dense_sparse_chart(), percentile=50.)
    data = json.loads(json.dumps(fh.summary(profile, seconds=.01)))
    assert data["active"] and data["percentile"] == 50. and data["events"] > 0
    assert fh.summary(None) == {"active": False}
```

Add a module-level `_dense_sparse_chart()` fixture builder used here and in Tasks 2-5: a sparse area of ~24 alternating-hand notes at `.8 s` spacing followed by a dense area of ~12 alternating-hand notes at `.12 s` spacing (same-hand gap `.24 s`, so the fixed `.2 s` fast-counter rule stays inactive). Sparse events must outnumber dense events so the median falls in the sparse band. Hand 0 uses `x = 0`, hand 1 `x = 3`, `y = 1`. Provide `DENSE_MID`/`SPARSE_MID` constants and parameters for the hand-0 directions in each area.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q`
Expected: FAIL (module and setting missing)

- [ ] **Step 3: Implement**

Add to `tools/config/config.py`:

```python
v2_fast_horizontal_bps_percentile = 50  # forward v2: horizontal cuts (d 2/3) are recut to vertical/
                                        # diagonal where local swing density (centered 1 s moving
                                        # average of distinct (time, hand) swings; same-hand notes
                                        # within min_time_diff count once) is strictly above this
                                        # percentile of the chart's own values; higher = fewer
                                        # fast areas; 100 disables
```

Implement `map_creation/v2_fast_horizontal.py` per the interface block using NumPy only (no project imports beyond `tools.config`). The module docstring states that "fast pattern" in the player's wording means this local density rule, distinct from `v2_fast_gap_seconds`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q`
Expected: PASS

- [ ] **Step 5: Cross-check the helper against the spec probe**

Run: `python ../devin-artifacts/vision-hands-20261204/fast_horizontal_probe.py --helper`
Expected: exactly `p50: 615`, `p60: 475`, `p75: 278` dense horizontals of 23480 notes, matching the inline spec mode. Any difference means the helper deviates from the spec (window edges, stack collapse, tie handling); fix the helper, not the probe.

- [ ] **Step 6: Commit**

```bash
git add tools/config/config.py map_creation/v2_fast_horizontal.py tests/test_v2_fast_horizontal.py
git commit -m "Add per-chart local swing density profile"
```

---

### Task 2: Horizontal-aware hard direction enforcement and the early pass

**Files:**
- Modify: `map_creation/v2_forward_directions.py` (`_arrow_order` line 301, `enforce_directions` line 315)
- Modify: `map_creation/v2_forward_postprocessing.py` (`repair_notes` line 420)
- Test: `tests/test_v2_fast_horizontal.py`

**Interfaces:**
- `_arrow_order(note, pred, *, ban_horizontal=False)` — with the ban, removes `d in (2, 3)`; when the note's current `d` is horizontal, stable-partitions verticals (0, 1) before diagonals (4-7). Without the ban: unchanged output (the reference oracle in `tests/test_v2_forward_postprocessing.py` calls it positionally). The cell loop stays outer, so the order is per cell: incumbent cell verticals, incumbent cell diagonals, then the nearest other cell (spec builder call: minimal displacement).
- `enforce_directions(notes, index, *, can_place=None, horizontal_profile=None, horizontal_only=False)`.
- `repair_notes(notes, *, rng=None, cap=None, logger=None, horizontal_profile=None)`; report gains `"fast_horizontal"` (early-pass stats) only when a profile is given.

**Early-pass semantics (`horizontal_only=True`):**
- Under `v2_hard_direction_policy == "drop"` return the empty stats immediately; the normal pass owns drop-policy removals.
- Seed only `fh.dense_horizontal_ids(view, profile)`; skip `_detect`.
- Never drop. Where the normal pass would call `drop()` (no accepted candidate, or the repaired-twice branch), keep the incumbent and count `stats["unresolved"] += 1`. Successors re-flagged by an accepted recut are repaired under the same no-drop rule.
- Consequences to preserve: `notes` is never rewritten, so `repair_notes`'s `view` (shared by `_reach_pass`'s `SpeedGroups` indices and `_collision_pass`) stays valid; the end-of-call residual `ValueError` (which audits every flow/fast-counter id, including pre-existing ones this pass never seeded) cannot trigger.

**Normal-pass semantics with a profile:** seed `detected["flow"] | detected["counter"] | set(dense_horizontal_ids)`; drop policy, `_MAX_PROPOSALS`, cell order, collision non-worsening and the residual `ValueError` unchanged; drop receipts add `"horizontal_fast": horizontal_bad`.

**Stats:** with a profile, add `"dense_horizontal"` (seeded dense horizontal count) and, in the early pass, `"unresolved"`. Without a profile the stats dict keys are exactly today's.

- [ ] **Step 1: Write the failing tests**

```python
def test_arrow_order_bans_horizontals_and_prefers_verticals():
    from map_creation.v2_forward_directions import _arrow_order
    note = _note(0, 1., 0, 0, 1, 2)
    pred = (.7, 0, 1, 3)
    assert _arrow_order(note, pred) == <today's order>          # pin current output literally
    banned = _arrow_order(note, pred, ban_horizontal=True)
    assert not {2, 3} & set(banned)
    assert [d for d in banned if d in (0, 1)] == banned[:2]

def test_early_pass_recuts_dense_run_to_vertical():
    # _dense_sparse_chart: hand-0 dense notes ping-pong 3,2,3,2...; last hand-0 sparse note d=1;
    # hand-1 notes vertical ping-pong everywhere; all flow-legal before the pass
    notes = _dense_sparse_chart(...)
    profile = fh.build_profile(notes, percentile=50.)
    stats = enforce_directions(notes, LocalNoteIndex(notes), horizontal_profile=profile,
                               horizontal_only=True)
    dense0 = [n for n in notes if n["hand"] == 0 and profile.is_dense(n["time"])]
    assert stats["dense_horizontal"] == len(dense0) and stats["dropped"] == 0
    assert stats["unresolved"] == 0 and stats["relocated"] == 0
    assert all(n["d"] in (0, 1) for n in dense0)
    assert fh.dense_horizontal_ids(notes, profile) == []

def test_early_pass_never_drops():
    # the same chart, enforce_directions(..., can_place=lambda trial: False,
    # horizontal_only=True): every dense horizontal keeps d/x/y, stats["unresolved"] equals
    # the seeded count, stats["dropped"] == 0, len(notes) unchanged.
    # Then the normal pass (horizontal_only=False, same can_place) drops them and every
    # receipt carries "horizontal_fast": True; audit_directions(notes) stays clean.

def test_early_pass_leaves_unrelated_violations_alone():
    # add one slow, flow-violating hand-1 pair in the sparse area plus the boxed-in dense
    # horizontals from the previous test: the early pass returns without raising and the
    # unrelated pair is unchanged (it is the normal pass's job)

def test_repair_notes_leaves_no_dense_horizontals():
    # fixture default (v2_pattern_flow False): repair_notes(notes, cap=lambda n: 9.,
    # rng=_ConstantDraw(), horizontal_profile=profile); no dense note has d in (2, 3),
    # len(notes) unchanged, out["fast_horizontal"]["dropped"] == 0,
    # audit_directions(notes) == {"flow": [], "fast_counter": []}

def test_slow_horizontal_is_untouched():
    # same chart with sparse hand-0 notes ping-ponging 2/3 (flow-legal); after repair_notes with
    # the profile, every sparse horizontal keeps its d, x, y

def test_drop_policy_skips_early_pass(monkeypatch):
    monkeypatch.setattr(config, "v2_hard_direction_policy", "drop")
    # enforce_directions(..., horizontal_only=True) changes nothing and drops nothing;
    # enforce_directions(..., horizontal_profile=profile) drops the dense horizontals with
    # "horizontal_fast": True receipts

def test_no_profile_keeps_existing_behavior():
    # the dense horizontal chart through repair_notes without horizontal_profile:
    # horizontals survive and "fast_horizontal" not in the report; and on a flow-violating
    # fixture enforce_directions(..., horizontal_profile=None) returns exactly today's stats
    # dict (same keys and values, recorded literally before implementing)
```

Replace `<today's order>` and the recorded stats with literal values computed from the current code before implementing (record them; do not derive expected values from the new code).

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q -k "arrow_order or early_pass or repair_notes_leaves or slow_horizontal or drop_policy or no_profile"`
Expected: FAIL (unknown keyword arguments)

- [ ] **Step 3: Implement in `v2_forward_directions.py`**

1. `_arrow_order`: add the keyword-only `ban_horizontal` per the interface.
2. `enforce_directions`:
   - After `view = _ordered(notes)`: `dense = fh.dense_ids(view, horizontal_profile)` (times never change in this function). Move the early return below it: `if not notes or not (flow_on or counter_on or dense): return stats`.
   - `violates()` returns `(flow_bad, counter_bad, horizontal_bad)` with `horizontal_bad = note["id"] in dense and note["d"] in (2, 3)`. Update every caller: worklist checks, `recheck_successors`, the repaired-twice branch and `drop()`.
   - Seeding, early-pass no-drop handling, drop-policy skip and stats per the semantics above. Route both drop sites through one small helper that either drops or counts `unresolved`, so the two modes cannot drift.
   - In the candidate loop, call `_arrow_order(note, pred, ban_horizontal=note["id"] in dense)`.

- [ ] **Step 4: Implement in `repair_notes`**

1. Add the keyword `horizontal_profile=None`.
2. Inside `playability_generation_phase()`, before the flow/non-flow branch: if a profile is given, `report["fast_horizontal"] = enforce_directions(notes, index, can_place=fence, horizontal_profile=horizontal_profile, horizontal_only=True)`.
3. Pass `horizontal_profile=horizontal_profile` to both later `enforce_directions` calls and to the center-view `direction_recovery` call.

- [ ] **Step 5: Run focused and neighboring suites**

Run: `python -m pytest tests/test_v2_fast_horizontal.py tests/test_v2_forward_postprocessing.py tests/test_v2_center_view.py -q`
Expected: PASS with no edits to pre-existing tests (no profile ⇒ unchanged behavior). A pre-existing failure means the no-profile path changed; fix the code, not the test.

- [ ] **Step 6: Commit**

```bash
git add map_creation/v2_forward_directions.py map_creation/v2_forward_postprocessing.py tests/test_v2_fast_horizontal.py
git commit -m "Recut dense horizontal cuts before forward positioning"
```

---

### Task 3: Pattern-flow repair guard

**Files:**
- Modify: `map_creation/v2_forward_flow.py` (`FlowContext.__init__` line 120, `repair_patterns` wrapper line 302)
- Modify: `map_creation/v2_forward_patterns.py` (`repair_patterns` line 566, `_repair_note` line 423, `_check_chunk` line 169)
- Modify: `map_creation/v2_forward_postprocessing.py` (pass the profile to `flow.repair_patterns`)
- Test: `tests/test_v2_fast_horizontal.py`

**Interfaces:** the dense ids travel on the flow context instead of through signatures, because `_check_chunk` has four callers (lane, wave, phrase and `v2_forward_lanes._attempt` lateral overlays) that all already receive the context.
- `FlowContext.__init__` sets `self.dense_ids = frozenset()`; every other `FlowContext` user (reach pass, expansion gate, shared swings) keeps the empty default.
- `repair_patterns(notes, index, cap, horizontal_profile=None)` in both modules; the patterns version sets `context.dense_ids = frozenset(fh.dense_ids(notes, horizontal_profile))` right after building the context. Times never change in pattern repair, so the set stays valid for the whole call.
- `_repair_note` skips `d in (2, 3)` when `note["id"] in context.dense_ids`.
- `_check_chunk` rejects with reason `"fast_horizontal"` via the existing `_reject(report, family, reason, notes)` when any chunk note has `d in (2, 3)` and its id is in `context.dense_ids`. Place it with the other per-note checks, before the style aggregate. This is defensive for waves, phrases and lateral cycles (their motifs use vertical/diagonal arrows) and real for lane translations, which keep incumbent arrows.

- [ ] **Step 1: Write the failing tests**

```python
def test_pattern_local_repair_skips_horizontals_for_dense_notes(monkeypatch):
    # v2_pattern_flow = True; monkeypatch flow.style_cost so horizontal trials cost 0 and every
    # other trial costs more than the incumbent: without dense ids a dense note is recut to
    # d 2/3 (assert this baseline in the test), with context.dense_ids set it is not
def test_pattern_local_repair_still_allows_slow_horizontals(monkeypatch):
    # same monkeypatch on a sparse-area note: the horizontal recut is still accepted
def test_pattern_chunk_rejects_dense_horizontal():
    # build the context, set context.dense_ids, call _check_chunk on a chunk containing a
    # dense d=2; it returns None and report["rejections"] has a "...:fast_horizontal" key
@pytest.mark.parametrize("pattern_flow", [False, True])
def test_repair_notes_leaves_no_dense_horizontals_both_branches(monkeypatch, pattern_flow):
    # production uses v2_pattern_flow = True; the Task 2 dense horizontal chart through
    # repair_notes(..., horizontal_profile=profile) ends with dense_horizontal_ids == [],
    # clean audit_directions and an unchanged note count in both branches
```

Use the existing `tests/test_v2_forward_flow.py` helpers for `FlowContext`/`LocalNoteIndex` setup and `_check_chunk` inputs.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q -k "pattern_ or both_branches"`
Expected: FAIL

- [ ] **Step 3: Implement** per the interface block; `repair_notes` calls `flow.repair_patterns(notes, index, cap, horizontal_profile=horizontal_profile)`.

- [ ] **Step 4: Run**

Run: `python -m pytest tests/test_v2_fast_horizontal.py tests/test_v2_forward_flow.py tests/test_v2_forward_postprocessing.py -q`
Expected: PASS, pre-existing tests unchanged.

- [ ] **Step 5: Commit**

```bash
git add map_creation/v2_forward_patterns.py map_creation/v2_forward_flow.py map_creation/v2_forward_postprocessing.py tests/test_v2_fast_horizontal.py
git commit -m "Keep pattern repair from reintroducing dense horizontals"
```

---

### Task 4: Expansion and emphasis admission gates

**Files:**
- Modify: `map_creation/v2_forward_expansion.py` (`validate_expansions` line 51, `_ForwardGate.check` line 170)
- Test: `tests/test_v2_fast_horizontal.py` (reuse `_retained` and state shapes from `tests/test_v2_forward_expansion.py`)

**Interfaces:** both read `state.get(fh.STATE_KEY)`.
- `validate_expansions`: `dense_horizontal = fh.dense_horizontal_ids(batch, profile)`; add `and not dense_horizontal` to `clear`. When a profile is present, both return dicts gain `"rejected_fast_horizontal"`: `len(batch)` when the batch is rejected and contains a dense horizontal, else `0` — an upper bound on copies the rule cost, since a batch can fail several checks at once. `v2_pipeline._rejections` aggregates it automatically. Without a profile the dicts are unchanged.
- `_ForwardGate.check`: right after the `forbidden_cut` check, return `"fast_horizontal"` when `fh.dense_horizontal_ids(proposed, self.state.get(fh.STATE_KEY))` is non-empty. The emphasis pass reports it as `note_emphasis.rejected.fast_horizontal` through its existing reason counter. Emphasis copies inherit their anchor's time and arrow, so this gate is defensive (a surviving dense anchor is never horizontal).
- Chains are not checked (out of scope).
- Accepted approximation: a learned copy sits up to .02 s after its anchor and is classified at its own time, so a copy of a slow horizontal anchor can land just across a window edge and be rejected. That costs a copy, never leaves a residual, and is counted in `rejected_fast_horizontal`.

- [ ] **Step 1: Write the failing tests**

```python
def test_expansion_rejects_dense_horizontal_copy():
    # dense/sparse retained base; one copy (kind="copy", anchor_id=<dense anchor>) with d=2 at a
    # dense time on a free cell; state[fh.STATE_KEY] = profile
    # validate_expansions removes it and reports rejected_fast_horizontal == 1
def test_expansion_keeps_slow_horizontal_copy_and_ignores_missing_profile():
    # the same copy shape in the sparse area is accepted (rejected_fast_horizontal == 0); the
    # dense copy is accepted when STATE_KEY is absent and "rejected_fast_horizontal" is not in
    # the report (proves the no-profile path is unchanged)
def test_emphasis_gate_rejects_dense_horizontal_copy():
    # _ForwardGate(state, song=None, eps=.02).check([dense d=2 copy]) == "fast_horizontal"
```

These tests also monkeypatch the extra `expansion_defaults` keys from `tests/test_v2_forward_expansion.py` (`v2_playability_enabled`, `v2_playability_reach`, `emphasize_beats_*`, `v2_speed_cap_scale = 0.`), which `_ForwardGate` reads. Check that the copy passes all other gates (cell, center view, direction guard) by asserting acceptance without the profile first, so the new rule is the isolated cause.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q -k "expansion or emphasis_gate"`
Expected: FAIL

- [ ] **Step 3: Implement** per the interface block.

- [ ] **Step 4: Run**

Run: `python -m pytest tests/test_v2_fast_horizontal.py tests/test_v2_forward_expansion.py tests/test_v2_note_emphasis.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add map_creation/v2_forward_expansion.py tests/test_v2_fast_horizontal.py
git commit -m "Reject dense horizontal expansion and emphasis copies"
```

---

### Task 5: Pipeline wiring and final validation

**Files:**
- Modify: `map_creation/v2_pipeline.py` (`_note_cleanup` line 931, `_finalize` line 1255, `_validate_state` line 1294)
- Test: `tests/test_v2_fast_horizontal.py`, plus one assertion in an existing forward `generate` test in `tests/test_v2_generation_pipeline.py`

**Interfaces:**
- `_note_cleanup`: after the intro floor, in forward mode with notes: time `profile = fh.build_profile(run.state["notes"])` (validates the setting) with `perf_counter`; `run.result.diagnostics["fast_horizontal"] = fh.summary(profile, elapsed)`; when not `None`, `run.state[fh.STATE_KEY] = profile`. Pass `horizontal_profile=profile` to `repair` only when `"horizontal_profile" in inspect.signature(repair).parameters` (the existing `locked_times` pattern) and the profile is not `None`.
- `_finalize`: `run.state.pop(fh.STATE_KEY, None)` next to the existing `_tracks`/`_occupancy` pops, after `_validate_state`. The retained-snapshot check runs before `_validate_state`, so final-net drops of retained notes stay allowed exactly like today's flow residual drops.
- `_validate_state` (forward branch): `profile = state.get(fh.STATE_KEY)`; `dense = fh.dense_horizontal_ids(state["notes"], profile)`; when a profile exists record `findings["fast_horizontal_residual"] = len(dense)`; add `dense` to `residual` so the existing loop also removes anchored copies, chains and arcs; after drops, include a re-check of `fh.dense_horizontal_ids` in the existing `ValueError` condition and extend its message with "fast-horizontal". Never rebuild the profile here.

- [ ] **Step 1: Write the failing tests**

```python
def test_note_cleanup_builds_one_profile_and_passes_it(monkeypatch):
    # run = SimpleNamespace(postprocessors=SimpleNamespace(repair_notes=spy), state={"notes":
    # _dense_sparse_chart(), "chains": []}, playability_mode="forward", rng=None, logger=None,
    # result=SimpleNamespace(diagnostics={})); _note_cleanup(run)
    # spy received horizontal_profile is state[fh.STATE_KEY]; diagnostics["fast_horizontal"]
    # reports active True, percentile 50 and a float "seconds"
def test_note_cleanup_percentile_100_builds_nothing(monkeypatch):
    # no STATE_KEY, spy called without horizontal_profile, diagnostics {"active": False}
def test_final_validation_drops_fast_horizontal_and_dependents():
    # state as in test_validate_state_forward_drops_residual_overlap plus STATE_KEY; a dense
    # retained d=2 with one anchored copy and one chain anchored on it; all three are removed,
    # findings["fast_horizontal_residual"] == 1 and hard_dropped_final counts the note drop set
def test_final_validation_keeps_slow_horizontal_and_ignores_missing_profile():
    # slow horizontal survives; without STATE_KEY no "fast_horizontal_residual" finding
def test_final_validation_uses_frozen_profile(monkeypatch):
    # monkeypatch fh.build_profile to fail the test if called; _validate_state still drops the
    # dense horizontal using state[fh.STATE_KEY]
```

In `tests/test_v2_generation_pipeline.py`, extend one existing forward `generate` test: `fh.STATE_KEY not in result.state` and `"fast_horizontal" in result.diagnostics`.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/test_v2_fast_horizontal.py -q -k "note_cleanup or final_validation"`
Expected: FAIL

- [ ] **Step 3: Implement** per the interface block.

- [ ] **Step 4: Run the focused coverage set**

Run: `python -m pytest -q tests/test_v2_fast_horizontal.py tests/test_v2_forward_flow.py tests/test_v2_forward_postprocessing.py tests/test_v2_forward_expansion.py tests/test_v2_note_emphasis.py tests/test_v2_generation_pipeline.py tests/test_v2_generation_postprocessing.py tests/test_v2_calm_effects.py tests/test_v2_flow_signature.py tests/test_v2_center_view.py tests/test_v2_shared_swings.py`
Expected: PASS. Pipeline tests that now see horizontals recut because the default percentile is 50 are failing on the intended behavior: pin `v2_fast_horizontal_bps_percentile = 100` only in tests whose subject is something else, and list each such edit in the task report.

- [ ] **Step 5: Commit**

```bash
git add map_creation/v2_pipeline.py tests/test_v2_fast_horizontal.py tests/test_v2_generation_pipeline.py
git commit -m "Wire the frozen density profile through forward generation"
```

---

### Task 6: Full verification, seeded paired NPS gate and documentation

**Files:**
- Create (outside the repo, not committed): `../devin-artifacts/vision-hands-20261204/fast_horizontal_arms.py`
- Modify: `docs/generation-v2.md`, `docs/baseline.md`, `AGENTS.md`

- [ ] **Step 1: Full CPU suite**

Run: `python -m pytest -q -m "not comparison"`
Expected: PASS (only the established comparison tests deselected).

Then run the opt-in gate: `python -m pytest -q tests/test_flow_signature_comparison.py -m comparison`
Expected: PASS unchanged; it calls `repair_notes` without a profile. Do not regenerate goldens.

- [ ] **Step 2: Generate seeded paired arms**

Why seeding: production samples positions and arrows at `v2_note_sample_temperature = .9` from an unseeded `np.random.default_rng()` in `v2_pipeline.variant_run` (`generate_batch` passes no `rngs`), so two production runs are independent draws. Existing same-setting arms differ by up to about ±2% per chart (`center-fenced` vs `center-recovery`: 0.981-1.019; `control` vs `dry-control`: 0.997-1.006), a large share of the 3% budget. Seeding in the harness makes both arms decode identically, so any difference comes from the rule. Production code stays unseeded.

`fast_horizontal_arms.py`:

```python
import json, shutil, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import calibrate  # puts the repository on sys.path; provides SONGS, SETTINGS, DATA

SEED = 20261210


def _seed_variants():
    # Both generate() and generate_variants() look variant_run up at call time. Spawned pool
    # workers would not inherit this patch, so the arms run serially in this process.
    import numpy as np
    from map_creation import v2_pipeline
    original = v2_pipeline.variant_run

    def seeded(song, requested_nps, *args, rng=None, audio_path=None, **kwargs):
        if rng is None:
            stem = Path(str(audio_path)).stem
            rng = np.random.default_rng(
                [SEED, zlib.crc32(stem.encode()), int(round(float(requested_nps) * 1e6))])
        return original(song, requested_nps, *args, rng=rng, audio_path=audio_path, **kwargs)
    v2_pipeline.variant_run = seeded


def run(arm, percentile):
    from tools.config import config, paths
    from main_multi import main_multi
    # folder setup, song copies, paths and export-off settings exactly as calibrate.run;
    # refuse to overwrite an existing runs/<arm>/run.json
    config.v2_fast_horizontal_bps_percentile = percentile
    report = main_multi(list(calibrate.SETTINGS), export_results_to_bs=False)
    # write run.json: arm, percentile, seed, songs, settings, status, failures,
    # report_path, elapsed_seconds


def main():
    _seed_variants()
    run("fh100-seeded", 100)
    run("fh050-seeded", 50)


if __name__ == "__main__":
    main()
```

Run from the repository root in WSL. Every other setting is the current production config; do not pass `calibrate.run` overrides. Use fresh arm names; if they exist, choose new suffixes, never overwrite. Leave both arms on disk for review.

- [ ] **Step 3: Check pairing validity, then measure**

Pairing validity comes first. For each of the 20 pairs, `raw_decisions.position_events`, `raw_decisions.position_notes`, `raw_decisions.arrow_notes`, the `onset_snap` report (minus `elapsed_seconds`) and `intro_zones.notes_dropped` must be identical. If any pair differs, the harness did not control sampling: stop and report; do not read the gate on unpaired charts.

Then, for each paired chart and in total, from the exported packages and each run's report diagnostics:

- final colored-note count ratio `fh050 / fh100` (equal to the NPS ratio, same duration); report per chart, per setting, mean and worst
- rule attribution in `fh050`: early pass `dense_horizontal` seeded, `changed`, `relocated`, `unresolved`; normal-pass drops whose receipt has `horizontal_fast`; `rejected_fast_horizontal`; `note_emphasis.rejected.fast_horizontal`; `playability_findings.fast_horizontal_residual` and `hard_dropped_final`
- recut success per chart: `1 - (normal-pass horizontal drops + final residual) / early seeded`
- profile summary per chart (cutoff, dense event share, seconds) and forward-repair `seconds` in both arms (runtime overhead)
- all 20 charts per arm decode; center-view, flow, fast-counter and overlap audit counts zero in both arms
- horizontal share of directed cuts at dense times in both arms, using a fresh profile on the exported notes. Frozen-profile residuals are zero by construction (`_validate_state` raises otherwise); fresh-profile dense horizontals in `fh050` are informational drift, expected small, and flagged in the report when above 1% of a chart's notes
- override propagation: every `fh100` chart reports `diagnostics["fast_horizontal"] == {"active": False}` and every `fh050` chart reports percentile `50`; otherwise the arms are invalid

Gate: pairing valid, and every paired chart ratio and the mean ratio within `[0.97, 1.03]`. If it fails, stop and report per chart which mechanism removed notes (normal-pass drops, copy rejections, final net, or collateral differences outside the attribution); do not relax the rule or the gate.

- [ ] **Step 4: Documentation**

- `docs/generation-v2.md`: add a fast-horizontal subsection near the cut-axis coupling controls: setting, swing-event moving average with the stack tolerance, strict per-chart percentile, frozen profile, drop-free early pass, normal-pass drop fallback, downstream gates, final net, and diagnostics keys.
- `docs/baseline.md`: append the probe table, the measured paired table and gate verdict, dated with the run date, distinguishing automated evidence from player approval (pending).
- `AGENTS.md`: one sentence in the Direction paragraph after the AX shaping sentence.

- [ ] **Step 5: Final review and commit**

Run `git diff --check`, review the complete diff, then:

```bash
git add docs/generation-v2.md docs/baseline.md AGENTS.md
git commit -m "Document the dense horizontal ban and its paired evidence"
```

Do not push or install playtest packages; report the evidence for the player's decision.

## Self-review

- Spec coverage: definitions/config with the stack tolerance (Task 1), drop-free early pass with per-cell vertical-first recuts and the normal-pass drop fallback (Task 2), pattern guard on the flow context (Task 3), copy gates (Task 4), frozen-profile wiring and final net (Task 5), seeded paired NPS gate, audits and documentation (Task 6).
- Mutation surface: the forward postprocessor namespace (`v2_pipeline.variant_run`) does not wire `apply_fast_direction_rules`, diagonal cap, speed cap, flow recuts, counter sweep or reach finalize; shared swings proposes `(0, 0)`/`(1, 1)` only; center view moves cells without recutting; emphasis copies inherit anchor time and arrow. No other guard sites are required.
- Failure modes closed by this revision: a shadowed `fast` local in `enforce_directions`; stale `view` and the residual `ValueError` after an early-pass drop; `_check_chunk` callers in `v2_forward_lanes` missing the guard; stack copies counted as extra swings; unpaired sampling noise read as rule cost.
- Names are consistent across tasks: `STATE_KEY`, `build_profile`, `dense_ids`, `dense_horizontal_ids`, `is_dense`, `horizontal_profile`, `horizontal_only`, `ban_horizontal`, `context.dense_ids`, `"fast_horizontal"`, `rejected_fast_horizontal`, `fast_horizontal_residual`.
