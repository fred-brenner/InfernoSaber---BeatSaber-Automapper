# Notes-Denominated Density Budget and Gated Doubles Promotion — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution, matching the 2026-12-04 center-view work). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the subdivision-fill density budget count notes instead of events, and make the doubles margin meaningful through a confidence gate, so doubles rise to the human 15–20% band targets at constant-or-thinner note density.

**Architecture:** Two small mechanism changes inside the existing v2 timing postprocessing (`map_creation/v2_postprocessing.py`) and count decisions (`map_creation/v2_timing_counts.py`), then evidence-driven calibration using the harness and corpus of the 2026-12-04 calibration. No pipeline restructuring; no model retraining.

**Tech Stack:** Python 3.10, NumPy, pytest, WSL CPU environment (`source /home/frede/.local/share/infernosaber-baseline/env.sh`).

**Spec:** `docs/superpowers/specs/2026-12-05-notes-density-doubles-design.md` — read it first; it contains the measured evidence and the acceptance criteria this plan executes.

## Global Constraints

- `v2_playability_enabled = False` must keep the legacy event-denominated budget and all legacy count behavior exactly.
- `v2_timing_double_margin = 0` with neutral gate values must reproduce today's count decisions bit-exactly, including natural argmax doubles.
- Fill granularity stays per-pass: each fill pass inserts all its midpoints or none.
- No hand-load balancing; no v1/search-mode changes; no timing-model event frames added or removed by the margin.
- Tests run in WSL: `source /home/frede/.local/share/infernosaber-baseline/env.sh` first. CRLF line endings in edited tracked files.
- Calibration evidence is append-only: new arm names, never overwrite `../devin-artifacts/vision-hands-20261204/runs/*/`.

## Review Focus

1. Playability-off generation must produce byte-identical lattices to before this branch — pinned by `test_notes_budget_playability_off_keeps_event_target` in Task 1.
2. A natural argmax double (`P2 > P1`) at a low-mass or low-ratio frame must never be demoted by the gate — pinned by `test_gate_never_demotes_natural_doubles` in Task 3.
3. The density budget must treat count-2 events as two notes, or thinning never happens — pinned by `test_density_budget_counts_doubles_as_two_notes` in Task 1.
4. The probe dump must write nothing when its env var is unset (production default) — pinned by `test_probe_dump_writes_nothing_without_env` in Task 2.
5. A high-difficulty fill pass must be skipped once the notes budget is already consumed, or the budget leaks in the 7+ band — pinned by `test_high_difficulty_fill_skips_when_notes_budget_met` in Task 1.

---

### Task 1: Notes-denominated subdivision budget

**Files:**
- Modify: `map_creation/v2_postprocessing.py` — `postprocess_timing` density-fill loop (~line 478) and high-difficulty fill condition (~line 444)
- Test: `tests/test_v2_generation_postprocessing.py` (append; CRLF; reuse `song`/`timing_defaults`/`beats` fixtures)

**Interfaces:**
- Consumes: existing candidates list of `{"time", "frame", "count"}` dicts; `config.v2_playability_enabled`.
- Produces: module-private `_fill_level(candidates) -> float` in `v2_postprocessing.py` — `sum(item["count"] for item in candidates)` when `config.v2_playability_enabled` is true, else `float(len(candidates))`. Tasks 4–5 rely on the stage diagnostics key `budget_suppressed_passes` (int) added to `timing_postprocessing` diagnostics.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_v2_generation_postprocessing.py`, using the existing fixtures (`map_filler_iters` monkeypatched to 1, `fill_map_times_scale` monkeypatched to insert a fixed array, mirroring `test_density_fill_skips_silent_spans`):

```python
def test_density_budget_counts_doubles_as_two_notes(song, timing_defaults, monkeypatch):
    # the target uses the last candidate time: 4*10/40 * 5.0 * 1.0 = 5 notes;
    # the 5 doubles carry 10 notes > 5, so no density fill pass may fire
    monkeypatch.setattr(config, "map_filler_iters", 1)
    monkeypatch.setattr(config, "max_speed", 4.)
    monkeypatch.setattr(config, "add_beat_intensity", 100)
    monkeypatch.setattr(config, "v2_max_note_gap_seconds", 0.)
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(post, "fill_map_times_scale", lambda times, idx: pytest.fail("fill fired although notes budget is met"))
    candidates, report = post.postprocess_timing(
        song, beats([1., 2., 3., 4., 5.], [2, 2, 2, 2, 2]), "unused.egg", skip=("bpm_alignment",))
    assert [item["time"] for item in candidates] == [1., 2., 3., 4., 5.]

def test_density_fill_fires_with_event_equivalent_singles(song, timing_defaults, monkeypatch):
    # same lattice as singles: 5 notes, and 5 > 5 is false, so the fill pass fires
    monkeypatch.setattr(config, "map_filler_iters", 1)
    monkeypatch.setattr(config, "max_speed", 4.)
    monkeypatch.setattr(config, "add_beat_intensity", 100)
    monkeypatch.setattr(config, "v2_max_note_gap_seconds", 0.)
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    insert = np.asarray([1.5, 2.5])
    monkeypatch.setattr(post, "fill_map_times_scale", lambda times, idx: insert)
    candidates, report = post.postprocess_timing(
        song, beats([1., 2., 3., 4., 5.], [1, 1, 1, 1, 1]), "unused.egg", skip=("bpm_alignment",))
    assert 1.5 in [item["time"] for item in candidates]

def test_notes_budget_playability_off_keeps_event_target(song, timing_defaults, monkeypatch):
    # playability off: the same 5 doubles count as 5 events < 10, so the fill fires
    monkeypatch.setattr(config, "map_filler_iters", 1)
    monkeypatch.setattr(config, "max_speed", 4.)
    monkeypatch.setattr(config, "add_beat_intensity", 100)
    monkeypatch.setattr(config, "v2_max_note_gap_seconds", 0.)
    monkeypatch.setattr(config, "v2_playability_enabled", False)
    insert = np.asarray([1.5])
    monkeypatch.setattr(post, "fill_map_times_scale", lambda times, idx: insert)
    candidates, report = post.postprocess_timing(
        song, beats([1., 2., 3., 4., 5.], [2, 2, 2, 2, 2]), "unused.egg", skip=("bpm_alignment",))
    assert 1.5 in [item["time"] for item in candidates]

def test_high_difficulty_fill_skips_when_notes_budget_met(song, timing_defaults, monkeypatch):
    monkeypatch.setattr(config, "map_filler_iters", 2)
    monkeypatch.setattr(config, "max_speed", 40.)   # both hd thresholds pass
    monkeypatch.setattr(config, "add_beat_intensity", 100)
    monkeypatch.setattr(config, "v2_max_note_gap_seconds", 0.)
    monkeypatch.setattr(config, "v2_playability_enabled", True)
    monkeypatch.setattr(post, "fill_map_times_scale", lambda times, idx: pytest.fail("hd fill fired although notes budget is met"))
    # 40*10/40*10*1.0 = 100 notes budget; dense doubles lattice of 60 events = 120 notes
    times = [1. + i * .15 for i in range(60)]
    candidates, report = post.postprocess_timing(
        song, beats(times, [2] * 60), "unused.egg", skip=("bpm_alignment",))
    assert report["budget_suppressed_passes"] >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_v2_generation_postprocessing.py -q -k "density_budget or event_equivalent or notes_budget_playability_off or high_difficulty_fill_skips"`
Expected: 4 FAIL (fill fires in all cases today; no `budget_suppressed_passes` key)

- [ ] **Step 3: Implement `_fill_level` and wire the budget**

In `map_creation/v2_postprocessing.py`:

1. Add module-private `_fill_level(candidates)` per the Interfaces block.
2. In `postprocess_timing`, initialize `budget_suppressed_passes = 0` near `merged_events` and export it in the final `diagnostics.update(...)` (line ~546).
3. Density loop: keep the loop shape, but break when `_fill_level(candidates) > target` (same target expression as today, hoisted into a local `density_target` before the hd-fill block); on a budget break add `budget_suppressed_passes += 1` before breaking — one increment per exited loop.
4. High-difficulty passes: extend the existing `if candidates and iterations and config.max_speed >= threshold:` with `and _fill_level(candidates) <= target`; when a pass is skipped because of the budget, increment `budget_suppressed_passes`. The target expression is the same one; hoist it into a local `density_target` before the hd-fill block.
5. When `v2_playability_enabled` is false the helper returns the event count, so both conditions reduce exactly to today's behavior — do not add a second code path.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_v2_generation_postprocessing.py -q`
Expected: all PASS, including the pre-existing fill tests (they run with the fixture's playability default — check `v2_playability_enabled` resolution in the file's fixtures and, if the fixture does not set it, confirm the repo default `True` still passes every pre-existing test; investigate any change rather than forcing it)

- [ ] **Step 5: Run the neighboring timing suites**

Run: `python -m pytest -q tests/test_v2_generation_postprocessing.py tests/test_v2_timing_counts.py tests/test_v2_intensity_postprocessing.py`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add map_creation/v2_postprocessing.py tests/test_v2_generation_postprocessing.py
git commit -m "Count notes instead of events in the subdivision density budget"
```

---

### Task 2: Gate-evidence instrumentation and measurement

**Files:**
- Modify: `map_creation/v2_postprocessing.py` — end of `postprocess_timing`
- Modify: `../devin-artifacts/vision-hands-20261204/calibrate.py` (outside repo — free-form)
- Test: `tests/test_v2_generation_postprocessing.py` (append)

**Interfaces:**
- Produces: when env var `V2_TIMING_PROBE_DIR` names a directory, each `postprocess_timing` call writes one npz there containing `candidates` (Nx3: time, frame, count), `probabilities` (the full frame matrix), and `raw_frames` (the entry lattice's frame indices). File name must be unique per call (`<audio-stem>_<pid>_<n>candidates.npz`). Nothing is written when the var is unset. The Step-5 measurement consumes these dumps to fix the gate sweep values that Task 4 uses.

- [ ] **Step 1: Write the failing tests**

```python
def test_probe_dump_writes_nothing_without_env(song, timing_defaults, monkeypatch, tmp_path):
    monkeypatch.delenv("V2_TIMING_PROBE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # nothing may leak anywhere
    post.postprocess_timing(song, beats([1., 2.], [1, 1]), "unused.egg", skip=("bpm_alignment",))
    assert list(tmp_path.iterdir()) == []

def test_probe_dump_writes_candidates_when_env_set(song, timing_defaults, monkeypatch, tmp_path):
    monkeypatch.setenv("V2_TIMING_PROBE_DIR", str(tmp_path))
    post.postprocess_timing(song, beats([1., 2.], [1, 2]), "unused.egg", skip=("bpm_alignment",))
    dumps = list(tmp_path.glob("*.npz"))
    assert len(dumps) == 1
    data = np.load(dumps[0])
    assert set(data) >= {"candidates", "probabilities", "raw_frames"}
    assert sorted(data["raw_frames"].tolist()) == [100, 200]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_v2_generation_postprocessing.py -q -k probe_dump`
Expected: 2 FAIL (no dump written)

- [ ] **Step 3: Implement the probe dump**

At the end of `postprocess_timing`, before the return: read `os.environ.get("V2_TIMING_PROBE_DIR")`; when set, `np.savez` the three arrays to a unique file there (create the directory if needed). `raw_frames` is the frame indices of `original` (the entry candidates). Keep it dependency-free (stdlib `os`/`pathlib` only) and outside any hot loop.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_v2_generation_postprocessing.py -q -k probe_dump`
Expected: 2 PASS

- [ ] **Step 5: Run the measurement**

In WSL with the env var pointing at a fresh probe dir, run one song through the existing calibration harness (`python ../devin-artifacts/vision-hands-20261204/calibrate.py run nb-probe --gap 0.4 --margin 0 --weight 1.0 --songs 1` with `V2_TIMING_PROBE_DIR` exported — environment propagates to the worker processes). Then analyze, separating candidates whose frame is in `raw_frames` (model events) from the rest (fill insertions):

- distribution of ratio `P2/(P1+P2)` for the two populations (deciles)
- distribution of absolute `P2` for the two populations (deciles)

Write the outcome as `../devin-artifacts/vision-hands-20261204/gate-evidence.md` with the decile tables and one decision line: which knob (`ratio` or `mass`) separates the populations and the starting sweep values for Task 4 (three values bracketing the separating region). If neither separates, record "model-events-only" as the outcome — the margin then effectively cannot use fill frames, and Task 4 sweeps only whether the budget concentration alone reaches the band targets. Append the same line to the SDD ledger.

- [ ] **Step 6: Commit**

```bash
git add map_creation/v2_postprocessing.py tests/test_v2_generation_postprocessing.py
git commit -m "Add opt-in timing probe dump for count-evidence measurement"
```

---

### Task 3: Confidence-gated margin

**Files:**
- Modify: `map_creation/v2_timing_counts.py`
- Modify: `tools/config/config.py` — add `v2_timing_double_ratio_floor = 0.` and `v2_timing_double_mass_floor = 0.` near `v2_timing_double_margin`, with one-line comments matching neighboring style
- Test: `tests/test_v2_timing_counts.py` (append)

**Interfaces:**
- Consumes: nothing new.
- Produces: `double_gate() -> tuple[float, float]` — `(ratio_floor, mass_floor)`, `(0., 0.)` when playability is disabled, validating each like `double_margin` (finite, nonnegative, ratio < 1, mass < 1). `event_counts(probabilities, bias, margin, gate=(0., 0.))` and `fill_count(row, margin, gate=(0., 0.))` — the gate tuple is `(ratio_floor, mass_floor)`. Callers pass `double_gate()`: `map_creation/v2_pipeline.py` line 102 and `replace_times` in `v2_postprocessing.py` (line ~381, extend the existing margin capture). Promotion rule per row: `natural = P2 > P1`; `promoted = not natural and P2 + margin > P1`; count 2 iff `natural or (promoted and P2 >= mass_floor and P2 >= ratio_floor * (P1 + P2))`. Task 4 relies on the diagnostics key `evidence_blocked` next to `promoted_events` (`timing_double_margin` report in `v2_pipeline.py` ~line 639) and `double_margin_fill_evidence_blocked` next to `double_margin_fill_promoted`.

- [ ] **Step 1: Write the failing tests**

```python
def test_gate_never_demotes_natural_doubles():
    # P2 > P1 stays a double even with mass and ratio floors it cannot meet
    from map_creation.v2_timing_counts import fill_count
    assert fill_count(np.asarray([.90, .04, .06]), .2, gate=(.9, .5)) == 2

def test_gate_blocks_noise_level_promotion():
    # near-tied low-mass row: margin would promote ungated, both floors block
    from map_creation.v2_timing_counts import fill_count
    row = np.asarray([.98, .010, .011])
    assert fill_count(row, .2, gate=(0., 0.)) == 2          # ungated control
    assert fill_count(row, .2, gate=(.4, .05)) == 1
    assert fill_count(row, .2, gate=(0., .005)) == 2        # mass floor it meets
    assert fill_count(row, .2, gate=(.6, 0.)) == 1          # ratio .524 < .6 blocks
    assert fill_count(row, .2, gate=(.5, 0.)) == 2          # ratio .524 >= .5 passes

def test_double_gate_gated_and_validated(monkeypatch):
    # playability off -> (0, 0) even when configured; invalid values raise when on
    ...

def test_event_counts_gate_neutral_is_bit_identical():
    # randomized rows: gate (0, 0) output equals pre-gate output for any margin
    ...
```

(`test_double_gate_gated_and_validated` mirrors the existing `test_double_margin_gated_and_validated`; the ratio test value in the second test is illustrative — pin exact numbers from the decision line in Task 2 when implementing.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_v2_timing_counts.py -q`
Expected: FAIL on the new tests (signatures do not accept `gate`)

- [ ] **Step 3: Implement the gate**

Implement per the Interfaces block in `v2_timing_counts.py`, add the two config values, pass `double_gate()` at the two call sites, and count blocked promotions in both diagnostics spots. Keep `event_counts` vectorized (boolean array ops, no python loop).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest -q tests/test_v2_timing_counts.py tests/test_v2_generation_postprocessing.py tests/test_v2_generation_pipeline.py`
Expected: all PASS (pipeline suite covers the neutral-path wiring)

- [ ] **Step 5: Commit**

```bash
git add map_creation/v2_timing_counts.py tools/config/config.py map_creation/v2_pipeline.py map_creation/v2_postprocessing.py tests/test_v2_timing_counts.py
git commit -m "Gate doubles promotion behind count-evidence floors"
```

---

### Task 4: Calibration sweep and margin selection (lead-run, no production code)

**Files:**
- Modify: `../devin-artifacts/vision-hands-20261204/calibrate.py` — add optional `--ratio-floor`/`--mass-floor` args setting the two config values (default 0), include them in `run.json` and the per-arm summary line

- [ ] **Step 1: Baseline arm `nb00`**: gap 0.4, margin 0, weight 1.0. Records the budget-only effect: doubles share per band, note-count change vs the 2026-12-04 `control`, events/sec. Confirm the thinning lands near the predicted dilution factor; investigate if notes *increase* anywhere.
- [ ] **Step 2: Margin arms** `nb05`/`nb10`/`nb15`/`nb20` (margin 0.05–0.20) with the Task 2 gate values. If the Task 2 outcome was "model-events-only", run margin arms anyway — the gate makes fill promotion impossible, and this measures budget concentration alone; alternatively sweep the mass floor at one margin if the evidence supports it. Pick per the spec acceptance: doubles map-median within ±3 points of human in every covered band, choosing the smallest sufficient margin.
- [ ] **Step 3: Acceptance check** on the chosen arm: failures empty, 20/20 decoded, center residual zero, hard audits clean, note counts per band below the 2026-12-04 control. If no margin qualifies, record the closest and STOP — defaults stay neutral; report to the user before any further work.
- [ ] **Step 4: Record** the arm table, per-band numbers and the selection in the SDD ledger and (verbatim numbers) for Task 5's docs.

---

### Task 5: Defaults, documentation, full validation

**Files:**
- Modify: `tools/config/config.py` — calibrated margin/floor values only if Task 4 qualified
- Modify: `docs/generation-v2.md` — extend the 2026-12-04 controls section for the budget and gate
- Modify: `docs/baseline.md` — dated calibration tables, note-count change, the evidence-decision line
- Modify: `AGENTS.md` — Direction/context pointers if defaults change

- [ ] **Step 1:** Apply Task 4's outcome to config defaults (or explicitly none on the stop path).
- [ ] **Step 2:** Write the docs with the measured numbers; statement that automated checks are not player approval.
- [ ] **Step 3:** Run focused suites then the full CPU suite: `python -m pytest -q -m 'not comparison'` — all pass.
- [ ] **Step 4:** Commit with `Calibrate gated doubles margin against the human corpus` (or `Document the stopped doubles calibration` on the stop path).
- [ ] **Step 5:** Whole-branch review against the spec, fix Critical/Important findings before reporting completion.
- [ ] **Step 6:** If a margin qualified, note in the final report that the cut-axis weight sweep from the 2026-12-04 plan is now unblocked as the next calibration task; it is not part of this plan.
