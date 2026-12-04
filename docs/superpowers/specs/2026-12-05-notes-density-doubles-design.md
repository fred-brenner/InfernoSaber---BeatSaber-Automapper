# Notes-denominated density budget and calibrated doubles promotion — design

2026-12-05. Follow-up to `2026-12-04-center-view-doubles-axis-design.md`, whose
timing doubles calibration failed: every positive margin overshot the human
doubles target by 34+ percentage points and added 31-40% more notes. This
design explains the failure structurally and replaces the mechanism underneath
it. The center-view rule is unaffected.

## Intent and why

Generated maps should synchronize the two hands the way human maps do: at any
note density, a roughly constant share of density rides on shared timestamps
(human doubles map-medians 19.9/17.1/15.2% in the 3-5/5-7/7+ NPS bands versus
8.7/10.9/12.6% generated), without inflating the total note count and without
forcing hand-load balancing. The user additionally wants the lattice slightly
thinner overall: current NPS runs a little above the expected number of beats,
so no measures to preserve exact NPS are taken.

## What the measurement showed (control arm, 5 songs x 4 settings)

- The raw timing model already synchronizes like a human: 774 events and 983
  notes per map (1.27 notes/event, human range 1.21-1.32).
- Fill stages (high-difficulty fill, density fill, start/end fill, onset
  coverage, gap fill) add ~500 events per map that are virtually all singles,
  diluting the final lattice to 1.14 notes/event.
- The density target (`len(candidates)` vs `max_speed/4 * duration *
  add_beat_intensity/100` in `density_fill`) is denominated in events, so a
  double never reduces filling. Promoting singles to doubles could therefore
  only add notes — the +31% overshoot was structural, not a tuning failure.
- Fill positions are midpoints between existing events where the model never
  fired; their frame probabilities are noise-level. At margin 0.05 nearly
  every fill event promoted (12,699 fill promotions versus 403 on
  model-selected events), which is why absolute-margin promotion is
  meaningless there.
- `high_difficulty_fill` bypasses the density target entirely (gated only by
  max_speed thresholds) and contributes more fill events than `density_fill`
  at high settings. A notes-aware budget that excludes it would leak exactly
  in the 7+ NPS band.

## Goals

- The fill machinery respects a notes-denominated density budget: an event
  counts as its note count (`sum(counts)`), so doubles reduce further filling
  and the lattice sparsifies as synchronization rises.
- The doubles margin becomes meaningful: after the accounting fix, calibrate
  it against the human per-band targets within +/-3 percentage points.
- A confidence gate keeps promotion away from noise-level frames.
- Neutral path stays structurally unchanged at margin 0 except the accepted
  thinning below.

## Non-goals and anti-goals

- No hand-load balancing; one-hand patterns stay on their hand.
- No changes to v1/legacy or search mode.
- No rescaling to preserve exact NPS: the unscaled notes-denominated budget
  deliberately lets maps thin out (roughly the dilution factor, ~10%).
- No timing model retraining; raw model event frames are untouched.
- Density accounting must not become a hard cap that starves fast sections:
  structural fills (start/end, onset coverage, max-gap) keep their existing
  rules.

## Approach

Chosen with the user from three sketches: (A) this design — notes-denominated
budget plus confidence-gated margin; (B) emphasis-driven fill counts (onset
strength/beat position) — deferred as optional later placement polish,
composes with A since A is accounting and B is placement; (C) thinning fills
directly without a sync mechanism — dropped, it cannot add doubles back.

## Design

### 1. Notes-denominated subdivision budget

`postprocess_timing` currently breaks the `density_fill` loop when
`len(candidates)` exceeds `max_speed * 10/40 * duration *
add_beat_intensity/100`. Replace the event count with the note count
`sum(counts)` for the same numeric target, and apply the same budget check to
the `high_difficulty_fill` passes (which today fire unconditionally above
their max_speed thresholds). Both fills are subdivision midpoint insertion
machinery and share one budget; onset coverage, start/end fill and max-gap
fill keep their structural rules unchanged (measured leak: ~2-4% of events,
accepted).

Effect at margin 0: natural model doubles count toward the budget, so fewer
fill events are inserted and the map thins by roughly the dilution factor
(order 10%, bounded and reported per band in calibration). The numeric target
is not rescaled — the thinning is wanted. Effect as the margin rises:
promoted doubles further reduce fill insertion, so the lattice sparsifies
while total notes hold at the budget. The same notes accounting already
exists in the stage diagnostics (`before/after_retained_notes`), so the
change is a small amount of plumbing plus one helper, covered by unit tests
for the boundary conditions (exact target, count-2 events, empty lattice).

Two calls (mine, correct me if you see it differently):

- The budget change is gated on `v2_playability_enabled` like the rest of
  this feature family: with the master switch off, subdivision fills keep the
  legacy event-denominated target, so the untouched control path stays
  untouched. Production runs with playability on, so the thinning applies
  there in full.
- Budget checks keep the existing per-pass granularity: each density-fill
  iteration or high-difficulty pass either inserts all its midpoints or none,
  decided before the pass. Finer per-insertion accounting would change fill
  ordering behavior for no measured benefit.

### 2. Confidence-gated margin

The margin comparison `P2 + margin > P1` stays, but promotion is withheld
where the frame carries no real count evidence. The gate form is decided by
measurement, not upfront: the first calibration step compares the
distribution of `P2 / (P1 + P2)` and of absolute `P2` at fill-inserted
positions versus model-selected events in one control package. Expected
outcomes and the gate they imply:

- If the ratio separates the populations (model events high, fill positions
  noise-low), the gate is a ratio threshold plus the existing margin.
- If only absolute probability mass separates them, the gate is an absolute
  `P2` floor.
- If neither separates them, fill positions carry no usable count evidence:
  the margin applies to model-selected events only, and fills stay singles.
  Doubles share then rises purely because the budget concentrates the lattice
  into model events; whether that reaches the human band targets is exactly
  what the calibration answers.

The gate is one config value with a neutral default that preserves the
current never-promote behavior (`v2_timing_double_margin = 0` unchanged);
like the margin it returns neutral when `v2_playability_enabled` is off, and
it applies equally to raw events and fill assignments — the distinction in
scope falls out of the measurement, not out of special-casing.

### 3. Calibration and acceptance

Same corpus, songs, settings and artifact layout as the 2026-12-04
calibration, new arm names, no overwritten evidence.

1. Measure the gate-evidence distributions above; fix the gate form.
2. Run margin arms 0 / 0.05 / 0.10 / 0.15 / 0.20 with the notes budget active.
3. Acceptance: doubles map-median within +/-3 points of the human target in
   every covered band; note-count change versus the 2026-12-04 control
   reported per band (thinning expected, no hard bound — but if any band
   gains notes the design has failed its purpose); zero new failures; all
   packages decode all four difficulties; hard audits clean.
4. If no margin qualifies, report the closest and stop with margin 0 — same
   stop gate as before.
5. Only after a qualifying margin exists: the cut-axis weight sweep from the
   previous plan becomes meaningful and runs unchanged (largest weight with
   pooled vertical+horizontal doubles share <=2% in every band).

### 4. Diagnostics

`timing_postprocessing` already records per-stage before/after retained
notes. Add the budget check inputs to the density/high-difficulty stage
records (notes-before, budget target) so calibration can verify the gate
binds as intended, plus a count of fill insertions suppressed by the notes
budget. No new per-note unbounded output.

## Open risks

- The unscaled budget thins maps ~10% at margin 0; if playtest says that is
  too much, the knob is `add_beat_intensity`, not a rescale factor baked into
  the budget math.
- If the ratio gate ends up promoting fills on noise, doubles share will
  calibrate but placement will be musically arbitrary — that is the playtest
  question for the deferred approach B, not a blocker here.
- `high_difficulty_fill` joining the budget changes high-difficulty character
  slightly at margin 0 (fewer unconditional subdivision inserts once natural
  doubles count). Accepted as part of the endorsed thinning; measured per
  band in calibration.
