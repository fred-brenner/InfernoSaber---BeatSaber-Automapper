# Fast horizontal ban in locally dense v2 patterns

## Intent

Make the player-approved AX direction shaping one step stricter in fast
areas: horizontal cut arrows (`d` 2/3) must not survive there. They are
recut to vertical or diagonal arrows early enough that the following
reach, collision, flow and pattern repairs can position the note for the
new swing. This is a direction-shaping rule, not another density reduction.

The player approved the mechanism conditionally: worst-case dropping is
acceptable only when paired output note count/NPS stays approximately the
same. The acceptance threshold is within 3% for each same-song/same-setting
chart and within 3% mean NPS across the verification set. If the first
implementation loses more, the repair search must be strengthened or the
change must not ship.

## Definitions approved by the player

Horizontal means only directed colored notes with `d` in `(2, 3)`. Dots
(`d = 8`) are not horizontal notes and remain unchanged. Chains, arcs,
walls, bombs and lighting are outside this rule.

Fast is chart-relative local density, not musical BPM and not the fixed
`v2_fast_gap_seconds` rule:

- A physical swing event is a distinct `(time, hand)` pair. Simultaneous
  same-hand stack members collapse to one event. Simultaneous red/blue
  notes remain two physical swings. "Simultaneous" uses the project's
  stack tolerance `min_time_diff` (.02 s): a same-hand note starts a new
  event only when it is more than .02 s after the previous same-hand note.
  (Builder call: learned-expansion copies sit .005-.02 s after their
  anchor, so exact-time matching would count every stack copy as an extra
  swing.)
- Density is evaluated per generated chart (one song at one app setting),
  never pooled across songs or difficulties.
- A time's local BPS is a simple moving average: the number of swing
  events inside a centered one-second window, divided by the window width.
  (Builder call: the fixed width replaces the earlier "covered width"
  wording, because dividing by the clipped width doubles the rate of a
  chart's first and last notes and would mark them fast even in a perfectly
  uniform chart. Edge windows are now slightly underestimated, the
  conservative direction.)
- The chart cutoff is a percentile of the local-BPS values of the chart's
  swing events. The new config value `v2_fast_horizontal_bps_percentile`
  defaults to `50`, the approved above-average proxy. Higher values are
  stricter and count fewer areas as fast; `100` disables the rule.
  Values must be finite numbers in `[0, 100]`; booleans are invalid.
- A note is fast when the local BPS at its time is strictly above the
  cutoff. Strictness keeps a uniform chart free of fast areas. Local BPS
  values are discrete, so ties make the fast share approximate rather than
  an exact quota, which the player explicitly accepted.

## Performance and approximation

Density is computed once per chart as one batch: one sort of the swing
events and vectorized `searchsorted` window counts. The resulting profile
is frozen and reused by every later consumer; nothing recomputes density
per candidate or per edit. Consumers first filter to horizontal notes (or
to the notes a pass already handles) and query only those.

The profile is computed in note cleanup after the onset snap and the intro
floor (the last steps that change note times or remove onsets before
repair) and before forward note repair. Forward repair never retimes
notes, and same-time expansion/emphasis copies do not add swing events, so
one frozen profile stays a faithful approximation through final
validation. Reusing it in final validation also prevents a moving cutoff:
recomputing after copies and drops would shift the percentile and drop
notes the earlier passes legitimately treated as slow.

## Forward-mode mutation surface

In production forward mode, the post-decode passes that can set a note's
direction are: the passes inside forward `repair_notes` (hard direction
enforcement, pattern-flow repair, center-view direction recovery), guarded
shared fast swings, learned expansion copies, and emphasis copies. The
legacy direction mutators (`apply_fast_direction_rules`, diagonal cap,
speed cap, flow recuts, counter sweep, reach finalize) are not wired into
the forward postprocessor set. Shared swings only propose vertical pairs.
The rule therefore needs integration in `repair_notes`, the two copy
admission gates and the final validation net, and nowhere else.

## Selected approach

Use the existing bounded hard-direction repair instead of adding a second
direction-search implementation:

1. Add a small density-profile helper module owning swing-event
   collapsing, the batch local-BPS profile, percentile validation and the
   fast/horizontal predicates.
2. Note cleanup builds the chart's profile once, records a short
   diagnostic summary, stores the profile under a private state key for
   the later gates, and passes it explicitly to forward note repair. The
   private key is removed when the run finalizes, like the other private
   state keys.
3. Forward hard-direction enforcement accepts an optional profile. With
   one, fast horizontal notes become hard violations and horizontal
   arrows are excluded from every candidate for a fast note. A note being
   recut away from horizontal tries vertical arrows before diagonal ones
   within each candidate cell, and cells keep the existing nearest-first
   order (builder call: a diagonal in the incumbent cell beats a vertical
   one cell away, keeping displacement minimal); other fast notes keep
   their existing candidate order minus horizontals. The existing bounded
   cell/arrow search, collision, reach, center-view and flow semantics are
   unchanged.
4. At the start of forward note repair, before reach/collision/pattern
   positioning, a horizontal-only enforcement pass recuts and, where
   needed, relocates fast horizontals. This early pass never drops: a
   note without a legal candidate keeps its incumbent for now, because
   its neighborhood has not been positioned yet. The same profile then
   goes to the later normal hard-direction pass, pattern-flow repair and
   center-view direction recovery, so later edits cannot reintroduce a
   violation. The normal hard pass is the only repair-time place a fast
   horizontal can be dropped, as its existing bounded last resort. Under
   `v2_hard_direction_policy = "drop"` the early pass is skipped and the
   normal pass drops fast horizontals directly, like other violations.
5. Pattern-flow local repair skips horizontal arrows for fast notes, and
   chunk checks reject any edited fast horizontal (defensive: the wave and
   phrase motifs already use vertical or diagonal arrows).
6. Learned-expansion and emphasis admission gates reject a proposed fast
   horizontal copy, counted as `rejected_fast_horizontal`.
7. Final forward validation treats fast-horizontal residuals like flow,
   fast-counter and overlap residuals, reusing the frozen profile and the
   existing dependent copy/chain/arc cleanup.

Calls without a profile (direct test calls, search mode, legacy paths)
behave exactly as today. The early pass is intentionally not the only
enforcement, because later pattern repairs and copies run after it.

## Approaches considered

- **Selected: early hard-direction integration plus downstream guards.**
  This follows the player's placement request, reuses the existing bounded
  repair and keeps the final invariant enforceable.
- **Decode-time masking.** Rejected: it cannot account for the
  post-snap density profile, gives repositioning no chance to adapt, and
  still needs downstream guards for copies and repairs.
- **Final-only dropping.** Rejected: simple, but too late to guide
  positioning and more likely to reduce NPS, violating the acceptance gate.
- **Exact recomputation after every edit.** Rejected: needlessly expensive
  and unstable because each drop/addition shifts the percentile. The
  player explicitly asked for batch simplifications and approximate
  behavior.

## Scope and preservation

Apply to production v2 forward playability generation, including Single
Mode when forward repair runs. Legacy v1, search mode and playability-off
generation remain unchanged. Do not change timing, density targets,
difficulty labels, hand assignment, model assets, dot probability mass,
AX arrow weights, accent doubles, shared swings or package formats.

## Verification and release boundary

Focused tests pin percentile validation, swing collapsing, the batch
moving average, uniform-density behavior, fast/slow horizontal repair,
candidate exclusion and vertical-first ordering, pattern guards, copy
gates, final residual cleanup, profile wiring/cleanup and the inactive
(no-profile, percentile `100`) behavior.

Before reporting completion, run the focused tests, the full CPU suite,
and paired generation on the same five songs at settings 5-8: a
percentile-`100` control against the percentile-`50` candidate, both on
current production settings. Production samples positions and arrows at
temperature .9 from an unseeded generator, so two production runs are
independent draws (existing same-setting arms differ by up to about 2%
per chart). The verification harness, not production code, therefore
seeds each chart's generator from its song and setting and runs serially,
and every pair must show identical pre-repair decode counts before the
gate is read. Require successful decode of all charts, clean
center/flow/fast-counter/overlap audits, zero final fast-horizontal
residuals under the frozen profile, and note count/NPS within the 3% gate.
Report early-pass recuts, relocations and unresolved notes, normal-pass
fast-horizontal drops, copy rejections, final drops, per-chart recut
success and runtime; report fast horizontals found by a fresh profile on
the exported charts as informational drift. Commit locally; pushing and
any playtest installation wait for the player.

Baseline expectation (read-only probe of the installed AX playtest
charts, 2026-12-10): at percentile 50 the classifier marks 615 of 1277
horizontals, 2.62% of all notes; 8 of 20 charts exceed 3% of their notes
and the worst reaches 7.3%, so the gate is only reachable when most fast
horizontals are recut rather than dropped.
