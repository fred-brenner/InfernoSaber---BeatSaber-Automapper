# Fast horizontal ban in locally dense v2 patterns

## Intent

Make the player-approved AX direction shaping one step stricter in fast
areas: horizontal cut arrows (`d` 2/3) must not survive there. They are
recut to vertical or diagonal arrows early enough that the following
reach, collision, flow and pattern repairs can position the note for the
new swing. This is a direction-shaping rule, not another density reduction.

The player approved the mechanism conditionally: worst-case dropping is
acceptable only when paired output note count/NPS stays approximately the
same. The acceptance threshold is the existing paired-playtest tolerance:
within 3% for each same-song/same-setting chart and within 3% mean NPS
across the verification set. If the first implementation loses more, the
repair search must be strengthened or the change must not ship.

## Definitions approved by the player

Horizontal means only directed colored notes with `d` in `(2, 3)`. Dots
(`d = 8`) are not horizontal notes and remain unchanged. Chains, arcs,
walls, bombs and lighting are outside this rule.

Fast is chart-relative local density, not musical BPM and not the fixed
`v2_fast_gap_seconds` rule:

- A physical swing event is a distinct `(time, hand)` pair. Simultaneous
  same-hand stack members collapse to one event. Simultaneous red/blue
  notes remain two physical swings.
- For each generated chart (one song at one app setting; never pooled
  across songs), collect those swing events in elapsed seconds.
- A note's local BPS is the number of swing events in a centered
  one-second window around the note, divided by the window width actually
  covered inside the first-to-last-note span.
- The chart cutoff is a percentile of these local-BPS values. The new
  config value `v2_fast_horizontal_bps_percentile` defaults to `50`, the
  approved above-average proxy. It is a per-chart percentile, not a global
  constant and not a fraction of musical BPM. Higher values are stricter
  and count fewer areas as fast; `100` effectively disables the rule.
  Values must be finite numbers in `[0, 100]`; booleans are invalid.
- A note is fast when its local BPS is strictly above that percentile
  cutoff. Strictness avoids marking every note fast in a perfectly uniform
  chart. Ties therefore make the percentile approximate rather than an
  exact quota, which the player explicitly accepted.

## Performance and approximation

Density evaluation must be batch-oriented and approximate, not an exact
repeated simulation. Building a profile is one sort/vectorized pass over
the chart's swing events plus vectorized `searchsorted` window counts.
Passes may compute or cache one profile for the note list they own. When
checking individual candidate notes, first filter to horizontal candidates
and query only those instead of rebuilding or iterating the whole chart.
Timing positions do not change during forward repair, so a profile stays
stable there. Expansion guards may reuse a cached approximate profile
rather than recomputing density for every batch.

## Selected approach

Use the existing bounded hard-direction repair instead of adding a second
direction-search implementation:

1. Add a small density-profile helper module. It owns swing-event
   collapsing, batch local-BPS calculation, percentile validation and the
   horizontal-fast predicate.
2. Extend forward hard-direction enforcement so horizontal fast notes are
   hard violations and horizontal arrows are excluded from candidates for
   fast notes. Keep its existing bounded cell/arrow search, collision,
   reach, center-view, flow and drop-as-last-resort semantics.
3. Call that enforcement in a horizontal-only mode at the start of forward
   note repair, before reach/collision/pattern positioning. The normal
   hard-direction pass later remains authoritative and also knows the new
   rule, so later edits cannot quietly reintroduce a violation.
4. Teach pattern-flow candidate checks not to accept a horizontal arrow
   for a fast note. Existing wave/phrase motifs already use vertical or
   diagonal arrows; this is primarily a guard for local repairs and a
   defensive rejection for chunk edits.
5. Teach append-only learned-expansion and emphasis guards to reject a
   proposed horizontal note in a fast region. They should query the cached
   profile only for horizontal proposals.
6. Final validation audits horizontal-fast residuals together with flow,
   fast-counter and overlap residuals. It computes one final batch profile
   and reuses that fixed profile across the residual drop/re-audit, so the
   audit does not chase a moving percentile threshold. Existing dependency
   cleanup removes dependent copies, chains and arcs when a final drop is
   unavoidable.

The early pass is intentionally not the only enforcement. Later pattern
repairs can recut notes and expansion/emphasis can add copies after the
early pass, so a hard guarantee needs those guards.

## Approaches considered

- **Selected: early hard-direction integration plus downstream guards.**
  This follows the player's placement request, reuses the existing bounded
  repair and keeps the final invariant enforceable.
- **Decode-time masking.** Rejected: it would prevent many horizontal
  arrows before postprocessing but cannot account for the fast-density
  profile cleanly, gives repositioning no chance to adapt, and still needs
  downstream guards for copies and repairs.
- **Final-only dropping.** Rejected: simple, but too late to guide
  positioning and more likely to reduce NPS, violating the acceptance gate.
- **Exact recomputation after every edit.** Rejected: needlessly expensive
  and unstable because each drop/addition shifts the percentile. The
  player explicitly asked for batch simplifications and approximate
  behavior.

## Scope and preservation

Apply to production v2 forward playability generation. The rule is
independent of cross-hand AX coupling, so it may also apply in Single Mode
when forward playability repair runs. Legacy v1, search mode and
playability-off generation remain unchanged. Do not change timing,
density targets, difficulty labels, hand assignment, model assets, dot
probability mass, AX arrow weights, accent doubles, shared swings or
package formats.

## Verification and release boundary

Focused tests must pin percentile validation, swing collapsing, batch
local-BPS behavior, tie/constant-density behavior, fast/slow horizontal
repair, candidate exclusion, downstream guards, final residual cleanup and
inactive-mode behavior. Existing tests that intentionally exercise other
direction mechanics may pin percentile `100` when the new rule is not
their subject.

Before activation is considered complete, run the focused tests, the full
CPU suite, and a production-default generation verification. Compare a
percentile-100 control against percentile-50 candidate output on the same
five songs at settings 5-8. Require successful decode of all charts, clean
center/flow/fast-counter/overlap audits, zero horizontal-fast residuals,
and note count/NPS within the approved 3% gate. Report drops and runtime.
Do not push a stricter variant beyond this approved behavior.
