# Cut-axis calibration and vertical-first arrows

## Intent

Make fast v2 patterns feel less frantic without making the maps sparser or
losing the accented doubles and shared swings from the approved DS playtest.
Keep DS as the control: density scale `0.85`, accent fraction `0.08` and
shared fast swings on. The player chose to test the existing cross-hand
coordination setting first and asked for a consistent preference: vertical
cuts first, diagonals second, horizontals last.

"Favor" means a soft preference at every speed, not a direction ban or
an instruction to override safe flow. Slow, independent and asymmetric
patterns remain valid. Do not change timing, the density dial, difficulty
labels, hand assignment, models, safety rules, or package formats.

The earlier excess lateral load (M1) and bimanual divergence (M3) came
from pre-DS charts. They motivate this test, but neither establishes a
current DS gap. M1 scores cut directions; M3 measures movement axes from
note positions within phrases. A more coordinated arrow pair does not
necessarily change M3.

## Approaches

- **Selected: test the existing coupling, then isolate the ordered
  preference.** The existing arrow decoder discounts vertical/horizontal
  mismatches on exact doubles and near opposite-hand notes. It treats
  horizontal/horizontal like vertical/vertical and leaves diagonals alone.
  Test it on its own, then check whether a separate family preference helps
  with or without coupling. This keeps the changes attributable and small.
- **Deferred: smooth fast phrases directly.** A guarded window over
  consecutive swings could avoid abrupt changes that an event-by-event
  decoder misses. It would add search and boundary checks and could flatten
  good patterns. Revisit only if the lighter approach does not help in play.

## Arrow preference

Use an opt-in v2 forward arrow-decoding setting,
`v2_arrow_direction_family_weights = (1., 1.)`, in
`tools/config/config.py`. The tuple is `(diagonal, horizontal)`; vertical
weight is always `1`. Accept the neutral tuple or finite real weights
`0 < horizontal < diagonal < 1`, rejecting booleans. Read the new setting
only in resolved forward playability outside Single Mode. Its neutral
path skips the weighting entirely, preserving the DS decode and RNG
behavior. No v1, search, Single Mode or playability-off behavior changes.
The pre-existing coupling setting keeps its own semantics; overrides of it
for this experiment are isolated to the forward-only harness runs.

In `map_creation/v2_pipeline.py`, apply the family weights to each present
hand's validated arrow scores before the existing coupling and selection.
Multiply `0/1` by `1`, `4/5/6/7` by the diagonal weight and `2/3` by the
horizontal weight. Rescale the directed scores to keep their original
total before coupling and temperature; leave dot score `8` unchanged.
All-dot input passes through. This does not guarantee the final dot rate,
which is checked on export. Use the same weighted inputs for exact-double
joint sampling, nearby singles, and unpaired singles, including argmax when
note sampling is off. Add no extra draws. Keep the approach-prior confidence
test based on the original model scores, and leave all later repair and
validation authoritative.

When both nudges are active, require `diagonal < cross_axis_weight`. A
horizontal partner can discount a vertical choice by
`cross_axis_weight`; this inequality keeps the policy's multiplier for that
vertical higher than for an equally likely diagonal even in that case.
It does not guarantee vertical wins against the model probabilities or
later safety checks. Keep the opposite-hand window at `0.25 s`.

## Paired CPU calibration

Start with the DS and coupling-only rows, then add the two preference rows.
Use the same five songs as the DS playtest and the same app settings
`5, 6, 7, 8`. These are generator settings, not human difficulty targets.

| Arm | Cross-axis weight | Diagonal weight | Horizontal weight |
| --- | ---: | ---: | ---: |
| DS control | 1.00 | 1.00 | 1.00 |
| Coupling only | 0.80 | 1.00 | 1.00 |
| Preference only | 1.00 | 0.70 | 0.45 |
| Both | 0.80 | 0.70 | 0.45 |

Keep all other generation settings, production model assets and temperature
fixed. Use the existing CPU packaging flow with a disposable, fresh WSL
output directory per arm and game-library export off. The previous DS
receipt reports package write errors despite files being present, so
generate a fresh control and require successful current-run receipts and
all 20 exported charts to decode per arm.

Use the batch pipeline's existing `rngs` injection point from the
calibration harness, not an app setting. The runtime normally leaves those
RNGs unseeded. Use one recorded seed per song and app setting, reset it
for each arm, and confirm a repeated neutral chart agrees on decoded
note tuples before interpreting differences. Hold input and pre-arrow
timing constant. At arrow-stage entry, capture the timing candidates marked
`accent_double` so the readout can distinguish those hits from other
doubles. Record realized flags, seed, timing note counts, package/export
status and guard drops with each arm.

## Readout and acceptance

- **Fast feel:** score exported directed same-hand arrivals at nonzero gaps
  up to `0.20 s`. Report vertical, diagonal and horizontal shares and their
  mean lateral stress (`0`, `0.5`, `1` respectively), plus dot share among
  all arrivals. Report the same breakdown for slower gaps. Separate fast
  arrivals at exact doubles from other arrivals so doubles cannot account
  for an apparent gain on singles. Report the existing whole-chart M1 and
  M3 scores alongside this breakdown.
- **Coordination:** report vertical/horizontal mismatch on directed exact
  doubles and on successive opposite-hand notes within the existing pair
  window. Track shared-onset share and same-vertical share on fast directed
  doubles using the DS probe definitions. A promoted accent survives if
  both hands still have a playable note within `10 microseconds` of its
  original anchor after export. Report the counts behind the shares and
  cross-hand interference; sparse cases are not evidence of a win.
- **Comparability:** pair by song and app setting; use the DS chart's
  measured NPS band if summarizing by band. Use the DS probe's NPS
  definition: exported colored notes divided by elapsed time from the first
  to the last colored note. Use only already-published human reference
  values for context, not a fresh corpus run.
- **Playtest shortlist:** consider only preference-enabled arms. Require
  clean exported center, flow, fast-counter and overlap audits. Pool
  center, overlap-recovery and direction-recovery drops across an arm, and
  divide by its exported colored note total (the earlier DS-report
  convention); require at most `0.5%` and report per-chart drops as well.
  Keep exported note counts within `3%` of DS for each paired chart and
  mean NPS within `3%` across the five songs at each setting. Across all
  paired charts, limit a pooled fast-dot-share increase to one percentage
  point. Limit reductions in pooled shared-onset share, fast same-vertical
  share and promoted-accent survival to one point each. A zero denominator
  in either arm leaves the corresponding gate unverified.
- **Pick one:** score fast directed arrivals **outside exact doubles** at
  settings `7` and `8`. Average the two paired lateral-stress changes within
  each song. To qualify, all ten chart pairs must have eligible arrivals,
  at least four of five songs must improve, and the median song improvement
  must be at least `0.01` on the `[0,1]` scale. On those same charts, pooled
  stress across **all** fast directed arrivals must not increase. Prefer the
  largest median improvement, breaking ties in favor of preference only.
  Show per-song deltas. Include soft interference and slow-section variety
  in the playtest brief rather than adding uncalibrated numerical vetoes.
  If neither preference arm qualifies, keep DS and report why rather than
  adding more knobs or moving the thresholds.

## Verification and release boundary

Pin neutral-path equivalence, strict ordering and unchanged zero-probability
choices, all-dot handling, singles and exact doubles, approach-prior
precedence, and inactive-mode behavior in focused tests. Verify the batch
entry uses each variant's scoped weights. Use the actual exported charts
for the safety and playability readout.

Leave both production defaults neutral for this calibration. Present the
shortlisted arm against DS for a paired playtest; do not flip defaults
based on the metrics alone. A later activation, if approved on feel, needs
fresh CPU regression and flow-signature verification. Never regenerate
comparison goldens just to make an experimental arm pass.
