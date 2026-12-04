# Center view, doubles and left/right axis coupling — design (2026-12-04)

Status: draft for approval.

## Intent

Two player-facing problems in current v2 maps (2.0.3.app1):

1. **Hidden notes.** Notes sit in the middle of the grid with notes right
   behind them, so the follow-up notes are hidden. Earlier attempts were soft
   preferences and did not stop it. The user wants one blunt, simple rule that
   makes it impossible.
2. **Unconnected hands.** Left and right hands feel like two unrelated mappers:
   one hand on up/down while the other is on left/right, and few shared beats.
   The user wants more identical left/right timestamps early in generation and
   a soft restriction on mismatched left/right movements.

## Baseline measurements

Probe: `../devin-artifacts/vision-hands-20261204/probe.py` (outside the repo),
output `probe_out_v203.txt` next to it. Human: the 60 curated
`evaluate_beats/bs_map_input` packages, all Standard difficulties. Generated:
the 254 `Data/prediction/new_map` packages stamped `2.0.3.app1`, all
difficulties. Rows are pooled shares per NPS band 3–5 / 5–7 / 7+ (no 2.0.3 maps
fall below 3 NPS).

| Measure | Human | Generated |
|---|---|---|
| Middle row, columns 2–3 (`x∈{1,2}, y=1`), next onset of either hand ≤ .4 s, per note | 1.6 / 1.9 / 0.8 % | 9.1 / 6.7 / 5.0 % |
| same, next same-hand note ≤ .4 s (current soft rule) | 1.2 / 1.5 / 0.6 % | 5.0 / 4.4 / 3.9 % |
| middle-row center note whose next onset is again middle-row center | 0.4 / 0.2 / 0.0 % | 2.7 / 1.5 / 0.9 % |
| Top row, columns 2–3, next onset ≤ .25 s, per note | 2.4 / 7.3 / 9.2 % | 4.7 / 6.4 / 7.9 % |
| Doubles (both hands in one onset) per onset | 22.0 / 16.2 / 19.1 % | 8.8 / 13.0 / 15.1 % |
| Doubles, map median | 19.9 / 17.1 / 15.2 % | 7.9 / 12.6 / 14.9 % |
| Doubles with one vertical and one horizontal cut | 1.0 / 1.3 / 1.4 % | 4.5 / 6.0 / 6.9 % |
| Other-hand note ≤ .4 s later, vertical+horizontal | 3.0 / 1.4 / 3.2 % | 3.9 / 5.0 / 6.4 % |
| 2 s windows where one hand plays ≥ 80 % | 3.0 / 3.0 / 2.2 % | 12.3 / 7.3 / 4.4 % |
| 2 s windows, per-hand median gap ratio ≥ 1.9 | 11.1 / 15.7 / 14.8 % | 13.1 / 13.9 / 11.6 % |

Causes found in the code:

- Production runs `v2_pattern_flow=True`. In that branch `repair_notes` skips
  both earlier center fixes (`_visibility_pass`, `clear_center_view`). Only the
  soft same-hand `center` style cost (12) and the same-hand `accepts_added`
  check remain. Roughly a third of the excess has an other-hand follower,
  which neither sees. `_reach_pass` and `_collision_pass` can still propose
  `(center, 1)`, the middle-row center cell, as a fallback.
- Position and arrow decoding sample each hand independently at
  `v2_note_sample_temperature = .9`, so double cut pairs are unrelated.
- Per-hand tempo is already human-like; the gaps are doubles and cut axes.

## Decisions

- **Doubles:** nudge the timing model's note count toward two on beats it
  already plays. Accepts a few percent more notes.
- **No hand-load balancing.** The user explicitly does not want notes moved
  to the other hand to spread load. A pattern on one hand stays on that hand.
- **Hidden notes:** block the center cells at position decoding, plus a final
  guard with the same rule (approach B below).
- **Movement nudge:** soft coupling at arrow decoding (approach A below).
- This changes the November 8 priority review, which set M3 coordination to
  "monitor; preserve independent and asymmetric patterns": the left/right cut
  axis of doubles and near pairs becomes an active **soft** preference.
  Independent rhythms and one-hand runs remain allowed. Record this as an
  addendum to `2026-11-08-playability-priority-review.md`.

## Goals, non-goals, anti-goals

Goals:

- Exported colored notes: zero middle-row center notes with a note of either
  hand ≤ .4 s later.
- Doubles share close to human in each NPS band.
- Vertical+horizontal doubles near the human rate.
- No new hard-audit findings (forbidden cuts, crossings, flow, overlaps).

Non-goals: top-row center cells (human-level today, and a core pattern of the
references per the November 18 flow-signature design); model retraining; changes
to timing event frames, the ≥135° flow rule, search/historical experiment
definitions or the v1 path.

Anti-goals: moving a hand's notes to the other hand; forbidding
vertical+horizontal pairs outright; a guard that drops many notes; another
weighted soft center penalty.

## Approaches considered

Hidden notes:

- A. Final guard only. Fewest parts, but it would move 5–9 % of notes after
  directions and flow are fixed, causing more drops and broken flow.
- **B. Block at position decoding plus the same final guard (chosen).** The
  model picks its next-best cell and arrows decode for that cell; the guard
  only catches notes that later repairs move back.
- C. Stronger soft penalty. Rejected; this is what has failed so far.

Movement nudge:

- **A. Soft coupling at arrow decoding (chosen).** It acts where the mismatch
  is created and does not fight the hard ≥135° rule.
- B. Postprocessing recut of one note per mismatched pair. Under the ≥135° rule
  a single recut usually only reaches a diagonal; fewer options.

Doubles:

- **Count margin on existing event frames (chosen).** No new beats.
- Raising class 2 inside `v2_timing_event_bias`: rejected, it also adds beats.
- Adding mirrored partners after postprocessing: rejected, late and not
  model-supported.

## Design

All new behavior is active only with `v2_playability_enabled = True` (so the
app1 control stays unchanged) and when its own setting is non-neutral. The new
settings are not added to the historical experiment `SWITCHES`, matching
`v2_pattern_flow`. Decode-level changes (1a, 2, 3) apply to every v2 note
postprocessing mode. The final guard (1b) and the additions rule (1c) run
whenever the forward adapter is selected, with or without `v2_pattern_flow`.
The zero-center guarantee therefore covers the forward production path only;
explicit `search` mode keeps its strict optimizer, which can still move notes
into center cells (my call: search is the historical path and gets no guard).

### 1. Center-view rule

One predicate, used in three places:

- **Center cell:** `x ∈ {1, 2}` and `y = 1`, either hand, dots included.
- **Follower:** a colored note of either hand at a later onset, i.e.
  `t_f > t + min_time_diff` and `t_f − t ≤ G` (inclusive). Same-onset
  notes (doubles, stacks within `min_time_diff`) and chain samples are not
  followers.
- **Setting:** `v2_center_view_gap_seconds = .4` (`G`; 0 disables 1a–1c).

**1a. Position decoding.** In `_positions_apply`, if the next timing candidate
starts within `G` after this candidate, set both hands' position categories for
cells `(1,1)` and `(2,1)` (categories 6 and 7) to zero. Mask the model output
once at the start of `_positions_apply`, so the sampled path, the argmax path
and the currently disabled hand-recovery helpers all read the masked
distribution (my call). Fallback when masking removes all required mass,
unreachable in practice: for a count-1 event, if the joint 24-entry weight
vector is all zero, decode the event unmasked; for a count-2 event, unmask only
the hand left without mass. The history records the decoded pair as usual.
Diagnostic: number of blocked events and fallbacks.

**1b. Final guard.** The last step of `forward.repair_notes`, in both the flow
and non-flow branches. Visit notes chronologically. For each note that is a
center cell with a follower, try in order, keeping time, hand, id and cut:

1. one column outward in the same row (left `x−1`, right `x+1`), skipped
   when the result is still a center cell (left at `x=2`, right at `x=1`);
2. the bottom row in the same column;
3. the outward column in the bottom row.

Skip bottom-row candidates for up-family cuts (0, 4, 5), which the existing
counter-direction rule flags in fast runs. Accept the first candidate that is
inside the hand's 3×3 area, passes `LocalNoteIndex.accepts`, is not a
`forbidden_cut`, and adds no hard same-hand flow or counter-direction finding
for the note or its same-hand neighbors. Check the latter locally with the
existing predicates; dots matter because their implied direction depends on
position. If no candidate passes, drop the note through `index.remove_ids`.
Report `checked`, `moved`, `dropped` and bounded examples of the dropped notes under
`forward_postprocessing["center_view"]`.

**1c. Additions.** Learned expansion (`v2_forward_expansion.validate_expansions`)
and forward emphasis reject an added note that is a center cell with a
follower, and an added note that becomes a follower of an existing center cell
note. Evaluate against the merged set: existing notes plus the whole proposed
batch. `FlowContext` is same-hand only, so this needs a cross-hand time view.
Call the check outside the `flow.enabled()` gate that guards `accepts_added`
today (my call), so it also holds in forward mode without pattern flow. After 1b
no base note moves or changes time, so exported colored notes on the forward
path satisfy the rule by construction.

Existing behavior stays: the soft same-hand `center` style cost, the
same-hand `accepts_added` check and the old non-flow center/visibility passes.

### 2. Doubles via a count margin

- **Setting:** `v2_timing_double_margin` (calibrated default; 0 reproduces
  today's counts exactly).
- The event decision is unchanged: a frame is an event when
  `max(P1, P2) + v2_timing_event_bias > P0`, as the current argmax decides.
- The count is 2 when `P2 + margin > P1`, otherwise 1. Use one shared helper in
  `infer_beats` and in the timing fill path (`replace_times`, which today uses
  `1 + argmax(P1, P2)`).
- Requested and conditioning NPS stay unchanged, so the note count rises with
  the double share. Single Mode still removes doubles.
- Diagnostic: events promoted from one to two notes, for model events and for
  fills.

### 3. Left/right cut-axis coupling at arrow decoding

- **Axis classes:** vertical {0, 1}, horizontal {2, 3}; diagonals and dots are
  unaffected. A **cross-axis pair** is one vertical and one horizontal cut.
- **Settings:** `v2_arrow_cross_axis_weight` (calibrated default, must be > 0;
  1 disables) and `v2_arrow_pair_window_seconds = .25`.
- **Doubles** (both hands at the event): sample `(dL, dR)` jointly from the
  outer product of the two hands' probabilities, multiplying cross-axis entries
  by the weight. Temperature applies to the joint distribution as it does to a
  single category; the argmax path takes the joint argmax.
- **Single-hand events:** if the other hand's latest decoded note is vertical
  or horizontal and lies within the pair window before this event, multiply
  this hand's directions on the other cardinal axis by the weight before
  decoding. Diagonal and dot partners trigger nothing, consistent with the
  doubles rule (my call).
- The approach-prior override keeps its confidence test on the unweighted
  model probabilities and still takes precedence.
- With weight 1 the existing per-hand code path runs unchanged, so RNG draws
  match today.
- Diagnostic: number of weighted events.

## Calibration and acceptance

Measurement uses the probe above on fresh CPU generations: a fixed set of at
least five local songs at app settings 5–8. The five November final-delivery
songs have audio in `Data/prediction/new_map/12345_<song>/*.egg` (Night raid
with a dragon, BWB - Break the Horizon, BWB - No Sleep, Lola Blanc - Angry Too,
Bunker Machen Laut); copy them to a disposable input folder. Use a disposable output folder, with no Beat Saber library
export. Choose defaults from small grids. Do not tune on the human maps
beyond the targets below.

- **Double margin:** in each covered band, the generated map-median doubles
  share lies within ±3 points of the human map-median (19.9 / 17.1 / 15.2 %).
  Pick the margin minimizing the largest deviation, and report the note-count
  increase.
- **Cross-axis weight:** pooled vertical+horizontal doubles ≤ 2 % in each
  band. Pick the largest weight (the weakest nudge) that achieves it, and
  report the other-hand ≤ .4 s cross-axis share as well.
- **Center rule:** zero exported middle-row center notes with a follower ≤ .4 s.
  Guard drops ≤ 0.5 % of notes; above that, stop and revisit 1a/1b before
  accepting.
- No new hard-audit findings; v2/v3 packages valid.

## Verification

Deterministic unit tests:

- **Center predicate:** cells, either-hand follower, same-onset exemption, the
  inclusive `G` boundary, chain samples ignored, `G = 0` disables.
- **Decode block:** masked only when the next candidate is ≤ `G` away; both
  hands for count 2; history matches the decode; zero-mass fallback.
- **Guard:**
  - outward move, and the off-side bottom move;
  - an up-family cut skips the bottom row;
  - a blocked candidate falls through to the next;
  - all candidates blocked leads to a drop;
  - id, time, hand and cut are preserved;
  - no new collision, forbidden cut or flow finding.
- **`accepts_added`:** rejects a center cell with an other-hand follower;
  rejects an addition following an existing center note; accepts a same-onset
  copy without a follower.
- **Double margin:** margin 0 gives identical counts on random probabilities;
  the margin rule itself; unchanged event frames; fills use the same helper.
- **Coupling:** joint weights; pair window and dot partner; override
  precedence; weight 1 keeps today's draws.

Run the focused suites from `AGENTS.md` plus the timing and pipeline tests,
then one full CPU suite. Rerun the opt-in flow-signature comparison and
regenerate its goldens only after reviewing the intentional diff. Record the
calibration and acceptance results in `docs/baseline.md`; automated checks are
not player approval.

## Documentation

- Add a subsection to `docs/generation-v2.md`.
- Add config comments for the new settings.
- Add a pointer in `AGENTS.md`.
- Record results in `docs/baseline.md`.
- Add the addendum to the November 8 priority review.

## Left to the builder

- Module and function names; a small dedicated module for the center predicate
  and guard is preferred.
- Exact diagnostic keys and test file placement.
- The local window used for the guard's flow check.
- The calibration grid values.
- How the probe is invoked for the acceptance runs.
