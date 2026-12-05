# Accent doubles and shared fast swings — design

## What should feel different

The notes budget thinned the maps, but the left and right hands still often
feel like separate rhythms. Keep the user's `L, R, LR, L` variety, while
letting both hands land on more strong musical hits and make more of those
fast doubles feel like the same swing (e.g. both up or both down). Don't
force a hand to take over a single, synchronize an entire stream, or trade
the center-view and same-hand flow improvements for a better doubles score.

We have two distinct problems, not one interchangeable metric:

- **Timing.** The `nb00` playtest shares 6.25%, 11.79% and 14.09% of onsets
  between hands across the 3–5, 5–7 and 7+ NPS bands (19.88%, 17.09% and
  15.20% in the prior human comparison). A confidence floor stopped noisy
  promotions, but no tested margin closed the per-band gap.
- **Movement.** In the same 20 exported `nb00` charts, 191 of 808 fast
  exact-time directed doubles have the same arrow; 159 have both up or both
  down. The next nearby double after a matching double also matched in
  83/126 cases after an even number of intervening single-hand onsets,
  versus 1/177 after an odd number. This is descriptive, not proof of a
  cause, but matches the player's one-hand phase-shift hypothesis. The old
  vertical-versus-horizontal weight cannot distinguish both-up from
  one-up/one-down and does not address the preceding and following swings.

## Approaches

- **Chosen: audio-weighted, note-neutral swaps + a separate guarded arrow
  pass.** Spend one note from a weak synthetic subdivision to turn a strong
  existing hit into a double. Try a matching vertical arrow pair where it
  remains playable on both hands. Independent switches let us measure which
  lever helps.
- **Move close opposite-hand singles onto one accent.** This would keep
  their hands and conserve notes, but would retime model-selected hits
  (including intentional alternating rhythms) and requires guarding both
  hands' new intervals. Defer unless the first experiment finds too few
  safe donor/recipient pairs.
- **Apply the existing cross-axis weight everywhere.** It changes neither
  doubles timing nor up/down phase, and can affect nearby singles. Leave its
  default neutral. Do not introduce forced alignment or hand balancing.

## Design

### 1. Put doubles on audible accents

Run a count-and-slot exchange after the final onset coverage in
`postprocess_timing`, before positions are decoded. Reuse the onset peak
times and strengths from `_detect_onset_peaks` and its cached audio analysis;
loudness stays diagnostic only. Start with sharp onsets outside detected
silence, not a second loudness threshold that would suppress quieter musical
accents. Use measured peaks, not a BPM-only downbeat grid: the existing BPM
alignment does not establish bar phase. Do not add a new timestamp or use
`P2 + margin` to decide promotions.

- Track origin internally through timing moves and merges. Only a
  count-1 event whose entire provenance is high-difficulty or ordinary
  density subdivision is a removable donor. Model, start/end, max-gap,
  and onset-coverage events, and anything merged with one, cannot be
  removed. Natural doubles cannot be removed or relabeled.
- Match each onset peak to its nearest final candidate within two onset
  envelope hops (~23 ms at 44.1 kHz). Assign each candidate at most one
  peak (stronger wins, then earlier); tie between candidates goes to the
  earlier one. Start with the existing strong-onset criterion for
  recipients, not coverage's relaxed loud-tier criterion alone. Recipients
  must be singles from the model or onset coverage and outside the intro,
  silence and post-pause entry gates. No match or invalid/missing analysis
  means no swap.
- Prefer stronger eligible hits. For each, spend one unprotected
  subdivision single at a nearby weaker hit (or no matching peak), on the
  same side of any silence/entry boundary and within one bar's duration
  (four beats at the detected BPM; no bar phase required). A matched donor
  must have weaker strength than the recipient and must not itself meet
  the strong-onset criterion. Freeze the intro and the union of subdivision
  entry windows on the unfilled post-spacing lattice and the final
  pre-exchange lattice; use both entry delay and the minimum-note ramp.
  Neither donors nor recipients may be inside these windows or detected
  silence, and a swap must not cross a protected interval. Preserve the
  first and last event on each side of a pre-exchange section break, and
  reject deletions that create a new entry-sized gap or exceed the enabled
  max-gap limit. Check the new gap against the live lattice; spend each
  donor once.
- Use a chart-wide cap as a configurable fraction of pre-exchange event
  count, rounded down, and keep new accent doubles at least one detected
  beat apart from each other. NPS bands are for offline calibration, not
  runtime buckets or quotas. An unserved accent remains a single. Each
  accepted swap decreases timing event count by one and leaves timing note
  count unchanged. Downstream model history and repair may change exported
  counts, so measure those separately rather than assuming exact NPS
  preservation.
- A promoted double starts at the existing timestamp. Carry its origin to
  the note snap so the per-hand snap cannot pull its two notes apart. For
  the initial experiment keep those two notes on the already accent-matched
  anchor instead of adding a new joint snap solver; ordinary notes keep
  their existing behavior. No new hand assignment rule: both hands play
  on the promoted event and the model still chooses all surviving singles.

### 2. Let genuinely compatible fast doubles share a swing

Run an independent, direction-only pass at the end of forward retained
cleanup (`_note_cleanup`), after snap/intro and the existing repair, before
the retained snapshot and expansion. Joint arrow decode was considered,
but at decode time the successor arrows aren't assigned yet, and later
individual recuts can undo the match. The later pass sees both sides of
each hand's swing. Expansion, arc decoding and final audits still run.

- Consider only exact-time doubles with one ordinary directed note per
  hand, and both hands arriving from a preceding distinct onset within
  the configured fast gap. Include natural and accent doubles. Leave
  mixed stacks, dots, already matching pairs and ambiguous same-hand
  neighbors (dots or stacks at the adjacent onset) alone in this first
  version.
- Try both-up and both-down, with at most a 45-degree change per hand.
  Prefer fewer direction edits, then smaller total angle, then stable
  direction order. Use no new RNG draws. Positions, times, hands, IDs,
  surrounding singles, and note count never change in this pass.
- Accept both directions together or neither. Check existing flow and
  fast-counter rules against each hand's predecessor and successor;
  check the physical pair and nearby swings together with the live local
  clearance index. Reject forbidden cuts, worsening reach excursion,
  or any increased style-cost component on either changed note or its
  neighbors. On each affected arrival edge allow the existing gap-banded
  speed cap, or the incumbent cost if already higher, as in the forward
  pattern pass; do not trade one harder edge for an easier one elsewhere.
  Run chronologically against live edits (never evaluate a second proposal
  against stale arrows). If neither candidate is legal, leave the pair
  independent; a phase reset is not required at every double.

## Validation and release

- Default off; separate controls, scoped to resolved forward playability
  only, both disabled whenever Single Mode is on. Otherwise strict single-note
  normalization could drop the added hand after a donor had been spent.
  Retain the existing notes budget and off/search/v1 behavior. Leave the
  margin and original cross-axis weight neutral. CPU-supported tools only;
  no model retraining or new dependency.
- Unit-test protected donor origin through merge/retime, exact timing
  note conservation, no silence/entry or max-gap regression, no-op when
  disabled or unmatched, and keeping promoted doubles intact through note
  snap. Test the arrow pass on a legal shared swing, a split-phase case
  that must not be changed, successor and collision rejection, and the
  unchanged singles/timestamps contract.
- Use fresh `control`, `accent only`, `movement only` and `combined` arms
  on the same songs/settings; keep export to the library disabled. Use
  curated human Standard charts to calibrate and report timing and fast
  movement separately by NPS. Report map counts per band, group charts by
  control NPS for paired density comparisons, and flag the previous
  two-chart 3–5 sample as insufficient for a default decision. Widen
  low-speed validation before claiming that band qualifies; use at least
  ten generated charts from at least five songs in that band, measured
  against control-arm NPS.
- Track shared-onset share, exact two-note doubles versus split pairs,
  accepted and unserved swaps, and note/slot changes. Track exact same-arrow
  and both-up/both-down fast doubles as both a rate and a share, plus
  no-legal-pair rejections and accepted recuts surviving export. Keep the
  timing ±3 point human-band target; don't count excess high-speed doubles
  as an improvement. For the movement lever compare arms with identical
  timing settings: require at least a 3 percentage point lift in the
  7+ band chart-median share of directed exact fast doubles using both-up
  or both-down, without going above the human chart-level upper quartile
  or degrading reach and style signatures. Report the actual eligible
  sample sizes; a chart with no eligible pair does not have a share.
- Require all charts to decode, clean serialized center/direction/overlap
  audits, the existing <=0.5% center-drop gate, and no growth in paired
  note totals by baseline band. Run focused/CPU and frozen flow checks.
  Keep experimental controls off until the evidence and fresh playtests
  support the result; if either lever isn't ready, report it separately.

The exploratory export probe and its machine-readable totals are in
`../devin-artifacts/vision-hands-20261204/nb00_coordination_probe.py` and
`nb00-coordination-baseline.json`. It uses 20 ms onset groups to match the
prior calibration, excludes stacks and dots from direction comparisons,
and uses exact timestamps (1 microsecond tolerance) for paired swings.
The parity comparison looks at the next directed exact double within
0.6 s, breaks on a stacked/split/undirected two-hand group, and counts an
even total of intervening single-hand onsets as equal hand parity.
