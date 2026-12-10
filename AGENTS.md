# InfernoSaber agent instructions

## Direction

Revive the existing Beat Saber automapper incrementally. App startup and legacy model generation were verified on CPU and GPU.
V2 application generation uses CPU, with seven v2 stages (arcs and walls
currently decoded by the pre-model heuristics — `v2_arcs_heuristic` /
`v2_walls_heuristic = True`, with sparse gameplay bombs placed outside the
note safe area (`v2_bomb_note_cell_gap`/`v2_bomb_note_time_gap`) by
`_heuristic_bomb_candidates`, gated by `add_bombs_flag`/`v2_bombs_prob`), a
bounded onset-peak snap post-cleanup
(`v2_notes_onset_snap`), a configurable start-of-map safety zone
(`v2_map_intro_no_notes_seconds`/`v2_map_intro_no_hazards_seconds`), strict
≥135° same-hand flow at fast gaps, with eligible slow turns in the final
priority policy (`v2_flow_min_turn_steps` / `v2_playability_late_turns`), a historical diagonal-direction cap
(`v2_diagonal_max_fraction`), post-pause entry-ramped, silence-aware timing
fills plus a pluggable max-gap safety net
(`v2_fill_entry_delay_seconds`/`v2_fill_respect_silence`/
`v2_onset_snap_unmatched_policy`/`v2_max_note_gap_seconds`/
`v2_gap_fill_source`), a decorative calm-area pulse pass that adds edge wall
flashes, corner bombs and laser flashes inside intentionally note-free gaps
without touching notes (`v2_calm_effects`), and a standalone append-only
v1-style note emphasis pass restoring slow-swing double/triple stacks after
learned expansion (`map_creation/v2_note_emphasis.py`, gated by
`emphasize_beats_flag`/`single_notes_only_flag`), the retained
encoder, and exclusive v1 `fav_15` lighting; GPU remains the training runtime.
The v2 center-view rule prevents middle-row center notes before close
followers in forward generation. Forward subdivision fills budget notes,
not onsets, when playability is on. Optional timing doubles do not add model
timing events or hand balancing. Player-approved AX arrow shaping is active in
standard forward generation: cross-axis coupling .8/.25 s plus vertical-first
directed weights (diagonal .7, horizontal .45).
Forward v2 also recuts horizontal arrows in chart-relative dense passages
using a frozen local swing-density profile
(`v2_fast_horizontal_bps_percentile`, default 50; 100 disables).
Accent-double exchange and guarded shared fast swings are on by default since
2026-12-06 (accent .08, shared swings) after player approval overrode the
failed automated gates; see docs/baseline.md.
Output density is calibrated by v2_density_scale (0.85), which scales the
beat intensity the fill budget and speed cap see in v2 forward generation.
Generation trims bombs outside the inclusive span between the first and last
surviving colored notes in both v2 and legacy output; intro/outro walls
remain governed by existing obstacle rules.
The five v1 presets remain selectable legacy options in the app and CLI
(`fav_15`, `pp3_15`, `easy_15`, `hard_15`, `expert_15`); a v1 selection
downloads its model folder on demand and runs the unchanged legacy pipeline
to per-difficulty `1234_*` folders, which combine into `12345_*` packages
(folder + ZIP) like the v2 path. Each song's `12345_*` package is assembled
and exported to the Beat Saber library (when the export flag/path is set) as
soon as all of that song's difficulties complete, without waiting for the
rest of the run.
WSL/Linux is the primary development environment; preserve Windows app
compatibility. Complete the requested task, including small supporting 
refactors when they simplify the change. Keep unrelated cleanup separate. 
Discuss changes to model architecture, generation semantics, or supported 
platforms before implementing them unless the task already authorizes them.

## Context pointers

- For domain terms, difficulty semantics, or timing units, read [CONTEXT.md](CONTEXT.md).
- For environment setup or running the WSL app, read
  [docs/development.md](docs/development.md).
- For RTX 5080 GPU execution, read [docs/gpu-execution.md](docs/gpu-execution.md).
- For the v2 target stages and their output responsibilities, read
  [docs/model-architecture.md](docs/model-architecture.md).
- For v2 dataset preparation, individual stage training, concept composition,
  review stops and opt-in model comparisons, read [docs/pipeline-v2.md](docs/pipeline-v2.md).
  It also covers training throughput, the `main_training.py` selection script,
  and the evaluated `v2_expert` inference bundle — the history-repair arm B
  install was evaluated live and rolled back (kept at
  `v2_expert_armB-history-repair`); the October bundle is active again.
  Completed training does not establish positive-case or gameplay quality;
  read the recorded limitations.
  Corpus comparisons require an explicit request.
- For repaired hazards/arcs and experimental v2 lighting datasets, masks, arc split overlays,
  calibration, or mixed legacy/replacement bundles, read
  [docs/sparse-stage-repair.md](docs/sparse-stage-repair.md). It also covers the
  optional `*_enabled_song_supervision`, `*_history_corrupt_*` and
  `*_negative_supervision_weight` training levers for sparse-stage history
  dependence and positive-unlabeled semantics, plus window-tolerant replay
  metrics (`tolerance_seconds`, default `.25`), the gated hazards `context`
  note-space input (`pipeline_v2_hazard_context_*`), and the gated hazards
  feasibility-mask inputs (`pipeline_v2_hazard_feasibility_input`). New preparation uses
  versioned sparse-stage policies. Preserve existing datasets and inference
  bundles; repair implementation alone does not establish replacement quality.
- For implemented intensity/timing/note contracts and training status, read
  [docs/model-beat-architecture.md](docs/model-beat-architecture.md).
- For production v2 generation, intensity postprocessing, note-decoding
  temperature sampling (`v2_note_sample_temperature`), model caching, worker
  settings, package formats, and unchanged external commands, read
  [docs/generation-v2.md](docs/generation-v2.md).
- For center-view prevention, timing double promotion, and cut-axis coupling,
  see [generation controls](docs/generation-v2.md#center-view-timing-doubles-and-cut-axis-coupling-2026-12-04)
  and the [approved design](docs/superpowers/specs/2026-12-04-center-view-doubles-axis-design.md).
- For legacy generation calls, checkpoints, and preprocessing, read
  [docs/model-architecture_old.md](docs/model-architecture_old.md).
- For feature priorities or planning model and pipeline improvements, read
  [docs/roadmap.md](docs/roadmap.md).
- For generation runtime speedups (measured profile, cross-variant batched
  decode, audio/encoder caching, thread scaling, worker scheduling), read the
  [speedup proposal](docs/superpowers/specs/2026-11-13-generation-speedup-proposal.md).
- For optional import fixes and small follow-ups, read [TODO.md](TODO.md).
- For recorded baseline results or comparisons, read
  [docs/baseline.md](docs/baseline.md). It distinguishes verified checks from pending work.
- For human-map beat benchmarks, trained intensity/timing comparisons, reference
  timing rules, and reruns, read
  [docs/development.md](docs/development.md#human-map-beat-benchmark).
  Use only the curated `evaluate_beats/bs_map_input` packages for comparisons;
  exclude `favorites_bs_input` and report skipped packages individually.
  Favorites remain valid *training* input: `--source-root` can be repeated to
  ingest several package folders, with automatic beatmap+audio deduplication.
- Before changing playability rules or optimization priorities, read the latest
  [player priority review](docs/superpowers/specs/2026-11-08-playability-priority-review.md).
  It supersedes conflicting goals in earlier experiments; distinguish accepted
  requirements from implemented behavior.
  The revised `priority` experiment is separate from historical `combined`; see
  [priority policy](docs/generation-v2.md#priority-policy-after-the-november-8-player-review)
  for its shared segment detector, joint repairs and final hard audits.
  Current CPU validation and the blind playtest are recorded in
  [baseline.md](docs/baseline.md#2026-11-08--priority-playability-validation-and-playtest).
  The final v2 default extends this policy with separately versioned local M2
  upper-center exposure, calibrated against human events and guarded during
  joint repair. Historical rise-only M2 remains explicit in reports; read
  [final visibility design](docs/superpowers/specs/2026-11-08-final-visibility-design.md).
  M2 stays soft: final-only residuals may exceed their unchanged base allowance
  by at most one onset group's occupancy, at <=3% eligible events per hand.
  Record exceptions separately; never inflate original limits or relax the
  reach/path hard bans or primary guards to pass them. Those hard-audit and
  quota contracts apply to the strict search/historical path: the
  [November 9 approved design](docs/superpowers/specs/2026-11-09-forward-postprocessing-design.md)
  makes the bounded best-effort forward postprocessing the
  production default (v2_note_postprocessing_mode = "forward") with
  residual playability findings reported as diagnostics; "search" restores
  the audited optimizer.
  Final delivery is five ordinary song packages at settings 5/6/7/8, without
  further A/B rounds; current validation evidence is recorded in the task ledger.
  The November 9 repeated-position pass makes guarded one-cell cut-direction
  moves after calibrated repair; see [repeat separation](docs/generation-v2.md#exact-repeated-position-separation).
  Repair-time evaluation memoizes arrival-speed and segment-geometry results in
  bounded caches and orders cheap conjunction guards before expensive checks;
  all safety semantics are unchanged. Production note repair defaults to
  v2_note_postprocessing_mode = forward: bounded best-effort passes plus an
  independent center-view move, a final hard same-hand flow/fast-counter pass
  (one vectorized detection pass per hand seeds a chronological flagged-note
  worklist; 9x8=72 proposals per note, an unrepairable base note is dropped
  as a bounded last resort and reported, and
  v2_hard_direction_policy = "drop" removes flagged notes directly; every
  distinct-onset same-hand pair must turn >=135°) plus a bounded same-cell
  overlap drop and append-only expansion/emphasis
  guards; residual reach/path findings are diagnostics and final validation
  drops stragglers instead of failing. search restores the
  strict optimizer; see docs/generation-v2.md.
- For the five note-pattern playability metrics, including M5 same-hand direction
  variety, fast reversals and time between changes, read
  [docs/development.md](docs/development.md#playability-metrics).
  The scorer runs offline. The opt-in CPU generation experiments and paired
  comparison instructions are in [generation-v2.md](docs/generation-v2.md#playability-experiments)
  and [development.md](docs/development.md#paired-playability-comparisons).
  `v2_playability_enabled = False` selects the app1 behavior. For the complete
  combined policy, shared acceptance guards, calibrated placement/M5 tails and
  bounded decoder recovery, read [generation-v2.md](docs/generation-v2.md#playability-experiments).
  Calibration budgets apply to eligible flagged events, not raw top-row share;
  keep historical scorecards and distinguish runtime validation from player approval.
  The November 8 offline event-calibration profiles use human trigger budgets
  of 3% for specific measures and up to 10% for coarse proxies; see
  [event calibration](docs/development.md#event-calibration-from-playtest-feedback).
  The combined candidate implements the far-opposite inward-cut ban and
  calibrated reach repair through `v2_playability_reach`. The `combined`
  experiment enables M1–M4, reach, slow turns and dwell together. It repairs
  before the retained snapshot, audits mutable expansions and rejects any
  forbidden final colored cut. Read the combined playtest record in
  [baseline.md](docs/baseline.md#2026-11-08--combined-reach-generator-and-second-playtest).
- For the existing user workflow, read [Readme.md](Readme.md).
- For the new intensity/timing/note framework, training commands, data contracts,
  and verification limits, read [docs/beat-model-training.md](docs/beat-model-training.md).
  It also documents intensity/timing input caching and grouped Keras execution;
  these have separate settings from the downstream trainers.
  Its training-framework acceptance stops at intermediate predictions; production
  composition and package export are documented separately in generation-v2.md.
- For legacy training work, consult
  [the existing installation and training guide](How%20to%20-%20Linux%20install%20for%20training%20and%20app.md)
  and verify its assumptions against the current code and environment.

Historical concept notes are reference material. Their priorities and "DONE"
labels require verification before becoming current requirements.

## Environment and execution

- Run project commands from the repository root; path discovery depends on the
  working directory and the presence of `main.py`.
- Use the selected project environment's Python interpreter with system site
  packages disabled.
- Use the recorded CPU or GPU package lock for the selected environment. Validate
  pretrained model loading when changing TensorFlow, Keras, or related packages.
- Use `tensorflow.keras` consistently. The GPU activation profile selects legacy
  Keras through `TF_USE_LEGACY_KERAS=1`; standalone Keras imports select a different
  API in that environment and break the existing TCN loading path.
- Main-script imports are inert: `main_app.build_app()` explicitly builds the UI
  and checks for updates; its guarded launch is spawn-safe. Generation loads the
  validated seven-stage projection of local `v2_expert`, retained encoder and
  configured v1 lighting assets once per CPU worker, and caches one recording.
  Reapply intensity postprocessing from cached raw shares for each generation;
  keep user-requested NPS separate from effective model conditioning NPS.
  V2 lighting is experimental: not yet implemented for production — optional/deferred.
  Preserve the bundle and experimental strict eight-stage validation/tools.
  Preserve explicit current-run completion records when combining packages; never
  infer success from output-folder existence. `main_training.py` is inert on import; running
  it selects the seven production v2 stages, sequentially by default or with
  bounded parallelism via `--parallel N`, routing intensity/timing and downstream
  models to their respective datasets/trainers. Menu numbers remain 1–6 and 8
  (arcs); lighting/7 directs callers to the explicit experimental pipeline trainer.
- Ogg export (`bs_shift/export_map.export_ogg`) prefers the `libvorbis` encoder
  on the pydub ffmpeg, then `paths.ffmpeg_binary` and the `imageio-ffmpeg`
  bundled binary; ffmpeg's native `vorbis` encoder stays last resort (it
  asserts `l != csub` on some input; conda aubio pins ffmpeg<5 in the Pinokio
  env, so that env's ffmpeg has no libvorbis).

## Validation

- For small code changes, run focused tests covering the affected behavior.
- For major or framework changes, run the full `python -m pytest -q` suite in the
  relevant environment(s). The suite covers song metadata and legacy TCN model loading.
- For v2 framework-only acceptance, exclude opt-in model comparisons with
  `python -m pytest -q -m 'not comparison'`. Keep training and corpus comparisons
  separate from synthetic forward/gradient/serialization checks.
- For documentation-only changes, limit validation to reviewing the text,
  relevant links, and the final diff; runtime tests are not required.
- For substantial changes to audio processing, map generation, or export behavior,
  also exercise a local sample song when the runtime is available. Use a disposable
  data/output folder and disable export to the user's Beat Saber library for checks.
- For the current beatmap syntax, successful map-package generation is sufficient
  baseline acceptance. Use viewer or in-game checks when explicitly requested or
  when changing beatmap syntax or compatibility.
- State which runtime and automated checks ran and which remain unverified.
- Only evaluate the CPU runtime, unless the task explicitly requires GPU execution. GPU runtime is only used for training.

## Files and compatibility

- Preserve pre-existing working-tree changes and untracked assets. The nested
  `mnt/` folder contains local model assets; treat it as user data.
- Keep model weights, training datasets, song audio, generated maps, environments,
  and caches out of source commits.
- Preserve the line endings of existing files when editing them. Keep any
  repository-wide normalization separate from functional work.
- Current path helpers expect forward slashes and trailing `/` on directory paths.
  Runtime/app settings writes (`update_dir_path` for `config.py`/`paths.py`)
  redirect to the untracked `tools/config/user_settings.py`/`user_paths.py`,
  which both modules import so tracked files stay clean for `git pull --ff-only`;
  expect these files after a manual app run rather than diffs to the tracked
  config files.
- When changing timing, distinguish elapsed seconds from serialized beat times.
  Preserve the currently implemented v3 output and v2 legacy option unless the
  requested task changes that compatibility.
- Releases: bump `InfernoSaber_version` in `tools/config/config.py`, commit
  `Release X.Y.Z` on `main_app_dev`, fast-forward `main_app`, tag `vX.Y.Z`, push
  branch+tag — then publish the GitHub release on the `fred-brenner/InfernoSaber-App`
  launcher repo (target `main`), which is what the in-app update checker reads.
  A `-reinstall` tag suffix forces the reinstall warning path for older installs.
  Pinokio Update pulls `main_app` of this repo ff-only; tracked files must stay
  clean on user machines (runtime settings persist to untracked
  `tools/config/user_settings.py`/`user_paths.py`).

## Coding Rules

- Preserve the original framework of settings, file paths, etc if possible.
- The project is referenced in my secondary project which builds a Pinokio App out of it. 
  If architectural changes to the framework are required, let me know.
- Only use simple, modular, and efficient code. Avoid complex structures, prefer combining tiny atomic functions!
- You are editing the development branch, and are free to (hard) adjust settings if needed.
- Update the AGENTS.md file according to my usage and the current state of the project. If you find any outdated information, please correct it.
- For large tasks, use subagents with GPT-6.1 Sol XHigh for specific tasks.
- Carefull when changing beatsaber map preprocessing tasks, I've put a lot of work into the current preprocessing pipeline, because beatsaber allows multiple different formats. 
## Bounded reference-style flow

Production forward postprocessing enables `v2_pattern_flow=True`: coherent same-column lane translations, bounded wave prefixes, non-overlapping two-to-four-note phrase repairs, one chronological local style pass and final adjacent-lane overlays run after hard direction/overlap repair and before the retained snapshot. Waves and phrases each allow at most 12 trials per window, local repair at most 12 expensive proposals per note, and lateral overlays at most 10 trials per four-to-eight-note window in each of at most two sweeps (`lateral_sweeps`; the second starts windows two onset groups into each run and re-derives runs from current positions). Lateral windows longer than four shorten to four when irregular; their x-only, direction-preserving adaptive-height and compact-bottom alternatives also serve irregular timing. Compact-bottom alternatives preserve the first and last notes and all directions. Phrase candidates use lane translations, connected center-to-bottom lowering instead of all-to-outer flattening, and mirrored outer-bounce, bottom-rebound, diagonal-rocker and fan motifs; phrase edits cannot increase touched same-lane triples. Repetition is a tie preference in other style repairs, while lateral overlays strictly reduce it without increasing any style component or relaxing existing guards. Prepared boundary rebounds share a predicate across hard repair, audits and append-only guards. The style cost has five components: inner middle-row notes with a same-hand follower within .4 seconds (terminal inner-middle notes are exempt), horizontal cuts, unprepared boundary entries, upper-center downward cuts and top-row horizontal cuts with a fast follower; horizontal cuts and continuing center-middle occupancy are soft style costs in that pass, and style edits cannot increase upper-center downward cuts. The separate final center guard can drop a blocking center note when no safe move fits. The `_speed_ok` check scales the per-note cap by `v2_speed_cap_gap_factors = (4.0, 3.5, 1.8, 1.0, 0.7)` indexed by the gap band to the previous same-hand note; empty or malformed entries restore the flat cap and the inline `_repair_note` check stays flat. Reach repair tie-breaks cost-equal feasible cells toward fewer same-lane triples, fewer fast-followed inner-middle placements and smaller displacement (`lane_varied` in reports). Expansion and emphasis additions must pass `accepts_added`, which rejects additions creating same-lane triples or fast-followed inner-middle placements (`flow_skipped` in reports). The mode bypasses the conflicting random center, repeated-position, diagonal-cap and axis-churn passes. `v2_pattern_flow=False` restores the previous forward sequence; search and legacy behavior remain unchanged. Style passes preserve note identities, times, hands and count; bounded `rejections` and `rejection_examples` diagnostics describe blocked proposals.

With `v2_pattern_obstacles=True`, enabled flow and heuristic walls can propose at most two upper-edge 1x1 accents in each regular eight-onset window, with at least four seconds between eligible window starts. Proposals preserve note swings and are subject to the existing final hazard validation, including chains and intro rules. `pattern_obstacles` reports `windows`, `proposed` and `accepted`; raw wall proposals include accents.

`map_creation/v2_flow_signature.py` summarizes a note list into transition and occupancy counters over five same-hand gap bands and a weighted distance in [0, 36] to `map_creation/reference_signature.json` (pooled from seven Expert+ reference maps, both hands). The opt-in `tests/test_flow_signature_comparison.py` (`comparison` marker, excluded from the default suite) replays two frozen 60-second pre-repair excerpts through `repair_notes`, pins the signature distance and specific style counters against `tests/fixtures/flow_signature_goldens.json`, floors the protected bottom-down and inner-top fast counters at 80% of golden, and requires clean serialized audits. Regenerate goldens only after an intentional improvement with `FLOW_SIGNATURE_UPDATE_GOLDENS=1`, then review the diff. Focused coverage: `python -m pytest -q tests/test_v2_forward_flow.py tests/test_v2_forward_postprocessing.py tests/test_v2_forward_expansion.py tests/test_v2_note_emphasis.py tests/test_v2_generation_pipeline.py tests/test_v2_generation_postprocessing.py tests/test_v2_calm_effects.py tests/test_v2_flow_signature.py`. Automated validation is not player approval.
