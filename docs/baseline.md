# InfernoSaber revival baseline

Recorded on 2026-10-14, before the initial documentation changes. This is a dated
snapshot, not a claim about the latest upstream state or a completed runtime setup.
The [runtime check below](#runtime-check-2026-10-14) records the subsequent
environment setup, app checks, and real-song generation.

## Agreed revival direction

- First milestone: run the existing app and generate a usable map with pretrained models.
- Primary development environment: WSL/Linux, preserving Windows app compatibility.
- Immediate scope: record the baseline and draft agent documentation. Runtime
  setup and generation verification are follow-up work.

## Repository state

| Item | Observed baseline |
| --- | --- |
| Branch | `main_app_dev` |
| HEAD | `60780a5acda4da67d0c67d01a4705719a77a91e2` |
| Latest commit | `macos fix folder selection`, dated 2026-04-28 |
| Tracking branch | `origin/main_app_dev` |
| Cached tracking comparison | 0 commits ahead, 0 behind; no remote fetch performed |
| Tracked files | 85, including 77 Python files |
| Staged changes | None |
| Modified tracked files | 64; all differ only in LF/CRLF line endings |

The line-ending finding was checked by comparing each modified file's bytes with
the Git index after normalizing CRLF to LF. `git ls-files --eol` confirms LF in
the index and CRLF in the working copy for those 64 files. Some other tracked
files already use CRLF in both places. No line-ending normalization was applied.

Pre-existing untracked files include Python caches, `bs_shift/output.csv`, and
the nested `mnt/` directory. The latter contains 24 files totaling 1,703,654,415
bytes, including model weights and encoders under `fav_15` folders. Their
presence was verified; their completeness and loadability were not.

## Current implementation, from source inspection

| Area | Existing entry point or component |
| --- | --- |
| Browser-based app | `main_app.py`, using Gradio |
| Single-run inference | `main.py` |
| Multiple-difficulty inference | `main_multi.py` |
| Interactive training orchestration | `main_training.py` |
| Audio preprocessing | `preprocessing/` |
| Beat timing prediction | `beat_prediction/` |
| Note mapping, postprocessing, and map serialization | `map_creation/` |
| Lighting prediction | `lighting_prediction/` |
| Training-map preparation and export helpers | `bs_shift/` |
| Shared configuration and path setup | `tools/config/`, `app_helper/` |

The implemented generation path combines audio preprocessing, beat timing
prediction, encoded audio for note-pattern prediction, lighting prediction,
and postprocessing for notes, obstacles, and arcs. The source currently selects
the `fav_15` model style and v3 beatmap output, with a v2 legacy option.

The downloader references `BierHerr/InfernoSaber` on Hugging Face and uses the
selected model style as a revision. Download availability and model loading were
not checked. The old README's branch/install advice has not been revalidated.

## Development environment

These observations describe this chat's WSL shell, not a native Windows or
Pinokio installation.

| Item | Observed baseline |
| --- | --- |
| Execution environment | WSL2/Linux; repository on the Windows filesystem under `/mnt/c/` |
| Default `python3` | `/usr/bin/python3`, Python 3.12.3 |
| Additional interpreter | `/usr/bin/python3.10`, Python 3.10.19 |
| `python` command | Not available in the current shell |
| Active environment | Neither `VIRTUAL_ENV` nor `CONDA_PREFIX` is set |
| Available tools | `ffmpeg`, `nvidia-smi`; actual GPU usability not verified |
| Runtime module discovery | TensorFlow, Keras, Gradio, ffmpy, librosa, mutagen, tkinter, and huggingface-hub unavailable to both inspected interpreters |
| Test module discovery | NumPy available; pytest unavailable to both inspected interpreters |

The existing installation guide targets Python 3.10. `requirements.txt` constrains
TensorFlow to `~=2.15.1` and Keras to `~=2.15.0`, among other packages. It does not
declare pytest, and its aubio requirement is commented out even though map
generation imports aubio. A working application environment has not yet been
established; Python 3.10 is the initial candidate to validate against this stack.

`tools/config/paths.py` currently leaves `dir_path`, `bs_song_path`, and
`bs_input_path` empty. Selecting an app data folder persists `dir_path` into that
source file and creates the expected directories. Existing weights inside the
nested `mnt/` tree are not automatically configured by their mere presence.

## Verification

- **Syntax:** all 77 tracked Python files parsed successfully with Python 3.10
  and Python 3.12. The Python 3.12 check emitted an invalid-escape warning in
  `countlines.py`; syntax parsing does not check dependencies or runtime behavior.
- **Current-shell test command:** `python3 -m pytest -q` could not start because
  pytest is not installed.
- **Isolated metadata tests:** all 4 passed in 1.38 seconds with Python 3.10.19,
  pytest 9.1.1, and NumPy 1.26.4 in a clean temporary environment.
- **System-package compatibility:** an earlier temporary environment inheriting
  system site packages failed during collection because Python 3.10 could not
  load the system NumPy C extension. Package discovery alone did not establish
  import compatibility; installing NumPy inside the clean environment resolved
  the test setup without changing project code.
- **App startup, model loading, song conversion, generated-map validation,
  Windows execution, and training:** not exercised.

For the successful isolated check, a temporary Python 3.10 environment outside
the repository installed its own pytest and NumPy, with no system site packages.
Tests ran from the repository root using:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$TEST_PYTHON" -B -m pytest -q -p no:cacheprovider
```

`TEST_PYTHON` denotes the temporary environment's interpreter. The environment
was removed after the run; no test dependencies were installed into the project
or system Python. This verifies the four mocked metadata tests, not real-file
audio-tag extraction or the inference pipeline. A future project environment
can use `python -m pytest -q` from the repository root once its test dependencies
are installed.

## Historical concept notes

The owner supplied `concept infernosaber.pdf` from their Downloads folder. It
contains 2019 mapping/encoding experiments, 2023 v3.2.0 format notes, and a
2024-05-06 preliminary model overview. The overview explicitly says its
`dev_v2` branch is outdated.

Its proposed separation into mapping, arrow, multiplier, intensity, obstacle,
event, and arc generators is historical design input. The proposal's "DONE"
and priority labels are not verified implementation status. The historical
InfernoSaber v2 branch and the Beat Saber v2 beatmap format are separate concepts.
The PDF has not been copied into the repository; this summary captures its
provenance and status for future agents.

## Proposed acceptance criteria for the first milestone

1. A documented Python environment can start the existing app from the repository root.
2. The selected pretrained model set loads successfully.
3. One local sample song produces a map package in a disposable output location,
   with export to the user's Beat Saber library disabled for the development run.
4. For the current beatmap syntax, successful package generation establishes the
   working baseline. Viewer or in-game validation is reserved for explicit
   requests or changes to beatmap syntax/compatibility, per the owner's clarification.
5. Relevant automated checks pass; Windows compatibility is checked where an
   execution environment is available, with remaining checks explicitly recorded.

Before the generation check, choose the local sample song, intended difficulty,
and canonical data/model folder. Agree on how note density should count
simultaneous notes and bombs before using BPS as a quality metric.

## Runtime check: 2026-10-14

The runtime work started at commit `91a03f9e04185df05a391b43e071cfa9332a7644`.
The original snapshot above remains historical. The owner authorized isolated
Python 3.10 setup, `fav_15` at BPS difficulty 5, and generation with Beat Saber
export disabled; the owner then supplied the sample song below.

### Working environment

- Python 3.10.19 at `/home/frede/.venvs/infernosaber`, with system site packages disabled.
- TensorFlow 2.15.1, Keras 2.15.0, keras-tcn 3.5.4, NumPy 1.26.4,
  scikit-learn 1.3.2, Gradio 5.29.1, and pinned upstream aubio 0.5.0a0.
- CPU inference with two TensorFlow threads per pool and one generation worker.
- Dedicated data root: `/home/frede/.local/share/infernosaber-baseline/Data/`.
- Existing configuration files retain the framework and CRLF line endings;
  `bs_song_path` remains empty, BPS 5 maps to `max_speed = 20`, and other difficulty
  slots are disabled.

The complete local `fav_15` set was copied from the nested
`mnt/c/Users/frede/Desktop/bs_test/Data/model/fav_15` folder in the repository.
The copy contains 9 files totaling 1,223,812,581 bytes. The other two local
`fav_15` folders were incomplete. No model download was needed.

See [development.md](development.md) for activation and setup details, and
[requirements-baseline.txt](../requirements-baseline.txt) for the resolved package
versions. The full lock was also reinstalled in a second clean temporary
environment: dependency checks, runtime imports, and all four metadata tests
passed (0.87 seconds for the tests). That environment was removed afterward.

### Setup findings

- The host's extra NVIDIA pip index repeatedly failed DNS resolution. Installation
  commands used PyPI alone without changing global pip configuration.
- Aubio 0.4.9 failed to compile against the host's FFmpeg headers with
  `AVStream has no member named codec`. Upstream commit
  `ad5cf975aed08cc4562dd008cf9f83b12b82ffb8` built successfully with the environment's
  NumPy and `--no-build-isolation`.
- Missing Tkinter/Tcl/Tk support was supplied through locally extracted Ubuntu
  packages and environment-local paths. No system packages were installed.
- TensorFlow emitted CUDA initialization messages; the selected CPU execution
  path still passed all reported checks. GPU execution was not evaluated.

### App and model checks

| Check | Result |
| --- | --- |
| `python -m pip check` | No broken requirements |
| Clean reinstall from the lock | Passed; runtime imports and 4 metadata tests also passed |
| Existing metadata tests | 4 passed in 0.72 seconds |
| App `/`, `/config`, `/gradio_api/info` | HTTP 200 for all three |
| Live app configuration | `fav_15`, BPS 5, one worker, other slots zero, Beat Saber folder empty |
| Gradio summary API | Successfully returned configured difficulty and disabled-library-export status |
| Five model files | Loaded with compilation enabled; all produced finite forward-pass outputs |
| Three stored pickle files | Loaded; both one-hot encoders passed transform/inverse-transform checks |

| Model | Parameters | Input shape(s), excluding batch | Output shape, excluding batch |
| --- | ---: | --- | --- |
| Beat predictor | 531,777 | `(24,264)`, `(24,1)`, `(24,1)` | `(1,)` |
| Audio encoder | 68,576 | `(24,20,1)` | `(16,)` |
| Note mapper | 62,848,896 | `(16,16,1)`, `(16,1)`, `(16,3380)` | `(16,3380)` |
| Lighting generator | 38,264,640 | `(16,16,1)`, `(16,1)`, `(16,1904)` | `(16,1904)` |
| Training autoencoder | 159,873 | `(24,20,1)` | `(24,20,1)` |

The notes dictionary contains 3,428 entries; the note and event encoders contain
3,380 and 1,904 classes respectively. Loading the autoencoder and making a
forward pass verifies those operations only, not the training workflow.

### Real-song generation

- Original input: `C:\Users\frede\Desktop\bs_test\Data\prediction\songs_predict\BWB - No Sleep.egg`.
- Source SHA-256: `b213b729a4cffad84421e6f5b6a8c7ce3dfae6db070e2ec3771e2edbdf10a0f5`.
- Input format: Ogg/Vorbis, stereo, 48 kHz; duration 134.506667 seconds.
- Source audio was copied into the isolated input folder and remained unchanged.
- Actual app call: `Client("http://127.0.0.1:7860").predict(1, "fav_15", 5, 0, 0, 0, 0, api_name="/run_process")`.
- The app API completed in 22.129 seconds, including preprocessing and model
  generation. This is a single-run measurement, not a performance benchmark.
- Beat Saber export remained disabled; all generated assets stayed in the
  isolated data root.

Output: `Data/prediction/new_map/12345_BWB - No Sleep.zip`, under the data root
above, alongside the unpacked map package.

| Generated content | Result |
| --- | --- |
| Beatmap format | v3.2.0; level metadata v2.0.0 |
| Beatmap file / label | `Easy.dat` / `Easy`, reflecting the app's first-slot labeling behavior |
| Numeric generation setting | BPS difficulty 5 |
| Colored notes | 517 |
| Bombs | 0 |
| Obstacles | 45 |
| Arcs | 104 |
| Lighting events | 480 |
| Detected BPM | 131.0905712462031 |

Package checks passed: JSON parsing; referenced beatmap/audio/cover files;
colored-note position, color, direction, and finite nonnegative times; ZIP CRC
and member matching; and complete FFmpeg audio decoding. These are basic
structural checks, not a comprehensive Beat Saber format validator.

The audio tags identify the song as `Vor dem Bass` by `bitcoinworldbeats`; the
app correctly preferred those tags over the filename for level metadata.

Reports and logs are stored under
`/home/frede/.local/share/infernosaber-baseline/`, including `model-check.json`,
`app-check.json`, `generation-check.json`, and `logs/app.log`.
The clean-reinstall result is recorded in `rebuild-check.json` and `logs/rebuild.log`.

### Remaining verification

- Exercise native Windows/Pinokio installation and folder-dialog behavior.
- Exercise the full training workflow if it becomes the next priority.

## GPU execution: 2026-10-14

The owner clarified that successful generation is sufficient acceptance for the
current beatmap syntax. Viewer or in-game checks are reserved for explicit
requests or format compatibility changes. The existing CPU generation therefore
establishes a working baseline.

GPU execution was then verified on the RTX 5080 (16 GB, compute capability 12.0)
under WSL2 with Windows driver 617.14. Direct WSL CUDA initialization succeeded;
the original TensorFlow 2.15 environment still enumerated no GPUs and lacked its
required cuDNN 8 library.

A separate environment at `/home/frede/.venvs/infernosaber-gpu` uses TensorFlow
2.21.0, tf-keras 2.21.0, NumPy 1.26.4, h5py 3.14.0, CUDA runtime 12.9.79,
and cuDNN 9.27.0.42. Its 134 packages are pinned in
[requirements-gpu.txt](../requirements-gpu.txt). See
[gpu-execution.md](gpu-execution.md) for activation and details.

Nine modules' standalone Keras imports were changed to `tensorflow.keras` so
the GPU profile can select the legacy API consistently. A new TCN H5 roundtrip
test failed before this correction and passed afterward. The CPU TensorFlow 2.15
environment still passes the complete five-test suite; the GPU environment also
passes all five tests. The model architectures and source weight files are unchanged.

| GPU check | Result |
| --- | --- |
| Driver and device | RTX 5080 visible; WSL CUDA initialization successful |
| Strict device placement | Matrix, convolution, and gradients executed on `/GPU:0` |
| Original model set | All five H5 models loaded and produced finite GPU outputs |
| Stored encoders | Both one-hot conversion roundtrips passed |
| Autoencoder training step | Finite optimizer step with GPU-resident trainable variables |
| Dependency consistency | `pip check` passed |
| App startup | HTTP/configuration/API checks passed |
| Real-song generation | Successful package creation at `fav_15` / BPS 5 |

The GPU app generated the same source song in 23.338 seconds and produced
`/home/frede/.local/share/infernosaber-baseline/gpu/Data/prediction/new_map/12345_BWB - No Sleep.zip`.
The package contains 509 colored notes, 43 obstacles, 104 arcs, and 480 lighting
events. Monitoring observed GPU compute worker PID 50633, with peak sampled
device utilization of 17% and total device memory use of 7,149 MiB. The memory
sample is device-wide, not a per-process allocation measurement.

The source song remained unchanged and Beat Saber export stayed disabled.
The GPU data/output root is separate from the retained CPU baseline; the active
`paths.py` now selects that GPU workspace. The GPU app now uses localhost port
7860 after the temporary CPU and GPU test instances were stopped.

The first strict GPU check took 22.844 seconds and exercised TensorFlow's PTX
compilation route for this hardware. The CPU and GPU timings above are individual
runs and do not establish a speedup. Full training-data orchestration remains
untested; the autoencoder optimizer step is verified.

Evidence is under `/home/frede/.local/share/infernosaber-baseline/gpu/`, including
`device-check.json`, `model-check.json`, `generation-call.json`,
`generation-check.json`, and logs. The earlier CPU reports remain intact.

## Human-map benchmark, 2026-10-14

Historical comparison: this set included two packages from `favorites_bs_input`.
The owner excluded that source on 2026-10-16 and designated the curated
`evaluate_beats/bs_map_input` folder as the comparison source. Use the curated-set baseline
below for future comparisons; the earlier results remain a record of that run.

The restored command was exercised against three local human-authored packages,
using their Standard / ExpertPlus beatmaps. References use unique colored-note
onsets, constant BPM, and zero song offset. Source paths, audio/map/info hashes,
and full timestamps are retained in the JSON reports.

| Song | Human mapper | Package | Audio duration (s) | Reference onsets |
| --- | --- | --- | ---: | ---: |
| Lost In The Echo | Heisenberg | `evaluate_beats/bs_map_input/4ac1 (Lost In The Echo - heisenbergirl)` | 205.726 | 733 |
| Avalanche | Zorowo | `favorites_bs_input/1460 (Avalanche - Zorowo)` | 120.764 | 840 |
| Stamp On The Ground - Nightcore | Nuketime | `favorites_bs_input/14e7 (Stamp On The Ground - Nightcore - Nuketime)` | 184.137 | 956 |

Package paths above are relative to
`/mnt/c/Users/frede/Desktop/BS_Automapper/Data/training/`. The original evaluation
set contained only Lost In The Echo; the other two packages came from local
favorites/training assets. Their relationship to the pretrained model's actual
training set is unknown. This is a local execution/comparison baseline, not a
held-out evaluation set.

The model was the existing `fav_15` beat checkpoint, SHA-256
`43803cea040631b99db72f7f1a123ca002e09b0e31c7dbf38f95e7c94741e448`.
Both profiles used seed 3, 20 ms tolerance, and the current configured timing
settings. No model weights, generation semantics, or persistent settings changed.

All nine CPU song/BPS combinations succeeded; a separate GPU check also completed
all nine combinations. Repeating CPU BPS 5 produced identical proposal timestamps
for all three songs. Routine validation now defaults to CPU, as described in
[development guidance](development.md#human-map-beat-benchmark).
Results below pool counts across the three songs. Measured density counts
processed proposals over the full 510.628 seconds of audio; reference density is
4.953 unique colored-note onsets/second. Timing MAE covers matched pairs only.

| Runtime | BPS setting | Proposals | Matches | Precision | Recall | F1 | Timing MAE (ms) | Measured proposal BPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU / TensorFlow 2.15.1 | 3 | 2,489 | 567 | 0.228 | 0.224 | 0.226 | 10.055 | 4.874 |
| CPU / TensorFlow 2.15.1 | 5 | 2,100 | 454 | 0.216 | 0.180 | 0.196 | 9.947 | 4.113 |
| CPU / TensorFlow 2.15.1 | 7 | 3,033 | 665 | 0.219 | 0.263 | 0.239 | 10.022 | 5.940 |
| GPU / TensorFlow 2.21.0 + legacy Keras | 3 | 2,490 | 568 | 0.228 | 0.225 | 0.226 | 10.040 | 4.876 |
| GPU / TensorFlow 2.21.0 + legacy Keras | 5 | 2,101 | 455 | 0.217 | 0.180 | 0.197 | 9.968 | 4.115 |
| GPU / TensorFlow 2.21.0 + legacy Keras | 7 | 3,033 | 665 | 0.219 | 0.263 | 0.239 | 10.022 | 5.940 |

One proposal/match differs between the CPU and GPU BPS-5 runs, on Avalanche.
Compare subsequent changes within the same runtime profile before attributing
small cross-profile differences to model quality. The BPS setting is an
approximate difficulty control; these results do not establish monotonic density
or an optimal setting for a human difficulty label.

Automated validation: `python -m pytest -q` passed **77 tests in each profile**,
including reference loading, scoring, failure reporting, temporary audio/config
isolation, song metadata, and legacy TCN loading. CLI help was checked in module
and direct-script forms. Source audio/info/beatmap hashes and model hashes matched
after the runtime runs, and recorded benchmark source hashes matched the files
that were validated. App configuration files were not written.

Local evidence, kept outside source control:

- CPU: `/home/frede/.local/share/infernosaber-baseline/beat-benchmark-2026-10-14-cpu.json`
  and its sibling `.log` file.
- GPU: `/home/frede/.local/share/infernosaber-baseline/gpu/beat-benchmark-2026-10-14-verified.json`
  and `gpu/logs/beat-benchmark-2026-10-14-verified.log` under the baseline root.

The reports retain the exact invocation and input paths for reruns; use a new
output filename. See [benchmark usage](development.md#human-map-beat-benchmark).
Scores describe processed timing proposals and agreement with these references.
Raw model output, final beatmap timing, musical quality, held-out generalization,
tempo-change/offset alignment, and native Windows execution remain unverified.

## Curated human-map benchmark, 2026-10-16

The active comparison source is exclusively the seven packages currently in
`Data/training/evaluate_beats/bs_map_input/`, beside the repository. The owner
confirmed this seven-package set after removing three of the initially added
packages. No `favorites_bs_input` content is used.

Selected Standard / ExpertPlus maps: Bad Hatter, Better When You're Gone, Insane,
Lost In The Echo, Shiawase No Monosashi, Shut Up and Dance, and Sweet Nothing.
All seven preprocess successfully; the final preprocessing report has zero skips.
An initially overstrict wall-position check was corrected to preserve signed
obstacle lanes and wide walls, consistent with the legacy dictionary format.
The source maps were not edited.

The evaluation-root command rebuilt 14 flat map/Info copies, seven audio copies,
21 legacy dictionary arrays, and the two aligned difficulty/name index arrays.
Prior derived contents and the preliminary diagnostic report were archived within
`evaluate_beats/archive/`. The 57 files in the current raw input and existing
`temp` package retained their exact hashes. Runtime configuration files and
pretrained model weights were not changed.

CPU validation used the retained TensorFlow 2.15.1 environment, the same `fav_15`
checkpoint, seed 3, 20 ms tolerance, and BPS settings 3, 5, and 7. All 21
song/setting combinations succeeded. The full automated suite passed **111 tests**;
prepare-only operation was also checked without importing TensorFlow. GPU and
native Windows execution were not evaluated for this change.

Current evidence under `Data/training/evaluate_beats/`:

- `preprocessing_report.json`: accepted source paths/hashes, preparation settings,
  skip list, and backup location.
- `results/beat-benchmark-cpu-2026-10-16.json`: complete CPU benchmark results with
  the preprocessing report embedded.
- `results/beat-benchmark-cpu-2026-10-16.log`: runtime log.

These results supersede the earlier mixed-source comparison for future work.
They still measure processed timing proposals; training overlap and final-map
quality remain unverified. See [the repeatable command](development.md#human-map-beat-benchmark).

## BPM estimation correction, 2026-10-16

The seven curated songs exposed a systematic 1.4–1.9% tempo overestimate in
`map_creation/find_bpm.py`. Directly feeding a perfectly periodic 128 BPM onset
sequence into the pinned aubio C beat tracker returns **129.740418 BPM**. This
isolates a bias inside the tracker independently of decoding and the Python
median-of-intervals wrapper. The comb filter's shifted harmonic-lag indexing is
consistent with the bias; see the [pinned tracker source](https://github.com/aubio/aubio/blob/ad5cf975aed08cc4562dd008cf9f83b12b82ffb8/src/tempo/beattracking.c#L149-L164)
and [zero-based autocorrelation implementation](https://github.com/aubio/aubio/blob/ad5cf975aed08cc4562dd008cf9f83b12b82ffb8/src/mathutils.c).
Decoded durations from aubio and independent audio readers agree within
milliseconds, ruling out a 1.4–1.9% audio-clock discrepancy.

### Detector choice and behavior

Use the existing librosa 0.11.0 onset extractor and SciPy 1.13.1 for whole-song
periodicity. Librosa's direct tempo estimate selects a discrete autocorrelation
lag, which is too coarse for this task's 0.1 BPM acceptance target; see its
[tempo source](https://librosa.org/doc/0.11.0/_modules/librosa/feature/rhythm.html).
[Essentia RhythmExtractor2013](https://essentia.upf.edu/reference/std_RhythmExtractor2013.html)
was considered, but its [Python bindings lack native Windows support](https://essentia.upf.edu/installing.html#building-essentia-on-windows).
The selected method adds no packages, model downloads, or changes to the CPU lock.

The implementation retains `aubio.source`, the existing default/fast/super-fast
sampling presets and manual overrides, and `[bpm, decoded_duration_seconds]`.
It extracts a librosa onset-strength envelope with `n_fft=win_s`,
`hop_length=hop_s`, and `n_mels=min(64, win_s // 4)`. A whole-song
[SciPy periodogram](https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.signal.periodogram.html)
uses a Hann window, constant detrending, spectrum scaling, and FFT length
`16 * next_power_of_two(onset_length)`. Candidate pulse rates span 40–320 BPM
at 0.005 BPM spacing; four harmonic powers are summed with weights `1/harmonic²`.
FFT padding samples the spectral peak more finely; it does not add observations.

The strongest fractional pulse rate is returned directly. It can represent a
subdivision of the musical beat. Reference BPM values and map metadata never
enter detection; no integer rounding or fixed correction factor is applied.
Silence, audio shorter than the FFT window, and fewer than four detected onsets
return zero BPM with decoded duration. Decoder failures propagate, and the
decoder closes after successful reads and read failures. Dictionary and argparse
namespace overrides both work; the CLI prints scalar BPM and the filename.

### Seven-song CPU verification

The owner supplied Tunebat labels and selected **0.1 BPM maximum error** after
normalizing integer multiples or reciprocals. These labels are comparison
references; their rounded values do not establish exact physical tempo.

| Song | Tunebat reference | Previous BPM | New raw BPM | New BPM / 2 |
| --- | ---: | ---: | ---: | ---: |
| Bad Hatter | 122 | 124.004273 | 244.000 | 122.0000 |
| Better When You're Gone | 128 | 129.835855 | 255.940 | 127.9700 |
| Insane | 105 | 106.457298 | 209.995 | 104.9975 |
| Lost In The Echo | 120 | 122.254876 | 240.000 | 120.0000 |
| Shiawase No Monosashi | 128 | 130.178110 | 255.990 | 127.9950 |
| Shut Up and Dance | 128 | 130.199662 | 256.005 | 128.0025 |
| Sweet Nothing | 128 | 130.203974 | 256.000 | 128.0000 |

All seven pass in all three sampling modes: **21/21 successful comparisons,
zero skips/failures**. Maximum normalized error is **0.030 BPM**, on Better When
You're Gone in default mode, corresponding to approximately 25 ms of accumulated
tempo-only drift over that recording relative to the supplied 128 BPM label.
Maximum error is 0.0125 BPM in each faster mode. Default-mode decoded durations
match the previous implementation exactly. Faster modes retain the decoder's
existing few-millisecond resampling differences. Insane's Info BPM is 210,
equivalent to twice its supplied 105 BPM reference; all other Info values match
the supplied labels.

The comparison, previous detector snapshot, executable comparison harness,
runtime log, full test log, and generation smoke report/log/harness are under
`../Data/training/evaluate_beats/results/bpm-comparison-cpu-2026-10-16T194526Z/`.
The measured report is `comparison-2026-10-16T194726Z.json`. It records input
paths/hashes, map and supplied BPM values, old/new estimates, integer factors,
errors, durations, runtimes, detector/source hashes, runtime versions, and
per-input failure handling. It evaluates BPM only. The earlier human-note timing
benchmark report remains the baseline for processed proposals.

Rerun the comparison from the repository root; each invocation creates a new
timestamped report alongside the retained pre-change detector:

```bash
source /home/frede/.local/share/infernosaber-baseline/env.sh
python ../Data/training/evaluate_beats/results/bpm-comparison-cpu-2026-10-16T194526Z/compare_bpm.py
```

### Automated and generation checks

The regression was verified before implementation: generated 90 BPM audio with
missing beats measured 89.174863 BPM and failed the 0.1 BPM assertion. After the
change, **42 focused tests passed**, including 22 cases across 60–240 BPM with
fractional tempos, missing beats, and subdivisions, plus offsets, presets,
manual overrides, duration, silent/sparse inputs, decoder errors, cleanup, and
CLI output. The full retained CPU suite passed **153 tests** with one existing
Keras HDF5-format warning.

A disposable CPU run of `map_creation.gen_beats.main(..., debug_beats=False)`
used a copied Better When You're Gone recording, BPS setting 5, and the existing
`fav_15` model set. It completed generation in 9.519 seconds with raw BPM 255.94,
producing v3 Expert (313 colored notes) and ExpertPlus (378 colored notes)
beatmaps. JSON references, note bounds/times, full FFmpeg audio decode, and ZIP
CRC passed. Beat Saber export was disabled. Source-package, model, and on-disk
configuration hashes remained unchanged.

Runtime: Python 3.10.19, TensorFlow 2.15.1, NumPy 1.26.4, librosa 0.11.0,
SciPy 1.13.1, and pinned aubio 0.5.0a0; CPU devices only. The beat model, final
alignment/grid snapping code, and model weights were preserved. Native Windows,
viewer/in-game behavior, variable-tempo tracking, and phase-alignment quality
were not evaluated by this change.

## CPU beat benchmark with corrected BPM, 2026-10-16

Reran all seven curated songs at BPS settings 3, 5, and 7, Standard/ExpertPlus,
seed 3, and the original 20 ms matching tolerance. All **21 runs succeeded**,
with zero skipped inputs. Python, TensorFlow, devices, settings, input hashes,
and the `fav_15` checkpoint match the earlier CPU benchmark. Only
`map_creation/find_bpm.py` differs among the earlier pipeline source hashes.
Captured timings before BPM processing reproduce the earlier run exactly in
all 21 cases. The rerun preserved pipeline sources, model weights, raw packages,
prepared evaluation caches, configuration, and previous reports.

| BPS setting | Previous F1 | Corrected-BPM F1 | Corrected BPM, bypass final alignment |
| ---: | ---: | ---: | ---: |
| 3 | 17.85% | 56.72% | 34.09% |
| 5 | 17.27% | 63.86% | 39.93% |
| 7 | 18.89% | 61.43% | 38.08% |

Both the detector change and final alignment improve 20 ms F1 in **21/21**
comparisons. Across settings, final alignment raises pooled F1 from 37.42% to
60.73%. It also improves pooled F1 at every evaluated tolerance (10, 20, 35, 50,
and 100 ms). Final alignment is no longer the main observed quality loss at
20 ms. Bypass variants are offline rescoring of captured arrays; the benchmark
itself runs the existing generator and alignment implementation.

Per-song results at BPS setting 5:

| Song | Previous F1 | Corrected-BPM F1 | Bypass final alignment F1 |
| --- | ---: | ---: | ---: |
| Bad Hatter | 19.91% | 60.96% | 45.67% |
| Better When You're Gone | 16.83% | 48.31% | 40.05% |
| Insane | 14.59% | 53.60% | 38.54% |
| Lost In The Echo | 16.50% | 68.56% | 44.32% |
| Shiawase No Monosashi | 15.80% | 75.68% | 60.29% |
| Shut Up and Dance | 15.56% | 67.22% | 15.85% |
| Sweet Nothing | 19.69% | 64.47% | 36.38% |

The improvement primarily repairs timing precision: pooled previous/new F1 is
9.22%/58.59% at 10 ms, 18.06%/60.73% at 20 ms, and 66.32%/66.67% at 100 ms.
Broad-window onset agreement changes little. Matched-pair timing error at 20 ms
falls from approximately 9.95 ms to 2.51 ms, with different matched populations.

The largest intermediate F1 loss is now onset rematching
(`sanity_check_timing2`) in 15 runs and density filling in six. Pooled onset
rematching reduces F1 from 63.11% to 42.39%, while final snapping subsequently
recovers much of the loss. These local measurements identify candidates for
complete-pipeline ablations; they do not establish that removing either stage
would improve final output. No learned-model change is justified by this
comparison alone.

Two remaining considerations:

- Integer-equivalent tempo values change the current aligner's grid resolution.
  A 2x pulse halves the interval used for whole-beat rounding and changes
  collisions. On saved **old** timings immediately before final alignment,
  using the corrected BPM at the original pulse level yields BPS 5 F1 52.92%;
  using its 2x pulse yields 63.57%, close to the full new run's 63.86%.
  The gains therefore include both fractional-tempo accuracy and finer grid
  resolution. These diagnostic variants keep the old upstream timings fixed.
- Better When You're Gone remains sensitive to its small residual BPM
  difference. Replacing 255.94 with the reference-equivalent 256 in the final
  step alone increases its BPS 5 F1 from 48.31% to 62.83%. Across all seven songs,
  the same-pulse reference variant only raises BPS 5 F1 from 63.86% to 65.01%.
  This measures agreement with the human map grid; it does not independently
  establish the recording's exact tempo or justify rounding all detected BPMs.

The unchanged collision handling still produces outliers: maximum final-stage
movement is 4.185 seconds (Insane, BPS 3), and Better When You're Gone has
nonmonotonic final arrays at BPS 5 and 7. There are six duplicate predictions
across the 21 final arrays. These remain alignment correctness concerns despite
its positive aggregate contribution. The next quality investigation should
measure onset rematching and filling through the full downstream pipeline while
retaining final alignment as the current baseline.

Evidence is saved outside the repository under
`../Data/training/evaluate_beats/results/beat-benchmark-new-bpm-cpu-2026-10-16T195723Z/`:
`benchmark.json` contains the new standard CPU results; `alignment-analysis.json`
and `.csv` contain stages and offline variants; `comparison-summary.json` and
`per-song-bps5.csv` contain comparisons; `tempo-level-diagnostic.json` isolates
the final-step pulse-level effect on old timings. Executable harnesses and logs
are retained alongside the reports. Inference took 86.52 seconds in total.

This evaluates processed timing proposals against the same human maps. Training
overlap and general musical quality remain unverified. No model or alignment
code was changed, no Beat Saber export occurred, and no GPU runtime was used.

## New intensity, timing, and note framework: CPU acceptance (2026-10-16)

Implemented the independent `training.beat_models` framework and its version-1
contracts. The dummy pipeline passed before neural builders were introduced.
Preparation, validation, deterministic dummy inference, untrained Keras smoke,
three stage-specific training dry runs, and explicit-checkpoint evaluation now
complete on CPU. See [the training guide](beat-model-training.md) for commands,
units, unsupported data cases, and checkpoint compatibility.

The retained CPU environment used Python 3.10.19, TensorFlow/Keras 2.15.1/2.15.0,
NumPy 1.26.4, and disabled GPU visibility. Full `python -m pytest -q` acceptance:
**213 passed**, including 60 new framework tests. Warnings are upstream Python
`randrange` deprecations and the existing legacy HDF5 save warning. No installed
packages, existing model weights, legacy generator, alignment, or export code
were changed during this implementation.

| Model | Parameters | Real-data examples checked | Save/reload maximum prediction difference |
| --- | ---: | ---: | ---: |
| Intensity | 60,481 | 6 whole-song examples | 0 |
| Timing | 180,483 | 12 first/last context windows | 0 |
| Notes | 173,450 | 48 reference note events | 0 |

Finite outputs, losses, connected finite gradients, validity masks, and exact
weight preservation passed. Separate guards rejected any attempted `fit`, Adam
construction, or optimizer application during executed Keras diagnostics. All
three future-training entry points passed `--dry-run`; the training branches
were not executed. Saved model artifacts are explicitly **untrained**.

The seven curated raw packages were selected at Standard/ExpertPlus. No
favorites inputs were used. Six maps passed preparation and remained in the
evaluation-only test split, with synthetic-training normalization used solely
for execution checks. The real evaluation data did not fit normalization.

| Song | Decoded seconds | Original colored notes | Retained colored notes | Unique retained onsets |
| --- | ---: | ---: | ---: | ---: |
| Bad Hatter | 176.027188 | 924 | 908 | 744 |
| Insane | 161.476375 | 718 | 709 | 616 |
| Lost In The Echo | 205.725500 | 896 | 894 | 733 |
| Shiawase No Monosashi | 171.064938 | 778 | 766 | 640 |
| Shut Up and Dance | 199.899813 | 894 | 887 | 627 |
| Sweet Nothing | 208.823563 | 1163 | 1158 | 1022 |

**Skipped:** `8215 (Better When You're Gone - Halcyon12)/ExpertPlus.dat`.
Source beats `219.83332824707031` and `219.83334350585938` become seconds
`103.04687261581421` and `103.04687976837158`. They differ by about 7.15
microseconds but both map to frame 10305. Exact-source grouping followed by
nearest-frame labeling therefore rejects this map rather than silently merging
its distinct onsets. This is a source/representation compatibility limit, not a
failure of audio decoding. The original package was left unchanged.

Explicit untrained checkpoints also completed teacher-forced stage evaluation
and composed autoregressive inference on the held-out dummy split and all six
accepted real songs. Note evaluation/decoding was capped at eight events per
song; timing covered each song. Reports identify the bounded results as partial.
They include intensity share/bin-count errors, timing precision/recall/F1 and
note-rate error, per-hand class/presence/position/direction accuracy, and composed
prediction arrays. These numbers verify diagnostic plumbing; random initialized
outputs and synthetic normalization support **no model-quality comparison** with
the previous trained benchmark.

Evidence resides outside the source checkout at
`../Data/training/evaluate_beats/results/beat-model-framework-cpu-2026-10-16T212414Z/`.
`acceptance-summary.json` indexes the final outcome; `commands.json` and logs
record executed diagnostics, `pytest-cpu.log` records the full suite,
`curated-dataset/manifest.json` records accepted/skipped sources and splits,
`curated-smoke/report.json` records no-update/serialization checks, and
`curated-evaluation/report.json` records stage and composed diagnostics.
`verify_commands.py` and `guarded_cli.py` preserve the executable checks. An
initial standalone harness import-path error was corrected before Keras checks;
its failed-attempt log is retained separately. Source hashes before and after
match for all **52 files** in the seven packages. A start-of-task tracked-file
hash comparison also confirms that pre-existing runtime changes were preserved.

No new model was trained and no optimizer step occurred. Actual CPU/GPU
training, native Windows execution, mapping quality, and full map generation
remain unverified. The existing pretrained generation pipeline remains separate;
this milestone ends at intermediate predictions.

## Near-time source synchronization: CPU acceptance (2026-10-17)

The new framework now reuses `config.min_time_diff` (0.02 seconds) to synchronize
nearby source events silently before per-hand first-cut reduction. Each group
uses its earliest timestamp and includes notes up to that timestamp plus the
configured interval, matching the existing helper's inclusive comparison.
Grouping is anchored rather than chained through the last merged note.
A group produces one timing entry with at most one colored note per hand.
Original numeric/JSON records and exact timestamps remain unchanged, and the
new `original_event_indices` array maps all source notes to synchronized events
for the future multiplier. Intensity is counted at each synchronized event's
anchor, including when the source notes straddle an intensity-bin boundary.

Target version is now **2**; schema and audio-feature versions remain 1. The
representation records the synchronization interval. Older exact-time datasets
and untrained checkpoints must be regenerated. See [the current training
guide](beat-model-training.md) for fresh versioned output directories.

CPU verification: **215 tests passed**, including near-time merging, inclusive
boundaries, first-onset anchoring, configurable/disabled synchronization,
source-order fallbacks, preserved source records, mapping validation, and
intensity-bin consistency. All seven Standard/ExpertPlus curated packages now
prepare, validate and complete bounded dummy/Keras smoke checks, with **zero
skips**. This supersedes the previous Better When You're Gone compatibility
skip; the map is accepted without changing its source files.

| Song affected | Original distinct onsets | Synchronized onsets | Original colored notes | Retained colored notes |
| --- | ---: | ---: | ---: | ---: |
| Better When You're Gone | 359 | 357 | 483 | 483 |
| Sweet Nothing | 1022 | 992 | 1163 | 1126 |

Other five songs retain their previous onset and retained-note counts. The
configured interval intentionally includes all nearby cuts, rather than only
microsecond numerical differences. Seven-song outputs are evaluation-only, with
synthetic-training normalization used solely for execution diagnostics. Seven
whole-song intensity examples, 14 first/last timing chunks, and 56 reference
note events passed finite loss/gradient checks with exact save/reload parity and
unchanged weights. No model training or optimizer update occurred.

Evidence: `../Data/training/evaluate_beats/results/beat-model-sync-cpu-2026-10-17-73e270/`.
`acceptance-summary.json`, `commands.json`, and `pytest-cpu.log` record acceptance;
`curated-v2/manifest.json` records grouping/provenance and all seven source maps;
`keras-smoke/report.json` records bounded CPU checks. Before/after hashes match
for all 52 input-package files. The existing setting, neural model definitions,
legacy generator and alignment files were left unchanged. GPU execution and
trained-model quality were not evaluated.

## Import filename compatibility and native Vorbis logging (2026-10-17)

The new raw-package reader now accepts the old cleanup's known Standard filename
pair in either direction: `<difficulty>.dat` and `<difficulty>Standard.dat`.
Exact Info references take precedence; unique case-only matches are also
accepted. Arbitrary replacements, ambiguous case matches, external references,
and alias files explicitly claimed by another beatmap remain rejected. Declared
and resolved names are recorded in source provenance and preparation reports.
Original packages are read without renaming maps or rewriting Info files.
Malformed sibling references are reported individually and do not invalidate a
valid fallback. The legacy cleanup itself was left unchanged.

Only the complete native FFmpeg stderr line
`[vorbis @ 0x...] Could not update timestamps for discarded samples.` is filtered
while aubio constructs, reads and closes the audio source. Other bytes and
warnings/errors are forwarded unchanged, including other codecs, different
Vorbis messages, and incomplete lines; decoder exceptions propagate. A scoped
fd2 pipe filter is used because native writes bypass Python stderr redirection.
Decode scopes are serialized; stderr is restored on exceptions, and failed
output sinks cannot deadlock decoding. Descriptor redirection applies within the
process during that decode scope. Sample extraction and normalization are
unchanged. Optional BPM-change support and further import follow-ups are tracked
in [TODO.md](../TODO.md).

CPU acceptance: **242 tests passed** (27 new logging/import regressions), with the
same upstream deprecation and legacy-save warnings. The real package
`162e4 (Up & Down - cat_using_a_toaster)` now fully prepares its Standard/ExpertPlus
map through `ExpertPlusStandard.dat` → `ExpertPlus.dat`: 1,121 original colored
notes, 1,036 retained notes and 742 synchronized onsets. Its 2,643,687 decoded
samples (165.2304375 seconds) are bit-identical with and without the filter; the
matching native warning falls from one occurrence to zero. All files in that
source package retain their hashes.

A read-only audit of the existing full-dataset preparation report found **111**
missing filename references, all `ExpertPlusStandard.dat`. All 111 now resolve;
89 pass the note reader and 22 remain unsupported for BPM changes. This audit
checks file resolution and note parsing; full decoding/target preparation was
verified for the real sample above. Full dataset preparation must be rerun into
a fresh output directory to include recovered maps. The existing full dataset,
checkpoints and training runs were not modified. No model training or optimizer
step was executed; new native Windows/GPU execution was not exercised.

Evidence: `../Data/training/beat_models_v2/import-compat-cpu-2026-10-17/` contains
`acceptance-summary.json`, `filename-audit.json`, `real-package-check.json`,
`pytest-cpu.log`, native raw/filtered stderr logs and reproducible decode/import
probes. See [the framework guide](beat-model-training.md) for current policies.

## Intensity epoch diagnostics (2026-10-17)

Intensity training now reports KL divergence, duration-aware uniform-note-rate
reference loss, and percentage reduction in KL relative to that reference, for
both training and validation. Reference entropy/loss are computed from nonempty
targets in each respective split, averaging songs equally; no new model passes
are required. A zero-reference-KL percentage is omitted. The metrics are added
before Keras History/progress callbacks, so console output and `report.json`
history contain the same values. Baselines and definitions are recorded in the
run configuration, and dry runs report preview-batch diagnostics. See the
[training guide](beat-model-training.md#intensity-training-display).

CPU acceptance: **246 tests passed** in TensorFlow 2.15.1; **4 targeted metric
checks also passed** on CPU using TensorFlow/tf-keras 2.21. The tests simulate
callback events without `fit` or optimizer construction and verify console
output, history, partial-bin weighting, empty-target exclusion, negative gains,
undefined percentages, NaN preservation, and unchanged model weights. The
existing completed intensity checkpoint still matches its saved manifest hash.
No training, optimizer update, dataset/preprocessing change, or model-architecture
change was performed. GPU execution of the new display was not exercised.

## Centralized new-model training configuration: CPU acceptance (2026-10-17)

The existing DNN section in `tools/config/config.py` now holds separate
`intensity_*`, `timing_*`, and `notes_*` blocks. They configure optimizer name,
learning rate, epoch and batch limits, clipping, seeds, shuffling, verbosity,
monitor/direction, early stopping, network widths/kernels/dropout/activation,
context lengths, conditioning noise, and loss weights. Shared new-model audio
and recording split fractions use `beat_models_*`, separate from legacy audio
settings. Existing configuration entries and CRLF line endings were preserved
byte-for-byte; the legacy import/format handling was not rewritten.

Builders and training/preview/evaluation paths use the configured stage values.
CLI epochs, batch size and conditioning override config only when explicitly
provided. Reports/manifests retain effective training and architecture settings.
The configured epoch count replaces the old hardcoded 100-epoch ceiling. Timing
context margins derive from the receptive field; incompatible context changes
require restarting the process and preparing compatible artifacts.

CPU verification: **271 tests passed**. New tests cover model-specific settings,
CLI priority, seeds/noise, non-default architectures and losses, grouped split
fractions, and fresh-process audio/context dimension consistency. All three
CLI training dry runs completed with optimizer constructors and `fit` forbidden.
The default representation is exactly unchanged, and seven existing target-v2
curated songs plus their previous untrained checkpoints still load. Bounded
forward/loss checks kept weights unchanged: seven intensity examples, 14 timing
windows and seven reference note events. Default parameter counts remain
60,481 / 180,483 / 173,450. No training, optimizer updates, or GPU execution ran.

Evidence is stored outside the checkout under
`../Data/training/evaluate_beats/results/beat-model-config-cpu-2026-10-17-3s3neh2s/`:
`acceptance-summary.json`, `pytest-cpu.log`, `no-training-check.json`, and the three
`dry-*/report.json` files. [The training guide](beat-model-training.md) explains
parameter locations, CLI overrides and artifact compatibility.

## Trained intensity/timing versus legacy beats: CPU comparison (2026-10-17)

The curated `evaluate_beats` benchmark now supports `--backend compare` and
`--backend intensity-timing`, with explicit `--trained-run` or separate stage
artifacts. Run `20261017-151437` supplies only its trained intensity and timing
checkpoints. The new adapter reuses the shared decoder/features and saved
training normalization, predicts whole-song intensity, supplies Info BPM
separately from requested colored NPS, and emits raw 100 Hz count argmax.
It does not load the trained notes checkpoint or call the later pipeline.
No threshold, spacing filter, rematching, snapping or forced count was added.

For the old model, an evaluation-only observer captures thresholded neural
outputs before existing spacing/filling/alignment and also retains its unchanged
processed debug result. The wrapper is restored after each call, including on
failure. The source generator, alignment, legacy preprocessing, training code,
model definitions/settings, and checkpoint files were not changed.

All seven Standard/ExpertPlus packages completed, with zero preprocessing skips
or failed inference cases. Sources are the same seven packages as the corrected
BPM baseline; no favorites are included. Primary scoring uses identical 20 ms
synchronized human references for every stage: **4,709 onsets**. Exact-reference
scores against **4,741 onsets** are retained for historical comparison. Models
are evaluated with the configured decoder, without benchmark threshold tuning.

Pooled onset F1 at an inclusive 20 ms tolerance:

| Numeric setting | Old raw thresholded | Old processed beat path | New intensity + timing |
| ---: | ---: | ---: | ---: |
| 3 | 21.88% | 56.90% | 40.30% |
| 5 | 21.87% | 64.06% | 51.41% |
| 7 | 22.03% | 61.59% | 55.93% |

The new pair beats the raw legacy output on all **21/21 song/setting cases**.
Against the processed legacy path it wins 1/7 songs at settings 3 and 5, and 3/7
at setting 7. At setting 5, Shut Up and Dance improves from 67.22% to 70.52%;
the other six songs remain below the processed baseline. This supports improved
raw proposals under each stage's existing decoding/time conventions, not an
improved replacement for the complete current beat path.

At setting 5, new precision/recall is **79.77% / 37.93%**, versus processed legacy
**59.18% / 69.82%**. The new output has 2,239 onsets (1.821/second), versus 5,556
processed old onsets (4.518/second) and 4,709 reference onsets (3.829/second).
Including predicted doubles, the new output contains 2,649 retained colored
notes, or 2.154 NPS. Its matched timing error averages 3.69 ms; old processed
matches average 2.53 ms. These means use different matched populations.

Equal numeric controls are not density-equivalent: legacy BPS is an approximate
application control, while new NPS counts colored notes and counts doubles twice.
The additional new run at each map's actual retained NPS still produces pooled
**50.18% F1**, precision 81.26%, recall 36.29%. It emits **2,376 colored notes**
against 5,773 retained reference notes. Requested density remains conditioning,
not a forced budget. The dominant observed weakness is missing events/low output
density, rather than poor placement of the emitted matches. This comparison does
not isolate whether predicted intensity, conditioning, or timing decisions cause
the omissions; a reference-intensity ablation on validation data remains a
separate diagnostic. Notes, alignment and training were left untouched.

Under the previous exact-reference convention, old processed pooled F1 remains
**56.72% / 63.86% / 61.43%**, reproducing the corrected-BPM baseline. New exact
F1 is **40.10% / 51.17% / 55.69%**. The small shift in the primary old numbers
therefore comes from synchronized references, not a legacy behavior change.

Overlap audit against the actual training dataset manifest found no matches for
any curated song's audio bytes or mono-16k decoded PCM across train, validation
or test, nor in either checkpoint's source list. Dataset preparation reserved
22 matching difficulty variants. This supports identifiable-recording exclusion
for the new run; arbitrary re-encodes without aliases and old-model training
overlap remain limitations. The seven-map result is not a gameplay-quality or
broad generalization claim.

The trained tf-keras 2.21 archives cannot deserialize directly into the retained
CPU Keras 2.15 package namespace. The adapter checks each manifest, architecture,
normalization and checksum, compares the full serialized execution graph to the
current model, then strictly restores the unchanged weights on CPU. Both trained
models loaded and produced finite probabilities through every valid tail frame.
No packages were installed or checkpoints converted.

Validation used Python 3.10.19, TensorFlow 2.15.1/Keras 2.15.0, NumPy 1.26.4,
and disabled GPU visibility. Full CPU suite: **324 passed**. There were **70**
successful stage cases: 21 old raw, 21 old processed and 28 new runs, including
seven reference-density runs. Guards rejected training/optimizer updates and
non-beat model loading/construction during the benchmark. All 52 input files
and nine checkpoint weight/metadata files, including the unused notes stage,
retain their original hashes. A separate real pair-only CLI smoke confirms no
legacy generator or new generation runner import. GPU evaluation and note
inference were not performed.

Evidence directory:
`../Data/training/evaluate_beats/results/beat-pair-comparison-cpu-2026-10-17-91fa7c/`.
`benchmark.json` contains the full comparison and adjacent `benchmark-arrays/`
contains probabilities/intensity/counts. `comparison-summary.json` and
`per-song-setting-5.csv` collect conclusions; `overlap-audit.py/.json` reproduce
the source/split audit. `guarded_benchmark.py`, `benchmark.log`,
`guarded_pair_only.py`, `pair-only-smoke.json`, and `pytest-cpu.log` retain the
execution checks. Post-inference reporting fixes for failed-run totals and
source-hash coverage passed focused tests; all measured inference cases had
succeeded, so those fixes do not change their predictions or scores.


## V2 concept framework: CPU acceptance without training (2026-10-17)

Implemented `training.pipeline_v2` following the agreed
[architecture](model-architecture.md). The connected concept uses the existing
intensity/timing pair and retained audio encoder, followed by separate positions,
arrows, multiplier, hazards and arcs models; lighting uses its own candidate
timeline. New model and preparation parameters live in `tools/config/config.py`.
Existing intensity/timing targets and checkpoints, the former joint-notes model,
legacy generation and source preprocessing remain unchanged.

The approved decisions are implemented: synchronized copies and explicit chains
for the multiplier, fixed per-song encoder normalization, simultaneous multi-label
lighting, and native human hazard positives in addition to scheduler candidates.
Hazard query provenance and scheduler coverage remain separate. Training-only
vocabularies and normalization are frozen for later curated comparisons.
Unsupported objects are preserved with masked targets and diagnostics; base-reader,
reservation and downstream preparation skips all reach the comparison report.

The framework provides immutable JSON/NPZ datasets, streamed stage batches,
explicit checkpoint compatibility, future training commands and guarded concept
composition. Independent encoder and six downstream comparisons are prepared,
require explicit execution, and were **not run**. No real-song accuracy result
is claimed. No full corpus preparation was run for these new stages.

Synthetic CLI acceptance completed under guards that reject `fit`, optimizer
construction and optimizer steps. It exercised four prepared dummy songs,
dataset validation, the complete dummy composition, all six untrained neural
models and the default named review stop. Every new network produced finite
outputs, losses and gradients; model weights remained unchanged. All six strict
`.keras` reloads reproduced predictions exactly (maximum difference **0.0**).
Additional tests exercise active audio/history/output gradient branches and
rejection of structural/synthetic fixtures by actual training entry points.

Synthetic-vocabulary parameter counts are positions 40,970; arrows 53,362;
multiplier 64,054; hazards 50,062; arcs 51,559; lighting 6,584,928. Lighting retains
the agreed legacy network topology; its multi-label class count, and template
heads in other stages, depend on the frozen real training vocabulary.

A separate generated 3.25-second waveform passed the actual retained encoder on
CPU with unchanged checkpoint/model weights. It exposed a 16-sample shortfall in
the native 14,800 Hz resampled tail. Encoder representation v2 now validates query
times against the beat framework's canonical duration and zero-pads unavailable
samples within the centered patch. Native samples, source hashes and event times
remain unchanged; both durations and the tail difference are recorded. A query
at 3.249 seconds succeeds, while the exact 3.25-second end remains excluded.

Final CPU suite: **405 passed**, with **10 opt-in comparison tests excluded**.
All 52 curated input files and nine files in trained run `20261017-151437` retain
their original hashes. Pre-existing working-tree edits and configuration values
were preserved; only a new v2 config section was inserted.

Runtime: Python 3.10.19, TensorFlow 2.15.1/Keras 2.15.0, NumPy 1.26.4, GPU
visibility disabled. Training, optimizer updates, GPU execution, independent
model comparisons and gameplay quality remain unverified. The default concept
stops at `bpm_alignment`; movement, swing, hazard/arc clearance and export also
have explicit review stops. Diagnostic traversal records bypasses and never
marks the result playable or export-ready.

Evidence is outside the checkout in
`../Data/training/pipeline_v2/runs/framework-cpu-2026-10-17-ed24f6/`.
`final/acceptance-status.json`, `final/keras-smoke/report.json`,
`final/review-stop/concept.json`, and `retained-encoder-synthetic.json` contain the
final synthetic checks. `final/pytest-cpu.log` and `final/pytest-cpu.xml` contain
the CPU suite; `acceptance-summary.json` and `files-before.json`/`files-after.json`
record the final result and source preservation. Exact preparation, stage-training
and later comparison commands are in [the v2 handoff](pipeline-v2.md).


## V2 training throughput and development launcher (2026-10-17)

The first user-started positions run exposed two training bottlenecks. A batch
needed 903,408 bytes of positions arrays but the full-song loader also decoded
104,104,462 unrelated bytes, including lighting. The process repeatedly waited
on `/mnt/c` filesystem access. The eager batch loop additionally dispatched
model/loss/gradient operations and copied metrics to Python for every batch.

The new training reader selects only the active stage, performs one combined
integrity/provenance/validation/count scan, and uses a configurable 1,024 MiB
RAM budget. Larger stages stream; a single producer prefetches two batches.
Startup reports checked songs and cache usage. Reusable TensorFlow functions
execute training and validation, accumulate per-head float64 sums/counts on the
model's device, and synchronize at progress/epoch boundaries. The existing
architecture, masks, shuffle, partial batches, objective, Adam/clipnorm settings,
early stopping and best-checkpoint behavior are preserved. Existing datasets
remain compatible and need no repeated preparation.

The obsolete `main_training.py` now presents a small selection menu for the six
new downstream stages and runs selected stages sequentially in separate child
processes. It uses the activated Python and a fresh timestamped output root.
`--models` skips the menu; `--dry-run` forwards validation-only requests.
Import/help are inert, failure stops the queue and Ctrl+C returns 130. The old
five-letter legacy selection has been retired. See [the launcher and performance
settings](pipeline-v2.md#small-development-launcher) for exact commands.

Read-only CPU measurements on the existing 875-map dataset:

| Check | Measured result |
| --- | --- |
| Unrelated decoded arrays per positions batch | 104,104,462 bytes before; **0** after |
| First selected batch, including source checks/metadata | median **0.304 s → 0.123 s** (2.46×) |
| One-time complete positions input scan | **126.54 s**; **325,616,016 bytes** cached (310.53 MiB) |
| Warm train + validation input passes | **555,127 examples / 4,338 batches** in **0.656 s** and **0.550 s** |
| Archive/JSON opens during those warm passes | **0**, guarded against accidental access |
| CPU forward + gradients, batch 128 | median **81.95 ms → 9.65 ms** (8.49×) |
| Eager/compiled numeric comparison | identical loss; maximum gradient difference **1.49e-8**; unchanged weights |

These are data-input and inference/differentiation measurements, not an
end-to-end GPU training speedup. Model calls in the gradient timing used
`training=False`; no optimizer updates ran. The real corpus input test performed
no model inference or accuracy comparison. The source dataset manifest and all
prepared artifact bytes were left unchanged.

Final retained CPU suite: **494 passed**, **10 opt-in comparisons excluded**.
All six models have eager/compiled output/loss/gradient and masked-target parity,
dynamic final-batch graph reuse, weighted metric/precision and unchanged-weight
checks. One real Adam graph was traced without execution: optimizer iterations
remained **0**, weights were unchanged, and finite checks precede weight updates.
The same 20 execution tests also passed using the TensorFlow **2.21.0** / legacy
Keras training environment with `CUDA_VISIBLE_DEVICES=-1`; no GPU computation
ran. Primary CPU checks used Python 3.10.19, TensorFlow 2.15.1 and NumPy 1.26.4.
All 52 curated input files and nine files in trained run `20261017-151437` retained
their hashes. The ongoing user-owned positions process was neither stopped nor
restarted. Actual optimizer execution and GPU throughput of the optimized runner
remain for the user's next explicitly started run.

Evidence:
`/home/frede/.local/share/infernosaber-baseline/diagnostics/v2-training-speed-20261017-221651/`.
`reader-benchmark.json` and `execution-benchmark.json` contain individual timings;
`benchmark_reader.py` and `benchmark_execution.py` reproduce them without training.
`pytest-cpu.log`/`.xml` and `pytest-training-env-cpu.log` retain test results;
`acceptance-summary.json` and `files-before.json`/`files-after.json` record the
scope and source preservation. The user elected to start fresh, so the launcher
creates a new run rather than restoring the previous positions weights.

## Intensity/timing training input and dispatch (2026-10-17)

Intensity/timing already used Keras-compiled training/validation steps and held
prepared arrays in RAM. They did not have the six downstream models' eager-step
or repeated-archive-loading bottleneck. Their remaining overhead is now reduced
with stage-specific array loading, explicit two-batch prefetch and 16 sequential
batch updates per graph call. The grouping preserves individual optimizer
updates and batch sizes; it does not accumulate gradients. The launcher now
selects all eight v2 stages and routes the beat pair to this trainer.

Intensity retains only coarse audio, bin durations and normalized target shares,
and no longer builds unused frame-level timing conditions. Timing retains its
needed fine/coarse audio and count/event arrays, excluding original-note
provenance arrays. Fixed reference/predicted conditions are cached; noisy
reference conditions are regenerated once per epoch, preserving shuffle/noise
RNG order. Checksums, selected target validation and split/normalization
provenance are checked once. The full dataset reader and former joint notes
trainer retain their existing behavior. Existing datasets remain compatible.

Unlike the six downstream stages, the beat pair retains its existing complete
RAM input cache: timing globally shuffles chunk references, so a small song cache
would repeatedly reread archives. Only batch lookahead is capped at two here.
Config uses `beat_models_training_` settings, separate from the downstream
`pipeline_v2_training_` settings. Keras loss aggregation, masks, intensity
diagnostics, optimizer settings, early stopping and best-checkpoint selection
are unchanged. Batch progress rounds to graph-call boundaries; reports include
effective execution settings, retained bytes and epoch throughput.

Read-only CPU input checks on the existing 875-map beat dataset:

| Check | Measured result |
| --- | --- |
| Intensity selected arrays, all 875 maps | **58,910,208 bytes (56.2 MiB)**; one-time checked load **58.52 s** |
| Timing selected arrays, all 875 maps | **6,020,085,856 bytes (5,741.2 MiB)**; one-time checked load **93.38 s** |
| Train + validation intensity input pass | **783 songs / 783 batches**, **0.027 s** then **0.011 s** |
| Train + validation timing input pass | **30,869 chunks / 3,859 batches**, **2.593 s** then **1.617 s** |
| File opens in either warm input pass | **0**, guarded against accidental archive/JSON access |
| Previously unused intensity frame conditions, all maps | **279,829,408 bytes**, **0.297 s** to construct; now omitted |
| Twelve-map sample retained arrays | full reader **106,799,052 bytes**; intensity **1,030,512 bytes**; timing **105,436,900 bytes** |

These are input-only measurements, without model inference, optimizer updates
or accuracy comparisons. The retained-byte figures exclude Python manifest
objects and TensorFlow memory. The evidence also records sample array-loading
times; the full-reader sample includes full provenance validation while selected
sample timings cover decompression only, so they are not an end-to-end speedup
comparison. All 875 prepared NPZ checksums were verified again after the checks.

Retained CPU suite: **612 passed**, **10 comparisons excluded**. Seven additional
execution-setting validation cases passed separately after that suite had
already collected its tests. The 37 focused input, execution and configuration
checks also passed using TensorFlow **2.21.0** / legacy Keras with
`CUDA_VISIBLE_DEVICES=-1`. Primary CPU runtime was Python **3.10.19**, TensorFlow
**2.15.1**, NumPy **1.26.4**. New checks cover eager/compiled predictions, losses,
masked gradients, variable song lengths/final batches, profile caching, epoch
noise, callback ordering, mocked training integration and serialization.
Grouped optimizer graphs were traced without execution: iterations and train
counters remained zero and weights stayed unchanged. No training was started;
actual optimizer execution and GPU throughput remain unverified. The existing
user-owned positions process was left running.

Evidence:
`/home/frede/.local/share/infernosaber-baseline/diagnostics/beat-pair-training-speed-20261017-223230/`.
`benchmark_reader.py`, `reader-benchmark.json` and its log retain the reproducible
input measurements; `pytest-cpu`, `pytest-settings` and
`pytest-training-env-cpu` logs/XML retain the checks. Source snapshots and the
acceptance summary record preservation of prior working-tree changes, curated
inputs and trained checkpoints. Training and comparisons were not run.

## V2 completed runs and inference bundle (2026-10-18)

All eight selected user-run trainings completed with finite histories, matching
checkpoint hashes and report/manifest consistency. Each stopped after ten
epochs without validation improvement. Official artifact loaders verify their
current architecture, encoder, normalization and frozen-vocabulary identities.
The outdated joint `notes` model is excluded throughout this evaluation and
from the copied inference bundle.

| Stage | Best epoch / completed epochs | Best validation loss | Selected run |
| --- | --- | --- | --- |
| Intensity | 3 / 13 | 5.194017 | beat `20261017-151437` |
| Timing | 2 / 12 | 0.109131 | beat `20261017-151437` |
| Positions | 23 / 33 | 1.079350 | downstream `20261018-114213-618262` |
| Arrows | 15 / 25 | 0.509317 | downstream `20261017-225050-484720` |
| Multiplier | 6 / 16 | 0.059555 | downstream `20261017-225050-484720` |
| Hazards | 10 / 20 | 0.452233 | downstream `20261018-114213-618262` |
| Lighting | 2 / 12 | 0.002638 | downstream `20261018-112404-720174` |
| Arcs | 13 / 23 | 2.13e-8 | downstream `20261018-112404-720174` |

Independent CPU comparisons used all seven curated `bs_map_input` packages,
with no skips or exact source/decoded-hash overlap with learning groups. Frozen
normalization, the retained encoder and vocabularies were reused. Frequency
baselines use only the 695 training-map records. Arbitrary re-encoded recording
overlap remains unknown. All downstream comparisons retain human upstream
objects and preceding human history, except the explicitly isolated Positions
own-history rollout.

| Stage | Curated result | Interpretation |
| --- | --- | --- |
| Intensity | Mean KL 0.06423 vs uniform-rate 0.11091: **42.08% improvement** | Useful intensity distribution learning; CE 5.10093 vs 5.14760. |
| Timing | Composed onset F1 **50.18%** at 20 ms; **2,376 / 5,773** retained colored notes | Density is **58.84% below** the supplied reference request. Reference intensity still produces only 2,468 notes. |
| Positions | Occupied-cell agreement **37.66%** with human history, **16.04%** with own history; frequency **12.82%** | Substantial sensitivity to preceding prediction errors. Entire-pair own-history agreement is 10.72%. |
| Arrows | Occupied-hand accuracy **78.66%**, frequency **24.32%** | Useful conditional direction learning; generated positions/directions remain separate checks. |
| Multiplier | **22 TP / 10 FP / 24 FN**, positive recall **47.83%**, F1 **56.41%** | Only 46 supported positive expansions; NONE dominates headline accuracy. |
| Hazards | Bomb precision **95.45%**, recall **52.50%**, F1 **67.74%**; positive wall exact geometry **48/97** | Conditional on scheduler/native-positive queries. The scheduler matches 0/156 source walls and 20/80 bombs; 59 walls are outside supported templates. |
| Lighting | **72 TP / 71 FP / 10,583 FN**; represented-label recall **0.676%**, F1 **1.334%** at threshold 0.5 | Very weak positive recovery despite low BCE. Source coverage is 56.87%; labels can coalesce source commands. |
| Arcs | **0/66** positive attachments recovered; shape MAE **0.4862** | All 66 positives are rejected. Validation has zero positive arcs, so its near-zero loss is misleading for positive quality. |

The complete arc preparation audit found 1,318 positive attachments across 31
training maps, zero validation positives, and 18 positives in one non-curated
test map. No non-curated model comparison was run. Anchor labels are zero in
the audited supervision. Multiplier validation is 96.81% NONE. Lighting has
2,048 frozen classes and 40,663,104 parameters; only 0.056% of supervised
training binary labels are positive. These findings describe data/selection
and positive-output limitations, not corrupt checkpoints. No thresholds,
architectures, weights, alignment or generation semantics were changed.

The requested inference copy is `../Data/model/v2_expert/`. It contains one
directory per stage with the original `best.keras`, `manifest.json` and
`report.json`, plus `encoder/encoder.h5`, its identity, normalization statistics,
vocabularies, `evaluation.json`, `bundle.json` and a usage note. All eight models
and the unchanged retained encoder load from the copied locations and pass
finite CPU forward checks. Checkpoints are byte-for-byte copies; normalization
and encoder identities match. The bundle was verified in a sibling staging
directory before publication into the originally empty destination. No source
checkpoint or training dataset was changed.

Runtime: Python **3.10.19**, TensorFlow **2.15.1**, NumPy **1.26.4**, CPU only.
The ten opt-in comparison contract tests passed with
`INFERNOSABER_RUN_V2_COMPARISONS=1 python -m pytest -q tests/test_pipeline_v2_evaluation.py`.
There were no training or optimizer updates. GPU inference, full composition,
collision clearance, final alignment/export and in-game quality were not tested.

Evidence:
`../Data/training/evaluate_beats/results/v2-completed-runs-20261018-140958/`.
`evaluation-summary.json` combines the audit and model quality findings;
`run-audit.json`, `beat-summary.json`, `downstream-summary.json` and their
per-song reports preserve the metrics and supervision counts. The beat outputs
are bit-identical to the earlier comparison of this same pair.
`copied-inference-bundle.json`, `package.log` and file snapshots record the
verified inference copy and source preservation.


## V2 production generator acceptance — 2026-10-18

The application now uses the local evaluated `v2_expert` bundle for all generation.
`main.py`, `main_multi.py`, `main_app.py`, their external arguments and environment
variables remain available. Legacy model names select v2; there is no downloader
or active v1 generation fallback. The historical runner is isolated in
`evaluation/legacy_generator.py` for explicitly requested comparisons. Training
entry points remain unchanged. See [generation commands and lifecycle](generation-v2.md).

Production composition applies retained timing cleanup before position/arrow
inference, and legacy note movement/flow before multiplier, hazards and arcs.
Heuristic extra notes remain separate from retained anchors. V2 owns hazards,
arcs, chains and independent lighting; no procedural fallback fills absent
predictions. Structured export writes v3 3.2.0 or legacy v2 2.0.0. Automatic Expert
uses a separate reduced-density model pass and preserves its legacy jump settings.

Validation used the recorded WSL CPU environment (Python 3.10, TensorFlow/Keras
2.15). The full `python -m pytest -q -m 'not comparison'` suite passed **751 tests**,
with **10 opt-in comparisons deselected**, in **121.41 seconds**. After the final
automatic-Expert metadata correction, **70 focused entry/export/metadata tests**
also passed. Existing dependency deprecation/legacy-format warnings remain. Checks cover dummy composition with all
object families, both serializers, audio-only inference, masks/tails, propagation
of counts and timestamps, zero/short maps, collision rejection, independent
lighting, checkpoint compatibility, resident caches, spawn configuration,
failure reporting, metadata assembly and retained training-launcher behavior.
The app built its 115 Gradio components without an update check; importing the
main scripts built no UI, loaded no TensorFlow, and made no update request.

The final full-song acceptance used **two CPU workers**, disposable copies of
**Bad Hatter** and **Shut Up and Dance**, and requested retained NPS **3 and 5**.
Library export was disabled. Both complete combined ZIPs were published with
**zero failures or format omissions**. Ascending requested difficulties retain
the existing **Easy** and **Normal** labels in the combined metadata.

Final run elapsed: **37.26 seconds** including worker loading and packaging,
after input preparation. Each worker loaded the bundle once, prepared its recording
once, and reused audio/BPM/intensity/encoder state for the second difficulty.

| Song | Requested NPS | Raw timing events | Cleaned timing events | Final colored notes | Unique onsets | Variant seconds |
|---|---:|---:|---:|---:|---:|---:|
| Bad Hatter | 3 | 197 | 475 | 326 | 273 | 25.93 |
| Bad Hatter | 5 | 346 | 803 | 637 | 527 | 9.71 |
| Shut Up and Dance | 3 | 335 | 403 | 340 | 249 | 25.74 |
| Shut Up and Dance | 5 | 471 | 805 | 683 | 537 | 10.10 |

Per-stage seconds in the same run (timing/arrow stages include their associated
cleanup; first variants include graph warm-up):

| Stage | Bad Hatter 3 | Bad Hatter 5 | Shut Up and Dance 3 | Shut Up and Dance 5 |
|---|---:|---:|---:|---:|
| intensity | 0.241 | 0.000 | 0.244 | 0.000 |
| timing | 2.272 | 1.845 | 1.643 | 1.554 |
| positions | 1.660 | 1.582 | 1.322 | 1.660 |
| arrows | 1.378 | 1.786 | 1.223 | 1.716 |
| multiplier | 0.928 | 1.009 | 0.943 | 1.056 |
| hazards | 2.296 | 0.634 | 3.094 | 0.966 |
| arcs | 0.704 | 1.020 | 0.599 | 1.034 |
| lighting | 3.517 | 1.675 | 3.907 | 1.972 |

Both workers reported one bundle load (~10.4–10.5 s), one audio preparation
(~2.0–2.2 s), and a cache hit for the second difficulty. Predicted intensity reuse
was explicit. The requested NPS is conditioning, not an exact final-count promise;
retained legacy cleanup still changes the final density substantially.

The final Bad Hatter variants contain 20 heuristic extra notes each, no accepted
learned copies, and one lighting command each. Shut Up and Dance contains 29/44
heuristic notes, 0/2 learned copies, and no lighting commands. All four predictions
contain no bombs, walls, arcs or chains. Raw hazard and arc decisions were already
NONE; those absences were not introduced by the clearance filters. Non-NONE
multiplier choices and rejected additions are recorded separately. Sparse lighting
and absent objects remain model limitations; no accuracy improvement is claimed.

Inspection parsed every Info/beatmap JSON, checked version/difficulty metadata,
audio/cover references, finite numbers, coordinates, durations, timing bounds,
chronological notes and ZIP contents against the published folders. Synthetic
checks additionally exercise chain/arc endpoints and legacy omissions. Companion
NPZ files were reopened with `allow_pickle=False`, validating normalized intensity
and timing probabilities, pre-cleanup notes and final note counts. SHA-256 hashes
of all **83 bundle and curated source files** match the pre-run snapshot. No
training, optimizer update, checkpoint change, library export, or package change
was performed on those source assets.

Artifacts (outside source control):

- [Bad Hatter — finished ZIP](../../Data/prediction/v2_acceptance/20261018-170043/new_map/12345_Bad%20Hatter.zip)
- [Shut Up and Dance — finished ZIP](../../Data/prediction/v2_acceptance/20261018-170043/new_map/12345_Shut%20Up%20and%20Dance.zip)
- [Complete generation report](../../Data/prediction/v2_acceptance/20261018-170043/acceptance.json)
- [Package inspection](../../Data/prediction/v2_acceptance/20261018-170043/package-inspection.json)

CPU logs and before/after asset evidence: `/home/frede/.local/share/infernosaber-baseline/diagnostics/v2-generation-20261018-164614`.

Gameplay and native Windows execution remain unverified. Arc clearance currently
samples the endpoint segment rather than reconstructing the native curved-handle
trajectory; reports explicitly distinguish production validation from gameplay
validation. Optional library export was tested with disposable targets, not the
user's installed game. Legacy v2 and all object families were exercised by dummy
integration; the two full-song packages use v3. Further reduction of legacy
postprocessing, curved-arc clearance review and model/preprocessing fusion remain
follow-up work in `TODO.md`.

## Sparse-stage repair: CPU acceptance (2026-10-18)

Hazards, lighting and arcs now have versioned repaired preparation/inference
contracts, stage-specific compatibility, positive-sensitive checkpoint metrics,
and an explicit validation-only calibration command. Hidden network widths,
learning rates, batch sizes and upstream models remain unchanged. Existing
datasets and `Data/model/v2_expert` retain their legacy policies and thresholds;
canonical arc NONE history is corrected on read without changing stored arrays.
Hazards retain the existing 17-category wall output and 19-row history embedding;
only lighting's class-dependent dimensions change. Repaired wall eligibility is
expressed through masks and clearance rather than vocabulary pruning.
See [contracts and later training commands](sparse-stage-repair.md).

Verified on the pinned WSL CPU environment (Python 3.10, TensorFlow/tf.keras 2.15):

- `python -m pytest -q -m 'not comparison'`: **940 passed, 10 deselected**
  in 154.28 seconds. Comparisons were not run.
- Synthetic production integration exercises notes, native chains, walls, bombs,
  arcs and independent simultaneous lighting through both v3 and legacy v2
  serializers. Chain occupancy correctly rejects conflicting attachments;
  legacy omissions remain explicit.
- Weighted/unweighted loss aggregation, finite eager/compiled gradients,
  bounded streaming PR-AUC parity, serialization and unchanged-weight checks
  pass. Metrics use histograms rather than allocating a threshold-by-example
  matrix. Stage-only caching and the training launcher remain covered.
- Calibration rejects disabled arc generation before loading a model and records
  its effective clearance controls. Sidecars bind checkpoints to exact learning
  split identities; generation still allows explicit user-option changes.
- SHA-256 verification of **1,510 source and bundle files** found no changes.
  No training, optimizer update, GPU execution, checkpoint promotion or library
  export was performed.

Full repaired preparation accepted **875/875 maps**, with no new downstream
skips. The **307 earlier base-import exclusions** remain listed individually.
The new output root is `Data/training/pipeline_v2/sparse-repair-20261018-r2`.

- Lighting selected the **1/16-beat** grid plus onsets/tail: **97.78%** of eligible
  TRAIN source commands are represented within 20 ms after collision handling.
  This is eligible-command coverage, not raw-source coverage. It yields **88
  effective classes** and **7,410,655 TRAIN queries**. Duplicate commands can
  share a target; TRAIN contains 2,919,544 positive class decisions.
- Effective wall sections: **100,594 TRAIN / 12,508 validation**; bomb cells:
  **21,070 TRAIN / 2,002 validation**. Across all splits, reference coalescing
  accepts **20,843 walls** and **24,984 bomb cells**. Source counts, partial wall
  coverage, exclusions and merged outputs are separate audit fields.
- Arc attachment positives: **960 across nine TRAIN recording groups**, **358
  across two validation groups**, and **18 in one TEST group**. The two moved
  groups retain their documented previous upstream exposure; global TEST and
  every other stage's assignments remain unchanged.
- Maximum wall endpoint displacement is **0.125 beat** (within floating-point
  tolerance). Unsupported custom geometry remains conservatively masked;
  missing normalized onsets affect wall supervision for 19 source maps. Raw
  records remain available rather than being guessed into supported geometry.
- Compressed arrays occupy **6.05 GB** (26.79 GB unpacked across all stages).
  Detailed evidence remains in the **613 MB** `preparation-audit.json`. Moving
  duplicated exclusions there reduced the training manifest from **1.09 GB to
  8.73 MB**; the manifest hashes the sidecar, which training does not parse.

The [full-data audit summary](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/acceptance-audit.json)
links these counts to the exact dataset. Detailed per-map exclusions, masks,
quantization and coverage remain in its dataset audit and song metadata.

All 875 finalized archives passed validation of their six downstream contracts.
`main_training.py --models hazards lighting arcs --dry-run` completed all three
stages with finite previews, unchanged weights and zero optimizer steps. Hazards
and lighting use bounded streaming; arcs fit within the configured RAM budget.
Three real-map hazard reconstructions exactly match the finalized targets,
histories, masks and diagnostics. Bounded real-data forward/gradient checks for
all three models passed, including `.keras` save/reload parity and unchanged
weights. The retained position, arrow and multiplier checkpoint manifests are
compatible with the repaired dataset. Reports are in this output root's
`dry-run/` and `real-smoke/` directories; these are untrained verification
artifacts, not replacement inference checkpoints.

A disposable full CPU package check with the unchanged bundle generated Bad
Hatter at requested 3/5 NPS. The maps contain 329/640 colored notes and 277/533
unique onsets. Both still contain one lighting command and no walls, bombs, arcs
or chains. This verifies legacy compatibility and package generation, not an
improvement in model quality. JSON, asset references, timing/geometry bounds
and ZIP contents passed inspection.

- [Finished regression ZIP](../../Data/prediction/v2_sparse_repair_acceptance/20261018-181007/new_map/12345_Bad%20Hatter.zip)
- [Package inspection](../../Data/prediction/v2_sparse_repair_acceptance/20261018-181007/package-inspection.json)

CPU logs, source hashes and review evidence are stored outside the repository at
`/home/frede/.local/share/infernosaber-baseline/diagnostics/sparse-repair-20261018-175250`.

Replacement training, validation calibration, reference-conditioned and
autoregressive model comparisons, and candidate-bundle playtests remain later
user-run work. Promotion requires positive-case improvement over empty/frequency
baselines and valid exported objects. There is no procedural fallback.


## Production lighting status (2026-10-19)

Production now uses seven v2 stages (intensity, timing, positions, arrows,
multiplier, hazards and arcs), the unchanged retained encoder and exclusively
the original v1 `fav_15` lighting model/event vocabulary. Independent v2 lighting
is **not yet implemented for production — optional/deferred**. Its experimental
training, repaired contracts, strict eight-stage tools and existing bundle assets
remain available; the dated evaluations and sparse-lighting results above record
the earlier production composition.

Application preflights select the seven-stage projection and require the
configured v1 lighting assets. Workers cache those assets and use cleaned
gameplay timings with the current `FixedEncoder` and legacy16 prefix pairing,
including `max(floor(N/16) - 1, 0)` complete-block calls. The normal training menu
and `--models all` select seven v2 stages, retaining arcs as menu item 8. Explicit
experimental lighting training uses `python -m training.pipeline_v2 train --stage lighting`.
See [generation details](generation-v2.md) and [training selection](pipeline-v2.md#small-development-launcher).

No training or corpus comparisons were run for this production-lighting change.
It does not establish improved map quality or in-game playability.

A full-song WSL CPU check generated Bad Hatter at requested 5 NPS with
`main(diff=20, export_results_to_bs=False, random_factor=0)` in 31.6 seconds.
The worker loaded exactly the seven production v2 predictors and the original
v1 lighting assets. Its 803 cleaned timing queries produced 49 complete blocks
and **784 lighting events**, matching the legacy16 contract. Final gameplay
contains **645 colored notes** (629 retained and 16 heuristic), with no learned
copies, chains, walls, bombs or arcs from the existing bundle/options. Source
assets were unchanged and Beat Saber library export was disabled.

The disposable package and ZIP are under
`/tmp/infernosaber-v1-lighting-sample-n69ph946/output/`;
`/tmp/infernosaber-v1-lighting-sample-n69ph946/acceptance.json` records package
inspection, active stage names, counts and SHA-256 identities for both v1 assets.
GPU inference, native Windows execution and in-game playability were not checked.

## Arc-only deployment and failed positive-case evaluation (2026-10-19)

The user requested evaluation, calibration and installation of the replacement
arc run in `Data/training/pipeline_v2/runs/sparse-repair-20261018/arcs`.
Only arcs existed in that run root. Training completed technically: **23 epochs**,
with **epoch 13** selected by validation attachment PR-AUC **0.1553**. This score
uses reference history; validation positive prevalence is **0.00554**. The selected
checkpoint's validation loss is **0.01758**; the lower loss recorded at epoch 2
does not identify the selected checkpoint. All positive TRAIN/validation anchor
labels are class 0, so reported anchor accuracy does not establish mode diversity.

Validation-only calibration ranked thresholds .01–.99 using the real decoder
and replayed the best three (.18, .11, .13) autoregressively. All three had zero
true positives. The prescribed tie break selected **0.18**. At that threshold:

| Evaluation context | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| Validation, reference arc history | 82 | 106 | 276 | 0.3004 |
| Validation, predicted arc history | 0 | 77 | 358 | 0 |
| Seven curated songs, reference arc history | 3 | 4 | 63 | 0.0822 |
| Seven curated songs, predicted arc history | 0 | 4 | 66 | 0 |

All seven curated packages prepared successfully; no favorites data was used.
Their 66 eligible source arcs all belong to Insane. The four autoregressive false
positives belong to Lost In The Echo. The replacement does **not** improve positive
F1 over empty/frequency baselines. TEST and curated examples were not used to tune
thresholds. Arc validation's two positive groups were previously exposed to
upstream models; TEST contains only one arc-positive recording group.

Reconstructed calibration inputs matched preparation bit-for-bit for all **4,891
queries** in six arc-positive validation maps, including history masks, elapsed
times and equal-time exclusion. Zeroing only history values reduced detections
on the 358 positive rows from **82 to 0** at threshold .18. All 82 detections need
preceding reference-positive history. The evidence supports a model that cannot
initiate useful arc sequences on its own, rather than a history assembly mismatch.

Despite the failed positive-case gate, the arc-only replacement was installed
at the user's explicit request. `Data/model/v2_expert` now contains checkpoint
SHA-256 `7d4e5a2b894d8e9bcda9531ddc0fa09afdfeefffb67215a6fb8ea12a99d113ea`,
its versioned arc contract and checkpoint-bound .18 calibration sidecar. Bundle
metadata explicitly records failed autoregressive quality. All other model,
encoder, normalization and vocabulary assets remain byte-identical. The complete
previous bundle is retained at `Data/model/v2_expert_before_arcs-20261019-191457`.
Training artifacts and curated source files remain unchanged.

CPU verification used the pinned Python 3.10 / TensorFlow/tf.keras 2.15 environment:

- **86 focused tests passed** for arc policy, bundle compatibility, calibration
  and sparse production integration. The full CPU suite was not rerun for this
  artifact review.
- A disposable full-generation check produced Insane at requested **3/5 NPS**,
  with **247/529 colored notes** and **272/528 lighting commands**. Both maps have
  zero raw arc attachment proposals and zero final arcs; clearance/export did not
  remove positive proposals. JSON, asset references, bounds, endpoint checks and
  ZIP inspection passed. Library export was disabled.
- No training, optimizer updates or GPU execution occurred during the review.
  Technical loading/export success does not establish gameplay quality.

Reports and sample (outside source control):

- [Evaluation summary](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/arc-review-20261019-191457/summary.md)
- [Calibration](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/arc-review-20261019-191457/calibration/arcs/calibration.json)
- [Seven-song comparison](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/arc-review-20261019-191457/comparison/arcs/report.json)
- [Installation and preservation checks](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/arc-review-20261019-191457/promotion.json)
- [Insane sample ZIP](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/arc-review-20261019-191457/package-check/new_map/12345_Insane.zip)

Detailed logs and source hashes are under
`/home/frede/.local/share/infernosaber-baseline/diagnostics/arc-promotion-20261019-191457`.

The complete CPU framework suite, `python -m pytest -q -m 'not comparison'`,
passed: **1,005 passed, 10 deselected, 1,246 warnings in 179.07 seconds**.
The log is `/tmp/infernosaber-v1-lighting-pytest.log`. Comparison tests were
excluded; no training or corpus comparison was started.

## Hazard-only deployment and CPU validation (2026-10-20)

The completed run at
`Data/training/pipeline_v2/runs/sparse-repair-20261019/hazards` was evaluated,
calibrated and installed at the user's request. The run stopped after **29/80
epochs**, selecting **epoch 19** by mean validation PR-AUC **0.47648** (wall
presence **0.83244**, bombs **0.12052**). It contains **52,237 parameters**.
Selected-checkpoint validation loss is **0.290696**; the reported minimum
**0.089874** belongs to epoch 1. Training losses are weighted and validation
losses unweighted; both vary substantially over the run. Technical completion
does not establish useful generated hazards.

Checkpoint SHA-256, graph, encoder, normalization, vocabulary, repaired policy,
training split and recorded source hashes matched. Hazard recording groups are
disjoint: **219 TRAIN / 28 validation / 28 TEST**. Validation has positive wall
sections in **19 groups** and bomb cells in **18 groups**. Two bomb cells have
only 22/24 TRAIN positives; all twelve bomb positive-loss weights reach cap 100.

Calibration evaluated all **99 thresholds (.01–.99)** on the **92 validation
maps / 394,432 queries**, then replayed the best three (.99, .98, .97) with
predicted own-stage history. Six single-thread CPU workers parallelized maps
using the unchanged project decoder and integer-count aggregation. An independent
audit confirmed protocol equivalence. **0.97** selected the highest decoded bomb
F1; walls retain categorical argmax including NONE. No TEST or curated examples
selected thresholds. At the selected threshold:

| Context | Head and unit | TP | FP | FN | F1 |
|---|---|---:|---:|---:|---:|
| Validation, reference history | Wall sections, exact geometry | 10,754 | 6,165 | 1,754 | 0.730893 |
| Validation, predicted history | Wall sections, exact geometry | 526 | 22,600 | 11,982 | 0.029522 |
| Validation, reference history | Bomb cells | 974 | 8,330 | 1,028 | 0.172298 |
| Validation, predicted history | Bomb cells | 31 | 22,640 | 1,971 | 0.002513 |
| Seven curated, reference history | Wall sections, exact geometry | 185 | 235 | 24 | 0.588235 |
| Seven curated, predicted history | Wall sections, exact geometry | 0 | 517 | 209 | 0 |
| Seven curated, reference history | Bomb cells | 41 | 161 | 11 | 0.322835 |
| Seven curated, predicted history | Bomb cells | 0 | 1,118 | 52 | 0 |

All seven curated packages evaluated with zero skips and no favorites input.
The replacement **fails positive-case improvement over empty/TRAIN-frequency
baselines**. Source representability remains separate: 156 original walls yield
10 fully and 12 partially supported objects, with 134 unrepresented. Original
bomb counts and unique supervised grid cells are also reported separately.
Every excluded source record remains identified in the comparison diagnostics.

Reference-history reconstruction matched prepared histories, masks, ages and
conditions exactly for **5,090 queries** on Shera and Beat it. Zeroing only
history values reduced positive wall presence/exact-geometry detections from
**26/22 of 32** and **117/117 of 141** to zero, retaining all other inputs.
Bomb matches on these maps were **4/10 → 0/10** and **0/42 → 0/42** at each tested
threshold (.5/.97/.98/.99). Both maps' first positive walls lacked preceding
positive history and predicted NONE. This bounded evidence supports dependence
on preceding reference hazards and difficulty initiating useful outputs, rather
than a saved/replayed history-input mismatch.

Despite the failed quality screen, the requested hazard-only replacement is
active in `Data/model/v2_expert`, using checkpoint
`e029308d634fbc0f8d15c64bd0ba78e0f07d3468ed326a8237f981b1ce73a30b`
and its checkpoint-bound **0.97** bomb calibration. All other model files,
including arcs and its .18 sidecar, encoder, normalization and vocabulary remain
byte-identical. Production lighting remains v1 `fav_15`. The complete previous
bundle is `Data/model/v2_expert_before_hazards-20261020-161736`. Source training
artifacts and all **21 curated source files** verified unchanged.

Pinned WSL CPU Python 3.10 / TensorFlow/tf.keras 2.15 verification:

- **79 focused tests passed** for hazard sections, calibration, bundle compatibility
  and sparse production integration.
- `python -m pytest -q -m 'not comparison'`: **1,051 passed, 10 deselected**,
  in **197.65 seconds**. No training or optimizer updates occurred during review.
- Two CPU workers generated Insane and Sweet Nothing at requested **3/5 NPS**
  in **67.89 seconds**, reusing a worker for each song's difficulties. Insane
  contains **263/561 notes, 7/1 walls, 272/528 lighting commands**; Sweet Nothing
  contains **359/739 notes, 1/1 wall, 496/992 lighting commands**. All four maps
  have zero raw bomb proposals and zero final bombs; filtering/export did not
  remove bomb predictions. They also contain no arcs or chains.
- JSON, referenced assets, timestamps/geometry, endpoints, ZIP integrity and
  reconstructed serialized-wall clearance passed. Library export was disabled.
  GPU inference, native Windows and in-game playability were not evaluated.

Artifacts outside source control:

- [Evaluation summary](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/summary.md)
- [Calibration](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/calibration/hazards/calibration.json)
- [Seven-song comparison and exclusions](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/comparison/hazards/report.json)
- [Installation and preservation checks](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/promotion.json)
- [Insane ZIP](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/package-check/new_map/12345_Insane.zip)
- [Sweet Nothing ZIP](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/hazard-review-20261020-161736/package-check/new_map/12345_Sweet%20Nothing.zip)

Detailed logs, source hashes and reproducible diagnostic scripts are under
`/home/frede/.local/share/infernosaber-baseline/diagnostics/hazard-promotion-20261020-161736`.

## Sparse-stage history-dependence repair attempt (2026-10-24)

Diagnosis: ~90 % of positive supervision are continuations of existing positive
history, and maps that never use a feature (96 % of songs for arcs, ~24–54 %
for hazard heads) read as "never fire". Two config-gated levers were trained
and evaluated: `*_enabled_song_supervision` masks a head's weights in
feature-free songs (per-head; unsupported positives count as disabled), and
`*_history_corrupt_rate/drop` empties sampled positive history records to NONE
rows on TRAIN inputs only. Calibration/evaluation reports now split scores by
history regime (`start` vs `continuation`) and `enabled_only`/`enabled_songs`.

Two GPU arms on `sparse-repair-20261018-r2` (same dataset, no re-preparation):
`runs/history-repair-20261024-c0` (masking only) and
`runs/history-repair-20261024-c50` (masking + corruption 0.5/drop 1.0).
Autoregressive validation/curated outcomes:

| Stage | Installed | Arm A (mask) | Arm B (+corrupt) |
|---|---|---|---|
| walls, validation F1 | 0.0295 | 0.062 | 0.064 |
| walls, curated TP/FP | 0/209, n/a | 26/209, 5 520 FP | **48/209**, 2 880 FP |
| bombs, curated TP/FP | 0/52, n/a | 6/52, 27 793 FP | 0/52, 0 FP |
| arcs, validation | 0/358 | 0/358 | 0/358 |
| arcs, curated | 0/66 | 0/66 (0 FP) | 0/66 (0 FP) |

Outcome: masking alone broke the absorbing state (first real autoregressive
recoveries), corruption cut bomb FPs by ~96 % and wall FPs by ~half on curated.
Precision remains unusable (~1.6 % walls) and the `start` regime still shows
no cold-start discrimination — the models fire, but not where hazards begin.
Arcs did not recover at all; only ~30 train songs / 6 validation songs are
arc-enabled, so a data-poverty ceiling likely binds in addition to exposure
bias. Remaining lever directions: history corruption did not teach
localization — the next fix is representation-side (richer per-query hazard
context, or decoding that scores candidates jointly rather than per-query
autoregression).

**Installed and rolled back (2026-10-24):** arm B replaced hazards and arcs in
`Data/model/v2_expert` at user request for a live evaluation (thresholds
0.98/0.87; production and CPU-runtime load validation passed). A `main_multi`
run over 8 songs emitted ~13 walls total across 24 difficulties (0 bombs,
0 arcs) — not the FP flood seen in validation, but the user judged the few
placements random. The October bundle was restored to `Data/model/v2_expert`;
arm B remains at `Data/model/v2_expert_armB-history-repair` and the backup
`v2_expert_before_history-repair-20261024-231200` was consumed by the rollback.
Evidence record:
`../Data/training/pipeline_v2/sparse-repair-20261018-r2/history-repair-review-20261024-c50/promotion.json`.
Key feedback: mapper walls/bombs are rare, nondeterministic choices — many
"negatives" are equally valid placements, so supervision is positive-unlabeled
rather than positive/negative, and strict cell-F1 is a miscalibrated gate.

**Arm C (2026-10-25/26, dataset `full-2026-10-25`, `runs/negweight-20261025-w10`):**
masking on, corruption off, `*_negative_supervision_weight = 0.1` — the new
positive-unlabeled lever scaling classification-head negative class factors.
The dataset adds arc/chain supervision (216 arc-supervised songs, 93 with
chains, vs ~30 arc songs before; AI-generated `12345_*`/`1234_*` packages
excluded). Teacher-forced validation improved sharply (wall F1 0.464,
PR-AUC 0.744; attach F1 0.254), but autoregressive calibration collapsed
(wall strict F1 0.038 at thr 0.98, **tolerant F1 0.0** — 767 decoded walls,
none near a reference; bombs strict 0.004; attach strict 0.045 with ~9×
over-prediction). Live `main_multi` over 8 songs: walls 5–21 per map
(plausible counts), but **288–1,965 bombs and 0–827 arcs per map** — unplayable
spam. Verdict: weight 0.1 removes too much negative signal; the lever works
as a fire/suppress dial and the usable point sits higher (~0.3–0.5, with
history corruption for anchoring). Candidate bundle `v2_expert_negweight-w10`
was assembled for the live test; production `v2_expert` restored unchanged.
Tolerant replay metrics (`tolerance_seconds` 0.25) now complement strict F1
in calibration sidecars.

**Arm D (2026-10-26, dataset `full-2026-10-26-context`, `runs/context-20261026-w50-c50`):**
new gated hazard `context` input (10 bins x 2 hands x 12 cells of note/chain
occupancy over `[now-0.5s, now+2.0s)`, presence only — no direction), masking on,
`*_negative_supervision_weight = 0.5`, `*_history_corrupt_rate = 0.5` / drop 1.0.
Hazards best epoch 1 (stopped at 6, patience 5); arcs best epoch 9.
Autoregressive calibration: hazards thr 0.96 — wall strict F1 0.043, tolerant
F1 0.003 (38 near-matches vs Arm C's 0), bombs strict 0.0096; arcs thr 0.85 —
attach strict F1 0.051, enabled-only 0.094, predicted 3.4k vs 1.7k reference
(~2x, down from Arm C's ~9x). Regime split is decisive: continuation wall F1
0.116 vs **start F1 0.003** — ~95% of spurious wall/bomb fires happen with
empty history at cold start; context did not fix the anchoring gap there.
Live `main_multi` over the same 8-song BWB spot-check set: **zero bombs on all
maps**, walls 0–4, arcs 1–32 (Expert only; ~0 on the denser ExpertPlus), chains
0. Verdict: Arm D eliminated the Arm C spam signature (maps are playable, not
flooded) but overcorrected hazards back toward suppression — the dial is
confirmed at both ends (1.0 suppress, 0.5+corrupt suppress, 0.1 flood) and
cold-start history dependence remains the dominant autoregressive failure.
Candidate bundle `v2_expert_context-w50-c50` kept; production `v2_expert`
restored unchanged. Also fixed: `stage_data` now only records
`hazard_context_*` keys when the emission gate is on, so legacy manifests keep
matching (base bundle validation regression caught by live assembly).

**Feasibility-gated hazard decode (2026-10-26, on Arm D artifacts):**
the frozen `ClearanceIndex`/`SectionDecoder` checks (note+swing occupancy,
geometry modes, wall-count limits) now also exist as pre-decision masks:
`SectionDecoder.wall_feasible`/`feasible_wall_classes`/`eligible_bomb_cells`,
gated by `options["hazard_feasibility_decode"]` (config flag
`v2_hazard_feasibility_decode`), with optional temperature sampling
(`options["hazard_sample_temperature"]`, config `v2_hazard_sample_temperature`;
walls sample the masked class softmax incl. NONE, bombs draw temperature-scaled
Bernoulli per eligible cell). Findings on 8 validation songs at thr 0.96:
- **Pure veto is a provable no-op** — `step` already rejected infeasible
  placements post-decision, so masking produced byte-identical metrics. Legality
  was never the deficit; Arm D outputs were already legal.
- ~10% of wall argmaxes and ~20% of above-threshold bomb cells target
  **impossible** placements (324/325 masked of ~6.7k queries) — wasted capacity
  evidence for masking *inside* training heads later.
- **Substitution is harmful**: masked argmax redirected to the next feasible
  class raised start-regime wall fp 3636→5188 and added legal-but-unwanted
  walls. Veto semantics kept.
- **History latch confirmed**: the redirect variant's bomb fp fell 1583→221
  purely as a downstream-state effect — own-decision history amplifies whatever
  passes the gate.
- Masked sampling at T=1.0 live (8 BWB songs): walls 0–10, bombs 0, all legal,
  per-map variance — preference shape is too weak for sampling to add quality
  yet; it needs the masked-choice retraining (model scores *within* feasible
  space + density head) before the sampler has signal worth drawing from.
Outputs: `gpu/Data/prediction/new_map/_armD-sample` (T=1.0); the earlier
redirect-variant outputs were overwritten in place.

**Arm E (2026-10-29, dataset `full-2026-10-27-feasible`, `runs/feasible-20261027-w50-c50`):**
masked-choice training — `feasible_wall` (per-class) and `feasible_bombs`
(12-cell) boolean inputs computed per hazard query from `SectionDecoder` state
(reference decisions at preparation, model decisions at rollout), consumed as
features and applied in-graph via the serializable `MaskLogits` layer (masked
wall softmax; sigmoid x mask for bombs), so infeasible classes carry no
probability mass, no gradient and no pseudo-negatives. History corruption now
keeps the most recent positive record; Arm E uses corrupt rate 0.5 / drop 0.5
(partial amnesia instead of Arm D's full-window emptying). The whole contract
is gated by `hazard_feasibility_input` / `pipeline_v2_hazard_feasibility_input`;
legacy datasets and bundles are unchanged (production `v2_expert` re-validated).
Measured on the prepared data: only ~6% of wall classes are legal per query
(~4 of 64 incl. NONE), ~67% of bomb cells — the unmasked model spent most of
its probability mass on impossible wall templates.
Training: hazards best epoch **6** (vs Arm D's 1 — the masked action space
keeps improving past epoch 1), val PR-AUC 0.459 (Arm D: 0.428); arcs best
epoch 11, PR-AUC 0.378 (0.369), shape MAE 0.040 (0.068).
Autoregressive calibration: hazards thr 0.98, arcs thr 0.77. Arm E vs Arm D:

- **enabled wall F1 0.633** (was 0.060), continuation wall F1 0.737 (0.116),
  wall tp 15473/21068 ref vs 2210 — the wall head now reproduces human wall
  structure rather than noise;
- start-regime wall fp 7064 (was 64324) — the masked head also suppressed the
  empty-history wall flood;
- bombs: enabled F1 0.010 (was 0.019) — unchanged at essentially zero; masked
  sigmoid fixed legality but the head still never learned *when* to fire;
- arcs: enabled attach F1 0.160 (was 0.094), recall 0.213 (0.078) — the
  keep-guard/partial corruption tripled recall, still sparse.

Live `main_multi` over the BWB set (ExpertPlus, 5/8 songs before a manual
timeout): **walls 5–14/map, every proposal legal** — and wall decisions
coalesce into structured runs (e.g. 544 accepted section proposals → 12 final
walls), i.e. plausible wall phrases rather than scattered singles. Bombs 0,
arcs 0 — the rate bottleneck is now *density*, not legality. Verdict: masked
heads turned the categorical (wall) stage from calibrated spam into learned
placement; bombs/arcs remain bottlenecked on when-to-fire and need a density-
style supervision signal next. Candidate bundle `v2_expert_feasible-w50-c50`
assembled (new directory; production `v2_expert` untouched) with both
checkpoint-bound calibration sidecars.

**Density/rate decode attempt for bombs (2026-10-30, evaluated, not adopted):**

Since Arm E's bomb head ranks reference-positive eligible cells well (mean rank
percentile 0.797, positive mean score 0.31 vs negative 0.023) but is badly
miscalibrated absolutely, a gated rate-matching decoder was implemented
(`v2_hazard_bomb_rate_decode`, `_BombRateWindow` in `hazard_sections.py`,
reused by `calibration._hazard_replay` so sweeps and production share
semantics): fire top-ranked eligible cells while the trailing-window placed
count lags the model's expected mass scaled by `bomb_rate_factor`.

Autoregressive replay on 4 bomb-dense validation songs showed it cannot rescue
the head:

- rate-matching at factor 0.05–0.9 placed 302–9822 bombs vs 585 reference —
  always off by an order of magnitude in one direction or the other;
  cell precision stayed 0.015–0.040 (F1 ≤ 0.034 vs 0.010 threshold baseline);
- per-query max-score gating (top-1 eligible argmax ≥ 0.4) is well separated
  under teacher forcing (71% positive-query recall at 3.9% negative-query rate)
  but under autoregressive replay still places ~3900 bombs vs 585 reference;
- per-song AR counts [308, 2146, 1428, 0] vs per-song reference ~130–190 —
  the head is inconsistent *per map*: floods on two songs, silent on a third.

Verdict: the masked-sigmoid head learned legality, not density; its scores do
not localize per query under autoregressive conditions, so no decode-side rate
control can calibrate them. The mechanism stays gated off (default), test-
covered, and reusable if a retrained head ever produces rankable per-query
scores. The proven path for the bomb head mirrors the wall fix: a masked
categorical head (NONE + 12 cells) so cell scores compete against an explicit
NONE logit — Arm F candidate.

**Arm F — factorized bomb head (2026-10-30, evaluated, not adopted):**

The pure 13-way categorical was rejected after finding 43.2% of positive bomb
queries carry ≥2 cells — argmax cannot represent them. Instead the hazards
model gained a gated scalar `bomb_presence` sigmoid (the "when" query-level
signal, strongly separated under teacher forcing) factorized against the
existing masked 12-cell "where" scores: decode fires
`p_presence × p_cell ≥ threshold` per eligible cell, preserving multi-bomb
queries. Presence supervision is derived in `loss_components` from existing
cell targets (no re-preparation); the flag rides
`manifest["training"]["bomb_presence"]` for artifact rebuild. Levers as Arm E
(`full-2026-10-27-feasible`, enabled-song supervision, corrupt .5/.5, negative
weight .5) plus `hazards_bomb_presence = True`. Run:
`runs/armf-presence-hazards` (best epoch 13/80, val_pr_auc 0.465).

Calibration (thr 0.28, parallel `--workers 7` sharded replay — see
sparse-stage-repair.md) vs Arm E, same dataset/levers:

| metric | Arm E | Arm F |
|---|---|---|
| bombs teacher-forced F1 | 0.154 | **0.235** |
| bombs AR placements | 46742 spam (F1 .004) | **0 — silence** |
| wall AR F1 | **0.616** | 0.435 |
| wall TF F1 | 0.753 | 0.653 |

The presence factor improved the teacher-forced signal and turned AR bombs
from spam into clean silence — but the AR operating curve has no usable point
(flood ~19714 placements below thr .10, zero at/above). Hiding bomb components
from the history input during AR replay collapsed the flood to 69 false
fires — the spam was ~97% own-history feedback — yet the head still never
fires at reference locations. The bottleneck is now precisely isolated to
autoregressive conditioning, not head parameterization: under own-decision
history neither cell nor presence scores localize. Walls also regressed
(shared-trunk cost of the extra head). Arm E remains the hazards candidate;
the presence flag stays available but should default off for bundles until
the conditioning gap is addressed (e.g. stronger/dedicated bomb-history
corruption or self-history training).

**Walls-only acceptance (2026-10-30):** bomb placement is now disabled at
decode via `v2_hazard_bombs_enabled = False` (`hazard_bombs_enabled` decode
option, also skips the rate-matching window). Bomb revisit is parked in
TODO.md. Hazards stage = walls-only until the conditioning gap is closed.

**Arcs operating-curve sweep (2026-10-30, `calibration-grid`, `--ar-grid .05`
over the Arm E checkpoint):** the widened AR grid confirmed the original
0.77 pick — the full-validation AR curve peaks there (F1 .068); there is no
better threshold. Decomposition at 0.77: 71% of the 8,538 false attaches land
on the 119 arc-*free* validation songs (~51/song) — the model floods songs it
received zero attach supervision on (enabled-song masking). Remaining spam is
concentrated in the start regime (F1 .007) vs continuation (.178). Two-tier
start/run thresholds were also probed and fail: the model never emits
attach ≥0.8 on empty AR history, so strict-start gives silence and
lenient-run reignites the flood. Diagnosis: history-presence shortcut +
unsupervised arc-free songs. Arm G (`arcs_history_corrupt_keep_guard=False`)
removed the guaranteed recent attach so real empty-history starts could enter
supervision — **evaluated 2026-10-30 and rejected**: it regressed on every
axis (AR F1 .056 vs .068, false attaches 16,006 vs 8,538, arc-free fp 11,528
vs 6,089, start F1 .005 vs .007). The history-presence shortcut hypothesis
was wrong — the attach signal is diffuse under AR conditioning regardless of
the keep-guard. Arm H (`arcs_enabled_song_supervision=False`, launched same
day) supervises attach negatives on arc-free songs to teach per-map gating —
**evaluated 2026-10-30 and rejected**: continuation F1 nearly doubled to .339
(best AR regime of any arm) and enabled-song F1 rose to .254, but arc-free
false attaches went 5× worse (33,157 vs 6,089, all cold-start) for net AR F1
.058 vs Arm E .068. Decode cannot exploit the continuation gain: gating cold
starts yields silence because the continuation regime needs a seeded arc in
history. Conclusion across G + H: cold-start attach has no learnable signal
under AR conditioning — the gap is structural, matching the bombs finding;
fixing it needs training-side conditioning work (scheduled sampling /
self-history), not another supervision lever.

**Production arcs reverted to the pre-model heuristic (2026-10-31):**
`v2_arcs_heuristic = True` decodes arcs through adjacent same-hand pairs +
`validate_arcs` legacy gates (`slider_time_gap`, `slider_probability`,
`slider_movement_minimum`, shared clearance) instead of the model attach head.
The arcs checkpoint remains in the bundle undecoded; `v2_arcs_heuristic=False`
restores the model path. Grounds: three repaired arms found no AR attach
operating point — cold-start has no learnable signal under own-history
conditioning, matching the bombs conclusion. Model arcs and bombs both remain
parked as GPU-later TODO entries.

Artifacts outside source control:

- [Arm A hazards calibration](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/history-repair-review-20261024-c0/calibration/hazards/calibration.json)
- [Arm A curated comparison](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/history-repair-review-20261024-c0/comparison/hazards/report.json)
- [Arm B hazards calibration](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/history-repair-review-20261024-c50/calibration/hazards/calibration.json)
- [Arm B curated comparison](../../Data/training/pipeline_v2/sparse-repair-20261018-r2/history-repair-review-20261024-c50/comparison/hazards/report.json)
- Run artifacts: `../Data/training/pipeline_v2/runs/history-repair-20261024-c0` and `...-c50`
- Arm C run + calibrations: `../Data/training/pipeline_v2/runs/negweight-20261025-w10`
- Arm D run + calibrations: `../Data/training/pipeline_v2/runs/context-20261026-w50-c50`
- Arm E run + calibrations: `../Data/training/pipeline_v2/runs/feasible-20261027-w50-c50`
- Arm E dataset: `../Data/training/pipeline_v2/full-2026-10-27-feasible/dataset`
- Arm E candidate bundle: `../Data/model/v2_expert_feasible-w50-c50`
- Live spot-check outputs: `gpu/Data/prediction/new_map/{_armB,_armC,_armD}`

## V2 legacy postprocessing ablation and note-mutator removal (2026-10-31)

Controlled comparison `evaluation/evaluate_v2_postprocessing.py` — 10
seed-paired arms × 2 songs ("BWB - Break the Horizon" 334.5 s/268.46 BPM,
"Bunker Machen Laut") × requested NPS 3/5/8 = 60 CPU generations on the
production `v2_expert` bundle, report `records.jsonl`/`report.json`. Zero
residual hard-invariant violations in **every** arm — the clearance fixpoint
(`enforce_note_flow_and_clearance`) alone is sufficient; it recuts/relocates
instead of mass-deleting.

**Timing.** Raw model events are already well-anchored: 99.2% within 50 ms of
detected onsets, 21 ms mean (`timing_minimal`/`raw` arms). BPM alignment +
onset snap mostly re-anchor filled events, not model ones. But the raw timing
model emits only ~25-35% of the requested event density (e.g. 255 events ≈
0.76/s at request 3.0/s), so `start_end_fill`/`density_fill_*`/
`high_difficulty_fill_*` are load-bearing — without them realized density
collapses to 0.65-3.0 NPS. **Fills kept; the event under-production is an
upstream model gap, not a postprocessing defect.** `silence_removal` trims
~240-290 filled events in silent spans — kept.

**Notes.** On the filled stream the positions/arrows models emit ~1.05
notes/event → density ≈ request. Then `legacy_note_flow` deleted 55-68%
(e.g. 1311→446 at NPS 3) so production realized only ~0.45× of the requested
NPS, and mirroring added notes the flow pass then culled (net +1-3%).
`notes_minimal` arm: model notes + structural dedup/retained labeling +
same-direction recut + clearance fixpoint → realized ≈ requested, residual
violations 0/6 runs, more non-cardinal direction variety. Median same-hand
IOI roughly halves (0.22s at NPS 8 — dense 16th streams; flagged for the
live playability check, not provable from metrics).

**Multiplier.** Near-inert: ≤4 accepted of 14-41 proposals per run
(`no_multiplier` ≈ `full`). Kept — it is the learned expansion path, ~1.2 s.

**Production change (dev branch).** `config.v2_cleanup_note_heuristics`
added, default **False**: `v2_pipeline.generate` then runs its default
postprocessors with `postprocess_notes(skip=LEGACY_NOTE_MUTATORS)` —
`mirroring` and `legacy_note_flow` (incl. `flow_additions`) omitted;
structural dedup, retained labeling, `same_direction_recut` and the
clearance fixpoint still run. Set the flag `True` to restore the previous
behavior. Verified live on "BWB - Break the Horizon" NPS 5 (CPU,
production `v2_expert`): 1566 notes / 1389 unique onsets / 4.68 NPS,
residual violations 0, `skipped_steps=["legacy_note_flow","mirroring"]`.
In-game playability check (same-hand IOI halves at high density, e.g.
median 0.11 s at NPS 8; ~37% dots at NPS 8 — both model-driven) remains a
separate live evaluation.

Artifacts: comparison report `records.jsonl`/`report.json` + per-run NPZ at
`gpu/Data/training/evaluate_beats/results/v2-postprocessing-20261031/`; test
`test_v2_postprocessing_evaluation.py` covers the skip mechanism, arms and
the flag wiring.

### Walls revert to the legacy obstacle generator (2026-10-31)

In-game playtests showed the repaired hazards model holding walls
continuously at fixed spots for long stretches and colliding with notes.
Production walls therefore reverted to the original rule-based obstacle
generator (`gen_obstacles.calculate_obstacles` over note-free lane spans,
then `validate_hazards` margins/type/position and note clearance) via
`v2_walls_heuristic = True`. The hazards model stage — rollout and query
decode alike — is skipped entirely (bomb decoding was already off via
`v2_hazard_bombs_enabled = False`); the checkpoint remains in the bundle
and the flag restores it for future evaluation.

Verified on CPU against production `v2_expert`: hazards stage reports
`mode=heuristic` in ~0.01 s (vs ~42 s rollout), walls are intermittent
outer-lane obstacles bounded by note-free spans, and out-of-contract
candidates are still rejected by the shared clearance (e.g. 23 of ~56
proposals on "BWB - Break the Horizon" NPS 5). Four playtest packages
were regenerated and zipped under `Data/prediction/new_map/`:
ExpertPlus/Expert wall counts 50/40, 35/36, 28/15 and 27/13 — vs 0–3
under the model path. Unit/e2e coverage in
`test_v2_generation_pipeline.py`; model-path tests pin the flag False.

### Bounded onset snap after note cleanup (2026-10-31)

New production postprocessing: `snap_note_times` (`v2_notes_onset_snap = True`)
runs after note cleanup and before the retained snapshot/multiplier. Each note
may move onto its nearest librosa onset peak inside
`v2_notes_onset_snap_ioi_ratio` (0.15) of its own same-hand inter-onset
interval; moves that would create same-cell, swing or same-hand-flow conflicts
(the clearance rules, applied to both hands) are rejected. Chain spans shift
with their anchor. Placing it before the multiplier keeps the retained-notes
invariant intact.

Verified on CPU against production `v2_expert` ("BWB - Move the Floor", NPS 3,
1027 notes): 279 moved (mean 14.8 ms, max 390 ms — sparse hands allow large
bounds), 1 blocked, 747 without an onset inside their bound; residual
clearance violations stayed zero and retained-note equality holds. Distance
to detected onsets improved modestly (median 59.1 -> 58.2 ms, share <=50 ms
43.4% -> 44.4%): most post-fill notes simply sit farther from any detected
peak than the 15% guardrail allows, which is the requested safety bound —
widening `v2_notes_onset_snap_ioi_ratio` trades clearance safety for
coverage. Unit/e2e coverage in `test_v2_note_onset_snap.py`.

### Onset-detector comparison for the note snap (2026-10-31)

Nine detection methods were compared on "BWB - Move the Floor" (168 s, 1027
generated notes, snap bound = 15 % same-hand IOI). Metrics: onset count,
share of notes with a target in bound (`moved`), pre/post-snap distance to
each method's own peaks, and cross-method consensus (share of a method's
onsets corroborated within 30 ms by any other method). A uniform-grid
control at the same density separates real peaks from pure density.

| method | N | moved% | preMed ms | cons% | verdict |
|---|---|---|---|---|---|
| librosa spectral flux (current) | 671 | 27.1 | 59.1 | 99.9 | the consensus set itself |
| flux + backtrack (attack start) | 671 | 10.9 | 53.9 | 96.3 | targets sit early, worse |
| multiband median flux | 675 | 27.3 | 59.5 | 98.7 | identical, no gain |
| superflux (lag 2, max 3) | 632 | 26.6 | 89.3 | 98.9 | worse alignment |
| percussive-only flux | 713 | 25.0 | 64.9 | 97.1 | no real gain |
| aubio hfc / complex / specflux | 653-721 | 10.6-13.4 | ~62 | ~99 | worse than uniform — systematic ~20-40 ms offset (threshold-crossing latency) |
| RMS energy peaks | 1148 | 25.9 | 36.3 | 43.3 | density buys distance, 57 % uncorroborated noise |
| uniform control (671) | 671 | 15.6 | 63.5 | — | flux beats it clearly |

Conclusion: the legacy librosa spectral-flux recipe is the best suited
detector — its peaks are the ones every other method corroborates, and
methods reporting onsets later (aubio) or earlier (backtrack) degrade
below the uniform control because generated notes are timed against
peak-style onsets.

Detection-parameter sweep on the same recipe: lowering `delta` below
`thresh_onbeat` buys little coverage (+2-4 pts) at falling consensus
(88→77 %); shortening the refractory `wait` 8→4 frames (+10 % onsets,
91 % consensus) is free. Post-snap distance to the strict strong-peak
reference is identical for all variants (~58 ms median) — extra weak
peaks never pull notes away from strong ones. Applied:
`v2_notes_onset_snap_wait = 4` (config knob, frames at hop 512).
Verified live: 296/1027 moved, 5 blocked, residual violations 0,
median distance to detected peaks 53.9 → 50.4 ms. The four playtest
packages under `Data/prediction/new_map/` were regenerated and zipped
with the snap active (e.g. "No Sleep": 463/979 and 384/670 moved).

### Wall clearance hardening (2026-10-31)

Playtests spotted note swings passing through walls. Two gaps were closed:
the `_heuristic_wall_candidates` lane scan grouped notes only by event-grid
times, so onset-snapped notes and multiplier copies were invisible to
`gen_obstacles` and could be spanned by proposals (off-grid notes now form
their own groups while empty grid events keep their split-marker role); and
`validate_hazards` only tested each note's centre cell — it now rejects a
wall when any cell of a note's full sweep volume intersects the wall box
inside `obstacle_time_gap` margins, matching the existing bomb rule.
Verified on all eight exported difficulties of the regenerated playtest
zips: 0 swing/box overlaps (previously also 0 centre-inside-box cases —
centre containment was already airtight). Coverage in
`test_v2_generation_pipeline.py` (`test_heuristic_walls_fill_only_note_free_lane_spans`,
`test_validate_hazards_rejects_walls_overlapping_note_swings`).

## Release readiness 2.0.0 (2026-10-31)

- `InfernoSaber_version = "2.0.0.app1-reinstall"`; `get_clean_version`
  serializes `2.0.0` into `info.dat` (verified in a generated package).
- Intended app path verified end-to-end on CPU:
  `python main_multi.py` (spawn workers, snapshot propagation,
  `validate_production_bundle`, `combine_packages`) produced all 8
  `12345_*.zip` song packages, 0 failures, ~63 s for 8 songs at NPS 3.
  Packages contain `*.egg`, difficulty `.dat`s, `cover.jpg`, `info.dat`.
  `main_app.run_process` uses the same `main_multi_par` path with forced
  `use_mapper_selection = "v2_expert"`.
- Full suite: 1162 passed, 10 deselected (calm-effects included).
- Model delivery: HF `BierHerr/InfernoSaber` is branch-per-selection. The
  retained v1 lighting assets (`tf_event_gen_2_12_5_5__22_18.h5`,
  `onehot_encoder_events.pkl`) are vendored inside the bundle at
  `v2_expert/v1_lighting/` and `config.v1_lighting_*_path` points there —
  the `v2_expert` branch is fully self-contained and no separate `fav_15`
  fetch is needed. Upload the local `../Data/model/v2_expert/` tree at
  branch root, excluding `*/report.json` and `evaluation.json` — the
  bundle `files` manifest was trimmed to the 23 inference files so
  downloaded bundles still pass `validate_production_bundle` (report
  logs stay local only). GitHub release tag
  `v2.0.0.app1-reinstall` on `fred-brenner/InfernoSaber-App` follows the
  appN convention; `-reinstall` is required since the bundle is enforced
  by startup validation.
- `model_download` now validates v2 selections via
  `validate_production_bundle`; the legacy `tf_event_gen_` check would
  fail on the bundle layout. `update_model_file_paths` /
  `get_full_model_path` remain legacy-only helpers.
- Vendored-lighting app run re-verified: `main_multi.py` produced all 8
  packages with the "V1 lighting" stage decoding through
  `v2_expert/v1_lighting/` (0 failures, ~51 s).

## 2026-11-07 — app1 playability experiments on CPU

The seed-3 Break the Horizon app control reproduced 1,386 colored notes, a
speed cap of 24 and 58 fast horizontal reversals. Direct generation and the
explicit control arm matched on notes, chains, walls, bombs, arcs, lighting and
the final NumPy generator state. The v3 export decoded to the same notes.
[CPU fingerprint](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/fingerprint/control.json)

The archived R7 Easy chart is a separate fixture. On the right-hand phrase at
1:40.58–1:43.27, the bounded direction repair replaced 12 horizontal arrivals
with one diagonal bridge and eleven vertical cuts. Both complete archived
charts have 1,480 colored notes and zero hard clearance residuals. The paired
packages retain the original audio.

In the initial 30-song, four-difficulty M1-only development run, the 120
paired charts had 137,971 colored notes per arm. Mean excess M1 incidents per
minute fell from 24.74 to 19.67 (20.5% closure). The p90 of song-average longest
fast horizontal runs fell from 7.8 to 5.75. One chart, Peter Fox — Alles Neu
(Normal, seed 932934959), gained a frozen overspeed during the opening ramp.
The repair now checks the original arrival cap and the cap at the earliest
possible surviving index. Replaying that seed produced 1,505 notes in both
arms and changed the frozen overspeed count from one in control to zero in
the corrected candidate. These figures describe the diagnostic M1 run.
[Development map results](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/exploratory-m1-full.json)

On the combined panel, the Normal chart of One More Night (seed 2367304112)
caught an ordering error in path repair. Onset snapping put two surviving IDs
in reverse chronological order. A time-window lookup then missed an opposite
hand in the destination cell 134 ms earlier. Geometry repair now orders its
local view by time and ID and checks full-stream clearance before committing.
All four exact-seed replays completed with 1,290 notes, intact retained notes
and zero frozen speed or flow violations. Candidate packages produced before
this correction were withdrawn from the comparison.
[Ordering regression and replay](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/verification/one-more-night.json)

The application/CLI smoke generated and combined a disposable Break the
Horizon package with the M1–M4 candidates enabled and library export
disabled. The generation experiments are opt-in through
`v2_playability_enabled`. [CLI completion receipt](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/cli-smoke/completion.json)

The corrected development run exported all 840 candidates. Development
selected the M1–M4 combination with late 90°/45° restoration at 500/650 ms
for experimental confirmation. Removing isolated recuts retained the four
target improvements. Across 240 reserved chart pairs, M1 excess fell by
18.97% (20% target), M2 by 71.67%, and M4 by 57.12%. M3 scored zero excess
above the human median, with 233 of 240 candidate charts below the matched
human lower quartile. M5 non-reversal-share distance improved 8.18% (15%
target), the fast-reversal distance was essentially unchanged, and 12
hand-specific dwell checks exceeded the harm margin. The median note-density
change was zero for each difficulty. All protected-note, frozen speed/flow,
anchor, v2/v3 and hard-clearance checks passed. Median CPU time changed by
−2.2%. No component was promoted.

The final CPU suite passed 1,509 tests with 10 opt-in comparison tests
deselected. The selected policy also completed ordinary CLI generation with
library export disabled. The five-pair blind pack is ready for player
feedback. [Full comparison](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/comparison.md)
· [Playtest guide](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/playtest-final/PLAYTEST.md)
· [Selected CLI receipt](../../Data/training/evaluate_beats/results/app1-playability-candidates-20261107/cli-smoke-selected/completion.json)

## 2026-11-08 — blind playtest feedback and hand reach

The player slightly preferred the candidate on archived Break the Horizon,
clearly preferred it on fresh Break the Horizon, preferred the app1 control
on Night raid with a dragon and No Sleep, and rated Angry Too a tie with a
possible slight candidate preference. Both archived charts still felt poor.
The candidate remains experimental.

The fresh Break the Horizon notes are identical at 1:50–1:54, including the
reported top-row crossing around 1:52. Nearby hazards, arcs, lighting and
jump settings match. Thus the preference for B does not establish a local
repair at that timestamp. Both Night raid variants retain the leftward
left-hand note in lane 3 at 1:16.873 after a 156 ms same-hand gap. Its model
approach lies beyond the opposite edge. Equal-height upper-row patterns
also expose a coverage limit in M2's rise formula.

An external raw-note diagnostic compared 51 curated human charts with all
120 development charts per arm, preserving stacks and separating dots.
Opposite-edge inward horizontal/diagonal cuts occurred at an equal-song
rate of 0.3932% of candidate arrows against a density-matched human rate
of 0.0415%. Exact horizontal examples appeared in four human maps (12
notes), 97 control charts (365 notes), and 98 candidate charts (329 notes).
The generation repair has no handed reach cost or final-stage veto for
this pattern. General opposite-side placements, required preparation and
fast travel need separate measurements. The player proposed banning the
extreme opposite-edge inward cut as a comfort rule.
[Feedback, note witnesses and matrix comparison](../../Data/training/evaluate_beats/results/playtest-feedback-20261108/review.md)

This follow-up ran CPU package decoding and analysis with the configured
Python interpreter and system site packages disabled. Assignment/pack
hashes, timestamp witnesses, all matrix sums and corpus denominators were
checked. It changed documentation and external diagnostic artifacts;
generation and the frozen comparison scorecards retain their prior state.

The player's follow-up broadens reach beyond opposite-edge inward arrows.
It includes preparation above the top row for down cuts and any hand motion
outside its usable area. The left nominal range is columns 1–3 from the
left, with a mirrored columns 2–4 working assumption for the right. The
follow-up diagnostic separates note position, approach and follow-through,
normal hand range and global grid extent. Modelled one-cell swing offsets
remain an approximation to actual physical hand reach.

The expanded diagnostic finds pure downward cuts on the top row at 4.52%
of candidate arrows versus 0.98% in the matched human reference. Modelled
preparation outside the nominal per-hand envelope occurs at 24.91% versus
15.91%. Conversely, the literal one-cell either-endpoint rule flags 87.14%
of matched human arrows, illustrating that sword-envelope offsets need
calibration before they define a hard physical hand-reach limit.
[Expanded reach measurements](../../Data/training/evaluate_beats/results/playtest-feedback-20261108/reach_envelope_results.json)

## 2026-11-08 — human-calibrated event budgets

The user selected eligible notes/pattern events as the rate denominator,
with a 3% default and permission to use up to 10% for less precise proxies.
The far-opposite inward cut remains a separate zero-allowance policy.
Offline calibration fit 3/5/10% sensitivities on the 51 curated human maps,
using every eligible event, including zero severity. Both equal-map and
pooled empirical trigger rates meet the selected budget in each NPS band.
Thresholds were saved before scoring the 120 development chart pairs.

The chosen banded profile uses 3% for M1/M4 and preparation/travel;
M2/M3 and coarse reach/follow-through/exposure measures use up to 10%.
Matched human/candidate lateral-preparation rates are 2.85%/7.89%, and
vertical-preparation rates are 2.74%/6.95%. M3's low high-tail rate still
coincides with excessive coordination (111 of 120 candidates below their
matched human Q1). M5 map summaries retain their existing distribution
comparisons; an event cap requires a separately defined pattern event.

CPU analysis verified formula parity on 291 maps, 120 exact pairs,
synthetic tie/geometry boundaries, source/reference hashes and all banded
fit-cap assertions. The fit is empirical; leave-one-map-out results can
exceed it. The generator repair and a fresh playtest are subsequent work.
[Calibration results and profile](../../Data/training/evaluate_beats/results/playability-calibration-20261108/summary.md)

## 2026-11-08 — combined reach generator and second playtest

Implemented the zero-allowance far-opposite inward-cut policy, calibrated
preparation/follow-through/travel costs and bounded joint cell/arrow repair.
The combined policy also includes the same-height visibility cost,
hand-ordered mirrored-double exception, bounded joint cell swaps, M3
normal-range preservation, slow decoded turns and per-hand dwell ranking.
Human-only v2 M2/M4 fits satisfy the approved 10%/3% observed event budgets.
The combined diagonal allowance uses the measured human-band p95 to avoid
forcing near-all-vertical patterns under the old 10% style cap.

All 12 fresh pilot packages completed on CPU, covering the app1 control,
previous combined arm and new combined arm at original seeds/settings for
Break the Horizon, Night raid with a dragon, Angry Too and No Sleep. New
colored-note counts are 1,366/1,593/1,092/719, compared with previous
1,386/1,596/1,088/708. Per-repair identities, timestamps and hands stayed
fixed. Whole-pipeline count drift ranges from −1.44% to +1.55% because the
earlier calibrated diagonal pass affects primary survivors. The new
frozen-speed/flow counters are zero in all four cases. App1 and previous-arm
outputs reproduce the prior notes.

The exact archived R7 reference was repaired offline using the same primary
combined hook and protected final audit. It retains 1,480 notes, times and
hands. Hazards were revalidated and arcs rebuilt against the repaired
endpoints; audio and original lighting were retained. Every repaired chart
in the five-pair pack has zero forbidden cuts. All ten packaged charts pass
clearance, endpoint/anchor checks and v2/v3 colored-note round trips.

Verification used the CPU environment with user-site packages disabled.
The complete non-comparison suite passed 1,574 tests, with 10 opt-in tests
deselected. An independent review found a missed M2 eligibility tail below
0.5; a red/green regression and calibrated cutoff fixed it before the final
pilot. The spawned app/CLI path generated and combined a disposable sample
with library export disabled. In-game feedback on this new pack is pending.
[Playtest guide](../../Data/training/evaluate_beats/results/combined-reach-playtest-20261108/playtest-final/PLAYTEST.md)
· [Public validation](../../Data/training/evaluate_beats/results/combined-reach-playtest-20261108/playtest-final/validation.json)

The small combined pilot reduces calibrated full-map M1 tail shares and
versioned M2/M4 on all five packaged charts, with all new M3 scalars inside
the matched human band. Raw M1 increases with more diagonal variation;
local M1/path and M5 regressions remain. The comfortable clip has 23→24
notes and a higher local path proxy, and Angry Too/No Sleep have more fast
reversals. Median generation-only CPU time rose about 20% on four cases.
The result is an opt-in combined test build for player feedback.
[Combined result and remaining playback questions](../../Data/training/evaluate_beats/results/combined-reach-playtest-20261108/results.md)

## 2026-11-08 — second combined playtest outcome

The player preferred the new repair only on the archived chart (pair01),
with remaining top-row discomfort. The prior preferred versions won on
fresh Break the Horizon (02), Night raid (03) and Angry Too (04). No Sleep
(05) tied with a tendency toward the prior version. The combined candidate
therefore regressed overall despite its ban compliance and better tail
scores. The reported right-hand far-left inward cut at1:51.972 is in02's
baseline; the repair removed that specific violation.

Actual public-ZIP comparisons show48–59% of matched notes changed,
roughly doubled diagonal counts and substantially more45-degree cut-axis
changes. The slow focus keeps all14times/cells but changes4arrows and
raises rawM1 .196→.484 even though both tails scorezero. The comfortable
focus adds a newM1tail and higher local path cost. An exact archived
production-hook replay traces substantial new moderate lateral work and
axis churn to the reach soft pass, with edit count only breaking ties.
The early human-p95diagonal cap also changes primary survivors.
[Playtest feedback and deterministic diagnosis](../../Data/training/evaluate_beats/results/combined-reach-feedback-20261108/public-pair-pattern-findings.md)

The player proposed last-to-first editing, retaining each accepted note
before continuing to its chronological predecessor. A separate controlled
reverse-order/greedy-freezing replay is being evaluated. Chronological
neighbor context and both-edge validation remain necessary.

The controlled reverse-order prototype was evaluated on five saved baseline
note streams, without model inference or package export. Incumbent-first
hard-ban repair changes29notes for28forbidden cuts, with zero final bans
and no added checked violations. Four cases require no backtracking; the
slow case at55.276727s needs one immediately later group released for a
joint move. Forward incumbent-first repair reaches the same result and is
faster on that case. Simply reversing the old soft optimizer still edits
hundreds of notes. This isolates the main benefit as minimal acceptable
choices, with traversal direction and bounded local backtracking separately
measured. The experiment does not yet integrate the calibrated soft repair
policy into production.


### Complete combined playability candidate — 2026-11-08

The complete opt-in policy now integrates M1–M5, versioned placement/reach,
original-first reverse hard repair, shared local/global acceptance, bounded
joint direction/cell bridges and deferred supported hand-pair recovery. Its
original model histories and primary survivors match app1; postprocessing
retains timing/counts and protects comfortable phrases. Earlier immediate
recovery trials were rejected for autoregressive ripple before any new pack
was published. Historical attempts are archived in the result directory.

Final CPU validation passed **1,649 tests**, with 10 opt-in comparisons excluded.
Five saved-chart replays and eight fresh generations passed exported-note,
clearance, hard-ban, v2/v3 and endpoint/anchor audits. All four fresh candidate
counts match controls (1,386 / 1,596 / 1,088 / 708), with zero forbidden cuts
and zero exported clearance violations. One pre-existing opening-ramp speed
exception remains unchanged and explicit. The actual comfortable 74–84-second
control remains identical. Candidate CPU time was 18.7–63.3 seconds, observed
1.80–3.38 times the paired control on the shared runtime.

All components being integrated does not establish human-equivalent quality.
One Dense joint pair reduces recovery fast reversals only 1,240 to 1,238;
substantial M5 excess remains. The original R7 fixture improves repeated
horizontal reversals 12 to 5 (excess 27.5 to 3.0), while fresh Horizon's marked
app1 phrase improves peak 15 to 9. Some saved preferred patterns retain better
scores than the fresh candidate; those comparisons and calibration/LOO limits
remain visible. Player acceptance is pending and production defaults stay app1.

[Complete plan](superpowers/plans/2026-11-08-complete-combined-playability.md) ·
[Final results](../../Data/training/evaluate_beats/results/complete-combined-playability-20261108/results.md) ·
[Five-pair playtest guide](../../Data/training/evaluate_beats/results/complete-combined-playability-20261108/playtest-final/PLAYTEST.md)


## 2026-11-08 — priority playability validation and playtest

The opt-in `priority` policy implements the player-reviewed preparation, path
interference and axis-cadence priorities. It uses a shared segment detector,
human-calibrated event tails and bounded joint cell/arrow repair, while keeping
M1/M3, fast reversals and long unchanged-axis runs as monitoring outcomes.
Historical experiment profiles and disabled app1 behavior remain separate.

Validation ran on the recorded WSL CPU environment with system site packages
disabled: **1,746 tests passed**, with ten opt-in comparisons deselected.
Independent scoped code and external-harness reviews passed. Human calibration
accepted 51 curated maps and individually recorded nine skips; fitted specific
and coarse event budgets are <=3% and <=10%, respectively. These are human
reference-fit budgets, not a guarantee that every generated passage meets them.

Four fresh app1/priority pairs produced 1,386 / 1,596 / 1,088 / 708 notes in each
arm. Candidate generation took 139.7 / 178.5 / 163.1 / 73.8 seconds, compared with
22.4 / 17.1 / 14.5 / 10.6 seconds for controls. All candidates passed independent
serialized fast-intersection/preparation, clearance, object and captured-cap
audits; no onset/hand/dot/count or local-density changes occurred between fresh
paired arms. Existing physical allowances remain recorded; the Night raid
primary replay preserves one bounded baseline speed exception. The eight fresh
packages contain no chain bodies; chain-positive coverage remains synthetic.

Compared with the previous complete playtest candidate, full-context composite
preparation flags in the problem windows changed as follows:

| Passage (elapsed seconds) | Previous | Priority | Eligible notes |
| --- | ---: | ---: | ---: |
| Break the Horizon 99.5–109.5 | 14 | 8 | 79 |
| Break the Horizon 110–114 | 9 | 0 | 28 |
| Night raid 74–78 | 3 | 1 | 38 |
| No Sleep 42–52 | 19 | 5 | 82 |

The separate archived R7 postprocessing replay preserves all 1,480 note
identities/onsets/hands/dots and reduces hard findings from 375 to zero. It uses
reconstructed surviving-chart-order caps, not recovered decoder IDs. Safety
filtering removes four walls and two bombs, and rebuilds 107 arcs. In the exact
100.58–103.27 s complaint window, excursion, outer-placement and axis flags are
zero; some preparation and slower-path events remain.

These are substantial geometry rewrites. Relative to the rejected intermediate
R3 policy, raw slower-crossing costs and full-map near-miss flags increase even
while severe reach/axis flags improve. Rare recovery-travel tradeoffs also remain.
The pack is ready for player feedback, not established headset comfort. Native
Windows execution and GPU inference were not tested; no game-library export,
model training, release or default-policy enablement was performed.

The frozen generation proof is `5b6249ba4d251af4b4e17d4015eb24ca51c8addfcc19c3d49972e0dbfa09080b`.
The public blind panel has four pairs: one exact saved-chart replay and three
fresh-generation comparisons against saved charts. Eight playable map folders,
the guide and blank feedback are inside the CRC-verified archive, SHA-256
`d862b4063fd6059c30d23eab5c1bdf4de122b635266e7180f6d204c7830b5005`.
Private assignments remain outside it.

[Playtest folder ZIP](../../Data/training/evaluate_beats/results/priority-playability-20261108-attempt4/playtest-final/Playtest%20map%20folders.zip)
· [Passage guide](../../Data/training/evaluate_beats/results/priority-playability-20261108-attempt4/playtest-final/PLAYTEST.md)
· [Implementation and validation ledger](../.superpowers/sdd/2026-11-08-priority-playability/progress.md)


### Player feedback on the priority playtest

The player preferred the new priority candidate clearly on 01 (B) and 04 (A).
The previous chart won narrowly on 02 (B), and won 03 (A) because the new chart's
top-row notes obscured sight. This is mixed feedback, not overall player approval.
At the time of this review the policy remained opt-in; the final delivery below
records its later promotion.

Read-only inspection of the delivered Night raid charts confirms a local
visibility problem at 74–78 s: central top-row notes increase from 5 to 10 of 38,
and the longest same-hand top-row run increases from one to seven notes, spanning
76.045–77.218 s. Whole-song top-row share falls from 24.4% to 19.7%, and the M2
score falls from .1949 to .1721, so both aggregate measures miss the reported
local regression. The existing top-row placement metric does register more
flagged rolling phrases (31→36) and higher excess (4.588→7.100). Visibility
measurement and its tradeoff in repair both need refinement. No new numerical
rule or generation change has been applied from this feedback alone.

[Decoded player feedback and visibility diagnosis](../.superpowers/sdd/2026-11-08-priority-playability/player-review-20261108.md)


## 2026-11-09 — final local visibility fix and five-song delivery

The corrected priority policy is now the ordinary v2 app/CLI default. It keeps
preparation/reach, intersecting-path and axis-cadence improvements and adds a
local upper-center visibility guard and bounded joint cell/arrow repair. M2 now
measures the last eight same-hand onset groups within 1.5 seconds, requiring
four groups and weighting stacked notes fractionally. All eligible zero events
remain in the denominator. Its fixed versioned human reference uses the same
51 accepted curated maps and nine individually named skips, with <=3% pooled
and equal-map trigger budgets. The historical rise-only M2 remains explicitly
separate; its units are not interchangeable with the new score.

Final verification on the WSL CPU environment, with system site packages
disabled, passed **1,788 tests**, with ten opt-in comparisons deselected.
Independent metric, solver and delivery-harness reviews passed. All 158 captured
source/reference/test/tool hashes remained unchanged through the full suite and
fresh generation. No GPU inference, training, dependency changes or release ran.

Twenty fresh charts were generated from the frozen final source/model inputs:
five songs, each at app settings **5 / 6 / 7 / 8**. The existing package composer
labels those charts **Easy / Normal / Hard / Expert**, respectively; these are
app density settings, not community star ratings. No comparison variants or
A/B assignments are included.

| Song | Setting 5 notes | Setting 6 notes | Setting 7 notes | Setting 8 notes |
| --- | ---: | ---: | ---: | ---: |
| Night raid with a dragon | 917 | 1,059 | 1,381 | 1,567 |
| BWB - Break the Horizon | 1,383 | 1,699 | 1,994 | 2,312 |
| BWB - No Sleep | 572 | 705 | 845 | 985 |
| Lola Blanc - Angry Too | 684 | 789 | 898 | 1,071 |
| Bunker Machen Laut | 776 | 882 | 1,241 | 1,413 |

The independent serialized audit covers all **23,173 colored notes** and both
primary/final speed-cap allowances per note. There are zero hard crossing or
preparation findings, clearance/flow findings, serialized speed violations or
unchecked speed transitions. Note identities, onset times, hands, dot mask and
counts are preserved through primary repair. Exported object audits cover
1,411 arcs, 1,128 walls and 570 bombs, with zero object rejections. These samples
contain no chains; chain-positive coverage remains synthetic. Per-chart CPU
generation took 55.3–354.3 seconds on the shared runtime.

All named focus windows have zero new-M2 visibility flags at every setting.
In particular, Night raid 74–78 s at setting 8 has **0/36 eligible flags**, five
central-top notes and a maximum consecutive top-row run of one note per hand.
Break the Horizon 99.5–109.5 s and 110–114 s also have zero local visibility flags
at settings 5–8. Low-density windows without four recent same-hand onsets have
no eligible M2 event; zero flags there do not establish general visibility.

Visibility is a soft rule. Final maps retain five original above-cutoff events
and eight explicitly recorded mild new residuals: Horizon 7 has one, Horizon 8
two, Angry Too 6 one, and Bunker 6 four. Each new residual began at/below the
human cutoff, remains within one onset-group occupancy quantum above it, and
fits the per-hand <=3% eligible-event budget. The largest actual new-residual
rate is 4/295 (1.36%). Existing above-cutoff tails cannot worsen; no new residual
is introduced by protected final expansions. Metric cutoffs and base allowances
remain unchanged. Exact times, baselines, severities, ceilings and denominators
are recorded in the audit rather than hidden in inflated acceptance limits.

The final source freeze is
`4fbbd647c42508c4062b755d9154de21a4b2663ab5bda6a6790b3eca99bec2f2`.
The complete serialized audit SHA-256 is
`0367c263d8ffe627752c819720cbb7a59918c9ba4ff38855b05357e87d744513`.
The final CRC-verified folder archive contains 36 members, totals 27,398,410
bytes and has SHA-256
`4832af19a4a9fe7f6d020a7de5144c5aac66da1eb6f1f7d0901a3ec976f7e8d1`.
The accepted run is `final-visibility-maps-20261108-attempt2`; the first failed
pilot and all historical playtest artifacts remain preserved separately.
Native Windows execution and headset comfort remain unverified. No maps were
exported to the user's Beat Saber library.

[Final five-song map ZIP](../../Data/training/evaluate_beats/results/final-visibility-maps-20261108-attempt2/final-maps/InfernoSaber%20final%20maps.zip)
· [Setting guide](../../Data/training/evaluate_beats/results/final-visibility-maps-20261108-attempt2/final-maps/README.md)
· [Compact audit summary](../../Data/training/evaluate_beats/results/final-visibility-maps-20261108-attempt2/final-audit-summary.json)
· [Implementation ledger](../.superpowers/sdd/2026-11-08-final-visibility/progress.md)


## 2026-11-09 — exact repeated-position follow-up

The default priority policy now performs one guarded chronological pass after
calibrated repair. An exact consecutive same-hand cell repeat proposes one cell
along the current arrow's cut, using vertical motion for diagonal arrows and
horizontal motion for pure left/right arrows. Destinations stay in that hand's
3×3 area. A safe top-row destination is accepted with 50% probability. Existing
speed, flow, clearance, reach, path and calibrated local visibility/priority
checks may veto the proposal. Dot notes, simultaneous same-hand groups and
protected retained notes remain intact; arrows, timing and note count stay fixed.
The pass is reported as `repeat_position_changed`.

Test-first implementation and independent focused review passed. The final CPU
suite passed **1,814 tests**, with ten opt-in comparisons deselected. The new
26-case focused module covers all eight arrows, per-hand bounds, the top-row
coin flip, live predecessors, stack protection, collisions, speed-guard routing,
real visibility rejection and integration before final audit. The production
and test hashes remained unchanged throughout final validation.

One fresh single-policy Angry Too generation at setting 8 produced **1,071
notes** in 118.9 seconds. The primary pass moved **133 notes**; the protected
final pass moved none. Primary/final audits found zero hard crossing or reach
findings, zero clearance/flow findings, zero M2 flags or mild M2 exceptions.
Note identities, onsets, hands and dot masks were preserved. Both v2 and v3
serializer round trips and endpoint/anchor checks passed. No library export or
new A/B pack was made. The earlier delivered 20-chart ZIP remains byte-identical;
this addition applies to subsequent generations. Headset validation is pending.

[Implementation and review](../.superpowers/sdd/2026-11-09-repeat-positions/progress.md)
· [Fresh generation evidence](../../Data/training/evaluate_beats/results/repeat-positions-20261109-attempt2/repeat-validation.json)


## 2026-11-09 — regenerated final five-song maps with repeat separation

At the player's explicit request, all five sample songs were freshly generated
at app settings **5/6/7/8**, with the repeated-position pass active. This run
contains **20 charts / 23,173 colored notes** and **3,118 guarded repeat-position
moves**, with a positive move count in every chart and no protected-final moves.
The earlier ZIP and generation artifacts remain preserved. The new archive is
the updated delivery; there are no A/B variants or library exports.

The existing reviewed single-policy harness ran three CPU workers, verified
current-run completion receipts and audited every serialized chart before
atomic publication. Root independently parsed all twenty audit rows and checked
identity/timing/hand/dot/count preservation, zero hard reach/crossing findings,
zero clearance/flow findings, zero serialized speed violations or unchecked
transitions, both sets of 23,173 per-note speed allowances, and exact per-hand
visibility acceptance budgets. Eight explicit mild primary M2 exceptions remain
within the existing soft policy; protected expansions introduce none. All 24
named focus windows have zero M2 flags. Object checks cover 1,629 arcs, 1,185
walls and 572 bombs, with no rejected objects; these samples contain no chains.

Production and repeat-test bytes match the unchanged **1,814-passing-test** CPU
suite (ten opt-in comparisons excluded). No source, model, reference, framework
or calibration changes were made for this regeneration. Source freeze SHA-256:
`e435ba491c24e6e63ff960cc3da11db5dc1fd49938a3db9c96837ac6dab3eac6`.
Complete serialized audit SHA-256:
`f06cb27272ca3c21fd9dd8e543e10c24951dbe5f7dfaa42de5bf439789eb222b`.

The CRC-verified updated bundle contains five playable folders and the setting
guide, totals **27,402,645 bytes**, and has SHA-256
`8096e2991c50742cf05ba92a65308099e1fad80ab6805b49f7e7c90c09da8577`.
Easy/Normal/Hard/Expert correspond to requested app settings 5/6/7/8. Native
Windows runtime and headset comfort remain unverified; CPU export and package
checks establish the artifact's validity, not player approval.

[Updated five-song ZIP](../../Data/training/evaluate_beats/results/final-repeat-maps-20261109/final-maps/InfernoSaber%20final%20maps.zip)
· [Setting guide](../../Data/training/evaluate_beats/results/final-repeat-maps-20261109/final-maps/README.md)
· [Audit summary](../../Data/training/evaluate_beats/results/final-repeat-maps-20261109/final-audit-summary.json)
· [Regeneration ledger](../.superpowers/sdd/2026-11-09-regenerate-final-maps/progress.md)

## 2026-11-13 — batched multi-difficulty decode timing attribution

Multi-difficulty v2 generation now shares one prepared recording and one
lockstep decode per song (`generate_song_group`, driven by `process_song`).
Per-record `elapsed_seconds`, per-variant runtime `generation_seconds`, and
per-stage `elapsed_seconds` in batched runs are amortized even shares of the
shared call — they sum to at most the real wall time rather than each variant
bracketing the whole loop. Interpret future profiling comparisons against
pre-batching runs accordingly.

## 2026-12-04 — center view and hand coordination calibration

The WSL CPU calibration generated Night raid with a dragon, BWB - Break the
Horizon, BWB - No Sleep, Lola Blanc - Angry Too, and Bunker Machen Laut at
settings 5–8. Each row below completed all 20 maps with no decoder failures
or Beat Saber library export. These are realized NPS bands; a dash is an
uncovered band. The direction weight was 1.0 in every arm.

| Arm | Median doubles, 3–5 / 5–7 / 7+ NPS | Exported notes (vs. control) | Blocking center notes | Center drops (share of exported notes) |
|---|---|---:|---:|---:|
| Human reference | 19.9% / 17.1% / 15.2% | — | — | — |
| Control, center off | 8.7% / 10.9% / 12.6% | 29,042 | 940 | 0 |
| Center only, 0.4 s | 8.4% / 10.4% / 12.0% | 28,859 (−0.63%) | 0 | 231 (0.80%) |
| Center + margin 0.05 | — / 55.7% / 49.6% | 38,036 (+30.97%) | 0 | 318 (0.84%) |
| Center + margin 0.10 | — / 59.0% / 52.8% | 39,271 (+35.22%) | 0 | 321 (0.82%) |
| Center + margin 0.15 | — / — / 57.8% | 40,035 (+37.85%) | 0 | 333 (0.83%) |
| Center + margin 0.20 | — / — / 61.0% | 40,808 (+40.51%) | 0 | 340 (0.83%) |

All six arms had 25,470 postprocessed timing events. At margin 0.05 there
were 403 raw model promotions and 12,699 timing-fill promotion decisions
(before subsequent timing merges and repairs). An absolute margin is large
relative to both note-count probabilities on low-confidence fill frames.
No positive margin met the ±3 percentage-point target; 0.05 was the closest
and still overshot by 38.6 points in the 5–7 NPS band (one map) and 34.4 points
in the 7+ band (19 maps). The weight sweep was not run; timing margin 0 and
arrow weight 1 remain neutral.

The center-only guard moved 757 notes and dropped 231. Guard recovery dropped
7 more; final validation needed no emergency drops. All active arms cleared
serialized center cases but exceeded the 0.5% guard-drop cap. In a separate
four-chart diagnostic rerun of BWB - Break the Horizon, reach repair introduced
253 of the 329 cases that reached the center guard. Avoiding those cells during
reach repair is the next candidate; it was not part of this calibration.
The development branch still uses the 0.4 s rule; it has not met the release gate.

The two frozen flow fixtures reproduce the historical counters exactly with
center view disabled. With the rule active they have clean hard audits and
preserve their original protected-counter floors. Fast center counters go from
9/5 to 0/0; output notes go from 569/494 to 567/493; same-lane triples rise from
99/71 to 107/76. Reference distances rise from 6.9671/5.4271 to
7.5569/5.8804. The updated goldens capture that intentional tradeoff; these
checks do not establish player approval.

Local run receipts, per-band summaries and the exact serialized center check
are under `../devin-artifacts/vision-hands-20261204/runs/` on the development
machine. The human comparison uses the curated Standard difficulties; skips
are listed by package and difficulty in the calibration output.

## 2026-12-04 follow-up — center-view repair fencing

The attribution prediction above was confirmed. Reach, collision and the main
direction repair now share one onset snapshot that forbids moving any note
into a blocking center cell (`v2_forward_postprocessing.repair_notes`); the
pattern-flow style passes remain unfenced and the final guard still covers
their output and every other residual. Re-running the same five songs at
settings 5–8 with gap 0.4 s, margin 0 and weight 1.0 (arm `center-fenced`):

| Arm | Guard checked / moved / dropped | Drop share | Exported notes | Blocking center notes | Decode |
|---|---:|---:|---:|---:|---:|
| Center only, unfenced | 988 / 757 / 231 (+7 recovery) | 0.80% | 28,859 | 0 | 20/20 |
| Center fenced | 126 / 110 / 16 (+0 recovery) | 0.06% | 28,978 | 0 | 20/20 |
| Control, center off | — | 0 | 29,042 | 940 | 20/20 |

The guard-drop gate (≤0.5%) is now met with an order of magnitude to spare,
exported note count is within −0.22% of the center-off control, and maximum
forward-repair time per map halved (about 2.8 s to 1.36 s) because fewer
late cascades need recovery. The remaining 126 guard cases come chiefly from
the unfenced pattern-flow style passes; fencing those is optional future
polish, not a gate issue. Reach or collision repairs that can only escape
into a blocking center now report the residual instead, which is the
intended visibility-over-cleanup precedence.

The frozen flow fixtures keep clean hard audits and stay above both
protected floors. Compared with the pre-fence goldens, reference distances
improve (7.5569/5.8804 to 6.5716/5.6410) and fewer notes are dropped
(567/493 to 581/497). Same-lane triples rise further in heeartbeeat (76 to
102): center cells used to be escape columns that broke lane runs, so the
fence keeps more notes in their lane. That is the accepted cost of the
visibility rule. The goldens were regenerated after inspecting these
counters; automated checks do not establish player approval.

In this calibration, the density budget counted events: a promoted double
added a note without consuming additional budget. Human maps at matched NPS
used 5–12% fewer events per second with 1.21–1.32 notes per event versus
1.12–1.18 generated. The next calibration changes the budget and separately
tests whether model evidence can prevent the earlier fill overshoot.

## 2026-12-05 — notes budget and doubles calibration

Five December songs at settings 5–8, the same curated human corpus and
onset grouping as the December 4 comparison, gap 0.4 s, cut-axis weight 1.
The forward subdivision budget uses the same numeric threshold as before,
but counts notes. It covers the high-difficulty and ordinary density passes,
not structural fills. Suppression is recorded as skipped passes, not a
counterfactual midpoint total: a skipped pass does not compute its inserts.

At margin 0 (`nb00`), the revised budget reduced exported notes from 29,042
to 27,205 (−6.3%) versus the December control, and pooled onsets per second
from 6.26 to 5.84 (−6.7%). At the same center-view settings, the preceding
`center-fenced` result had 28,978 notes. The neutral notes budget suppressed
16 passes and is active in forward playability.

The 20 opt-in timing dumps recorded 15,473 raw model decisions and 14,013
actual fill count decisions. Median absolute `P2` was 0.1295 at raw events
and 0.00026 at fills. For a simulated margin of 0.05 on those frames, an
absolute floor of 0.20 preserved all 403 model promotions and admitted just
5 of 10,854 fill promotions. A ratio-only floor of 0.45 admitted 55 fill
promotions while keeping 401 raw promotions. The sweep used an absolute
`P2` floor of 0.20 and no ratio floor; it does not change natural doubles.

| Arm (margin) | 3–5 NPS doubles | 5–7 NPS doubles | 7+ NPS doubles | Exported notes | Actual promotions, raw / fill | Center drop share |
|---|---:|---:|---:|---:|---:|---:|
| Human median | 19.88% | 17.09% | 15.20% | — | — | — |
| Dec. 4 control | 8.70% | 10.94% | 12.59% | 29,042 | 0 / 0 | center off |
| `nb00` (0) | 6.25% | 11.79% | 14.09% | 27,205 | 0 / 0 | 0.110% |
| `nb05` (0.05) | 7.84% | 13.31% | 15.19% | 27,193 | 403 / 5 | 0.103% |
| `nb10` (0.10) | 9.70% | 14.30% | 17.11% | 26,832 | 841 / 6 | 0.086% |
| `nb15` (0.15) | 10.92% | 15.31% | 18.09% | 26,753 | 1,168 / 11 | 0.097% |
| `nb20` (0.20) | 12.56% | 17.71% | 18.37% | 26,885 | 1,403 / 12 | 0.097% |

All 100 charts across the five notes-budget arms decoded. Serialized center,
direction and overlap audits were clean, with no final hard-audit drops.
The center guard and recovery drops remained under 0.5% in every arm.

| Arm | Change in notes by observed NPS band (3–5 / 5–7 / 7+) | Change on the same charts, grouped by control NPS band |
|---|---:|---:|
| `nb00` | +961 / +3,264 / −6,062 | −10 / −277 / −1,550 |
| `nb05` | +995 / +1,902 / −4,746 | −4 / −220 / −1,625 |
| `nb10` | +981 / +2,542 / −5,733 | +21 / −120 / −2,111 |
| `nb15` | +1,011 / +2,337 / −5,637 | +28 / −97 / −2,220 |
| `nb20` | +1,035 / +2,355 / −5,547 | +33 / −48 / −2,142 |

Charts moved into lower bands as they thinned: the control had 1/8/11
charts in the three bands, versus 2/10/8 at margin 0 and 2/9/9 at positive
margins. Observed-band totals therefore rose in the lower bands despite
fewer notes overall. The paired column distinguishes that migration from
actual note changes on the same charts.

**Decision: no promotion default.** No arm met the ±3 percentage point
target in all bands. `nb20` had the smallest worst-band miss, but the
3–5 NPS median still missed by 7.32 points (only two generated charts),
the 7+ band overshot by 3.17 points, and the matched 3–5 NPS chart gained
33 notes. Margin and both evidence floors stay at 0, cut-axis weight stays
at 1, and the cut-axis sweep remains blocked. No hand balancing was added.
Automated checks do not establish player approval.

WSL CPU verification passed 2,245 non-comparison tests and both frozen
flow-signature comparisons on the calibration revision. After the review fixes
for resolved search mode, ratio gating on empty evidence and empty probe dumps,
282 targeted timing and generation tests passed. No goldens changed.

Local receipts, skips from the human corpus, exact metrics and probability
deciles are in `../devin-artifacts/vision-hands-20261204/` under
`runs/nb*/`, `nb-reference.json` and `gate-evidence.md`.

## 2026-12-05 — accent doubles and shared fast swings calibration

The paired experiment used the same five December songs, fresh neutral controls,
gap 0.4 s, margin 0, cut-axis weight 1, and library export disabled. Settings
5–8 produced 20 charts per high-speed arm; settings 3–4 produced 10 charts per
low-speed arm. The `.08` fraction was bracketed once by `.04` and `.12` after it
missed. All ZIPs opened, every expected chart decoded with nonzero notes, and
the minute-scale arm times are consistent with the existing harness: `nb00`
also took 65.0 s because each song's difficulties share one batched decode.

Counting follows the pinned coordination probe: 20 ms onset groups, exact
two-hand pairs within 1 µs, no dots or stacks in movement comparisons, and a
0.20 s preceding same-hand gap for fast pairs. Shared-onset shares below are
chart medians, matching the earlier doubles calibration; pooled values are in
the machine-readable evidence. Comparisons use the fresh `ab-control`, not the
December `nb00` build.

### Timing lever

| Arm | Promoted / unserved swaps | 3–5 NPS shared onsets | 5–7 NPS | 7+ NPS |
|---|---:|---:|---:|---:|
| Human median | — | 19.9% | 17.1% | 15.2% |
| `ab-control` | 0 / 0 | 6.5% | 11.7% | 13.9% |
| `ab-accent04` | 676 / 1,213 | 9.2% | 14.5% | 19.0% |
| `ab-accent08` | 834 / 1,055 | 11.1% | 16.0% | 19.5% |
| `ab-accent12` | 834 / 1,055 | 10.8% | 16.0% | 20.0% |
| `ab-combined08` | 834 / 1,055 | 11.2% | 16.5% | 19.4% |

The exchange conserved timing notes exactly in every active arm (26,973 before
and after across the 20 high-speed charts). Fractions `.08` and `.12` produced
identical swap counts: the donor/protection constraints, not the configured
cap, already bind at `.08`. Exact versus split two-note two-hand groups by
observed band were:

| Arm | 3–5 exact / split | 5–7 exact / split | 7+ exact / split |
|---|---:|---:|---:|
| `ab-control` | 104 / 1 | 1,207 / 31 | 1,278 / 75 |
| `ab-accent04` | 142 / 2 | 1,442 / 28 | 1,585 / 64 |
| `ab-accent08` | 168 / 1 | 1,682 / 30 | 1,412 / 71 |
| `ab-accent12` | 165 / 3 | 1,528 / 27 | 1,640 / 63 |
| `ab-movement` | 98 / 4 | 1,232 / 36 | 1,329 / 78 |
| `ab-combined08` | 172 / 3 | 1,568 / 27 | 1,594 / 74 |
| `ab-control-low` | 144 / 0 | 260 / 6 | — |
| `ab-combined08-low` | 339 / 1 | 336 / 5 | — |

No accent fraction met the ±3-point chart-median target in the measurable
bands: the 5–7 band was inside the target, but 7+ overshot human by +3.8,
+4.3 and +4.9 points at `.04`, `.08` and `.12` respectively. On the pooled
statistic the 7+ arms were inside the human band, but that does not change the
release outcome because the low-speed coverage and paired-density gates below
still fail.

The low-speed extension is insufficient for a 3–5 NPS default decision:
`ab-control-low` contributed only 6 measured 3–5 NPS charts across 4 songs,
short of the required 10 charts across 5 songs. In that insufficient sample,
the combined low-speed arm's chart-median shared-onset share was 7.3% versus
19.9% human. Out-of-band charts were not counted as evidence.

### Movement lever

At 7+ NPS, the human chart-level upper quartile for same-vertical fast doubles
was 50.0%. The principal gate is the chart-median share among directed exact
fast doubles:

| Arm | Fast directed doubles | Both up / both down | Same-vertical chart median | Same-vertical rate/min |
|---|---:|---:|---:|---:|
| Human | 861 | 151 / 113 | 35.4% | 6.31 |
| `ab-control` | 508 | 54 / 46 | 19.1% | 3.90 |
| `ab-movement` | 521 | 58 / 62 | 20.2% | 4.68 |
| `ab-accent08` | 604 | 62 / 54 | 17.4% | 5.07 |
| `ab-combined08` | 615 | 74 / 72 | 23.3% | 5.69 |

Versus the same timing lattice, movement alone lifted the 7+ chart median by
only 1.1 points, short of the required 3. With accent doubles it lifted the
median by 5.9 points and stayed far below the human upper quartile. Median
paired per-chart shifts were +4.1 and +3.7 points respectively, so the
movement-only verdict is sensitive to whether the gate is read as a shift in
arm medians or as a paired median; the written gate uses the former. At 5–7
NPS the same-arm medians rose from 17.4% to 29.6% without accent and from
25.3% to 35.7% with accent. Exact same-arrow share did not improve at 7+:
human/control/movement/accent/combined medians were 38.5%, 24.7%, 23.5%,
24.9% and 24.7%.

The pass remains highly selective. In `ab-movement` it saw 849 eligible pairs,
with 193 already matched, 41 recut and 615 without a legal pair; 37 of the 41
recuts survived export. In `ab-combined08` it saw 1,036 eligible pairs, with
252 already matched, 64 recut and 720 without a legal pair; 58 of the 64
recuts survived export. The low-speed combined arm recut none.

### Density, safety and signatures

Paired exported-note changes, grouped by the corresponding control chart's
baseline NPS band (3–5 / 5–7 / 7+), were:

| Comparison | Paired note delta by baseline band |
|---|---:|
| `ab-accent04` − `ab-control` | +18 / +22 / +107 |
| `ab-accent08` − `ab-control` | +20 / −64 / +82 |
| `ab-accent12` − `ab-control` | +5 / 0 / +123 |
| `ab-movement` − `ab-control` | −2 / −30 / +18 |
| `ab-combined08` − `ab-control` | +12 / −23 / +105 |
| `ab-combined08-low` − `ab-control-low` | −30 / −14 / — |

Every high-speed active arm therefore misses the strict no-growth gate in at
least one baseline band, even when the whole-arm total is lower. All 140
generated charts decoded. Serialized center, same-hand flow, fast-counter and
overlap audits were zero in every arm. Center plus recovery drops remained far
below the 0.5% gate: 0.051% control, 0.059–0.077% high-speed active arms,
0.121% low control and 0.155% low combined. Final hard-audit drops were zero.

Positions and times are mechanism-invariant for the movement pass, but the
strict no-worse signature caveat is not cleanly satisfied. Paired 7+ median
shifts for movement alone were M1 lateral load +0.006, M3 divergence +0.011
and M4 interference +8.18 severity/minute; with accent they were +0.016,
+0.022 and +2.70. These are small and remain far below the human high-speed
interference scale, but they are not uniformly neutral.

**Decision: both levers stay opt-in and off.** `v2_accent_double_fraction`
stays 0 and `v2_shared_fast_swings` stays false. No combined `.04`/`.12` arm
was generated because no accent-only bracket qualified; `.08` already reaches
the mechanism's donor-limited swap count. There is no default activation, no
cut-axis unblocking, and no release push from this evidence. No fresh playtest
was performed in this round; automated validation is not player approval.

WSL CPU verification passed 2,287 non-comparison tests (12 deselected) and
both frozen flow-signature comparisons. Machine-readable metrics, per-band
tables, package paths and receipts are in
`../devin-artifacts/vision-hands-20261204/ab_analysis.json`,
`ab_analysis.md`, and `runs/ab-*/`.

## 2026-12-06 — output-density calibration (−15% NPS) and playtest verdict

Player verdict on the accent/shared-swing A/B playtest: the combined arm
(accent fraction .08 + shared fast swings) was **much better** than control.
That is player approval of the direction; the levers themselves remain
opt-in/off in code until the activation decision is taken explicitly, and the
automated gate failures from 2026-12-05 stand as documented context.

The same playtest reported the maps still too difficult overall. A
movement-demand comparison against the human corpus (same decode, per-gap
buckets) showed the cause is not raw hand speed — generated and human
position-movement demands match closely at every gap size. The measurable
differences are structural: at 7+ NPS the generated charts carry roughly 43%
more fast lateral cut stress (M1: 0.252 vs 0.176 median) and about double the
bimanual axis divergence (M3: 0.190 vs 0.094). Humans shift to vertical
cutting and parallel/mirrored hand axes under speed pressure; the generator
does not. Cross-hand interference (M4) is far lower than human, and same-direction
continuations never occur (strict reversal alternation; humans use them
sparingly at 0.2–0.4%). The structural direction problem is deferred to the
cut-axis/direction-shaping design cycle.

For the density complaint, probe arms measured the beat-intensity dial's
leverage on output NPS (settings 5–8, five songs): intensity 76 produced
output ratios 0.787–0.880 per setting versus the 90 baseline, intensity 62
ratios 0.732–0.767. The dial covers fills and — by design — scales the
movement-speed cap linearly with density.

**Change:** `v2_density_scale = 0.85` (new config key) scales the effective
beat intensity inside v2 forward generation only: the subdivision fill budget
and the speed cap both see the scaled intensity, replicating the measured
intensity-76 probe semantics. v1 legacy presets, search mode, and the
user-facing dial semantics are unchanged; scale 1.0 restores prior behavior
exactly.

Verification arm `ds085` (production defaults with the scale active,
otherwise identical to `ab-control`): output NPS ratios per setting 0.799 /
0.871 / 0.876 / 0.829 for settings 5/6/7/8 — **mean 0.844, a 15.6% reduction**,
on target. The nine unit tests that pinned exact pre-calibration speed-cap
values now pin `v2_density_scale = 1.` explicitly (they test cap mechanics,
not the calibration); a new test pins the density-scale/cap coupling itself.

WSL CPU verification and receipts: `runs/ds085/`, `runs/di76/`, `runs/di62/`,
`movement_demand.json` and `intensity_probe_nps.json` under
`../devin-artifacts/vision-hands-20261204/`.

**Activation (2026-12-06, player-approved).** The playtest of `ds085comb` —
accent fraction .08 + shared fast swings on top of the density scale — was
approved as the production feel ("DS feels right"). Both levers are therefore
now on by default: `v2_accent_double_fraction = .08` and
`v2_shared_fast_swings = True`. Context that stands: the 2026-12-05 automated
gates formally failed (high-speed shared-onset overshoot, movement-only lift
below +3, paired note growth in some baseline bands, insufficient low-speed
coverage). The density calibration makes the note-growth concern moot in
practice — the `ds085comb` arm measures 0.80–0.89 of pre-scale control NPS per
setting with zero flow/fast-counter/overlap audit residuals across all 20
decoded charts — and the player verdict is the arbiter the gates feed into.
Low-speed maps are barely affected by either lever (no recuts and few
promotions below 5 NPS in measurement), so the coverage gap carries little
risk. The structural direction findings (fast lateral stress, bimanual
divergence) remained open work for the cut-axis design cycle addressed next.

## 2026-12-06 — AX cut-axis and vertical-first playtest activation

**Player verdict and activation.** The merged AX playtest was approved as the
production feel ("ax is perfect"). The player considered that an even stricter
direction preference might work, but explicitly chose to keep exactly AX for
now and asked for it to be pushed. Production v2 forward defaults are therefore
`v2_arrow_cross_axis_weight = .8`, `v2_arrow_pair_window_seconds = .25`, and
`v2_arrow_direction_family_weights = (.7, .45)`: vertical cardinals keep weight
1, diagonals .7 and horizontal cardinals .45, applied softly before cross-axis
coupling and selection. Density `.85`, accent doubles `.08`, shared fast swings,
timing selection, hand assignment, safety repair and package formats remain the
approved DS behavior.

**Scope.** The family preference is inactive in v1, search, Single Mode and
playability-disabled generation; v1 never reads either arrow-shaping setting.
The pre-existing cross-axis coupling keeps its documented decode-level semantics
across v2 note-postprocessing modes. The preference preserves directed probability
mass, dot mass, zero-probability directions, RNG draw count and the approach
prior's confidence test on original model scores; later repair and validation
remain authoritative.

**Merged playtest evidence.** At the player's request the final candidate skipped
separate coupling-only and preference-only arms. Five songs were generated at app
settings 5/6/7/8 with DS plus the combined AX arrow settings and installed as
mapper `InfernoSaber AX` beside the DS control. All 20 charts decoded; center-view,
same-hand flow, fast-counter and overlap audit counts were zero. On Hard/Expert,
fast directed arrivals were 4192/6534 vertical (64.1%) in AX versus 3790/6457
(58.7%) in DS, with 23480 AX notes versus 23479 DS notes across all 20 charts.
Runtime RNGs were unseeded, so this evidence validates the configuration rather
than a reproducible paired chart realization; the reduced arm matrix and seeded
pairing from the original design remain intentionally unrun.

**Production-default smoke.** After activation, a fresh CPU generation of
`BWB - No Sleep` at settings 5/6/7/8 used the resolved defaults with no harness
arrow overrides. The run completed one four-difficulty package with zero failures;
all four charts decoded, `arrow_direction_family_weights` was `[.7, .45]` in every
variant, and flow/fast-counter/overlap audit counts were zero (notes: 591 Easy,
679 Normal, 764 Hard, 960 Expert; weighted cross-axis events: 244/312/286/540).

**Verification.** Focused generation/runtime/shared-swing tests plus the
flow-signature comparison selection: **141 passed**. Full CPU suite:
**2298 passed, 12 opt-in comparison tests deselected**. The ten pipeline-v2
corpus/model comparison tests remain opt-in and were not run. GPU execution,
model retraining and any stricter direction calibration remain unverified.

## 2026-12-10 - fast horizontal ban in dense v2 passages

**AX probe.** The 20 installed AX playtest charts contain 23,480 colored notes
and 1,277 horizontal cuts. This read-only cross-check matched the independent
classifier at all three percentiles:

| Percentile | Dense horizontal cuts | Share of all notes | Worst chart share |
| --- | ---: | ---: | ---: |
| 50 | 615 | 2.62% | 7.3% |
| 60 | 475 | 2.02% | 7.3% |
| 75 | 278 | 1.18% | 3.2% |

**Seeded verification.** WSL CPU generation ran the same five songs at
settings 5-8 with the current AX defaults and identical per-chart RNG seeds.
The only setting difference was percentile 100 (control) versus 50
(candidate). All 20 pairs matched before repair, including note IDs, times,
hands, cells and directions, as well as decode counts, onset-snap summaries
and intro-floor drops. All 40 exported charts decoded and passed the
center-view, same-hand flow, fast-counter and overlap audits. The output
reports confirmed that the control never built a profile and the candidate
used percentile 50 on every chart.

Candidate note counts as a percentage of the paired AX control (also the
NPS ratio for the same song duration):

| Song | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Night raid with a dragon | 98.81% | 100.00% | 100.00% | 99.84% |
| BWB - Break the Horizon | 100.00% | 99.94% | 99.86% | 100.32% |
| BWB - No Sleep | 100.17% | 100.45% | 100.13% | 99.76% |
| Lola Blanc - Angry Too | 100.00% | 100.09% | 100.00% | 99.84% |
| Bunker Machen Laut | 99.59% | 100.00% | 99.89% | 100.17% |
| Mean of paired ratios | 99.71% | 100.10% | 99.98% | 99.99% |

**Density gate: pass.** All individual ratios were within 3%. Mean chart
NPS was 5.2482 (control) versus 5.2462 (candidate), a 0.04% decrease, and
pooled note counts were 22,237 versus 22,228. The early pass seeded 184
dense horizontals and made 1,164 edits including flow repairs to successors;
342 edits moved the note to a different cell and four attempts were deferred.
Of the 184 originally flagged notes, 178 survived with a nonhorizontal cut;
six were removed by the existing overlap pass, including two the control
also dropped. There were no early drops, no hard-direction drops attributed
to a dense horizontal, no copy rejections attributed to this rule, and no
final-net drops or frozen-profile residuals.

**Profile drift and runtime.** An independent profile rebuilt from exported
notes found 541 dense horizontals in the control and 14 in the candidate.
All 14 were on Lola Blanc - Angry Too at setting 6 (1.31% of its notes):
the rebuilt cutoff fell from 11 to 10 BPS after repair. They were not dense
under the frozen profile used in generation. The two CPU generation arms
ran in 117.9 s and 127.5 s, respectively; aggregate forward repair took
7.83 s and 7.48 s, and candidate profile builds took 8.2 ms total. These are
single-run timings, not a performance benchmark.

**Verification and release boundary.** The full CPU suite passed (2,332
passed, 12 opt-in comparisons deselected); both frozen flow-signature
comparisons passed unchanged. The paired captures and JSON report are under
`../devin-artifacts/vision-hands-20261204/runs/fh050-seeded/` and
`../devin-artifacts/vision-hands-20261204/runs/fh100-seeded/`.
This is automated evidence, not player approval. No playtest packages were
installed and nothing was pushed or released.
