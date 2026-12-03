# Data catalog — recordings, telemetry, derived datasets, pinned names

Reference companion to `src/data_processing/AGENTS.md` (the structural map) and
`docs/refactor-data-pipelines.md` (the architecture). This page holds the
*inventory*: what the raw recordings contain, how their telemetry was
calibrated, which derived-dataset recipes exist, and what every `dload.lock`
pin is. Publishing mechanics: `docs/data-and-artifacts.md`.

## DREGON recording inventory

All recordings are **8-channel, 44.1 kHz**; motor telemetry rate ≈ 929 Hz.

| Split | Recording ID | Duration | `motors_measured` | `motors_command` | Notes |
|-------|-------------|----------|-------------------|------------------|-------|
| `in_flight_noise` | `free-flight_nosource_room1` | 71 s | ✓ | ✓ | pure drone noise |
| `in_flight_noise` | `free-flight_nosource_room2` | 82 s | — | ✓ | pure drone noise |
| `in_flight_noise` | `hovering_nosource_room2` | 45 s | — | ✓ | hovering |
| `in_flight_noise` | `updown_nosource_room2` | 54 s | — | ✓ | up-down manoeuvre |
| `in_flight_noise` | `rectangle_nosource_room2` | 44 s | — | ✓ | rectangle path |
| `in_flight_noise` | `spinning_nosource_room2` | 41 s | — | ✓ | spinning |
| `in_flight_source` | `free-flight_speech-low_room1` | 63 s | ✓ | ✓ | drone + co-recorded speech (low level) |
| `in_flight_source` | `free-flight_whitenoise-low_room1` | 65 s | ✓ | ✓ | drone + co-recorded whitenoise (low) |
| **`test`** | `free-flight_speech-high_room1` | 53 s | ✓ | ✓ | drone + co-recorded speech (high level) |
| **`test`** | `free-flight_whitenoise-high_room1` | 61 s | ✓ | ✓ | drone + co-recorded whitenoise (high) |
| **`test`** | `silent-flight_whitenoise-low_room1` | 78 s | — | — | no drone motors |
| `clean_source` | `clean_speech_*`, `clean_whitenoise_*`, `clean_chirps_*` | 1–10 s | — | — | isolated sources, no drone |
| `motor` | `motor_Motor{1-4}_{50,60,70,80,90}`, `motor_allMotors_70` | 25–45 s | — | — | individual/combined motor runs |

**`test` split (2026-10-14, paper real-data protocol).** The three `test`
recordings are held out: scored once at the end, never in a training stream or
a validation panel. `sources.dregon.TEST_RECORDING_IDS` is the guard key
(`mixing.load_noise_source_frames` and the `real_valid_panel` generator raise
on them). The published `DREGON-frames@261b09971c8a` predates the split: its
`meta.split` still reads `in_flight_source` (the two high flights) and
`noise_free` (silent flight), so select or exclude by `recording_id`, never by
`meta.split`. The `noise_free` split no longer exists in the builder.

### Telemetry tracks: `motors_command` vs `motors_measured`

Both are time-last `(4, M)` Series (4 rotors), carried as `tdseries`
`StampIndex`-backed Series (values `.data`, stamps `.tindex.abs_stamps`).

- **`motors_command`** — commanded RPS from the flight controller. Present in
  every recording with motor data. Two logging artefacts:
  - *Leading freeze*: the first N samples are stuck at a constant high value
    before the real command sequence begins. `sources.dregon.clean_command_spikes`
    zeros this (and median-filters along time). Already applied in the
    published `DREGON-frames`.
  - *Trailing freeze*: the last 45–1577 samples are stuck at a constant value —
    the logger stopped before the motors spun down. Landing is **not** visible
    in command values; never use raw command tail samples as ground truth.
- **`motors_measured`** — actual measured rotor speeds. Only in the five
  `free-flight_*_room1` recordings. Shows the real spindown during landing
  (drops to ~55–78 RPS in the last seconds before the trailing freeze). Used
  for in-flight window detection whenever present.

Published `*-frames` datasets are reduced to a single `rps` entry by
`frames.adapt_recording_frame`, which prefers `motors_measured`
(`frames.PUBLISHED_RPS_KEYS`, since 2026-08-05). On the five room1 recordings
that log it, both the label track and the in-flight detection are therefore the
measured one; every other recording falls back to the cleaned command, whose
trailing freeze is then not trimmed (end trim effectively 0 s). The raw
`motors_command_raw` block is kept alongside as the uncleaned counterpart.

### In-flight window (takeoff / landing trim)

All recordings begin with ~5–13 s of pre-takeoff/ramp-up. Computed with
`min_motor_rps: 30.0` (the recommended value; the loader default is 0 for
backward compatibility — always pass 30.0 for new datasets):

| Recording | trim_start | trim_end | inflight | detect key |
|-----------|-----------|---------|---------|-----------|
| free-flight_nosource_room1 | 9.4 s | 0.2 s | 59.8 s | measured |
| free-flight_nosource_room2 | 8.1 s | 0.0 s | 70.7 s | command |
| hovering_nosource_room2 | 7.2 s | 0.0 s | 32.8 s | command |
| updown_nosource_room2 | 5.7 s | 0.0 s | 41.6 s | command |
| rectangle_nosource_room2 | 7.6 s | 0.0 s | 33.4 s | command |
| spinning_nosource_room2 | 8.7 s | 0.0 s | 28.0 s | command |
| free-flight_speech-low_room1 | 9.8 s | 0.4 s | 50.7 s | measured |
| free-flight_speech-high_room1 | 8.6 s | 0.4 s | 42.9 s | measured |
| free-flight_whitenoise-low_room1 | 12.2 s | 0.4 s | 49.9 s | measured |
| free-flight_whitenoise-high_room1 | 9.8 s | 0.4 s | 47.5 s | measured |

Implementation: `mixing.find_inflight_window(tf, motor_key, min_motor_rps,
clean=…)`; `mixing.resolve_motor_tracks(tf)` → `(detect_key, rps_key,
needs_cleaning)` picks `motors_measured` for detection when present, else
`motors_command`. In the `sample-dir-v1` mixes the saved `rps.npy` comes from
`motors_command` (cleaner signal at the time those were cut).

## Michael's DJI Matrice 100 rig

Four recordings of the same airframe (DatCon `ACType|M100`), in two raw trees.
Telemetry (`Motor:Speed:*`, RPM) logs at ~29 Hz vs DREGON's ~929 Hz, so
`rps.npy` is shorter in the mixes; handled downstream via the per-sample
`motor_sample_rate`.

| | FLY124 / FLY125 | FLY103 / FLY108 |
|---|---|---|
| raw dataset | `recording_with_motor_speed` | `new-drone-noises` (`103_2.wav`, `108_2.wav` + DatCon CSVs) |
| channels | 8 (mic ring) | **1 (mono)**, no `mic_pos` |
| native rate | 44.1 kHz | 48 kHz |
| duration | 122 / 178 s | 106.5 / 99.4 s |
| log vs audio | log starts ~0.15 s early | log is ~2× longer than the audio |
| alignment path | legacy (crop the audio head) | **anchored** (`load_raw_aligned(..., anchor=True)`) |
| constants | `MICHAELS_FILES` (measured, WP13/WP14) | `MICHAELS_TEST_FILES` (measured 2026-08-24) |
| role | training (FLY125) / validation (FLY124) | **held-out TEST set** — no training derivation may root on it |
| published as | `michaels-frames` (derivable, `recipe_version 3`, carries `rps_refined`) | `michaels-test-frames` (derivable, pinned) |

Current shipped constants (`src/data_processing/sources/michaels.py`):

| recording | `time_offset` | `time_dilation` | `MICHAELS_RPS_SCALE` |
|---|---|---|---|
| FLY124 | −20.753813 | 1.001654644 | ×1.00698 (g = 0.698 % ± 0.069) |
| FLY125 | −26.337849 | 1.005178509 | ×1.00706 (g = 0.706 % ± 0.034) |
| FLY103 | −0.898263 | 1.011846126 | ×1.005251 (g = 0.525 % ± 0.028, 5 windows) |
| FLY108 | −0.394115 | 1.011957365 | ×1.005696 (g = 0.570 % ± 0.012, 4 windows) |

**Where the calibration is applied.** Inside `sources/michaels.py:load_raw_aligned`
(keyed by CSV stem via `rps_scale_for()`), so every consumer — the registry
builders that publish `michaels-frames`/`michaels-test-frames`,
`load_michaels_timeframes`, the `derivations.py` specs rooted on those frames,
the online-mix `kind: frames` source — is calibrated with no call-site change.
Recordings with no measured constant fall back to 1.0. **Not calibrated**: the
raw `Motor:Speed:*` columns published as the `motor_speed` block (the raw
counterpart of the canonical `rps`, like DREGON's `motors_command_raw`), and
anything that parses the CSV itself. Frame `meta` records `time_offset` /
`time_dilation` / `rps_scale` + a `provenance.calibration` note; frames
published before 2026-07-31 carry `rps_scale` 1.0.

### FLY124 / FLY125 calibration history (WP13 / WP14, 2026-07-31)

All three constants are measured against the label-free VK reconstruction
residual (referee + stages in `scripts/michaels_calib/calib.py`; write-up
`docs/experiments/rps-refine-precision.md` §§ WP13 (timing + model form) and
WP14 (rev/s magnitudes, refit)). They replaced the hand-tuned pair from
`notebooks/michael_data_analysis.ipynb` (offsets −20.84 / −26.51, dilations
1.001 / 1.0048, scales ×1.00839 / ×1.00690).

- **Timing was a dilation error on both**: the audio-optimal telemetry lag
  drifts linearly with time (+0.654 ms/s FLY124, +0.377 ms/s FLY125; R² 0.94 /
  0.92; residual RMS 2.9 / 4.5 ms vs 12.0 / 16.2 ms for a constant lag).
  Folded in via `time_dilation/(1−b)`, `time_offset − a/(1−b)` — the
  `fit_lag` algebra, which now lives in `scripts/michaels_calib/fit_new.py`
  (the original `fit.py` and the `run_sweep.py` driver were removed in the
  2026-08 script cleanup; git history keeps them).
- **Values were ~0.6 rev/s low at cruise.** Additive vs multiplicative is a
  statistical tie (per-rotor discriminator has no power: free-line R² ≈ 0.01,
  per-rotor spread 6–17× what either model predicts). Shipped as
  **multiplicative** because the frames cover warm-up/idle, where a scale
  vanishes as rps → 0 but an additive +0.6 rev/s would invent motion. WP14
  adds a second reason: the global gain is **degenerate with a sample-clock
  error** (`dilation − 1 ≈ εa − εt`, `g ≈ −εa − εr`), which is exactly
  multiplicative — a *label-for-this-audio* correction, not proof the ESC is
  miscalibrated. The same degeneracy backs the **global-only** model form: a
  clock error is common to all four rotors. Per-rotor constants are
  unidentifiable (between-rotor spread 0.099/0.051 < within-rotor scatter
  0.155/0.109) and a per-rotor lag is refuted three ways (WP14 §§ A–D).
- **Scale supersession (WP14).** The first shipped scales (×1.00839 / ×1.00690)
  came from a 2–4 window per-rotor mean that included the near-equal-speed
  twin rotors (LFront/RBack), which the audio cannot resolve; they disagreed by
  0.15 pp and FLY124's was 0.14 pp too high (+0.12 rev/s over-correction at
  cruise). Both are now one global fit per recording over all 13 cruise
  windows, non-twin rotors only, agreeing to 0.008 pp. Timing unchanged.
- **Validation** (`post` stage on the shipped constants, 13 cruise windows, no
  edge hits; job `python-b7e225`, old scales `python-0445f6`):

  | recording | n | resid lag mean / RMS / max | resid value offset mean | (old scales) |
  |---|---|---|---|---|
  | FLY124 | 4 | −2.92 / 3.40 / 4.29 ms | **−0.054 rev/s** | −0.178 rev/s |
  | FLY125 | 9 | +1.21 / 3.22 / 8.04 ms | **−0.009 rev/s** | +0.004 rev/s |

  Timing stays closed (residual lag RMS at the fit's own level, no drift); the
  value error is ≈ 0 on both (FLY124's residual fell 3.3×, ~1/10 of the
  0.56 rev/s the calibration removes). The −0.054 leftover exceeds the +0.004
  the refit projected because the estimators differ (refit: per-rotor offsets
  on non-twin rotors; this scan: one global offset over all four). Both are
  far inside the 0.175–0.213 rev/s per-window scatter.
- **Anything built from Michael's telemetry before 2026-07-31 is stale** —
  `beatvk-valid-raw`, `results/beatvk_vk_arms`, `DREGON-LM-V4-michaels*`, and
  any published FLY124 label-accuracy number.

### FLY103 / FLY108 — the held-out TEST recordings (2026-08-24)

Registry entry `michaels-test` (builder `michaels.build_test`), derivation
`michaels-test-frames` (derivable, not adopt-only — the builder *is* the
recipe; `recipe_version` 1 = the 2026-08 calibration). Pinned in `dload.lock`.

**Anchored alignment.** The legacy path uses `time_offset` only to decide how
much audio head to crop and then treats the log stamps as audio time — right
only because FLY124/FLY125's logs start ~0.15 s before their audio. FLY103/108's
logs start 50–78 s early, so they use the explicit model
`t_log = time_offset + t_audio / time_dilation`: the audio is never cropped, the
stamps become `(t_log − time_offset) · time_dilation`, and the row cut is
`wav_duration / time_dilation` of log time. Folding a measured
`lag(t) = a + b·t` gives `time_dilation / (1 − b)` and
`time_offset − a / time_dilation` (**not** the legacy `− a / (1 − b)`).

**Calibration, two stages (both done).**

1. `scripts/michaels_calib/coarse_align.py`: one STFT per recording, scored at
   the telemetry-predicted comb bins (`k · 2 · rps`, k = 1..10, cruise frames
   only), scanned over every feasible log offset; the global peak anchors five
   per-segment peaks and the line through them is the (offset, dilation) pair.
   Seeds: FLY103 −0.8915 s / 1.0119078, FLY108 −0.3956 s / 1.0119673;
   per-segment residual RMS 1.9 / 3.4 ms; whole-recording score +5.6 % / +6.1 %
   over the best single offset at dilation 1. Both agree on a **1.19 % clock
   dilation to five decimals** — 7× FLY125's and 20× FLY124's, a property of
   that recording session.
2. `scripts/michaels_calib/fit_new.py` (job `michaels-fit-new-6743bd`): the
   WP13/WP14 VK procedure on the coarse seed — `lag` per cruise window → the
   refined (offset, dilation); `val` at each window's best lag → the global
   multiplicative rev/s scale. Residual lag RMS 2.53 ms (5 windows) / 1.11 ms
   (4 windows); fine constants agree with the coarse pass to 7 ms offset and
   1e-4 dilation. The per-rotor `prot` stage is deliberately off: with one
   channel and rotor pairs 2.0 / 2.5 rev/s apart, an offset of the expected
   size walks one rotor into its neighbour and the VK solve stalls; WP14
   already settled what that stage decides.

**Content.** Over the audio span the telemetry calls FLY103 1.4 % ground /
12.7 % warm-up / 86.0 % cruise (89.8 s of cruise, mean 69.6 rev/s) and FLY108
6.8 % / 9.6 % / 83.6 % (81.6 s, mean 80.6 rev/s). FLY108's first 16 s window is
the takeoff ramp (per-rotor std 26.6 rev/s) and `fit_new.py` drops it.

## November 2026 motor recordings (`new_motor_data`)

FLY013, FLY018 and FLY022 pair DJI M100 telemetry with a separate ZOOM H1n
stereo WAV (48 kHz). The DAT is the original telemetry; the DatCon CSV is an
export, not an independent clock. All three CSVs contain the four
`Motor:Speed:{RFront,LFront,LBack,RBack}` fields in RPM. Do not align by file
duration or file modification time.

The rotor hubs stayed fixed relative to the microphone in all three November takes (project owner confirmation, 2026-11-30). This also applies to FLY022, for which the exact microphone coordinates are undocumented. FLY018 and FLY022 remain free-flight recordings.

`Clock:offsetTime` uses 85 million ticks per second. GPS UTC transitions in
FLY018 and FLY022 instead give 84.0025 and 84.0028 million ticks per elapsed
second. FLY013 has no valid GPS UTC; its WAV recorder date is in 2017.
FLY013 also has five false high-word increments in `Clock:Tick#`. Each inserts
50.529 s into `Clock:offsetTime`; the low 32 bits and onboard flight timer
continue normally. For CSV channels, apply `motor_dat.datcon_ticks` to the
**whole CSV clock column before slicing**, or use the reader's `DatCon` table.
Never interpolate over the apparent gaps or retime the audio to fill the log.

Use the **DAT motor-packet tick** for RPM: the CSV holds the latest decoded
speeds on its row clock, and switching rows does not imply a new measurement.
Matching the four RPM values reproduces all 15,453 / 27,788 / 32,456 populated
CSV rows (FLY013/018/022). The held packet is a median 34 / 29 / 29 ms older
than the row stamp. Native motor packets arrive about every 60 ms and retain
the spin-down beyond each CSV end. Both readers return a mapping of group
name to DataFrame, not one wide table: each stream retains its own samples.

```python
from data_processing.sources import raw_root
from data_processing.sources.new_motor_data import read_aligned_motor

dat = raw_root("new_motor_data") / "14_Nov" / "FLY018.dat"
log = read_aligned_motor(dat)        # read_motor_dat(dat) for the unaligned native ticks
list(log)                            # catalog without decoding every stream
rpm = log["Motor"]                   # includes RFront, LFront, LBack, RBack in RPM
imu = log["imu_atti_00"][["audio_s", "ax", "ay", "az"]]
gps = log["gps_glns_00"][["audio_s", "utc", "lat_deg", "lon_deg"]]
export = log["DatCon"]               # all columns of the sibling CSV on its own row clock
```

The native tables are read directly from the DAT on lookup. Bind a table to a
variable for repeated use. Each has the original `tick_raw`, unwrapped `tick`,
packet byte `offset` and `in_order` flag. `read_aligned_motor` adds `audio_s`
to every group, including the export. Of the 79–80 native groups per file,
18 use undocumented layouts: `log["record_<type>"]["payload"]` preserves the
original decoded bytes. No sensor meanings or interpolated values are invented.
The `DatCon` table is available only with a companion CSV; use it for derived
signals such as `IMU_ATTI(0):roll:C`. It retains the original `Clock:Tick#`
and `Clock:offsetTime` alongside the repaired row `tick`.

`audio_s = A + tick / f`, with zero at the first WAV sample. A spectral comb fit
provided the initial per-recording clock maps (`november_motor_clock.py`).
The final clocks below were selected against independent coupled Vold–Kalman
reconstructions (`november_vk_clock.py --gain comb`). FLY013's setup photo
shows bare motors: use shaft orders 84/98 there, and even orders 2–14 for the
propeller recordings. The WAV and measured RPM values are unchanged. Held-out
RMS measures timing consistency with the local VK residual minima, not with
an external trigger. [Protocol and results](experiments/rps-refine-precision.md#november-m100-does-the-vk-waveform-residual-support-the-acoustic-comb-clock).

| Recording | Selected map | A (s) | f (MHz) | WAV length (s) | Native motor span on WAV clock (s) | Held-out VK lag RMS (ms) |
|---|---|---:|---:|---:|---:|---:|
| FLY013 | VK | +29.096095 | 84.000817 | 624.539 | 34.106 to 611.181 | 2.02 |
| FLY018 | VK | −53.896370 | 84.000625 | 952.421 | −48.827 to 964.096 | 0.62 |
| FLY022 | retained comb | −273.865007 | 84.001237 | 907.016 | −268.746 to 922.179 | 2.31 |

Filter to `0 <= audio_s < wav_duration` for overlays. FLY013 has no motor
packets for the WAV's first 34.1 s or last 13.4 s. FLY018/022 have logs on
both sides of the WAV; a real packet gap stays a gap. For signals on the
export grid use `log["DatCon"]`. Prefer the native
`log["Motor"]` for rotor speeds, as shifting a CSV row cannot recover the
individual sensor's acquisition tick.

### November recording frames

`new_motor_data-frames@e766b6a9306b` is a `tdframe-v1` derivation of
`new_motor_data@6e2a87737456` (three recordings, three shards, 2.6 GiB).
Each sample is a whole recording: stereo `audio`, four native `rps` tracks
in rev/s, native packet groups under `dat`, and `dat_bytes`, the original
file including headers, checksums, padding and undecodable ranges. The CSVs
and photos stay in the raw parent; frame metadata records their hashes.
The publication readback compared all 15,840,752 native packets, every WAV
sample and all three embedded DAT SHA-256 hashes to that exact parent.

```python
from plots import explore
from data_processing.sources.november_frames import group_to_table, restore_dat

frame = explore.load_recording("new_motor_data-frames", "FLY018")
imu = group_to_table(frame, "imu_atti_00")  # native data, original row order, calibrated audio_s
restore_dat(frame, "FLY018-recovered.dat")  # verifies SHA-256 against the frame's metadata
```

## Derived dataset variants

Every variant is a frozen spec in `derivations.SPECS`; there are no creation
CLIs. `python scripts/derive.py list -v` prints them with notes and
fingerprints; `derive <NAME>` materializes one; `adopt <NAME> --commit` points a
derivation ref at an existing historical pin.

### DN-LM (DroneNoise-LibriMix) — Paper 1

Specs `DN-LM-train` / `DN-LM-valid` (generator `dn_lm`, derivable).

- Sources: LibriSpeech `train-clean-100` + `drone_audio/Binary_Drone_Audio/yes_drone`
  (the label-1 recordings; the raw tree's `*/unknown/` mixes ESC-50/WN/silence
  negatives, which the paper's DN-LM excluded).
- 1 s samples, 16 kHz mono, SNR −30…0 dB; inverse-distance attenuation.
- Split: 6480 train / 720 valid. No `rps` field.

### DREGON-LM V4 — current (multichannel)

Specs `DREGON-LM-V4-{train,valid}`, `DREGON-LM-V4-michaels-{train,valid}`,
`DREGON-LM-V4-michaels-valid-full` (generator `dregon_lm`, **adopt-only** — the
published bytes are the historical uploads; the generators reproduce the recipe
but the mixing RNG is not byte-stable across machines).

- `mode: "synthesized"` (train): noise chunks from the published frames
  datasets + LibriSpeech, mixed per channel. Per sample: `mixture.wav (T, 8)`,
  `vocals.wav`, `noise.wav`, `rps.npy (4, M)`, `meta.json`.
- `mode: "real_valid"` (valid): raw 8-channel clips from `in_flight_source`
  recordings, **no mixing**. `mixture.wav` = the raw recording, `rps.npy` =
  telemetry; no `vocals`/`noise` (no clean reference exists), so `eval.py`'s
  speech-enhancement metrics do not apply — RPS evaluation only.
  `params.max_non_overlapping: true` emits every non-overlapping clip of every
  in-flight window instead of `num_samples` random draws. With 8 s clips only
  ~15 non-overlapping clips exist across the 2 default recordings; larger
  `num_samples` overlaps (fine for RPS eval).
- Shared V4 knobs (`_V4_PARAMS`): 1 s train / 8 s valid, 16 kHz, SNR U[−30, 0],
  `speech_per_channel: independent`, `source_white_noise_prob: 0.3` (replaces
  speech with white noise as the *target source*; distinct from
  `white_noise_prob`, which adds WN on top of speech — use 0.2–0.4 for diversity
  training), `min_motor_rps: 30.0`.
- Noise pool of the michaels variants: DREGON `in_flight_noise` excluding
  `free-flight_nosource_room1` + Michael's `FLY125` for training; room1 +
  `FLY124` for validation (leakage split — keep it in online-mix policies too).

#### The noise-only twin (`DREGON-LM-V4-michaels-valid-full-nospeech`)

`DREGON-LM-V4-michaels-valid-full` is 37 real 8 s clips, 14 of which are not
rotor noise only: `free-flight_speech-low_room1` (7) and
`free-flight_whitenoise-low_room1` (7) play a loudspeaker into the room during
the flight. `real_valid` mode mixes nothing — `mixture` *is* the raw 8-mic
recording (`snr_range` / `source_white_noise_prob` are inert) — so that source
is acoustic and cannot be removed. The twin therefore **drops** those 14 clips:
it is the 23 `source_type: nosource` clips (`free-flight_nosource_room1` 8 +
FLY124 15), copied **byte for byte** by the `dregon_lm_subset` generator
(measured: max abs difference 0.0 on audio and `rps`, per-clip RMS ratio
1.000000; same clip order as the parent's samples 00014–00036; each row keeps
its parent id under `source_id`). Read it against the full set to price what
the speech costs — parts `real_nospeech` vs `real` in
`experiments.rps_bench.PARTS`, configs `conf/data/m3cur_s2_nospeech.yaml` vs
`conf/data/m3cur_s2.yaml`.

The subset is cut from the published bytes, **not** re-derived, because the
parent is a stale artifact: re-running its generator on today's pinned parents
moves the labels (DREGON `rps` by up to 16 rev/s, since `adapt_recording_frame`
prefers `motors_measured` while the parent was cut from `motors_command`) and
moves the FLY124 audio (the 2026-07-31 telemetry calibration changed the
alignment). A twin whose labels had moved would not be comparable.

### `rp-real-valid-v1` — the paper real-data validation panel (2026-10-14)

Spec `rp-real-valid-v1` (generator `real_valid_panel`, **derivable**, pin
`a73562cdd610`), the validation set of every `rp_*` run
(`docs/experiments/paper-real-protocol.md`, `conf/data/rp_real.yaml`). It
replaces `DREGON-LM-V4-michaels-valid-full` for that protocol only. 52 clips
of 8 s, 8 ch, 16 kHz, `sample-dir-v1` with a per-clip `meta.json`:

| clips | `dataset` | `source_type` | content | label |
|---|---|---|---|---|
| 0–7 | `dregon` | `nosource` | `free-flight_nosource_room1` | `motors_measured` |
| 8–14 | `dregon` | `loudspeaker` | `free-flight_speech-low_room1` | `motors_measured` |
| 15–21 | `dregon` | `loudspeaker` | `free-flight_whitenoise-low_room1` | `motors_measured` |
| 22–36 | `md2` | `nosource` | FLY124 raw | `rps` (calibrated) |
| 37–51 | `md2` | `mixed` | the clips 22–36 again, + LibriSpeech dev-clean: 37–44 at −5 dB, 45–51 at −20 dB | `rps` (calibrated) |

- Clip recipe = the frozen split's (`mixing.iter_real_valid_clips`, 8 s,
  `max_non_overlapping`, `min_motor_rps 0`, seed 43) on today's pinned
  frames. Measured against `DREGON-LM-V4-michaels-valid-full`: the 22 DREGON
  clips have byte-identical audio (same `start_time`s). Their labels changed
  from `motors_command` to `motors_measured` (old/new ≈ 0.999). FLY124 labels
  are the calibrated track: panel/published ratio 1.00000 on clip 30, frozen/new
  0.9931. The frozen FLY124 clips sit 86 ms later in the recording than the
  new ones (cross-correlation r ≥ 0.994), which is the calibration's time shift.
- `meta.json` keys (`derivations.REAL_VALID_PANEL_META_KEYS`): `recording_id`
  (the real recording, not unique per clip; `clip_index` is), `dataset`,
  `source_type`, `snr_db` (`null` unless mixed), `t_start_s` (seconds from the
  recording's audio start), `label_key`, `channels`, `sample_rate`,
  `duration_s`, `clip_index`, `speech_utterances` (8 dev-clean ids or `null`).
  `DregonLMFrameDataset` exposes them all as `frame["meta"]` (+ `channel` when
  flattened).
- Mixing: one distinct dev-clean utterance ≥ 8 s per (clip, channel), cut at
  a seeded offset (`default_rng(20261014)`). Source-to-noise SNR is computed over
  the whole 8-ch clip (`mix_at_source_to_noise_snr`, `per_channel=False`) with
  the online mixer's reference floor (0.02 rms → power 4e-4). No augmentation.
  The speech parent is the raw dload tree `librispeech-dev-clean`
  (`175724bf2911`, fetched by `downloaders.fetch_librispeech_dev_clean` from
  OpenSLR SLR12, md5-checked). No training stream uses it.

### Superseded variants

The V1/V2/V3/test recipes and the one-off `rps_*` probe sets are consumed as
plain pinned uploads and are **not** re-derived — `derivations.HISTORICAL_PINS`
(V1 mono, Paper 2 baseline; V2 motor combos; V3 per-channel mono; `test`
smoke recipe). Recipes are in git history (the deleted creation CLIs).

## Per-rotor telemetry rigs (rps only, no audio)

The public rotor-speed corpora of the rps-trajectory campaign. Every frame
carries `rps` (rev/s, dims `("rotor", "time")`) + `meta` and **no audio**;
registry entries are `modality="telemetry"` with a custom fetcher (no
publisher here offers a pinnable zenodo/HF/mendeley artifact), so the raw tree
materializes into `.cache/source_raw/<name>` and the builder IS the recipe.
`experiments.rps_traj.data.load_rig` reads them and permutes the rotor axis to
the mixer order `[RFront, LFront, LBack, RBack]` (`ROTOR_TO_MIXER`).

| Dataset | Rig | Flights | Airborne | Native rate | Speed source | Licence |
|---|---|---|---|---|---|---|
| `NeuroBEM-frames` | `neurobem_quad` (UZH RPG, 0.772 kg, agile) | 247 dropout-free segments over 95 flights (75.3 min recorded) | 2479 s | 400 Hz (4 segments of one flight: 164 Hz) | `esc_feedback` (betaflight blackbox, `mot k` rad/s ÷ 2π) | **none stated** — project page carries only a UZH copyright line + citation request |
| `Blackbird-frames` | `blackbird_quad` (MIT Blackbird) | **1 of the pinned 45** (209 s) — canonical host offline since ~2024 | 199 s | ~187 Hz event stamps | `tachometer` (custom optical motor encoders, RPM ÷ 60) | MIT (tooling only); data "released for research use" |
| `VID-frames` | `vid_m100` (DJI M100 + M3508, 4 flights) + `vid_m3508_bench` (4 single-motor bench runs, `n_rotors=1`, **not a campaign rig**) | 4 + 4 | 397 s (`vid_m100`) | ~930 Hz event stamps (MCU hardware clock) | `esc_feedback` (M3508/C620 CAN, rpm ÷ 60) | AGPL-3.0 (tools only); data "released for research use" |
| `NanoBench-frames` | `nanobench_cf21b` (Crazyflie 2.1 Brushless, 45 g) | 15 (750 s recorded; melon = test split) | 668 s | 100 Hz (exact grid) | `esc_feedback` (DSHOT eRPM ÷ 6 pole pairs, published as rad/s ÷ 2π) | **none** — no licence file, GitHub declares none (2026-09-15) |
| `PITCN-frames` | `pitcn_quad` (NYU ARPL `dragonfly17`, 0.25 kg) | 68 bags (61.4 min recorded) | 3345 s | 100 Hz (uniform) | `esc_feedback` (`/dragonfly17/motor_rpm` `float64[4] rpm` ÷ 60) | **none published**; releasing repos are GPL-3.0/MIT + citation request |

Access notes worth keeping (all verified 2026-09-15, full evidence in each
module's `PROVENANCE`):

- **Blackbird** — `blackbird-dataset.mit.edu` is NXDOMAIN, the legacy S3
  buckets return `AccessDenied`, and the 4.79 TB academic torrent contains
  only camera `.tar`/`.mp4` members (zero telemetry). The one recoverable
  flight (`clover/yawForward/maxSpeed5p0`) comes from a third-party mirror of
  the publisher's own CSV export. The other 44 flights of the pinned subset
  resolve with no code change the day MIT restores the host, so
  `recipe_version` stays 1 — the flight list *is* the recipe.
- **VID** — the publisher bundles D435 camera streams into every flight bag
  (5–17 GB each) and offers no telemetry-only variant, so the fetcher *streams*
  each bag over HTTP through its own rosbag1 reader and stores only the motor
  records (`data/VID/*.motors.npz`, 22 MB for 8 sequences).
- **PI-TCN** — both Drive links in the README are dead (HTTP 404, not a quota
  interstitial); the 68 original bags are fetched from the authors' follow-up
  repo `arplaboratory/long-horizon-dynamics` (`data.zip`).
- **NeuroBEM** — only `processed_data.zip` + `Flights.txt` are fetched (the
  zip is deleted after extraction); `raw_data/`, `pdf/`, `predictions/` are
  not. Four segments of `2021-02-18-16-43-54` are logged at 164 Hz, not 400:
  **group by `meta.system.native_rate_hz`**, never assume the nominal rate.

## Recording annotations

`drone-recording-annotations` is an index, not another copy of the waveforms.
Its key is **parent dataset, full parent manifest SHA, exact sample key**.
[`parents.json`](../src/data_processing/recording_annotations/parents.json)
freezes the active corpus. A separate `uni-cpu` footer census found 583,989
data keys and 21 `_meta` records in 65 parent versions. These are *not*
583,989 independent recordings: clips, channel files, remixes, simulations,
negative controls and logs are distinguished by provenance. A superseded
pin without its own index never inherits annotations by matching a filename.

**Fixed-throttle census (original recordings).** Across the 65 indexed parents,
608 original recording units qualify as `constant`, including documented fixed
commands with actual RPM drift. Count simultaneous microphones once; exclude
resampled copies, derivatives, digital mixtures, controls and simulations.
Sound physically recorded alongside the motors does **not** exclude a take.

| Source | Recording units | Explicitly drone-only |
|---|---:|---:|
| [DroneAudioSet](https://arxiv.org/abs/2510.15383), low/high in §3.2 and Table 2 | 560 | 56 |
| [DREGON](https://dregon.inria.fr/datasets/dregon/), one commanded shaft speed | 21 | 21 |
| SPCup19: AGH, Maverick, [NSS Chellamma](https://dregon.inria.fr/SPCup2019_egonoise/SPCUP19_NSS_Chellamma_documentation.pdf) | 16 | 15 |
| [AVQ](https://webspace.eecs.qmul.ac.uk/lin.wang/demo/avq_files/table.jpg), fixed throttle | 6 | 4 |
| [KU Leuven](https://arxiv.org/abs/2211.02690), fixed joystick setting with live speech | 3 | 0 |
| [Acoustic Sensing](https://doi.org/10.1109/ACCESS.2023.3253719), Table 2: `n121` constant 100%; `n122` dynamic | 1 | 1 |
| [Salford](https://doi.org/10.61782/fa.2023.0249), §3 Fig. 5: acoustically steady M3 hover; throttle not stated | 1 | 1 |
| **Total** | **608** | **98** |

For reproduction, filter `has_audio=True`, `provenance_kind="recording"`,
`speed_regime="constant"`. For DroneAudioSet group the three mic paths
by **all** publisher path fields except microphone identity, retaining the
`File1`–`File6` or `silence` suffix. The 1,680 qualifying files represent
560 segments in 80 experimental configurations (280 low, 280 high segments);
the number of motor starts is not documented. The other 48 original keys are
already grouped. No other dataset in the inventory established a qualifying run:
a current bin (ANU), an altitude hold (ChuMS), or an unmapped calibration
without released audio (D3SET) does not establish a fixed-throttle recording.

Release `drone-recording-annotations@497ea2c5828a` has 3,398 constant audio
entries, including 1,728 with `provenance_kind="recording"` before microphone
grouping. `ca-throttle-stage-f68c6e` verified that the new classifications
changed no waveform locator, estimated rotor speed, wind result or measurement.

**Opt-in continuous rotor tracks.** `drone-rotor-track-candidates@5c90fd52418a`
contains 1,728 `tdframe-v1` trajectory-only Frames for the same 608 original
recording groups (17 packs, 35,800,100 bytes; all keys and packs cold-verified).
These are experimental acoustic estimates, **not** independent tachometer
measurements. No audio, no replacement of supplied telemetry or `rps_acoustic`,
and no change to the default annotation pin. Fetch the exact version with
`dload pull drone-rotor-track-candidates --version 5c90fd52418a`. The sample
key is `<source dataset>/<exact source key>`. Rates (rev/s), anonymous track
IDs, estimated tolerances and a provenance mask share a clock; in
`rps_multiscale_provenance`, 0 = unknown, 1 = locally measured, 2 = supported by
a track or by its shaft-order calibration, 3 = interpolated, 4 = inactive.
Missing rates are NaN, not zero. Tolerances are not calibrated confidence
intervals. A populated rate with unknown harmonic order can still be wrong.
See the [multiscale evaluation](experiments/static-rig-profiles.md#whole-record-multiscale-trajectories).

To join a trajectory to its exact original Frame, the research artifact
`multiscale_reviewed_order_c7f73e94` also provides `review/source_shards.json`.
Pull that index, then the single corresponding `tracks/part-NNN.jsonl.gz`
and `receipts/part-NNN.json` via `scripts/r2sync.py pull`. No parent shard
is needed unless requesting audio:

```python
from data_processing.recording_annotations.trajectories import load_tracked_frame

f = load_tracked_frame("results/multiscale_reviewed_order_c7f73e94",
                       "AVQ", "S1_seq1", audio=False)
rates, provenance = f["rps_multiscale"], f["rps_multiscale_provenance"]
```

In the initial acoustic release (`e129e424098f`), 1,620 of the 583,708
audio-bearing keys met the earlier `constant` rule: 394 `resolved`, 1,023
`partial`, and 203 `unresolved`. The pass also examined potential plateaux
in mixed or undocumented runs. Across all
parents it accepted 94,570 individual rates in 53,704 time windows. Of
these, 1,621 windows on 389 keys resolve **four of four**; a four-rate window
on a six-rotor aircraft is partial and is not included in that count.
`ca-spectrum-final-proof-608e6b` checked every source key and every finite
rate. That release is
135,243,992 bytes on R2 (one gzip-compressed SQLite index per parent), with
no audio payload or change to a parent pin. `ca-publish-channel-316deb`
read back all 65 indexes and matched their staged SHA-256 digests.

The older `SPCUP19-egonoise` pack encodes ChuMS frequency axes and level
spectra under `audio`. These 144 arrays are **not** half-second recordings.
The index retains them as non-waveform products with links to their source;
134 keys in that pack contain actual audio, including the 72 individual
ChuMS microphone waveforms. The final correction removed the audio channel
count from the 144 spectra; it reused 64 index shards and added one 250,816-byte shard.

```python
from data_processing import recording_annotations as ra

idx = ra.open_release().index("DREGON-frames")
filters = {"relative_motion": "fixed", "rotor_activity": "single",
           "speed_supplied": "yes", "tach_status": ["resolved", "partial"]}
for row in idx.select(filters, limit=5):      # metadata only; no PCM download
    rec = idx.record(row["key"])              # evidence and per-window rates
    print(row["key"], rec["sound_content"], rec["evidence"]["blade_count"])
# Fetch an annotated Frame only when needed:
# f = ra.load_frame("DREGON-frames", key); f["meta"]["recording_conditions"]
```

Filters are ANDed across fields, ORed within a field. `unknown` means evidence
is insufficient; `not_applicable` means the question does not apply. Neither
means “no”. `has_audio` and `provenance_kind` separate acoustic observations
from flight logs or repeated representations. Existing parent pins, source
speed series, split restrictions and licences stay unchanged; this index
does not grant permission to redistribute a parent recording.

| Filter | What the value describes |
|---|---|
| `rig_mount` | Aircraft constrained on a stand, tethered, grounded, handheld or in free flight; not the location of the mic. |
| `speed_regime` | Operating regime. One stated fixed throttle, power or shaft-speed setting during the motor-on run counts as `constant`, even when the measured RPM drifts. Without such a protocol, use source or measurement evidence for steady, changing or mixed operation. A hover, a fixed airframe or a motor-current label alone is not a fixed throttle. |
| `propulsion`, `rotor_activity` | Propeller installed vs bare shaft; one, all, a subset or no active rotors. Counts are `n_active` and `n_rotors`, not hard-coded to four. |
| `relative_motion` | Motion of the **hubs relative to the microphones**. Onboard mics can be fixed in free flight. A nominal fixed-position external hover is not a rigid attachment. Inspect `role_motion` on multi-recorder Frames. |
| `speed_supplied` | Whether shaft speed is supplied, including run labels; `supplied_kind` distinguishes measurements, commands, nominal/run means and calibrated BPF. Current, throttle and PWM alone are not speed. Acoustic estimates do not change this field. |
| `sound_content` | Drone only, another source physically co-recorded, a digital mixture, both, or no drone. An outdoor sound digitally mixed into chamber audio does not move the recording outdoors. |
| `environment` | Actual acquisition room/field. Ordinary indoor, anechoic and semi-anechoic are distinct. |
| `blade_count` | Blades per active shaft. Four motors with two blades each is `2`, not `4` or `8`. Stacked propellers on a shaft count together. Check the evidence for an inferred stock fit. |
| `wind` | Significant microphone wind/downwash, not a weather-station reading. Inspect `role_wind` and the evidence; a short or high-pass-filtered clip can be unassessable. |

Two useful cross-checks on the filters:

- The [DREGON acquisition protocol](https://dregon.inria.fr/datasets/dregon/)
  says the airframe for `MotorX_YY.wav` was suspended on a nylon string and
  held still by hand. That is `tethered` with `relative_motion=fixed`, not
  `fixed_stand`. `YY` is a nominal **turns/s** label; no measured bench trace
  is supplied.
- [Yi et al., Fig. 1](https://arxiv.org/abs/2304.11708) shows two blades on
  each of the twelve photographed hubs of KAIST types A–C. A propeller fault
  shortens a blade by about 10%; the installed blade count stays two. The
  on-drone signal was recorded in an anechoic chamber and digitally mixed
  with outdoor noise. `Clockwise` and `CounterClockwise` denote commanded
  manoeuvres, not microphone channels.

`wind/1` measures low-frequency (23–188 Hz) broadband fluctuations after
masking tonal lines. It uses a microphone array to distinguish pressure
buffeting on a capsule from an acoustic source heard coherently across the
array. A positive channel covers at least 30% of the **assessed time**;
`wind_detail` gives the role, channels, view coverage and evidence mode.
On held-out AuDroK fly-pasts with the documented Mi4 low-frequency rise,
four of eight were flagged and four remained unknown; none was called calm.
None of 240 DREGON clean loudspeaker takes was flagged (198 below threshold,
42 unknown). The compact-array mode without a coherent reference has weaker
validation. Mono low-frequency rumble alone cannot certify wind; outdoor
weather is not a substitute. Verification jobs: `wind-final-fede03`,
`wind-exact-0c86df` on `uni-cpu`.

The full wind pass examined 90,793 audio roles in 88,577 indexed samples,
including 28 D3SET dual-recorder samples, three QMUL suspended/ground pairs
and all 7,200 DN-LM **noise** stems. The role-level verdicts were 283
significant, 128 mixed, 22,730 not significant and 67,652 unknown
(`ca-wind-coverage-459f37`). These counts exclude short unassessed clips and
are not counts of independent flights.

`rps_acoustic` and `rps_acoustic_uncertainty` are additional time-stamped
series in rev/s when a shaft rate is supported. Anonymous slots are **rate
ranks within each observation**, not identified front/rear motors. Read the
window boundaries, harmonic support, acceptance and uncertainty before using
one as a label. Overlapping lines cannot establish two identical rotors; an
unresolved slot is missing, not the rig average. Uncertainty measures acoustic
repeatability, not absolute clock accuracy. The original AVQ/DREGON
[long-window measurements](experiments/static-rig-profiles.md) document why a
single whole-take FFT can miss rotors on a drifting bench rig.

For example, `AVQ/S1_seq2` is `partial` over the whole take, yet 27 of its
60 windows resolve four simultaneous shaft rates. The first 0–2 s window
contains 79.80, 85.35, 88.85 and 97.15 rev/s, with repeatability tolerances
0.24, 0.17, 0.24 and 0.09 rev/s. These are **anonymous**, not motor IDs.
By contrast, the sole active shaft in `DREGON-frames/motor_Motor4_80` is
named `Motor4`; its 6.2–11.1 s window measures 79.617 rev/s, not the
nominal 80 printed on the file.

The acoustic pass proposes shaft families from peaks of long Hann FFTs,
using shorter views when a line drifts. A separate fit to whitened spectral
bands tests the proposed order against its multiples and submultiples.
Where a recording supplies independent shaft feedback, it can check a
candidate **after** the fit; a published nominal run speed can constrain its
scale. The fitted rate still comes from the audio. Each accepted window says
which check supported it; an assisted result is not a blind tachometer
benchmark. Native BPF estimates tuned against the audio (e.g. D3SET) are not
independent speed feedback.

## Additional rotor-acoustics recordings

Acquisition starts from the dload bucket, not from the upstream download
page. The 26 November inventory found 78 dataset names and 153 manifests.
`AuDroK@ea0e533e6ce4` already contains the seven original distributions
(3,501 files, 15.0 GiB); use it as the raw parent. Two superficially related
pins are not substitutes: `KAIST-rotating-acoustic` is a 3,010 RPM industrial
testbed, and `zenodo_drone_noises` holds the seven survey WAVs `n116`–`n122`,
their ZIP and Arrow copies. Neither contains the KAIST drone-fault study.
DREGON, AVQ, SPCup19 and DroneAudioSet are not re-ingested.

**Derivative overlap.** The pinned [DADS compilation](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples/blob/981b832c35b45a57518c989f0f79101adb4ae91f/README.md)
is not an independent holdout. Its positive file IDs `drone-1`–`1332` match
Al-Emadi's release; `1333`–`1365` are SPCup19; `1366`–`1370` are DREGON;
`1371`–`1535` are the [Salford originals](https://doi.org/10.17866/rd.salford.22133411.v3);
`1536`–`1591` are AuDroK Dresden Mic1. The remaining 162,000 half-second clips
are KAIST mic1 mixtures, including examples from its official test split.
These blocks were checked against source lengths and waveforms; not every
KAIST or Al-Emadi waveform was compared. Use the native releases and their
recording-level splits, not shuffled DADS clips.

New acoustic Frames preserve the released rate and microphone channels.
The three leading key components are URL-escaped **microphone placement /
operating condition / source subcategory**. The manifest identifies this
convention with `browse_key: placement/condition/subcategory/v1`: the
listening page can group recordings from shard footers without fetching the
Frames. Publish one Frame per continuous take, not per storage window. Put
simultaneous microphone files in documented channel order; preserve placement,
geometry, native clocks, per-channel valid spans and derived/reference roles.
Reading a single original waveform intact preserves its sample sequence. Across
source files, first establish take identity and gap-free chronology, then check
the waveform step and change in slope on **each** channel at the proposed seam
(`sources._common.clean_audio_seam`). A clean seam alone cannot establish order
or synchronize recorders. Keep uncertain joins, independent clips and clock
resets separate; never hide a join with a crossfade. Split evaluation by take,
not by microphone, excerpt or derivative.

**Production inventory.** The 15 pins below contain 327,691 Frames in
74.37 GiB of logical payload; 14 Chirocopter Frames contain logs only. Counts
include derivatives and controls, not just independent training examples.
`dload.lock` is authoritative for the exact versions.

| dload pin | Source coverage → Frames | Interpretation |
|---|---:|---|
| `D3SET-frames@2f9a85db202c` | 32 source groups + 27 derivative excerpts → 60 | [IntRoLab release](https://github.com/introlab/d3set/tree/b7f80cfbb1393ed490a8677cb1550ed95b076718), GPL-3.0. Twenty of 21 paired flights keep onboard and ground-array audio in one Frame; one misaligned array stays separate. Native motor, motion and GPS tracks retain their own time evidence, including unaligned rows. Each derivative identifies its parent and sample offset. |
| `AIRA-UAS-frames@ca182fba6b5c` | 21 full captures → 21 | [UNAM AIRA-UAS](https://calebrascon.info/AIRA-UAS/), CC0. Eight onboard channels, 48 kHz PCM32 preserved exactly in float64. The array mirror is acoustically indistinguishable; recording 6 retains explicit valid lengths for its two early-ending microphones. No telemetry was released. |
| `ANU-drone-motor-current-frames@7e6cdd6a83f8` | 11 motor-current settings + room control → 12 | [Zenodo 16196947](https://zenodo.org/records/16196947), CC BY 4.0. Each run retains all 32 channels; `mic_pos` uses the authors’ 30-position table with NaN for unused inputs 7 and 8. Current is a run setpoint. The 48 kHz rate is inferred from the acquisition protocol. |
| `AuDroK-frames@09c86c8685f0` | 3,500 source WAVs → 546 chamber takes + 56 Dresden flights | [Mobilithek](https://mobilithek.info/offers/605778370199691264), derived from the unchanged `AuDroK@ea0e533e6ce4`. Channels within a take retain their order and valid spans; publisher array sums are a separate signal. No redistribution licence granted: **project-internal only**. |
| `QMUL-insitu-aerial-frames@1ebd9ba6ed09` | 9 field WAVs + 5 author derivatives → 11 | [Zenodo 19925797](https://zenodo.org/records/19925797), CC BY 4.0. Three hover takes pair the suspended and ground microphones on separate native 48 kHz grids tied to a common producer cue. The ambient parts remain distinct; montages and denoised outputs are derivatives. |
| `QMUL-bird-drone-frames@35569b18618d` | 8 complete WAVs → 8 | [Zenodo 8403622](https://zenodo.org/records/8403622), CC BY 4.0. Six suspended 48 kHz hover takes, a drone-off control 1 m above the loudspeaker, and the 20 kHz playback source. The suspension length is nominally 2 m; [Wang et al.](https://doi.org/10.1111/2041-210X.14234) identify the third-party playback source. |
| `Hear-and-Avoid-frames@0ae57fd3fd98` | 82 array WAVs + 11 video audio streams → 93 | [DataverseNL v1](https://doi.org/10.34894/ARULTD), CC0. External general-aviation aircraft, not the paper’s onboard Bebop audio. Array captures are mono at 50 kHz; video sound is native stereo AAC decoded at 48 kHz. Flight/video IDs link devices without claiming sample synchronization. |
| `KAIST-drone-fault-frames@dc72a3f825fc` | 324,000 mic files → 318,743 unique mono waveforms | [Zenodo 7779574](https://zenodo.org/records/7779574), CC BY 4.0. Independent 0.5 s, 16 kHz mixtures of tethered-drone audio and campus noise. Identical pairs retain both file IDs; same mixing parameters do not establish stereo synchronization. Disputed labels are flagged. |
| `ICSV31-drone-anomaly-frames@4283d7085731` | 7,920 challenge clips → 7,920 | [KAIST challenge](https://github.com/ICSV31AIchallenge/ICSV31-AI-Challenge), CC BY-SA 4.0. Distinct 2 s mono 16 kHz remixes, **not independent drone recordings** from KAIST 2023. Original train/eval/test retained (5,400/1,080/1,440); challenge eval/test must not train challenge submissions. Shared segment content was found in a waveform probe; there is no exhaustive clip-to-parent mapping. |
| `KULeuven-UAV-egonoise-frames@ada893bc5216` | 3 whole RPM runs → 3 | [KU Leuven RDR v1.1](https://doi.org/10.48804/PZAVUC), CC BY-NC-SA 4.0. Each is one 17-channel, 44.1 kHz recording: twelve under-body microphones, four under-rotor references, then the external speech reference. Labels and geometry share the audio channel axis. RPM is a run average. |
| `IDMT-Berne-frames@7de75c07dfe0` | 163 distributed segments of 8 flights → 12 runs | [Zenodo 17525811](https://zenodo.org/records/17525811), CC BY 4.0. 81.5 minutes from an external eight-channel 48 kHz array. Each run retains original segment offsets, array-local `mic_pos`, and stamped `drone_pos`/`drone_doa`. Altitude is not measured. |
| `Chirocopter-frames@b3692a40cb4c` | 14 flight WAVs + 8 noise tests + 14 remaining log records → 36 | [Dryad](https://doi.org/10.5061/dryad.cf472n3) / [Zenodo](https://zenodo.org/records/4993744), CC0. Native 250 kHz mono. Each flight carries its aligned GPS, IMU and six motor command codes (not RPM); out-of-audio or unstamped rows remain in a separate log Frame. |
| `SDU-DroneBatArray-frames@e85db749c130` | 9 complete WAVs → 9 | [Zenodo 7329733](https://zenodo.org/records/7329733), CC BY 4.0. The bat, drone-noise, sonar and noise-floor recordings last 5–20 s at 300/375 kHz. The four-channel array has nominal 1.30 m vertical spacing; the 1 m test is mono. The per-file hardware high-pass setting is not specified. |
| `Salford-DroneNoise-frames@bfa82a593e97` | 18 nine-mic events + 2 single-mic hovers + 9 calibrations → 29 | [University of Salford Figshare v3](https://doi.org/10.17866/rd.salford.22133411.v3), CC BY 4.0. The external 50 kHz ground array is ordered M1–M9. The two M5-only events and the independent calibrations are not padded into nine microphones. |
| `UaVirBASE-frames@c68f403afed7` | 128 drone takes + 4 ambient takes → 132 | [Zenodo 15391924 v1.0](https://doi.org/10.5281/zenodo.15391924), CC BY 4.0. Eight synchronized 96 kHz channels from an external NTG-2 mast. Native PCM and the complete per-take JSON are preserved; weather and static pose annotations are not motor telemetry. [Acquisition paper](https://doi.org/10.3390/app15105378). |

The [listening page](explainers/harmonic-noise-datasets.qmd) reads these pins
by range. `dload pull` is not needed to listen.

Production range check (no cached audio or preview store): KU Leuven ch17
at 5000 rpm, 21.3–25.0 s, read 692,123 bytes in three HTTP 206 responses;
Salford hover M8, 3.3–6.2 s, read 617,544 bytes in three. Neither required a
whole shard or added a shard to the laptop’s dload cache.

The supervisor [recording survey](../writing/slides/2026-11-28_generator-week/_survey.qmd) counts only original drone sound: 1,518 recording groups from 20 datasets. One primary microphone stream supplies the time for each group. It excludes release copies, remixes and Hear and Avoid (crewed aircraft). The slide links a per-recording JSON index with the exact parent versions and keys. For reviewed labels, `review` records the previous value, evidence and source; the base Frame and telemetry stay unchanged. A steady acoustic pattern is not a measurement of each rotor's speed.

AuDroK's [separate metadata offer](https://mobilithek.info/mdp-api/files/aux/607921792037576704/SQL_tables_AuDroK_20230620.xml) supplies `Uniformity_Rotation` for the 3,276 chamber-channel filenames. Across the 546 phases, the publisher labels 390 constant, 78 increasing and 78 decreasing. These are operating classifications, not numerical RPM or synchronized tachometer tracks. No Dresden flight is assigned a speed class using a chamber filename.

The survey uses three independent counts: rotors installed on the aircraft, rotors operating during the take, and simultaneous acoustic speeds supported in one window. Documented ordinary flight and stock-propeller counts are marked as inferences; they are not per-shaft measurements. On the wind split, a microphone contrast needs simultaneous positive and quiet evidence. A broad low-frequency rumble is reported separately from wind of established origin. A suspended microphone without a tracked path is not labelled rigid or moving by assumption.

**Recording assembly audit (26 November).** Readback from the pinned packs
identified 6,123 per-channel streams across the 11 windowed releases. At all
2,573 former audio-field boundaries (including the independent KU Leuven
reference track), the step and the change of slope passed on every channel.
Those checks concern our own storage windows, not adjacency between different
publisher files. For IDMT, 151 within-part boundaries also passed the waveform
and position checks. Four part transitions jumped 8–166 m and stay separate:
the 163 published segments form 12 continuous runs, not eight uninterrupted
flights. The extra native sample in `P4-static-01` is retained.

QMUL in-situ's three hover takes have two native 48 kHz Series, `audio`
(suspended mic) and `ground_audio`. The authors' two 22.05 kHz montages
identify corresponding 600 s excerpts: ground minus suspended file offsets
are +34.193, +34.888 and −10.731 s at 20, 25 and 30 m. These cues locate the
recorders on a common timeline; they do **not** calibrate phase. The residual
lag changes by 5–12 ms during a hover, with propagation and clock drift
inseparable. Neither native waveform is cropped, padded or resampled.

The KU Leuven release stores all 17 WAVs on `audio`, with the **same
channel labels on `audio`, `mic_pos` and `mic_role`**. Channels 01–12 are
the under-body main array; 13–16 are the four under-rotor noise references;
17 is the external speech mic 0.2 m above the loudspeaker. `mic_pos` gives
estimated metres in stand coordinates (+x towards the loudspeaker); NaNs
mark unidentifiable components. The separate `mic_site_pos_body` and
`mic_site_possible` entries retain candidate sites and unresolved permutations
instead of assigning arbitrary coordinates. Channel 17 is **not** an
additional onboard reference for beamforming. Across early/mid/late speech
the onboard-minus-external delay is 6.1–8.0 ms, with 2–7 samples of within-run
change; no shared hardware clock is documented and the delay is left intact.

Clock caveat on `KULeuven-UAV-egonoise-frames@ada893bc5216`: the stored
`GridIndex` has the correct sample count and rate but declares a zero
duration. `RPM5000` contains 32.2972 s of 44.1 kHz audio. For overlays the
reader uses the analysed role's grid origin and `n_samples / sample_rate`;
it does not shorten the recording to the enclosing Frame's declared extent
or rewrite the parent.

For D3SET, all 27 derivative excerpts match parent windows within one PCM16
LSB. Of the 21 original flights with onboard and array sound, 20 support the
producer's alignment; the training flight `26 oct session2 vol2` is nearly a
whole clap period off (0.915–0.920 s) and remains two linked recordings.
Array propagation delay is not a clock error and is not subtracted.

AuDroK's 546 anechoic takes each group the six microphone files of a
measurement phase. The phases themselves have no acquisition timestamps,
and proposed successive seams pass no more reliably than impossible pairs:
do not concatenate phases. One take (`04-LD`) retains two three-channel
clock groups because their relative offset (0/256/512 samples) is unresolved.
In each of 56 Dresden flights `audio` is Mic1 and `array_sum_audio` holds
the three published *array sums*, not 72 individually available microphones.

KAIST 2023's 0.5 s windows overlap by 0.25 s and are independently remixed.
All 324,000 release files are accounted for by 318,743 distinct **mono**
waveforms; 5,257 exact duplicate pairs retain both file IDs. Do not splice
remixes or interpret their matching SNR strings as synchronization. For
1,978 disputed drone-B right-movement files, retain the original labels but
exclude them from verified healthy selections (counts below). Repeated source
windows in different official splits are not independent evaluation examples.

**Production cutover (26 November 2026).** `uni-cpu` job
`ro-release2-cutover-61f89f` promoted the twelve replacements and new Salford
release. The consumers switched only after full R2 shard-hash verification;
the job then retired the twelve old manifests and 1,480 exclusive shards.
The replacements uploaded 61,072,183,840 bytes and retired 60,393,911,436:
**+678,272,404 bytes** of physical shard storage. Although their logical
payload is 149,448,661 bytes smaller, an older retained QMUL-bird version
still owns 827,721,065 bytes of the former payload. Salford added 738,272,785
bytes; `ro-release-uavir-381a84` added 17,010,766,942 for UaVirBASE. Across
both jobs, unique R2 shard bytes increased by **18,427,312,131**, from
577,434,893,727 to 595,862,205,858. Raw acquisition ZIPs were not uploaded.
All 202 pre-existing orphan shards were left alone; ICSV31 and the raw AuDroK
parent were unchanged. Rollback copies and publication/readback receipts are
under `hns-uni-publish-20261126/releaseops/` in Apocrita scratch.

Salford's duplicated M5 file keeps both publisher IDs without duplicating
the waveform. UaVirBASE's 132 sidecars put at least 8.178 s between native
takes. Each Frame keeps the source JSON verbatim, WGS84 microphone metadata
and an eight-row, channel-labeled local ENU `mic_pos`. The recorder's weather
timestamps and wall clock are not silently synchronized; pose is a take-level
label, not a trajectory or RPM track. Every one of the 1,056 channel hashes
matches the publisher's PCM. Full-scale samples in the source remain intact.

In [ICSV31's filename specification](https://github.com/ICSV31AIchallenge/ICSV31-AI-Challenge#dataset-composition),
`Front`, `Back`, `Right`, `Left`, `Clockwise` and `CounterClockwise` are
**commanded movements of the tethered aircraft**, not microphone IDs. The
numeric suffix identifies a challenge file, not its acquisition timestamp.
Do not stack the six directions or join their independently noise-mixed clips
by index.

**Healthy subsets without copying audio.** `python scripts/r2sync.py pull
uni-publish-20261126/reports/healthy` retrieves the versioned key lists into
`results/uni-publish-20261126/reports/healthy/`. Choose the
`NAME@FULL_VERSION.keys.txt.gz` matching `dload.lock`; the previous KAIST
selector is retained for rollback, not for selecting new keys. Every selected
key is a normal underlying rig in a mixture; disputed labels are excluded.

| Selector | Train | Valid/eval | Test | Total |
|---|---:|---:|---:|---:|
| `KAIST-drone-fault-frames@dc72a3f825fc` | 21,600 | 7,022 | 7,000 | 35,622 |
| `ICSV31-drone-anomaly-frames@4283d7085731` | 5,400 | 540 | 720 | 6,660 |

The compressed KAIST selector for `dc72a3f825fc` has SHA-256
`1c8ccf7fbc93bc815e90dca2b9a8e436224622a9adcae6300c1a2e64c5f0afc4`.

Calibration evidence for AIRA and KU Leuven:
`r2://ml-data/artifacts/acoustic-frames-20261126/geometry/b45589045c66496ccffe533800cb7bea852f12dc9b50b3b0253013760147e733.zip`
(SHA-256 is the basename). It contains the two AIRA delay matrices and the
scripts to extract/refit them, plus the coordinate reconstruction from the KU
Leuven paper's original plots. It contains no waveforms.

Chirocopter readback accounted for all 2,938,794 decoded telemetry rows,
including 230 backward/duplicate-counter OSD rows kept without invented
timestamps. The [per-flight clock fits](../src/data_processing/sources/chirocopter_clocks.json)
align the six motor commands with acoustic power. Uncertainty is ±0.5 s on
12 flights, ±1.0 s on FLY104 and ±1.5 s on FLY113; recorder timestamps alone
differed from the GPS/audio fits by 73–86 s. The 250 kHz files retain audible
energy (notably 170–590 Hz peaks in louder flight excerpts); no calibrated
speech-band microphone response is available. [Fu et al.](https://doi.org/10.1111/2041-210X.12992)
recorded full-spectrum audio at 250 kHz. The 16 kHz eighth-order Butterworth
in [Kloepper & Kinniry, Methods and Fig. 1](https://doi.org/10.1038/s41598-018-26122-z)
was applied to **extracted bat calls**. The 14 deposited flight WAVs last
462.084–673.742 s; the eight separate baffle-test WAVs each really contain
12,500 samples (50 ms) at the same rate.

The SDU 1 m mono WAV's BWF header names `Avisoft-RECORDER`. Its reference
of 25,821,184 samples at 375 kHz is 68.85649 s from the start of monitoring
([recorder manual](https://www.avisoft.com/RECORDER.pdf)), not a clock shared
with the array WAVs. Neither the levels nor the header's implausible calendar
date establish a calibrated hardware response or absolute time.
The [SDU methods](https://doi.org/10.1002/ece3.9577) specify a 151 kHz
anti-alias filter plus either a 16 kHz first-order or 9 kHz second-order
hardware high-pass; no per-file setting is given. The four bat excerpts are
300 kHz, the five noise/control recordings 375 kHz. Durations span 5–20 s,
not a time-expanded file format.

**Excluded on licensing grounds:** [HISSandaROAR SD024](https://hissandaroar.com/v3/tech-support/)
(vendor FAQ 6 and 15: standard licences prohibit ML) and [Audio Shade
Quadcopter Flight](https://audioshade.com/legal) (audio research expressly
excluded; [A Sound Effect EULA §3.3](https://www.asoundeffect.com/license-agreement/)
also excludes non-commercial ML). Neither previews nor purchased standard
copies are a source for the training corpus.

## Pinned catalog (`dload.lock`)

Tests assert every `dload.lock` name is a `SPECS` entry, a `sources.REGISTRY`
entry, or listed in `ARTEFACT_PINS` / `HISTORICAL_PINS`.

- **Raw sources** (CLI raw-file convention): `DREGON`, `librispeech`,
  `librispeech-dev-clean` (the `rp-real-valid-*` speech, validation only),
  `drone_audio`, `music`, `new-drone-noises`, `recording_with_motor_speed`,
  `zenodo_drone_noises`, `new_motor_data` (November 2026: FLY013 in `10_Nov/`,
  FLY018 in `14_Nov/`, FLY022 in `15_Nov/`). Each session includes its original
  DJI DAT, DatCon CSV and stereo ZOOM WAV; the first two also include a JPG.
  [`UOEMD-VAFCVS`](https://doi.org/10.17632/msxs4vj48g.2) has 128 distinct
  motor runs, each with one microphone plus synchronized vibration and
  temperature. Its 257 files are the CSV/MAT versions of those runs and a
  shared time vector, not consecutive fragments or separate microphones.
  `AuDroK` stays pinned as the immutable XML/WAV parent of `AuDroK-frames`.
- **Derived DREGON-LM** (17, `sample-dir-v1`, per split):
  `DREGON-LM-{train,valid}`, `DREGON-LM-V2-{train,valid}`,
  `DREGON-LM-V3-{train,valid}`, `DREGON-LM-V4-{train,valid}`,
  `DREGON-LM-V4-michaels-{train,valid}`, `DREGON-LM-V4-michaels-valid-full`,
  `DREGON-LM-V4-michaels-valid-full-nospeech` (its noise-only twin),
  `DREGON-LM-test-{train,valid}`,
  `DREGON-LM-rps_{eval_long,eval_specific,train_specific}_samples`.
- **Real validation panel** (1, `sample-dir-v1` + per-clip `meta.json`):
  `rp-real-valid-v1` (`a73562cdd610`, derivable).
- **DN-LM** (2, `sample-dir-v1`): `DN-LM-{train,valid}`.
- **Rich frames** (3, `tdframe-v1`): `DREGON-frames` (`recipe_version 2`,
  `261b09971c8a`), `michaels-frames` (`recipe_version 3`, `8e9d149560dd`) —
  both now **derivable**, no longer adopt-only — and `michaels-test-frames`
  (FLY103/FLY108, the held-out TEST set; derivable).

  Since those versions every frame with a rotor-speed track carries **two**:
  the raw one (`motors_measured` / `motors_command` / `rps`) and **`rps_refined`**,
  the F_VK/L-BFGS refined trajectory, gated by regime so standby keeps the
  telemetry exactly (`data_processing.rps_gating`). Coverage is all 10 DREGON
  recordings with telemetry — including the five `*_room2` flights, which
  publish only `motors_command` and had no refined labels at all until the
  loader started resolving its reference track per recording — plus FLY124 and
  FLY125. The 262 DREGON bench runs have no rotor label and no track; a
  recording without a sidecar would publish its reference track under the
  refined name, so the field is never partially defined.

  The labels themselves are **git** artifacts, not dload ones:
  `src/data_processing/refined_labels/<recording_id>.npz` (+ `.report.json`),
  produced by `scripts/refine_dregon_rps.py`. Each spec's
  `gen["refined_labels"]` records the track name, the gate policy and a
  `{recording_id: 16-hex SHA-256 prefix}` manifest, verified at generation, so
  a re-refinement mints a new derivation identity rather than reusing a
  memoized snapshot.
- **Per-rotor telemetry rigs** (5, `tdframe-v1`, `rps` only — no audio;
  inventory + licence caveats in "Per-rotor telemetry rigs" above):
  `NeuroBEM-frames` (247), `PITCN-frames` (68), `NanoBench-frames` (15),
  `VID-frames` (8), `Blackbird-frames` (1). All derivable
  (`recipe_version 1`, generator `source_frames`, `raw: {kind: download}`).
- **External harmonic-noise datasets** (11, `tdframe-v1`; registry
  `src/data_processing/sources/`, driver `scripts/derive.py`, plan
  `docs/external-datasets-plan.md`):
  `MIMII` (54057; industrial fan/pump/slider/valve, 8-ch 16 kHz 10 s, 3 SNR
  tiers), `MIMII-DG` (17999; fan/gearbox/bearing/slider/valve mono, domain-shift
  sections), `drone-detection-samples` (180320; mono 16 kHz binary
  drone/no-drone), `DroneAudioSet` (2313; 2 quads × 2 throttles × 3 rooms, 8-ch,
  drone-only/source-only/mixed subsets), `AeroSonicDB` (1895; aircraft flyover +
  rich aircraft/engine/prop meta), `SPCUP19-frames` (74, derivable, recipe 3
  `@a81ee75821c6`; all 10 SPCUP19 team packages, 1/3/8/16 ch at 16/44.1/48 kHz,
  0.85 h; every recording tagged from its team's report + supplementary files
  in `src/data_processing/sources/spcup19_meta/<Team>.yaml` — condition 41
  flight / 18 bench / 2 handheld / 13 rotors_off, active rotors, external
  source — with `mic_pos` on 63 and `rotor_pos` on 42 recordings; KumamoTech's
  16-ch HARK audio + pose decoded from its ROS bags; ChuMS = 9 hover tests with
  1/2/3 stacked propellers per rotor, its two recorders re-aligned; the
  adopt-only `SPCUP19-egonoise` pin (278, ChuMS as 216 Freq/SPL/single-mic
  arrays) stays for its by-name consumers),
  `HornBase` (1080; horn/not-horn — tonal, not rotating-source), `HUSTmotor`
  (24; 6 health states × 4 speeds, acoustic + X/Y/Z vibration),
  `KAIST-rotating-acoustic` (5; sound-pressure at 3010 RPM), `AVQ` (12, recipe 2
  `@a37840cace1e`; audio-visual quadrotor on a tripod — never airborne —
  onboard 8-ch array, 44.1 kHz; tagged per sequence from the publisher's spec
  table in `sources/avq_meta.yaml`: 5 ego-noise only (4 constant throttle =
  `bench`, S2_seq2 time-varying = `bench_varying_speed`), 3 speech only with the
  motors muted (`rotors_off`; S1_seq4 = the table's "seq5", two talkers at fixed
  grid spots; S2_seq3/4 a walking loudspeaker), 4 mixtures S2_seq5–8 (constant
  100 % / time-varying, walking loudspeaker); `rotor_pos` not published (rotor
  spacings only, frame rotation undocumented), channel map assumed from file
  order; labeled seqs carry `angle_vad` DOA/VAD + `mic_pos`; recipe 1
  `@50dd53d1a6c0` tagged every sequence "speech + rotor ego-noise" and stays for
  `AVQ-egonoise` / `noise-v2-bench-points`). Every recording Frame carries
  `system`/`observation`/`operating`/`label` meta (make/model, how observed —
  onboard vs flyover — SNR, condition). Harmonicity is measured separately
  (`harmonicity.py`, analysis stage).
- **Byte-exact raw companions** (1, `raw-files`): `AVQ-raw` (26; the AVQ
  videos + `cameraParams.mat` + `.docx` docs + raw mic_pos/angle_vad/
  av_calibration mats — everything except the per-channel `MONO-*.wav`, which
  is the audio in `AVQ`). Generator `raw_subset`.
- **Purpose-built derived subsets** (2, `tdframe-v1`):
  - `AVQ-egonoise` (5; the pure rotor ego-noise sequences of `AVQ` —
    `S1_seq1`/`S1_seq2`/`S1_seq3`/`S2_seq1`/`S2_seq2`, the only AVQ recordings
    *without* an `angle_vad` entry and therefore without the speech source —
    **channel 0 only, 16 kHz mono**, 705 s in one 43 MiB shard, AVQ's
    per-recording `meta` + provenance kept). Generator `frame_subset`. It exists
    so the F2 pools (`conf/online_mix/se_avq_survey.yaml`,
    `se_survey_alldrone.yaml`, `se_survey_allharmonic.yaml`,
    `derivations.SE_CATEGORY_NOISE`'s `avq_ego` category) can be a plain
    `audio_pool` with no `include_keys`/`channel`: manifests carry no key list,
    so key filtering over `AVQ` had to download all 11 shards (~4 GiB) to find
    those 5 recordings, and one AVQ shard is a 352 MB **multipart** object that
    s3transfer's ETag validation rejects on some boto3 builds (Kaggle:
    `S3DownloadFailedError ... did not match expected ETag`) — a false alarm
    (the sha256 matches), but fatal there. `AVQ`/`AVQ-raw` are unchanged.
  - `AVQ-egonoise-vkrps` (7; `AVQ-egonoise` joined with blind-VK RPS
    **pseudo-labels** from the annotator `scripts/vk_pseudolabel.py` @ fa5053fc
    — the script was removed in the 2026-08 cleanup; the commit hash in the
    spec's `gen.annotator` is the provenance). One Frame per contiguous accepted
    segment, recordings split at NaN/refused spans (a frame is accepted iff all
    4 rotor labels are finite), segments ≥ 10 s kept: ~617 s total, one 38 MiB
    shard. Each Frame: mono 16 kHz `audio` + `rps` `(rotor, time)` StampIndex
    Series on the 0.032 s grid (michaels-frames events convention) + provenance
    meta (annotator commit, `refuse_conf`, per-segment mean VK confidence).
    Spec adopt-only (a GPU annotator sits in the loop); consumed as
    `kind: frames` in `conf/online_mix/beatvk_avq_dload.yaml` (beat-VK R2 arm).
    Labels are cruise-only (66–117 rev/s), not telemetry — pseudo-ground-truth.
- **noise-model-v2 bench/static fit points** (1, `tdframe-v1`):
  `noise-v2-bench-points` (135; every static/bench drone-noise recording the
  project holds that yields one speed per rotor — 20 DREGON single-motor bench
  runs at nominal 50–90 turns/s + the four-motor `allMotors_70` control, 7 SPCUP19
  AGH single-rotor takes + 7 four-rotor SPCUP19 stationary windows over 3 team
  rigs, 2 SPCUP19 ChuMS propeller-rig runs (2 and 3 propellers), 92
  DroneAudioSet `drone-only` recordings over 4 design cells, 6 AVQ
  constant-throttle ego-noise windows — **18 distinct rig/condition cells**).
  Per Frame: the stationary part of the audio at its native rate with every
  channel kept (≤ 30 s) + `meta.rig`, `meta.corpus`, `meta.speed_rev_s` (**one
  entry per rotor**: the resolved rates then the mean comb rate `f̄` for the
  rotors the split could not separate), `meta.resolved_mask`,
  `meta.speed_source`, `meta.speed_tolerance` (median 0.25 rev/s),
  `label.n_rotors_resolved` / `label.multiplicity_unresolved` (99 of 135
  points read `f̄` for at least one coincident rotor; 7 resolve all four),
  `meta.source_id` / `source_offset_s`. Generator `noise_v2_bench`,
  `recipe_version` 2.
  **The speeds are estimator output, not telemetry** — a long-window Welch
  harmonic sum with an odd-harmonic octave check
  (`scripts/noise_v2_bench_speed.py`). Two gates, because a single-comb margin
  cannot be cleared by a multi-rotor rig at all (the accepted comb of
  `motor_allMotors_70` scores 6.43 dB where one motor on the same rig at the
  same throttle scores 15.3–17.8 dB): a **single-rotor** recording needs a
  ≥ 3 dB margin over the best rival comb (own `m/n ≤ 4` family excluded), a
  **multi-rotor** recording needs LINE EVIDENCE instead — a peak 6 dB over the
  band's local median inside `k·f̄ ± 6 %` at ≥ 3 orders of the line comb — and
  both need the two window halves to agree to ≤ 1 rev/s and a ≥ 8 s window.
  The margin is still stored per point but is not gated on for multi-rotor
  rigs. Weak odd-shaft-order evidence no longer refuses a reading; it flags
  `octave_unresolved` (37 of 148 usable readings), and the factor-2 failures it
  admits are removed by a per-cell median check (9 readings). The accepted
  labels are the committed manifest
  `src/data_processing/noise_v2_bench_points.json`, hashed into the spec
  (`gen.manifest`), so a re-estimation mints a new derivation identity — the
  first pass's `@8f49bb0f77d3` (73 points, 11 cells) and the margin-gated
  second pass `@0dc685bf949a` (78 points) are superseded by `@00f32a1210d6`
  and no longer pinned. Audio comes from the pinned `DREGON-frames` /
  `SPCUP19-egonoise` / `AVQ` parents plus the publishers' own files for the
  DroneAudioSet `drone-only` parquet (3.1 GiB of the 88 GiB pin) and the
  SPCUP19 ChuMS rig archive — neither pin is key-indexed, so streaming them
  whole to reach 168 + 9 recordings is avoided. Cross-checks, corpus verdicts
  and the rejected list: `results/noise_v2/survey/` (`survey_table.md`,
  `findings.md`); the DREGON throttle law is reproduced to 0.555 rev/s mean
  error (unchanged by the gate change, which leaves single-rotor mode
  untouched), `allMotors_70` resolves four rotors at 64.65/67.66/68.74/
  69.57 rev/s against its 68.6 rev/s law value, the SPCUP AGH blind readings
  to 0.148 rev/s on 6 of 7 takes, and the DroneAudioSet cell medians to
  ≤ 2.7 % of the paper's 168/235/259 Hz blade-pass lines (the `drone2 low`
  cell disagrees by +35.7 %). The ChuMS rig is read with a 16 s window: its
  propeller speeds drift, so the 30 s multi-rotor window smears its lines
  (`3prop_repeat2`: no line cluster at 30 s, three propellers at 16 s).
- **VK decompositions** (2 materialized, `tdframe-v1`; consumer
  `DecompFrameDataset`, `docs/experiments/amplitude-target-training.md`):
  `decomp-frames-v1` — the coupled Vold-Kalman decomposition of the three
  decomposable real recordings (DREGON `free-flight_nosource_room1` on the
  refined labels, Michael's FLY124/FLY125) as per-`(mic, rotor, k)` amplitude
  envelopes at 100 Hz + validity mask + broadband residual + the exact
  audio-rate carrier the solve used, on one re-anchored time origin.
  Adopt-only (a multi-hour cluster solve sits in the loop;
  `scripts/vk_decompose.py`, artifacts under `r2://ml-data/artifacts/vk-decompose/`).
  v1 used a **flat 1 Hz** per-track bandwidth, so its mid/high-k amplitudes are
  underestimates and its residual carries the leaked comb energy.
  `decomp-frames-v2` — the same join over the linewidth-matched re-solve
  (`artifacts/vk-decompose-v2/`), pinned. `decomp-frames-v3-{dregon,michaels}`
  (per-rig, the combined-rig arms' source) exist only as placeholder names in
  `conf/data/decomp_frames_v3_combined.yaml` — no spec, no pin yet.
- **Fixed SE validation sets** (4, `tdframe-v1`, `{mixture,target,meta}` per
  clip; generator `se_valid`): `SE-valid-drone`, `SE-valid-harmonic` (F1;
  `recipe_version` 2 = rebuilt with the silent-draw filter,
  `mixing.MIN_DRAW_POWER`), `SE-valid-avq-survey` (F2, 250 clips),
  `SE-valid-avq-split` (session-split memorisation probe, S1 seen / S2 unseen).
- **beat-VK frozen validation** (1, `tdframe-v1`): `beatvk-valid-raw` — 4
  recordings (DREGON room1 nosource/speech-low/whitenoise-low on
  `motors_measured` + FLY124), native-rate audio + raw telemetry + the 16 s
  window manifest. Adopt-only.
- **Declared, not materialized**: `librispeech-pcm16` (memoized mono int16
  decode of the librispeech pin at 16 kHz — the derived-dataset replacement for
  the deleted `packed_int16` speech cache; point a policy's
  `sources.speech[].dataset` at it to skip per-encounter FLAC decode).
- **Fitted-model artefacts** (1, CLI convention, from `data/`, declared in
  `derivations.ARTEFACT_PINS`): `rps-traj-fits` — 15 KiB of JSON, the
  rotor-speed trajectory campaign's seven per-rig fits plus the rig posterior
  (the global fit), published by `scripts/rps_traj_publish_fits.py` and read
  per flight by `rps.kind: fitted_traj`
  (`docs/experiments/rps-trajectory-model.md`). Not derived from recordings:
  it is fitted parameters, versioned like data because the streams consume it.

Consumption paths: `DloadFrameDataset` / `dload:NAME[@VER][/subpath]` URIs /
`frames:NAME` specs — `streams.py`'s module docstring and
`docs/data-and-artifacts.md` (end-to-end flow, cache env vars, measured
streaming numbers).
