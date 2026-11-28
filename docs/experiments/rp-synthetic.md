# Synthetic training on the rp protocol

**Status:** in progress · started 2026-10-22

## Motivation

The rp protocol (`paper-real-protocol.md`) trains on real noise recordings
only. This campaign trains the same models on synthetic noise, synthesized
online, under the same protocol: the same model, loss, LR schedule, batch,
speech mixing and real validation panel. Each synthetic family is a "simple
variant" that keeps one property of real rotor noise and drops the rest. The
first variant is the **diverse static comb**:

- each rotor gets a harmonic comb whose profile stays constant within a window;
- profiles come from a wide population: even/odd power laws, Student-t line
  departures, drop-outs and rotor levels;
- each microphone gets a white floor that buries a drawn share of the lines;
- the rotors fly the fitted trajectory model under the reduced hyperprior
  (`rps-trajectory-model.md` § "Reduced hyperprior").

The stream is `conf/online_mix/rp_combdiv.yaml` and the draws are shown in
`docs/explainers/diverse-comb.qmd`.

## Setup

**Stream.** `rp_combdiv` is `rp_all` with the real noise replaced by
`kind: diverse_comb` (weight 2.0), next to the silence arm (0.4). Everything
else matches `rp_all`: 2 s clips, LibriSpeech train-clean-100 per channel at
U(−30, +5) dB, random_gain and spectral_recolor at p 0.5. Each comb render
is 4 s long and is reused for 40 draws, each draw cutting its own 2 s window
(`render_reuse: 40`, `render_duration_s: 4.0`), as in the `prior` stream.
The lines go through the noise model's line kernel (`noise_model.render`).

Measured on one thread, 8 mics, 2026-10-22:

| stream | cost per 2 s draw |
|---|---|
| comb | 0.006–0.012 s |
| `noise_prior_v1_5050` | 0.024–0.027 s |

**Validation** (`conf/validation/rp_real_combdiv.yaml`). Two parts:

- the rp real panel, unchanged: all 22 scores, with `real_macro` among them;
- `static_comb`: 512 mono items (64 draws × 8 mics) of the `rp_combdiv`
  stream, drawn once at the start of each run (`FixedSynthFrameDataset`).
  - Seed 771001; training uses 20261022.
  - 8 s clips, like the real panel.
  - One drone, flight and render per clip.
  - Speech and SNR as in the stream; augmentations stripped.
  - The silence arm is included at its stream weight.

**Stop.** `validation.control: [real_macro, static_comb]`. The run stops at
saturation (`min_rounds` 50, `final_patience` 30), and only once neither
control's 5-round median has improved for 30 rounds. A run that still
improves on the synthetic panel therefore keeps training while its real
scores get worse. Every primary score keeps both best checkpoints, `median`
and `raw`, including `best_static_comb_{median,raw}.ckpt`.

## Runs

| run | model | stream | job | real_macro | static_comb |
|---|---|---|---|---|---|
| `rp_pyrseplstm_k64_combdiv` | `hppnet_pyrseplstm_k64` (as `rp_pyrseplstm_k64_all`) | `rp_combdiv` | `rp-pyrseplstm-k64-combdi-a48dbc` (vast A100-80, `b44b5d29`; W&B `al9s52jz`); finished 2026-10-23 17:48 UTC at the 100 000-step cap (200 rounds, 17.4 h) | 16.20 at the synthetic-selected step 97 000; 15.39 at the real-selected step 100 000 (5-round median 15.80) | 0.387 at step 97 000 |

At the synthetic-selected step 97 000, the real scores are: DREGON 20.08,
MD2 12.32; zero 0.73, standby 27.60, ramp 31.77, cruise 13.13 rev/s
(`results/rp_pyrseplstm_k64_combdiv/validation_history.jsonl`, identical to
W&B `al9s52jz`). `omnirun pull` timed out three times (ReadTimeout after about
60 s, 486 files / 469 MB), so the outputs were fetched straight from the
daemon's artifact bucket (`omnirun-artifacts/<job>/outputs/`).

The run was submitted twice by mistake. Both jobs write to the same R2 prefix,
so the R2 best-checkpoint aliases are whichever job last improved. The
duplicate `cf3649` lost its vast instance at round 137 (W&B `envtdy23`). omnirun
restarted it from step 0 (`resume: false`), and it was cancelled at 12:43 UTC on
2026-10-23, before that restart uploaded anything (newest R2 object 12:28).

## Results

**Interim panel re-score (2026-10-23, `scripts/rp_panel_eval.py` on uni-gpushort, job
`rp-panel-synth-262144`, `results/rp_panel_eval/synthetic.json`).** The rows are:

- three synthetic-only HPPNet-L2 arms of the earlier campaigns, at their
  `best_real_overall` checkpoints (frozen build `hppnet_l2_r2legacy`);
- the combdiv run at R2's `best_real_macro_median`, which is `a48dbc`'s step
  48 500 (raw `real_macro` 15.69 in its W&B history, the same number here).

All four checkpoints were selected on real recordings: the old arms on room 1 /
FLY124 under the pre-calibration labels, combdiv on this panel. Rev/s PIT MAE:

| run | real_macro | dregon | md2 | zero | standby | ramp | cruise |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prior_v1_hppnet_l2` | 6.77 | 8.09 | 5.46 | 12.11 | 14.98 | 17.77 | 2.97 |
| `nv3r4_hard_legacytraj_hppnet_l2` | 4.25 | 5.22 | 3.27 | 1.33 | 6.31 | 15.17 | 3.24 |
| `nv3r4_hard_fullhyper_hppnet_l2` | 4.67 | 6.07 | 3.28 | 1.90 | 6.19 | 12.21 | 3.88 |
| `rp_pyrseplstm_k64_combdiv` | 15.69 | 18.99 | 12.38 | 1.30 | 29.07 | 30.12 | 12.11 |

Per dataset, zero / standby / ramp / cruise:

| run | dregon | md2 |
|---|---|---|
| `prior_v1_hppnet_l2` | 28.99 / 23.24 / 17.64 / 3.91 | 2.00 / 12.83 / 17.89 / 2.08 |
| `nv3r4_hard_legacytraj_hppnet_l2` | 0.21 / 15.60 / 20.12 / 3.68 | 2.00 / 3.89 / 10.53 / 2.82 |
| `nv3r4_hard_fullhyper_hppnet_l2` | 0.01 / 15.31 / 13.17 / 5.15 | 3.04 / 3.81 / 11.31 / 2.67 |
| `rp_pyrseplstm_k64_combdiv` | 0.11 / 14.48 / 33.80 / 20.51 | 2.02 / 32.87 / 26.67 / 4.13 |

On its own synthetic panel the combdiv run reaches `static_comb` ≈ 0.42
(5-round median). On real audio its cruise error is 12.1 against 3.0–3.9 for the
fitted-noise arms, and 20.5 on DREGON alone.

**Failure analysis and a panel defect** (explainer
`docs/explainers/synthetic-transfer-failures.qmd`; per-frame predictions from job
`rp-panel-dump-1878a4`).

- prior_v1 makes few octave errors (×2 ≤ 6 %, ×½ ≤ 9 % of rotor-frames). It
  fails in three ways:
  - it invents rotors under DREGON's white-noise loudspeaker;
  - it predicts "off" on MD2's audible 31–41 rev/s rotors;
  - it misses DREGON idle (15.3 rev/s), and so does nv3r4.
- **The DREGON labels in each recording's first clip are time-warped.** The
  telemetry starts 5.5–6.5 s after the audio. `mixing._valid_span` takes the
  Series' container bound instead of the first stamp, and `rps.npy` is
  untimed, so the loader's end-to-end stretch spreads the clip's last
  1.5–2.5 s of telemetry over all 8 s.
  - Idle shows 2.5–3 s early, over silent audio.
  - All 3160 DREGON "zero" frames have no telemetry.
  - Later clips are within ±0.09 s.
  - With labels at their recorded stamps, DREGON MAE becomes 5.83 for
    prior_v1 (was 8.09) and 5.17 for nv3r4 legacytraj (was 5.22).
  - The panel has not been re-derived.
- **The training streams are not stretched, but their DREGON idle is
  missing.** `online_mixing` interpolates the telemetry by time. The rp
  streams' DREGON sources are the five room-2 flights, which publish only
  `motors_command`.
  - The command has no idle. Room 1, which has both tracks, shows the
    tachometer at 15.3 rev/s while the command is 0 and then ramps up from 0.
  - In room 2, the motors are audible 1.8–2.1 s before the command reaches
    15 rev/s, or 1.2–1.5 s after removing the 0.6 s start-up seen in room 1.
    The rotors idle there, labelled 0 or 1–15 rev/s: ≈ 7 s of 244 s.
  - The 2.5–6.2 s of silence before each first stamp is sampled and labelled
    0, which is correct.
  - **Decision (Dmitrii, 2026-10-23): tolerated.** The streams stay as they
    are and no run is retrained: retraining every run on these streams costs
    too much for ≈ 3 % of the room-2 frames.

## The prior_v1 rigs in noise model v4 (2026-10-24)

The hard setup draws drones from the wide prior. Instead of resampling it, the
16 384 gated rigs of the old wide prior that `prior_v1_scv2` /
`prior_v1_hppnet_l2` trained on (`prior-v1-banks`, `prior_v1_n16384.npz`,
`static-rig-profiles.md` § "Generic drone prior") are rewritten as
`noise-v4-fit/3` payloads (Dmitrii, 2026-10-24; `noise-v4` merged into main
for this at `a7968caf`). Code: `experiments.noise_model.prior_v4.convert_prior_v1`,
bank `data_processing.noise_model.prior_bank_v4` (`noise-prior-bank-v4/1`,
lazy `PriorBankV4`, read by `kind: noise_v2` via `preset_bank`), builder
`scripts/prior_bank_v4_build.py` (77 s on 13 workers), report
`results/prior_rigs/prior_v4_n16384.report.json`.

Rules (`RULES_VERSION = prior_v4/1`), per rig:

| v4 part | from the v1 rig | decision |
|---|---|---|
| aero + motor lines | power-preserving split at `k = 3pn`: the motor line takes the boost's share of the coherent core, `C (1 - 10^{-b/10})`, without pedestal; a boost ≤ 0 leaves no motor line | the coherent core is exact; the boosted line loses its pedestal skirt |
| `alpha_aero` | `amp_exp` | — |
| `alpha_motor` | **redrawn** from N(0, 2) truncated to ±4 | Dmitrii: v4 physics (bench −2.1…+1.9) |
| pedestal | rotor mean of v1's σ² per order; `σ²_A = min(σ², c_g)`, the rest to the phase at the same rate; `c_g` the bank's own caps `prior_v4.AMP_CAPS` (rules `prior_v4/2`, below) | Dmitrii: same expected spectrum, no flicker above the caps |
| shaft | `eps = σ_ν / (2π·80)`, `λ_ref = λ`, flat law | exact |
| floor | one floor on the mean speed, `b0 = floor_exp`, `b1 = 0` | v4 flight rule (v1 summed `s_r^b` per rotor) |
| mics | unit response; v1's 3.4 dB per-(mic, line) scatter becomes the pool option `line_scatter_db: 3.4`, drawn per clip outside the model | Dmitrii |
| wind | SC `sc` block drawn once per rig from v1's law (p 0.7; per mic `33u − Exp(8)` dB over the rig's 20–100 Hz floor at s̄ = 1; gust law offset 0, scale 2 m/s, 0.75 Hz) | Dmitrii: fixed windy capsules per rig |

Result: 89.5 % of rigs have live motor lines (3–6 orders); `alpha_motor`
sd 1.77; 70.3 % windy, 65.5 % of all capsules live; 72.8 % of (rig, order)
cells exceed the amplitude cap (96 % at k ≥ 41, mean phase σ² 0.40 there).
Checks: the coherent core is identical to v1's; with a rotor-shared pedestal
the expected spectrum at 80 rev/s matches v1 to < 0.05 dB away from motor
orders. On the real rigs the rotor-mean pedestal moves it by up to 0.58 dB
(median worst 0.23 dB), and within ±2 orders of a boosted motor line by up to
3 dB (the removed skirt). Two cells keep a phase σ² above v4's cap of 3 (3.25,
4.41, both k ≤ 8). The renderer is no slower than v1's (8 rigs × 4 s × 8
mics: 15.8 s against 17.5 s).

**Phase pedestal proposal (2026-10-25, under review).** The converted lines
are needles: v1 measured only the slow amplitude flicker (0.25 s frames,
0.2–1 Hz) and gave the phase to one quiet shaft, while the bench measures a
per-line phase pedestal once the shaft is removed (step A0). Skirt over floor
at the midpoints between lines, 80 rev/s: the DREGON flight fit stays under
the floor up to k = 60 (−21 to −3.6 dB) and goes above it only where its
bench data say nothing (k > 60, +1.9 dB median, pedestals at their caps);
the converted median rig sits 11–26 dB under. Proposed
(`prior_v4.with_phase_pedestal`, not in the published bank): σ²_φ and W
log-normal around the A0 blade-pass medians per order group (σ² 0.04 / 0.20 /
0.96 / 1.70 / 1.67, W 0.8 / 0.8 / 1.6 / 4.9 / 8.4 Hz for k 1–3 / 4–8 / 9–20 /
21–40 / 41+), caps σ² ≤ 3 and W ≤ 24 Hz, and a floor guard: all pedestal
skirts 3 dB under the wind-free floor at every midpoint at 80 rev/s (σ²_φ
shrinks; the analytic guard reads 1.6 dB under the exact periodogram, so it
is that lenient). On rig 13504 the guard shrinks 43 orders. Listening
comparison (v1 / converted / proposed on one trajectory):
`notebooks/prior_rigs_explainer.ipynb`, last section.

**Without the guard (2026-10-25, Dmitrii).** The guard cut the total pedestal
(amplitude + phase σ²) below the converted rig's on 13–72 of 115 orders on
the six comparison rigs (2–5 of them because the draw replaces the
converted phase part, the rest the guard). Without it, the total drops on
2–5 orders per rig, and the skirts over the wind-free floor at the midpoints
(80 rev/s, exact periodogram, median per k 1–8 / 9–20 / 21–40 / 41–60 /
61–98) are −10.1 / −12.2 / −6.6 / −2.5 / −2.3 dB on rig 13504 but reach
+6 / +14 / +18 dB above k = 20 on rig 2624 (whose converted skirts are
already +3 / +7 dB over the floor above k = 40). The notebook comparison now
shows the unguarded draw (`prior_rigs_lab.PED_GUARD`).

**The amplitude cap** (`v4_priors.AMP_GROUPS`, from the 0.25 s-frame
`amplitude_jitter.json`) sits under A0's demodulated amplitude measurement
(non-motor orders, unfiltered; p90 0.05 / 0.61 / 0.23 / 0.21 / 0.23 against
caps 0.075 / 0.29 / 0.24 / 0.20 / 0.12 for k 1–3 / 4–8 / 9–20 / 21–40 / 41+;
7–22 % of orders above the cap). The MD2 flight fit holds all 90 orders at
k ≥ 41 at the cap; the DREGON bench fit 8 of 108 there and 5 of 12 at
k 9–20. In the v1 bank the cap moves v1's σ² into the slow phase part on
95 % of orders at k ≥ 41 (that σ² is v1's k² σ_ψ² wobble term, meant at
25 Hz, but `drone_prior.PriorSpec.wobble_gamma_hz` is never used: v1 renders
it at its 1 Hz amplitude rate).

**Bank amplitude caps raised (2026-10-25, Dmitrii; rules `prior_v4/2`).**
`prior_v4.AMP_CAPS` = the larger of the fits' cap and the A0 p90: 0.075 /
0.61 / 0.24 / 0.21 / 0.23 for k 1–3 / 4–8 / 9–20 / 21–40 / 41+. The fits'
priors (`v4_priors.AMP_GROUPS`, used by the bench and flight fits and the
paper's amplitude table) are unchanged. The converted expected spectrum does
not move (the total σ² per order equals the published bank's to the float16
storage, ≤ 5e-4 relative); only the split does: v1's σ² exceeds the cap on
1 / 17 / 39 / 84 % of orders at k 4–8 / 9–20 / 21–40 / 41+ (was 4 / 17 / 41
/ 95 %), and the amplitude part at k > 40 goes from 0.12 to 0.23 (median of
five of the six comparison rigs). With the phase pedestal on top (no guard),
the total falls below the converted one on 1–5 of 115 orders per rig. The
published `prior-v4-banks@fd1e8ae9` is still `prior_v4/1`; it is rebuilt
once the phase-pedestal rule is fixed. The notebook comparison converts on
the fly under the current rules.

**Identifiability gate for v4 rigs (2026-10-25, Dmitrii).** The gate of
`experiments.noise_model.identifiability` now reads `noise-v4-fit/3` payloads
(same rule, frame pool and verdict; `L` and `B` from the v4 lag law and
`v4.broadband_periodogram`). Decisions: a rig is gated AFTER its phase
pedestal is drawn, and the gate IGNORES the rig's wind (`B` = floor + static
share + every other line). A motor line counts as part of its order's
harmonic. Checked against the exact wind-free `v4.expected_periodogram`
split into one harmonic and the rest: 0.004 dB worst over 195 lines of rig
13504 (`test_prior_v4.py` pins 0.05 dB). On 49 bank rigs (every 341st; the
v1 bank's own pool, seed 20261002), with the phase pedestal: 98.0 % pass the
bank's rule (3 dB, 2 orders, 80 %), 95.9 % the v3 rule (2 dB / 3 / 90 %);
±2–3 % at n = 49. Without the pedestal, 100 % pass. For reference, counting
the wind in `B` would drop the pass rate to 79.6 % / 73.5 %. Cost: ~26
core-s per rig (49 rigs in 105 s on 12 workers with a test run alongside),
so a full regate is ~120 core-h on `uni-cpu`.

**Wind per clip, not per rig (2026-10-25, Dmitrii; rules `prior_v4/3`, bank
format `noise-prior-bank-v4/2`).** Converted rigs carry no wind
(`params.wind` None). As in v1, wind is a render-time augmentation: the
`render_noise` / `kind: noise_v2` option `wind_sc` (v1's law, keys
`p_wind`, `max_over_floor_db`, `shield_mean_db`, `gustiness`; v1's bank uses
0.7 / 33 / 8 / 3) draws per clip none with probability `1 - p_wind`, else
one intensity `u` and per capsule `max_over_floor_db u - Exp(shield)` dB
over that capsule's rendered 20-100 Hz floor (v1's `_sc_wind`, reused). It is
refused for a payload with its own wind and for non-v4 payloads. Every clip
draws its own wind, so the audio is more diverse, and the gate question
above no longer depends on wind. The published `prior-v4-banks@fd1e8ae9`
(`/1`, per-rig wind) no longer loads; the rebuild with the phase pedestal
and the gate replaces it.

**The bank is redrawn from the prior, not converted (2026-10-25, Dmitrii;
rules `prior_v4/4`).** So that the paper can say every training rig is a draw
from the described prior, the bank no longer maps the 16 384 v1-bank rigs
(which had passed v1's own gate). `prior_v4.sample_prior_v4(seed, worker,
attempt)` draws a drone from the v1 laws (`drone_prior.sample_prior`,
`PriorSpec` defaults), maps it by the rules above (`v4_from_v1`), and draws its
phase pedestal (`PHASE_GROUPS`, no floor guard; it replaces the map's phase
part). `scripts/prior_bank_v4_build.py` gates every draw on one trajectory
pool (8 hyperprior windows of 8 s, 80 frames, stream `[20261024, 7919]`)
under the agreed rule `GateConfig()` (2 dB, 3 orders, 90 % of eligible
frames, at least 10 eligible; the rule the fits pass). A failing draw is
rejected and redrawn. Each bank rig records `(draw_worker, draw_attempt)`,
which gives it back exactly (`test_prior_v4.py`). The report gives every v1
law's scalar over all draws and over the kept ones.

Measured before the build (120 draws): 49 % pass the agreed rule, 70 % the v1
bank's rule (3 dB, 2, 80 %), and 64 % pass the agreed rule without the phase
pedestal. The failures are rotors short of 90 % of their eligible frames;
the pool's eligible counts are 46 / 37 / 48 / 27. A 12-rig smoke kept 12 of
28 draws. Over these few draws, the kept ones have a higher tail (−2.6 vs −4.5 dB),
a larger odd penalty at k = 3 (7.6 vs 4.7 dB) and a larger motor boost (7.7 vs 5.6 dB). The
caps are part of the laws: 20 % of the k 9–20 amplitude pedestals sit at
`AMP_CAPS`, and the phase σ² reaches its cap of 3 at the p95. Cost: ~2.5 s of
gate per draw on one thread, ~1.6 GB RSS per worker.

**Built and published (2026-10-25).** omnirun `prior-v4-bank-a14f5a`
(`uni-cpu`, 48 workers, 2794 s, code at `055f746c`) kept 16 384 of 31 257
draws (52.4 %). By first failing rotor, the rejections were rotor 1: 3877,
rotor 2: 9512, rotor 3: 195 and rotor 4: 1289, matching the pool's eligible
counts of 46 / 37 / 48 / 27 frames. The gate selects louder lines: the kept
draws have motor boost 6.25 vs 4.98 dB (mean over all draws), k = 2 over the
floor 22.9 vs 22.0 dB, tail −3.2 vs −4.0 dB, slope 24.3 vs 24.9 dB/decade.
The float16 round trip is within 0.031 dB on the tables and 5e-4 relative on
the pedestal. Published as `prior-v4-banks@2ee5131e`
(`prior_v4_n16384.npz`, 23.3 MiB, pinned); report
`results/prior_rigs/prior_v4_n16384.report.json`.

## Validation sectors (2026-10-26)

The priorv4 runs are scored on six synthetic sectors next to the real panel
and `static_comb` (`conf/validation/rp_real_priorv4.yaml`). Dmitrii decided
their content on 2026-10-25/26:

- the distance to a fit is perceptual;
- the axis sectors are weak comb, strong motor family and wide phase pedestal;
- the static-comb panel is reused;
- DREGON is the bench fit c7;
- MD2 is the per-regime pair r6c1 / r6c3;
- the neighbourhoods are drawn by prior-shaped perturbation.

Code: `experiments.noise_model.sectors_v4` and
`scripts/validation_sectors_v4_build.py`.

**Distance.** The distance between two rigs is computed as follows:

- take the mic-mean `v4.expected_periodogram` without wind (2048-point Hann
  at 16 kHz);
- evaluate it at 40, 60 and 80 Hz, with the four rotors at speed −3, −1, +1
  and +3 Hz;
- pass it through a 64-band mel filterbank (30 Hz–7.9 kHz) and take dB;
- remove the mean, so level does not count, because the stream normalises
  level;
- the distance is the RMS of the dB difference over bands and speeds.

A standby/cruise pair is power-blended by `regime_blend_weight`. The DREGON
and MD2 fits are 4.83 dB apart. Fresh prior draws give no neighbourhood:
the nearest of 1200 is 3.0 dB away and the 32nd nearest 4.0–4.1 dB, so the
neighbourhoods are perturbations of the fits.

**Prior-shaped perturbation** (`sectors_v4.perturb_fit`). The fit's own
parameters move by the wide prior's spreads times one strength *s*. Each rig
is one draw, shared by the two regimes of a pair. What moves:

- the comb against the floor: k2 (all orders), the decay slope, the
  blade-pass boost, the odd-order penalty and the motor boost;
- a level per rotor and a scatter per line;
- `alpha_aero`, `alpha_motor` (kept within ±4), the floor exponent `b0`, the
  static share and the 14 floor-shape weights;
- the amplitude σ² per order, and the phase σ² and half-width per order,
  within their caps.

The shaft, the mic response, the motor orders and the floor level stay the
fit's. The fit's wind is dropped; the stream adds `wind_sc` per clip, as for
the bank.

**Calibration.** For each fit, *s* is set so that the median distance to the
fit is 1/3 of the 4.83 dB gap (1.61 dB). With 32 draws per rung:

| strength | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| DREGON median (dB) | 0.42 | 0.85 | 1.49 | 2.13 | 3.21 | 4.39 |
| MD2 median (dB) | 0.43 | 0.85 | 1.49 | 2.14 | 3.34 | 4.48 |

This gives *s* = 0.375 (DREGON) and 0.374 (MD2).

**Gate.** The identifiability gate now handles a shaft law that depends on
speed: each rotor's shaft is evaluated at its own frame speed, with one kernel
table per rotor and frame. It also handles a standby/cruise pair of v4
payloads, blended per frame. `test_prior_v4.py` checks both against the exact
expected periodogram (within 0.05 dB). On the bank's trajectory pool, both
fits pass the gate.

**Build.** omnirun `val-sectors-v4-36a4a4` (`uni-cpu`, 32 workers, 420 s,
code at `3dbdc5c0`):

- rig seed 20261026 (the training bank's is 20261024);
- the bank's gate rule and trajectory pool;
- 32 rigs per sector;
- the 1024-rig axis pool kept 1024 of 2049 gated prior draws;
- the DREGON neighbourhood kept 32 of 33 draws, the MD2 neighbourhood 32 of
  113 (rejected on rotors 1 and 3: 35 and 40 draws).

Published as `validation-sectors-v4@9dfde9ea` (pinned). Its `report.json`
holds the per-sector statistics. Medians, with p10–p90 in brackets:

| sector | rule | k2 over floor (dB) | motor boost (dB) | pedestal width (Hz) | to DREGON (dB) | to MD2 (dB) |
|---|---|---|---|---|---|---|
| axis pool (1024) | gated prior draws | 22.4 [14.0, 32.0] | 6.2 [1.7, 11.2] | 0.37 [0.04, 4.4] | 7.0 [4.7, 10.5] | 7.5 [4.9, 13.2] |
| `uniform` | 32 at random | 24.7 [17.7, 32.4] | 8.3 [3.7, 12.8] | 0.15 [0.03, 1.3] | 8.0 [5.0, 11.0] | 10.1 [5.9, 14.4] |
| `weak_comb` | lowest k2 | 6.3 [3.6, 8.6] | 5.4 [0.8, 11.3] | 3.2 [0.17, 7.3] | 7.8 [5.4, 9.3] | 7.3 [5.8, 10.7] |
| `strong_motor` | highest motor boost | 23.4 [16.4, 29.5] | 13.6 [13.1, 15.4] | 0.16 [0.03, 2.5] | 8.1 [5.1, 10.4] | 10.5 [5.7, 13.1] |
| `wide_pedestal` | widest lines | 14.6 [6.1, 25.9] | 5.8 [2.0, 8.5] | 7.3 [6.6, 9.9] | 9.8 [8.0, 12.1] | 7.8 [6.0, 9.6] |
| `near_dregon` | perturbed bench fit | – | – | – | 1.65 [1.04, 2.38] | 5.0 [4.7, 5.3] |
| `near_md2` | perturbed MD2 pair | – | – | – | 5.0 [4.4, 5.5] | 1.64 [1.16, 2.22] |

The pedestal width is the power-weighted (1 − e^{−σ²})·W of the aerodynamic
orders at 80 Hz. The phase pedestal is drawn independently per order, so no
single law coordinate measures it. Every neighbourhood rig is nearer its own
fit than the other fit: the largest own-fit distance is 3.6 / 3.0 dB, and the
smallest other-fit distance is 4.5 / 3.3 dB.

**Panels.** Each sector is rendered through
`conf/online_mix/rp_priorv4_sectors.yaml`:

- the training stream without its silence arm;
- `entry_order: cycle`, so 32 clips × 8 mics = 256 items render each rig once;
- 8 s clips, augmentations off, every clip its own flight;
- panel seeds 771101–771106;
- a neighbourhood rig flies its own drone's fitted trajectory law
  (`traj_rig` dregon / michaels).

The stop waits on `real_macro` and `uniform`. `uniform` alone selects the
synthetic checkpoint (`best_uniform_median`), which seeds the fine-tuning.

## Prior coverage map (2026-10-26)

**Question (Dmitrii).** Does the wide-prior bank cover the neighbourhood of the
MD2 fit at all? The `near_md2` scores and the synthetic-only models' real MD2
against real DREGON cruise suggest it does not.

**Distance** (`experiments.noise_model.rig_distance`, decided with Dmitrii).
The old sector distance (`sectors_v4.log_mel`) fixes which rotor gets which
speed offset, so relabelling a rig's rotors moved it by 0.85–2.0 dB (median
over 24 labellings; max 3.0 dB). That is the size of the neighbourhoods
themselves. The new distance is invariant by construction:

- every rotor at each of 15 reference speeds, 10–150 rev/s;
- the expected periodogram on a 4096-point Hann window at 16 kHz (3.9 Hz bins),
  mic-mean, 30 Hz – 7.9 kHz, no wind, split into each rotor's lines `L_r`
  (`v4.rotor_line_periodograms`) and the one broadband part `B`;
- harmonic feature per rotor: `10 log10(1 + L_r / B)` per bin and speed;
- broadband feature: `10 log10 B`, the rig's mean removed;
- harmonic distance: RMS over (speed, bin) of two rotors' feature difference,
  averaged over the best of the 24 rotor matchings (one matching for all
  speeds); broadband distance: RMS difference of the broadband features;
  total = their sum, in dB;
- a standby/cruise pair is power-blended per speed with the renderer's weight.

A relabelled rig is at exactly 0. The map is metric MDS (SMACOF from the
classical solution) of each distance, with Kruskal's stress-1.

**Run.** `scripts/rig_distance_map.py` (`37822beb`) on `uni-cpu`
(`rig-distance-map-159b00`): 2048 random rigs of the 16 384-rig bank (seed 0),
both fits and all 192 sector rigs. Features 79 s on 32 cores; the map is
`results/rig_distance_v4/map.png` (`--plot`), the numbers
`results/rig_distance_v4/summary.json`. Stress-1: total 0.16, harmonic 0.17,
broadband 0.09.

**Results** (dB, full distance, not the map; nearest / median over the 2048
bank rigs):

| | DREGON fit | MD2 fit |
|---|---|---|
| total | 35.5 / 42.2 | 16.2 / 21.8 |
| harmonic | 17.2 / 22.0 | 7.2 / 12.1 |
| broadband | 15.0 / 20.2 | 6.1 / 10.0 |
| own neighbourhood sector, total median | 4.5 | 3.7 |

Fit to fit: total 36.6. Two random bank rigs: median about 10.7 total.

- Both neighbourhoods lie outside the bank's cloud in all three maps; DREGON's
  about as far from the bank as from MD2, MD2's next to it.
- Restricted to 40–100 rev/s (the speeds the fits saw; 160 bank rigs), MD2's
  harmonic distance to the bank drops to 3.4 / 3.9 and its broadband to
  4.5 / 6.9: MD2's noise is covered where it flies. Its full-range distance
  comes from 110–150 rev/s (harmonic median 19.2), where its fit extrapolates.
  DREGON stays 15–22 dB away in every speed range.
- The axis sectors (weak comb, strong motor, wide pedestal) overlap `uniform`
  and each other: tails of the prior's coordinates are not distinct spectral
  regions under this distance.
- Why DREGON is far: its bench fit's lines stand 36–38 dB over its floor
  (rotor mean of `10 log10(1 + L/B)` over 30 Hz – 2 kHz at 80 rev/s), against
  1.3–3.9 for MD2 cruise and 0.6–6.9 for six bank rigs. `near_dregon` is
  therefore bench-clean audio, much easier than DREGON flight audio.
- The DREGON and MD2 trajectory laws are alike in an 8 s window: median
  closest-pair separation 1.8 vs 2.1 rev/s, share of time a pair is within
  1 rev/s 0.48 vs 0.31. MD2's law spends more windows at low speed (p10 of a
  window's mean speed 8 vs 16 rev/s; bank 27).

**Why `near_md2` scores worse than `uniform`** (diagnostic `sector-diag-5f321c`,
`uni-gpushort`: the four pretrained `best_uniform_median` checkpoints on the
whole `rp_real_priorv4` panel, per-frame dumps from `scripts/rp_panel_eval.py
--dump`; PIT-MAE in rev/s):

| model | `uniform` | `near_dregon` | `near_md2` | `near_md2` frames under 20 rev/s (18 %) | `near_md2` cruise |
|---|---|---|---|---|---|
| HRSPNet | 1.11 | 0.77 | 7.85 | 22.9 | 4.3 |
| HPPNet-L2 | 2.64 | 4.50 | 10.31 | 36.8 | 4.2 |
| HarmoF0-L2 | 4.73 | 6.88 | 10.78 | 16.9 | 9.2 |
| Conv+BiGRU | 3.28 | 2.58 | 12.71 | 32.5 | 7.9 |

Two MD2 properties lie outside what the bank trains on; the errors are not tied
to a microphone (per-mic MAE flat).

1. **Idle level.** MD2's fitted law idles at 7.5–9 rev/s (0.105 of hover);
   DREGON's at 15–17 (0.198). The hyperprior idles at 0.35 of hover, i.e.
   12–33 rev/s over `hover_range`. On `near_md2` frames under 20 rev/s the
   targets have median 7.8 rev/s, HRSPNet predicts median 16.1 (90th
   percentile 69); on `near_dregon` (target 15.3) it predicts 16.0.
2. **Line broadening with order.** At 80 rev/s the −3 dB width of an MD2
   cruise line (4096-point periodogram) is 11.7 Hz at k = 10, 46.9 at k = 30 and
   82 at k = 60: above k ≈ 20 its comb merges. Bank rigs (40): median 7.8 /
   7.8 / 15.6, 90th percentile 7.8 / 15.6 / 31.6; DREGON 7.8 / 7.8 / 31.2. MD2's
   speed-dependent shaft law (`a_sigma` 2.35) has no counterpart in the
   prior's flat shaft. On `near_md2` cruise the error grows as rotors close in
   (HRSPNet 1.5 at a closest pair ≥ 4 rev/s, 6.4 under 1 rev/s), which
   `uniform` cruise does not show (0.7 / 0.8): with only the low orders
   resolved, close rotors are separated only by `k Δ` at small `k`.

The spectral distance misses property 2: `10 log10(1 + L/B)` compresses lines
that stand only 1–4 dB over the floor, so narrow and wide weak lines read
alike.

## Paper grid (2026-10-23): hard setup approved 2026-10-26

Dmitrii approved the hard setup for the four models on 2026-10-26. The rest of
the grid waits for approval. These runs fill
the `\wip` cells of the pretraining table and the simplistic-synthetic
ablation in the rewritten Section VI of the paper. Recipe (Dmitrii,
2026-10-23):

- **Synthetic stream.** The real stream with the recordings replaced by
  renders. No label augmentation.
- **Stop and selection.** The stop works as in combdiv: both controls. Two
  checkpoints are reported, synthetic-selected and real-selected.
- **Fine-tuning.** Starts from the synthetic-selected checkpoint and uses
  `rp_all` without label augmentation. A fresh AdamW, max LR 5e-4 (half the
  pretraining max; Dmitrii, 2026-10-26, replacing 1e-4), a short warm-up, and
  a cosine over 20 000 steps. Configs `rp_*_priorv4_ft_lr5e4`.
- **Reference.** The better of the model's two real-only runs.

Models: HRSPNet (`hppnet_pyrseplstm_k64`), HarmoF0-L2, Conv+BiGRU
(`hb_scv2_mag_nogate`), HPPNet-L2.

| paper cell | runs | stream | blocked on |
|---|---|---|---|
| pretraining table, easy | 4: `rp_{pyrseplstm_k64,harmof0_l2,scv2,hppnet_l2}_easyv4` | `rp_easyv4`: 1024 + 1024 ungated perturbations of the DREGON bench fit with its fitted gust wind and of the MD2 pair (`easy-v4-banks@80fa07c8`), each flown on its own drone's trajectory law; validation `rp_real_v4easy` | decided 2026-10-26 (§ "Easy setup") |
| pretraining table, hard | 4: `rp_{pyrseplstm_k64,harmof0_l2,scv2,hppnet_l2}_priorv4` | `rp_priorv4`: the wide prior in v4 (`prior-v4-banks@2ee5131e`), flown on the constrained hyperprior (`hover_range` [35, 95], `rotor_sep` [2, 15], shrink 0.57); validation `rp_real_priorv4` | approved 2026-10-26; submitted (§ "Hard setup runs") |
| pretraining table, tuned | 8: `rp_*_{priorv4,easyv4}_ft_lr5e4` (`checkpoint: best:uniform@rp_*_priorv4`, `best:near_macro@rp_*_easyv4`) | `rp_all` without label augmentation, max LR 5e-4 | queued after their pretraining (`--after`) |
| ablation table, static comb, tuned | 1 (HRSPNet) | `rp_all` without label augmentation, from combdiv's synthetic-selected checkpoint (step 97 000) | nothing; can start on approval |
| ablation table, stochastic comb | 2 (HRSPNet: alone, tuned) | a stochastic-comb stream under this protocol | (e) |

Open decisions:

- **(a)** Resolved 2026-10-26: prior-shaped perturbations
  (`sectors_v4.perturb_fit`) at the validation neighbourhoods' strengths,
  ungated (§ "Easy setup").
- **(b)** Resolved 2026-10-26 for the easy setup: the DREGON half is drawn
  around the accepted DREGON flight payload, the bench fit c7 with its fitted
  SC gust wind and no flight refit (`noise-model-v4.qmd` § 8.4; PIT 2.63 against
  the bar 1.680, so still short of parity).
- **(c)** Resolved 2026-10-25: the hard setup's wide prior is drawn fresh
  from the prior_v1 laws in v4 (rules `prior_v4/4`, `prior-v4-banks@2ee5131e`);
  the paper's wide-prior table still needs rewriting from those laws.
- **(d)** Resolved 2026-10-26: § "Validation sectors".
- **(e)** Resolved 2026-11-01: § "Stochastic comb (2026-11-01)".

Cost, from combdiv: a synthetic-only run hit the 100 000-step cap after
17.4 h on a vast A100-80. Per draw, fitted-model renders cost more than combs
(v2: 1.97 s per 2 s × 8 mics; v4 prior rigs 0.026 s per 2 s draw at 40 reuses, prior_v1's 0.027, one thread, 2026-10-26). A fine-tuning run is 20 000
steps, 1–3 GPU-h at the real runs' rate (HarmoF0-L2 1.4 h per 25 000 steps,
HRSPNet 4.1 h per 32 000). In total: 19 training runs, 8 of them
synthetic-only at up to ~17 h each.

The real-data runs which the rewrite needs are in `paper-real-protocol.md`,
§ "Paper grid after the experiments rewrite".

### Hard setup runs (submitted 2026-10-26)

All eight run on `uni` at `0d839b3b`. The pretraining runs use 16 CPUs (12
data workers), 64 GB and a 48 h limit. HRSPNet and HPPNet-L2 run on an H100,
because `sae` rejects the A100-80 request ("Requested node configuration is
not available"). Each fine-tune runs with `--after` its pretraining, on the
same GPU type, with 8 h.

Smoke on `uni-gpushort` (`smoke-priorv4-8c23e2`, `smoke-priorv4-ft-cfa194`;
HarmoF0-L2, 120 + 60 steps, rounds of 20):

- the six sectors build at start, about 1 min each;
- one validation pass over all panels takes 11–13 s;
- every sector is scored each round;
- the pretraining stage uploads `best_uniform_median.ckpt` once the 5-round
  median window fills;
- `checkpoint: best:uniform@…` loads it with 0 missing and 0 unexpected keys.

| model | pretraining job | fine-tuning job, max LR 1e-4 | fine-tuning job, max LR 5e-4 |
|---|---|---|---|
| HRSPNet | `rp-pyrseplstm-k64-priorv-952a47` (H100) | `rp-pyrseplstm-k64-priorv-6d5279` | `rp-pyrseplstm-k64-priorv-a462b2` |
| HPPNet-L2 | `rp-hppnet-l2-priorv4-87756c` (H100) | `rp-hppnet-l2-priorv4-ft-0dc27e` | `rp-hppnet-l2-priorv4-ftl-d77f38` |
| HarmoF0-L2 | `rp-harmof0-l2-priorv4-e2322c` | `rp-harmof0-l2-priorv4-ft-969c0d` | `rp-harmof0-l2-priorv4-ft-bd45da` |
| Conv+BiGRU | `rp-scv2-priorv4-5a5364` | `rp-scv2-priorv4-ft-cd0055` | `rp-scv2-priorv4-ftlr5e4-d4da7a` |

The 5e-4 fine-tunes (`rp_*_priorv4_ft_lr5e4`, `ef74a51e`; Dmitrii,
2026-10-26) set the max LR to half the pretraining max (1e-3) instead of a
tenth. Everything else is the same as the 1e-4 fine-tunes. The HarmoF0-L2 and
Conv+BiGRU jobs were submitted directly; the HRSPNet and HPPNet-L2 jobs wait
`--after` their pretraining jobs, next to the 1e-4 ones.

**Results (2026-10-26, W&B).** Each score is the raw value at the round with
the lowest 5-round median of the selection score, as in
`paper-real-protocol.md`. All values are PIT-MAE in Hz on `val/real_macro`
unless the column says `uniform`; tuned columns give the step of 20 000.

| model | pretraining stop | synth-selected: `uniform` / `real_macro` | real-selected: `real_macro` | tuned, 1e-4 | tuned, 5e-4 | real-only |
|---|---|---|---|---|---|---|
| HRSPNet | 96 500 | 78 500: 1.10 / 6.15 | 83 000: 5.77 | not run (git fetch failure) | **2.15** (8 500) | 2.52 |
| HPPNet-L2 | 66 000 | 52 500: 2.61 / 7.98 | 40 000: 6.44 | 4.39 (8 000) | 3.89 (16 000) | 3.39 |
| HarmoF0-L2 | 68 500 | 53 500: 4.73 / 12.28 | 36 500: 9.84 | 2.66 (19 000) | 2.59 (11 500) | 2.62 |
| Conv+BiGRU | 73 500 | 71 500: 3.28 / 9.89 | 45 000: 8.62 | 3.18 (3 000) | 2.55 (13 000) | 2.65 |

All four pretraining runs stopped by saturation.

- **5e-4 is the fine-tuning recipe** (Dmitrii, 2026-10-26). It beats 1e-4 on
  every model run at both (by 0.07–0.63 Hz). The 1e-4 runs stay as the record
  of the switch; no further 1e-4 fine-tunes.
- HRSPNet is the first fine-tune clearly under its reference: 2.15 against
  2.52, all of it on DREGON (all 3.89 → 3.05, cruise 2.97 → 1.94); MD2 level
  (1.14 → 1.25), zero frames worse on both drones (DREGON 0.62 → 1.03, MD2
  2.96 → 4.56). Rounds after step 3000 lie within 2.05–2.38.
- Conv+BiGRU ends 0.10 under its reference, HarmoF0-L2 0.03 under (about the
  round-to-round wobble), HPPNet-L2 0.50 over.
- The fine-tuning started from the loop's `best_uniform_median.ckpt`, which
  moves only on a median improvement of at least `min_relative_improvement`;
  the tables report the plain argmin of the five-round median. They differ
  for three of the four runs: HRSPNet starts from 75 000 (table 78 500),
  HPPNet-L2 from 51 000 (52 500), Conv+BiGRU from 58 500 (71 500; median
  lower by only 0.001); HarmoF0-L2 matches (53 500). Same for the
  real-selected column: HRSPNet `best_real_macro_median` is 81 500 (table
  83 000), Conv+BiGRU 41 000 (45 000).
- The fine-tunes are validated on the real split only; their synthetic scores
  come from the panel re-score below.
- The 5e-4 numbers are in the paper's Table IX.
- **Real-only and hard-tuned models on the synthetic panel**
  (`scripts/rp_panel_eval.py --validation rp_real_v4easy`; omnirun
  `rp-realonly-synth-eval-8c2de7`, `rp-scv2-raw-synth-eval-a513dd`,
  `rp-hardtuned-synth-eval-fc38f9`; `results/rp_panel_eval/{realonly,hardtuned}_synth_v4*.json`).
  Each model is scored at the checkpoint of its table round: real-only
  `best_real_macro_median`, except Conv+BiGRU `best_real_macro_raw` (its
  median checkpoint is step 53 000, real_macro 2.71; the table's argmin-median
  round is 67 000, 2.65); tuned HRSPNet and HPPNet-L2 `best_real_macro_median`,
  HarmoF0-L2 `best_real_median` (step 11 500), Conv+BiGRU `best_real_macro_raw`
  (13 000). The real views reproduce Tables VII and IX exactly.

  | model | training | `uniform` | weak_comb | strong_motor | wide_pedestal | near_dregon | near_md2 | `near_macro` | static_comb |
  |---|---|---|---|---|---|---|---|---|---|
  | HRSPNet | real only | 30.54 | 25.21 | 34.13 | 18.62 | 6.84 | 13.53 | 10.19 | 11.90 |
  | | hard, tuned | 9.05 | 17.23 | 10.34 | 12.79 | 2.87 | 8.04 | 5.46 | 4.59 |
  | HarmoF0-L2 | real only | 28.63 | 28.37 | 36.37 | 24.53 | 5.63 | 13.04 | 9.34 | 16.37 |
  | | hard, tuned | 20.20 | 27.03 | 26.10 | 22.44 | 5.38 | 11.93 | 8.66 | 14.29 |
  | Conv+BiGRU | real only | 49.14 | 59.99 | 52.20 | 55.86 | 9.61 | 47.08 | 28.35 | 17.97 |
  | | hard, tuned | 21.06 | 27.47 | 34.28 | 22.99 | 4.15 | 11.42 | 7.79 | 14.50 |
  | HPPNet-L2 | real only | 26.03 | 31.38 | 20.92 | 28.09 | 14.12 | 12.03 | 13.08 | 9.73 |
  | | hard, tuned | 13.55 | 23.81 | 13.90 | 18.71 | 5.82 | 9.72 | 7.77 | 11.18 |

  Real-only models are 26–49 Hz off on `uniform` (hard pretraining: 1.10–4.73).
  Fine-tuning keeps part of the synthetic skill: `uniform` 9.05 (HRSPNet) to
  21.06, between the two; HRSPNet keeps the most. Table IX's Synth. is `uniform`.

### Easy setup (decided 2026-10-26)

Dmitrii's decisions:

- **Drones.** Each entry is ONE prior-shaped perturbation
  (`sectors_v4.perturb_fit`) of a base fit, at the strengths the validation
  neighbourhoods were calibrated to (0.375 DREGON, 0.374 MD2: median spectral
  distance one third of the fit-to-fit gap). Bases: the accepted DREGON flight
  payload (bench fit c7 + fitted SC gust wind,
  `results/noise_v4/flight/benchwind/dregon__c7__benchwind_gust.json`, imported
  from branch `noise-v4`; the perturbation keeps the wind) and the MD2
  standby/cruise pair. Each entry flies its base's fitted trajectory law
  (`traj_rig` dregon / michaels).
- **No gate.** The fits are real drones; the gate is for prior draws. Gated, the
  MD2 half would keep only 28 % of draws (the `near_md2` build), biased toward
  louder lines.
- **Size.** 1024 per fit, 50/50 (equal counts under the pool's uniform draw).
- **Selection.** `near_macro` = mean of `near_dregon` and `near_md2`
  (`conf/validation/rp_real_v4easy.yaml`); the stop waits on `real_macro` and
  `near_macro`; `best_near_macro_median` seeds the fine-tuning (5e-4 recipe).

**Bank.** `noise-nbhd-bank-v4/1`
(`data_processing.noise_model.nbhd_bank_v4`): every base payload once in the
meta, per draw only the fields a perturbation moves (float64, read back
exactly). `scripts/easy_bank_v4_build.py` (seed 20261027, draw `i` of a fit
from `SeedSequence([seed, tag, i])`), omnirun `easy-bank-v4-749cde`: 2048
draws in 18 s, 22.9 MB; published `easy-v4-banks@80fa07c8`, pinned. Render
cost (one thread, 4 s × 8 mics): 0.4–0.8 s for MD2 entries, 1.0 s for DREGON
(prior_v4 rigs 1.05 s).

**Stream.** `conf/online_mix/rp_easyv4.yaml`: `rp_priorv4` with the easy bank,
no per-clip `wind_sc` (DREGON entries carry their fitted wind and the pool
refuses `wind_sc` on a windy payload; MD2's flight fits carry their own floor),
`line_scatter_db` 3.4 as in the hard stream.

Caveat: `near_dregon` (the selection's DREGON half) is built from the
bench-only fit without wind, while the training DREGON half carries the gust
wind; the validation neighbourhood is therefore cleaner than what the easy runs
train on.

**Runs (submitted 2026-10-26, `uni`).** Smoke `smoke-easyv4-586ce9`
(HarmoF0-L2, 120 + 60 steps): every panel scored, `best_near_macro_median.ckpt`
uploaded, the fine-tune loads it with 0 missing / 0 unexpected keys.

| model | pretraining job | fine-tuning job (5e-4, `--after`) |
|---|---|---|
| HRSPNet | `rp-pyrseplstm-k64-easyv4-8a85c9` (H100) | `rp-pyrseplstm-k64-easyv4-e521d6` |
| HPPNet-L2 | `rp-hppnet-l2-easyv4-ec4193` (H100) | `rp-hppnet-l2-easyv4-ft-467001` |
| HarmoF0-L2 | `rp-harmof0-l2-easyv4-981698` | `rp-harmof0-l2-easyv4-ft-75b117` |
| Conv+BiGRU | `rp-scv2-easyv4-1cc57d` | `rp-scv2-easyv4-ft-147745` |

**Results (2026-10-27, W&B; Table VI).** Raw values at the round with the
lowest 5-round median of the selection score; PIT-MAE (Hz).

| model | stop | near-selected: `near_macro` / `uniform` / `real_macro` | real-selected `real_macro` | tuned (step) |
|---|---|---|---|---|
| HRSPNet | 48 500 | 35 000: 4.14 / 17.94 / 7.31 | 6.57 | 2.33 (7000) |
| HarmoF0-L2 | 48 500 | 33 500: 8.38 / 24.60 / 10.49 | 6.86 | 2.57 (4500) |
| Conv+BiGRU | **5000, non-finite** | 4000: 8.40 / 31.16 / 9.31 | 9.31 | 2.94 (17 500; first run 2.83 at 18 500) |
| HPPNet-L2 | 82 000 | 52 000: 4.97 / 25.04 / 8.84 | 6.91 | 3.26 (10 000) |

Conv+BiGRU stopped on a non-finite validation round (`val/loss`,
`val/strong_motor`) at step 5000, so its rows are provisional. Resumed from R2
(`resume=true logging.resume_id=f7kaox5v`): `rp-scv2-easyv4-resume-34d7c6`
(uni; the first attempt `-f56b45` failed at the cluster's git fetch), fine-tune
rerun `rp-scv2-easyv4-ft-r-397eb9` (`--after`). Synthetic
score of the tuned rows: `rp-easytuned-synth-eval-093be0`.
All three failed: the resume and its fine-tune because they were submitted from
a scratch worktree without `.env` (`dload pull` raised `NoCredentialsError`),
the panel eval because `uni-gpushort` placed it on a V100 (sm_70), where the
HRSPNet Triton kernel does not compile. Resubmitted 2026-10-29 at `f9f03e17`:
`rp-scv2-easyv4-resume2-86cbe6` (uni), `rp-scv2-easyv4-ft-r2-dd4c2d`
(`--after`), `rp-easytuned-synth-eval2-252b74` (uni-gpushort, `--vram 40`).

**Outcome (2026-11-01).** The resume restarted at step 4500 and hit the same
non-finite round (`val/loss`, `val/strong_motor`) at step 5000, so the
Conv+BiGRU easy pretraining is still provisional. The non-finite round is
deterministic; its cause is not yet investigated. The fine-tune rerun (W&B
`ubonw37z`) started from the same step-4000 checkpoint and reached 2.94 at
17 500, against 2.83 at 18 500 in the first run (`bpe30410`). This 0.11 gap is
the run-to-run noise of one fine-tune. The rerun overwrote the first run's
checkpoints on R2, so Table VI now quotes the rerun.

`--vram 40` did not keep the eval off the V100s. The rerun
`rp-easytuned-synth-eval3-13beb4` runs with `TAP_CONV_TORCH=1` (the torch
path), and HarmoF0-L2 was rescored at its table round by
`rp-easytuned-hf0-synth-e-7e3d62` (`best_real_median`, step 4500; its
`best_real_macro_median` is step 3000, real_macro 2.51). Outputs are in
`results/rp_panel_eval/easytuned_synth_v4{,_harmof0}.json`. The real views
reproduce the tuned rows to 0.01.

| model | `uniform` | `near_macro` |
|---|---|---|
| HRSPNet | 23.07 | 5.90 |
| HarmoF0-L2 | 26.08 | 8.15 |
| Conv+BiGRU | 37.40 | 15.78 |
| HPPNet-L2 | 26.69 | 7.70 |

Easy fine-tuning keeps less of the `uniform` skill than hard fine-tuning
(9.05–21.06), which is expected: the easy pretraining never reached `uniform`.

## Mixed training (2026-10-29)

Dmitrii: train every grid model from scratch on 50 % synthetic and 50 % real
data with label augmentation, once for each synthetic setup. No fine-tuning
stage. Read the results against the real-only `rp_*_alllab` runs and the
pretrain-then-tune `rp_*_{easyv4,priorv4}_ft_lr5e4` runs, on `real_macro`.

**Streams.** `conf/online_mix/rp_{easyv4,priorv4}_mixlab.yaml` is one online
mix. Its sources are the real pool of `rp_all_labelaug` (merged, weight 2), the
`noise_v2` source of `rp_easyv4` / `rp_priorv4` verbatim (weight 2) and the
silence arm at 0.8. That gives 41.7 % real, 41.7 % synthetic and 16.7 % silence
chunks: exactly half of each parent stream, since each has silence at 16.7 %.
The policy is `rp_all_labelaug`'s. `noise_rate_warp` (p = 1) now applies to the
native-rate real chunks only. Synthetic renders are made at 16 kHz and pass
through unwarped with exact labels. Before `f9f03e17`, `build_noise_stream`
refused any engine except silence under a warp policy.

Smoke check (`f9f03e17`, 240 clips per stream, in-process): 112 real (all
warped), 92 synthetic and 36 silence. The expected split is 100 / 100 / 40.

**Setup.** Model, loss, LR, validation panel and stop rule are the synthetic
pretraining run's: `rp_real_v4easy` (control `real_macro`, `near_macro`) and
`rp_real_priorv4` (control `real_macro`, `uniform`). HPPNet-L2 uses 64 × 2
accumulation and the others 128 × 1. Each job gets 16 CPUs (12 workers),
64 GB and 48 h on `uni`, with no GPU pin.

Known data defects, inherited unchanged from the parent streams:

- The MD2 regime blow-up: a stopped rotor under the cruise fit's α_motor
  −4.0. It hits 3.5 % of easy MD2 renders and 2.1 % of hard renders.
- The easy MD2 half carries no wind, while `near_md2` validates with
  `wind_sc`.

| model | easy (`*_easyv4_mixlab`) | hard (`*_priorv4_mixlab`) |
|---|---|---|
| HRSPNet | `rp-pyrseplstm-k64-easyv4-860b68` | `rp-pyrseplstm-k64-priorv-8b1f9a` |
| HarmoF0-L2 | `rp-harmof0-l2-easyv4-mix-d7c906` | `rp-harmof0-l2-priorv4-mi-f90064` |
| Conv+BiGRU | `rp-scv2-easyv4-mixlab-d1d875` | `rp-scv2-priorv4-mixlab-954411` |
| HPPNet-L2 | `rp-hppnet-l2-easyv4-mixl-3516c2` | `rp-hppnet-l2-priorv4-mix-2f2d69` |

**Results (2026-11-01, W&B; Table VI "easy, mixed" / "hard, mixed").** All
eight runs stopped by saturation (37 000–78 500 steps). Each value is raw
`val/*` at the round with the lowest five-round median of `real_macro`;
`uniform` is read at that same round. All values are PIT-MAE in Hz.

| model | real only | easy, tuned | hard, tuned | easy, mixed (step) | hard, mixed (step) | `uniform`: easy / hard mixed |
|---|---|---|---|---|---|---|
| HRSPNet | 2.52 | 2.33 | **2.15** | 2.48 (28 500) | 2.24 (55 000) | 22.83 / 1.59 |
| HarmoF0-L2 | 2.62 | 2.57 | 2.59 | **2.36** (63 000) | 4.61 (30 000) | 24.05 / 9.97 |
| Conv+BiGRU | 2.65 | 2.94 (prov.) | **2.55** | 2.94 (50 500) | 2.89 (54 500) | 23.87 / 4.21 |
| HPPNet-L2 | 3.39 | 3.26 | 3.89 | **2.97** (51 500) | 4.17 (59 500) | 23.14 / 3.38 |

W&B runs: easy `o9nhx3u0`, `eqvkd572`, `bv16lw6t`, `9a8fzuve`; hard `tykzoxrx`,
`vtdal2ho`, `59gs164v`, `hdy8j35o`, in table order.

- **Easy mixed** is the best training of HarmoF0-L2 (2.36) and of HPPNet-L2
  (2.97). It beats each model's own real-only reference by 0.26 and 0.42 Hz.
  For HRSPNet it ties the reference (2.48 against 2.52). Conv+BiGRU is worse
  (2.94 against 2.65), and its MD2 zero frames reach 10.34 Hz.
- **Hard mixed** helps HRSPNet only: 2.24, 0.09 Hz over the hard fine-tune
  (2.15), with `uniform` kept at 1.59 against 9.05 after fine-tuning.
  HarmoF0-L2 (4.61) and HPPNet-L2 (4.17) lose on stopped rotors, with zero
  frames at 9.54 / 23.77 and 22.88 / 17.63 Hz (DREGON / MD2).
- The mixed runs keep the synthetic skill of their setup: hard `uniform`
  1.59–9.97, against 9.05–21.06 for the hard fine-tunes.
- One seed per cell. The Conv+BiGRU fine-tune rerun shows run-to-run noise
  of about 0.1 Hz.

## Stochastic comb (2026-11-01)

The second simplistic generator of the paper's Table VIII (`tab:ablation`).
Dmitrii's decision: use the stochastic family at its module defaults
(`StochasticRanges` as is). The visibility block of arm H was rejected because
its knobs were picked on real validation scores. A single-factor "static comb
plus drift" was rejected because it needs a new engine.

**Stream.** `conf/online_mix/rp_stochcomb.yaml` is `rp_combdiv` with only the
engine swapped to `kind: stochastic`. The two combs share everything else:

- the trajectory block;
- the level law speed^2.5, with no recording-chain floor, so a stopped rotor
  is silent;
- each 4 s render normalised to RMS 0.1;
- mic gains −4 to 0 dB;
- the comb to Nyquist with a 0.1 band taper (up to 500 orders);
- 4 s renders reused 40 times, each draw its own 2 s window;
- the silence arm, speech and augmentations.

The stochastic pool reused whole clips before `6853ed0c`. It now takes
`render_duration_s` as the static comb and noise_v2 do. A test checks that each
draw is a slice of a render, with its rotor track cut at the same samples.

**Cost.** A stochastic render costs 0.23 CPU-s per 4 s × 8 mics (static comb:
0.11). A local draw of 200 clips made 5 renders.

**Validation.** `conf/validation/rp_real_stochcomb.yaml` holds the real panel
plus a 512-item `stoch_comb` panel (seed 771002), built as `static_comb`. The
run stops when neither `real_macro` nor `stoch_comb` improves. Caveat: on the
salv2 grid, the stochastic synthetic views ranked models inversely (good scores
came with average predictions). The synthetic-selected cell may therefore be a
poor checkpoint.

**Runs (submitted 2026-11-01, all succeeded by 2026-11-02, `uni`, `6853ed0c`):**

| run | job |
|---|---|
| `rp_pyrseplstm_k64_stochcomb` (16 CPUs, 48 h) | `rp-pyrseplstm-k64-stochc-c91b13` |
| `rp_pyrseplstm_k64_stochcomb_ft_lr5e4` (`--after`) | `rp-pyrseplstm-k64-stochc-9fa752` |
| `rp_pyrseplstm_k64_combdiv_ft_lr5e4` (from `best_static_comb_median`, step 88 000) | `rp-pyrseplstm-k64-combdi-f4a38e` |

The table's static-comb synthetic-selected round is 97 000. That is the argmin
of the median; the loop's saved checkpoint moved last at 88 000.

**Results.** Table VIII reports raw real-validation macro PIT-MAE at the
round with the lowest trailing five-round median of the selection score.
The retrieved checkpoint indices select those same rounds for all new cells.

| training data | synthetic-selected | real-selected | fine-tuned |
|---|---:|---:|---:|
| stochastic comb | 11.51 | 11.54 | 2.30 |
| static comb | 16.20 | 15.39 | 2.15 |

Units: Hz. Stochastic pretraining stopped by saturation at step 60 000:
`stoch_comb` selects step 32 500 and `real_macro` selects 45 000. Its
fine-tune starts from `best_stoch_comb_median` and selects step 8000.
The static-comb fine-tune selects step 15 000 and retains the saved
88 000-step warm start noted above. Both fine-tunes finish at the 20 000-step cap.

Source: the completed jobs' `validation_history.jsonl` and
`best_checkpoints.json`, freshly retrieved into `omnirun-outputs/<job>/results/<experiment>/`.
The CLI pulls hit the documented 60 s timeout; the same authoritative output
objects were fetched directly from `s3://omnirun-artifacts/<job>/outputs/`.
`results/rp_stochcomb/table_viii.json` records exact values, selected steps,
artifact prefixes and source-file SHA-256 hashes.

Both combs transfer poorly without real-data fine-tuning. Their fine-tuned
scores lie within the range of the fitted-model fine-tunes in Table VIII;
one seed does not establish equivalence between generators.

## Fine-tuning seed replication (2026-11-05)

**Status:** seven of eight additional runs succeeded, all reaching 20 000 steps.
Hard seed 2 (`hrsp-ft-hard-s2-f35ea3`) initially failed during the GitHub fetch,
before training. Its unchanged retry is running; the live history now reaches
16 000 steps, and its current best is included in the provisional Table VIII update below.

**Motivation.** Dmitrii requested two more fine-tuning seeds for each HRSPNet
initialization in Table VIII after observing lower raw minima and faster
adaptation from fitted-model pretraining. Keep both raw-best and median-selected
scores and the learning curves; do not change the selection rule for one arm only.

**Setup.** Seeds 1 and 2 supplement the original seed 0 for static comb,
stochastic comb, fitted easy and fitted hard. This measures fine-tuning
variability conditional on each original pretrained checkpoint, not variability
of pretraining. Replay each arm's original published code revision. Warm starts
are pinned to the completed pretraining jobs' immutable
`r2://omnirun-artifacts/<job>/outputs/results/<experiment>/best_<score>_median.ckpt`
objects rather than mutable `best:` aliases; this does not redo pretraining
with the corrected shaft renderer.

All replicas use `rp_all` without label augmentation, batch 128, six data
workers, a fresh AdamW at max LR 5e-4, 1000 warm-up steps, cosine to 20 000
steps and validation every 500 steps. Resources: one H100, eight CPUs,
48 GB RAM and an 8 h limit per job.

The online mixer is seeded independently of the global Torch/NumPy seed.
Therefore global seeds 1/2 also use stream seeds 20261015/20261016
(original: 20261014), paired across all four initializations. The existing
`OnlineMixFrameDataset.from_config` factory receives the unchanged `rp_all`
policy except for `base_seed`; the fixed real validation panel is unchanged.

| initialization | warm-start step | code revision | seed 1 | seed 2 |
|---|---:|---|---|---|
| static comb | 88 000 | `6853ed0cd9ae` | `hrsp-ft-static-s1-7fd17a` | `hrsp-ft-static-s2-e958da` |
| stochastic comb | 32 500 | `6853ed0cd9ae` | `hrsp-ft-stochastic-s1-ca5b39` | `hrsp-ft-stochastic-s2-7134be` |
| fitted easy | 33 500 | `8b4e5ffb1e5c` | `hrsp-ft-easy-s1-c667a7` | `hrsp-ft-easy-s2-5cddc0` |
| fitted hard | 75 000 | `ef74a51ecdb5` | `hrsp-ft-hard-s1-cc73dc` | `hrsp-ft-hard-s2-f35ea3` |

Every replica has a distinct experiment name ending `_s1` or `_s2`, R2 artifact
prefix and collected-output glob, so none overwrites the original run.
`results/rp_stochcomb/finetune_seed_jobs_20261105.json` retains the commands,
full revisions, checkpoint URIs and ETags, seeds and job IDs.

**Verification.** All eight Hydra configurations compose. A local two-sample
CPU preflight exercises the seeded real-data stream and HRSPNet forward pass.
All four frozen checkpoints load with zero missing or unexpected keys. The
daemon accepted all eight jobs with their intended code, commands and group.

**Provisional results.** Include the original seed 0 in each arm. Values below
are mean ± sample standard deviation across completed fine-tuning seeds.
The warm-start checkpoint is fixed within each arm; these are not independent
pretraining seeds.

| initialization | completed seeds | raw-best PIT-MAE (Hz) | median-selected PIT-MAE (Hz) | median steps to raw error < 2.52 Hz |
|---|---:|---:|---:|---:|
| static comb | 3 | 2.155 ± 0.067 | 2.189 ± 0.039 | 1500 |
| stochastic comb | 3 | 2.268 ± 0.022 | 2.325 ± 0.024 | 2000 |
| fitted easy | 3 | 2.447 ± 0.102 | 2.478 ± 0.141 | 5500 |
| fitted hard | 2 | 2.0513 ± 0.0001 | 2.140 ± 0.009 | 500 |

Raw-best is the minimum raw `real_macro` across all 40 rounds. Median-selected
is the raw value at the lowest trailing-five-round median, excluding incomplete
windows, as in the paper. The speed threshold is the existing real-only reference,
not a separate target for each model; validation occurs every 500 steps.

Hard seeds 0/1 reach their raw minima at 3000/4000 steps, while static-comb
seeds 0/1/2 reach theirs at 8000/7000/12 000. The mean errors over validation
rounds through step 5000 are 2.262 (hard), 2.500 (static), 2.516 (stochastic)
and 2.989 (easy). Thus the completed hard runs have both lower raw minima and
better early adaptation. This is not a universal advantage of fitted-model
pretraining: the easy arm is worse than both combs. No equivalence or significance
claim is justified from this provisional, fixed-pretraining comparison.

Sources: freshly retrieved histories and checkpoint indices of all eleven
completed runs in `omnirun-outputs/<job>/results/<experiment>/`.
`results/rp_stochcomb/finetune_seed_summary.json` stores per-seed values,
aggregate definitions, selected steps, source paths/hashes and the retry record.
The pre-training GitHub-fetch failure log is retained as
`results/rp_stochcomb/failed_hard_s2_f35ea3.log`.

**Table VIII update (2026-11-10).** Dmitrii requested three-seed raw-best
scores and a column for the optimizer step at the best score. The running
hard seed is included using its actual current best, not an imputed copy of
another seed: 2.089404 Hz at step 9000, observed through step 16 000 of 20 000.
Its live history was uploaded at 2026-11-10 17:45:23 UTC. All other histories
contain the full 40 rounds.

| initialization | raw-best PIT-MAE, Hz | steps at raw best, thousands |
|---|---:|---:|
| static comb | 2.16 ± 0.07 | 9.0 ± 2.6 |
| stochastic comb | 2.27 ± 0.02 | 6.2 ± 1.5 |
| fitted easy | 2.45 ± 0.10 | 6.3 ± 0.8 |
| fitted hard, provisional | 2.06 ± 0.02 | 5.3 ± 3.2 |

Both columns give mean ± sample standard deviation over seeds 0/1/2,
conditional on fixed pretrained weights. These steps are the argmin of
each seed's raw validation error, not the first crossing of the reference
threshold in the earlier completed-run snapshot above. The synthetic-only
columns remain single-seed, median-selected values; the real-only reference
remains 2.52 Hz and has no fine-tuning step.

The table marks the incomplete hard seed explicitly. Its caption, the shared
seed description and the directly dependent results/discussion/conclusion
passages distinguish this raw-selected three-seed comparison from the
single-seed median-selected results elsewhere in the paper. Sections I–IV
are unchanged. Source values, steps, live-object timestamps and file hashes:
`results/rp_stochcomb/table_viii_multiseed.json`.

In the current PDF, the added held-out-test table shifts the generator ablation
from Table VIII to Table IX (`tab:ablation`); the architecture table is now
Table VIII. The updated generator table was built and visually checked on page 18.

## CQT chain rows in the hard setup (2026-11-14)

**Question (Dmitrii).** On the held-out test split, real-only training reverses
the last row of the paper's chain table: the CQT models with $k \le 64$ (5.02 /
4.13 Hz without / with label augmentation) and with the ConvLSTM (4.12 / 4.04)
beat HRSPNet (5.02 / 4.56), while HRSPNet fine-tuned from the hard setup reaches
2.34 ± 0.01 over three seeds (`paper-real-protocol.md`, "Test result,
ablations"). Does HRSPNet's STFT pyramid pay off on the test split once the CQT
rows get the same synthetic pretraining?

**Setup.** `rp_hppnet_l2k64_priorv4` and `rp_hppnet_l2k64_convlstm_priorv4`:
the two CQT rows on the hard stream `rp_priorv4`, which is unchanged since the
HRSPNet run at `0d839b3b` (same bank pins; the later `v4.py` and
`online_mixing.py` changes are off its render path). Batch 64 × 2, max LR 1e-3,
validation `rp_real_priorv4`, one H100, 16 CPUs, 64 GB, 48 h. Each fine-tunes
with HRSPNet's recipe (`*_priorv4_ft_lr5e4`) from `best:uniform@`, three seeds
with fixed pretrained weights: seeds 1 and 2 add
`experiment_name=<exp>_s<n> seed=<n> +data.train.params.base_seed=2026101{5,6}`,
the stream seeds of the HRSPNet seeds (the new `from_yaml(base_seed=)`
override; checked equal to the policy those jobs inlined). Fine-tunes wait
`--after` their pretraining on an H100, 8 CPUs, 48 GB, 8 h. All at `25f836e5`.

| model | pretraining | fine-tune seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| CQT, $k \le 64$ | `rp-hppnet-l2k64-priorv4-abaeee` | `rp-hppnet-l2k64-priorv4--104659` | `rp-hppnet-l2k64-priorv4--c7a57b` | `rp-hppnet-l2k64-priorv4--b14785` |
| CQT, $k \le 64$, ConvLSTM | `rp-hppnet-l2k64-convlstm-e938e4` | `rp-hppnet-l2k64-convlstm-66fab0` | `rp-hppnet-l2k64-convlstm-6c04ca` | `rp-hppnet-l2k64-convlstm-42cebb` |

**Readout.** `scripts/rp_test_eval.sh` on the six fine-tuned seeds at
`best_real_macro_raw` (as Table IX), against HRSPNet's 2.34 ± 0.01 on test and
2.06 ± 0.02 on validation.

**Interim result (2026-11-14, omnirun `rp-test-eval-chain-0d7144` at
`5f396112`; `results/rp_test_eval/chain_synth/{test,valid}.json`).** Scored
the finished runs only: both pretrainings (stopped at 50 500 and 67 000 steps),
the three $k \le 64$ seeds and ConvLSTM seed 0; ConvLSTM seeds 1-2 were still
running. Every fine-tuned checkpoint is its seed's raw validation minimum and
reproduces it. Macro PIT-MAE (Hz):

| model | real only, aug. (test) | synthetic only, uniform / real-sel. (test) | fine-tuned (validation) | fine-tuned (test) |
|---|---|---|---|---|
| CQT, $k \le 64$ | 4.13 | 5.94 / 6.56 | 2.71 ± 0.07 (n = 3) | 3.17 ± 0.16 (n = 3) |
| CQT, $k \le 64$, ConvLSTM | 4.04 | 6.23 / 4.90 | 2.49 ± 0.04 (n = 3; seed 0 2.44) | 2.93 ± 0.22 (n = 3; seed 0 2.73) |
| HRSPNet | 4.56 | 4.10 / 4.36 | 2.06 ± 0.02 (n = 3) | 2.34 ± 0.01 (n = 3) |

Under hard pretraining, the STFT pyramid pays off on the test split: HRSPNet is
0.83 Hz below the $k \le 64$ CQT model (about five of its seed SDs) and 0.39 Hz
below ConvLSTM seed 0, the reverse of real-only training. The lead is on MD2
(test 1.45-1.60 against 2.09-2.22 and 2.40; MD2 cruise 0.87-1.05 against
1.27-1.42), on DREGON zero (0.27-2.16 against 6.04-11.73 and 1.46) and DREGON
ramps (4.71-5.75 against 7.75-10.47 and 6.08). The CQT models are slightly better
at DREGON cruise (1.70-1.88 against 1.95-2.08). ConvLSTM seed 0 errs by 21.50 on
the 123 MD2 zero frames. The synthetic-only selected checkpoints are the stored
`best_uniform_median` / `best_real_macro_median` from which the fine-tunes start.

**All three ConvLSTM seeds (omnirun `rp-test-eval-chain-16e064`, 2026-11-14).**
Test 2.73 / 2.91 / 3.16, so HRSPNet's lead over the ConvLSTM model is
0.59 Hz on test (0.43 on validation). Every ConvLSTM seed fails on the 123
MD2 zero frames (23.44 ± 2.44 Hz, HRSPNet 3.48 ± 0.65). HPPNet-L2 seed 0 at
its raw minimum (step 11 500, `rp-test-eval-hppl2s0-a41c9a`): validation 3.66,
test 5.51. Table VIII now carries these columns.

**The chain table takes this recipe (Dmitrii, 2026-11-14).** Table VIII
(`tab:arch`) reports every row as hard pretraining plus three fine-tuning
seeds, read on validation and test at each seed's raw minimum. Launched at
`632982f7` to complete it (`scripts/rp_test_eval.sh chain_synth` / `base_synth`
score them once finished):

| run | jobs |
|---|---|
| HPPNet-L2 fine-tune seeds 1-2 (seed 0: `rp-hppnet-l2-priorv4-ftl-d77f38`) | `rp-hppnet-l2-priorv4-ft--e02dcd`, `…--cb6d42` (H100) |
| HRSPNet without recurrence (`hppnet_pyrsep_k64`: `head: sepconv`, 0.44M), pretraining | `rp-pyrsep-k64-priorv4-aae9b6` (H100, 48 h) |
| its fine-tune seeds 0 / 1 / 2, `--after` the pretraining | `rp-pyrsep-k64-priorv4-ft-002d06`, `…-b57e9a`, `…-16410c` |
| HarmoF0-L2 fine-tune seeds 1-2, priority −10 | `rp-harmof0-l2-priorv4-ft-f31011`, `…-0897b5` |
| Conv+BiGRU fine-tune seeds 1-2, priority −10 | `rp-scv2-priorv4-ft-lr5e4-926d11`, `…-fc70d6` |

**HRSPNet without its harmonic gather (decided 2026-11-14, Dmitrii).** The
gather (`conv_3`, 71 proportional taps `k·r` and `r/k`, 145 536 weights) is
replaced by `taps: dilated`: `n_taps` fixed offsets `r + j·Δo`, evenly spread
from the fundamental to the top level's ceiling (7992 Hz), i.e. a plain
dilated convolution along linear frequency, which no harmonic of a moving
rate stays aligned with. Same reads, kernel and everything else. Two widths:
71 taps (Δo 110.3 Hz, the parameter count of HRSPNet, 0.52M) and 128 taps
(Δo 61.2 Hz, 0.64M), to see whether more but simpler taps recover any of it.
Rejected: a learned dense frequency-to-rate map (unmatched capacity, +0.77M)
and a fundamental-only read. Same recipe as the chain, at `3c86f28c`:

| variant | pretraining | fine-tune seeds 0 / 1 / 2 |
|---|---|---|
| 71 dilated taps | `rp-pyrseplstm-dil71-prio-7f1c27` | `…-08dd93`, `…-0553bd`, `…-50d485` |
| 128 dilated taps | `rp-pyrseplstm-dil128-pri-6b353e` | `…-567085`, `…-18b065`, `…-97ff72` |

Both arms are in `scripts/rp_test_eval.sh chain_synth`.

**Results (2026-11-15, omnirun `rp-test-eval-final-d51e2b` at `aa071a49`;
`results/rp_test_eval/{chain_synth,base_synth}/{test,valid}.json`).** All 18 runs
succeeded; every fine-tuned checkpoint is its seed's raw validation minimum
(checked against `validation_history.jsonl`). Macro PIT-MAE (Hz), fine-tuned,
mean ± SD over three seeds:

| model | params | validation | test | test per seed |
|---|---|---|---|---|
| HPPNet-L2 | 0.52M | 3.83 ± 0.19 | 5.11 ± 0.55 | 5.51 / 5.33 / 4.48 |
| + harmonics $k \le 64$ | 0.87M | 2.71 ± 0.07 | 3.17 ± 0.15 | 3.00 / 3.20 / 3.30 |
| + ConvLSTM | 0.87M | 2.49 ± 0.04 | 2.93 ± 0.22 | 2.73 / 2.91 / 3.16 |
| + STFT pyramid = HRSPNet | 0.52M | 2.06 ± 0.02 | 2.34 ± 0.01 | 2.33 / 2.34 / 2.34 |
| HRSPNet without recurrence | 0.44M | 2.79 ± 0.28 | 4.34 ± 0.42 | 4.32 / 4.76 / 3.93 |
| HRSPNet, 71 dilated taps | 0.52M | 3.68 ± 0.26 | 5.17 ± 0.18 | 5.36 / 5.15 / 5.00 |
| HRSPNet, 128 dilated taps | 0.64M | 3.57 ± 0.29 | 6.02 ± 1.16 | 5.17 / 7.35 / 5.56 |
| HarmoF0-L2 | 0.37M | 2.59 ± 0.01 | 4.83 ± 0.14 | 4.71 / 4.98 / 4.79 |
| Conv+BiGRU | 1.50M | 2.52 ± 0.05 | 6.00 ± 2.92 | 4.27 / 9.37 / 4.35 |

Every step of the chain lowers both errors; the harmonic range is the largest
step, the STFT pyramid the second. Both side ablations lose HRSPNet's advantage:
without recurrence, the DREGON zero, standby and ramp frames fail (26.8 / 28.3 /
15.1 Hz against 0.9 / 13.2 / 5.1); without the harmonic gather, the model falls
to HPPNet-L2's level, and 128 taps are worse and less stable than 71. The two
baselines are as good as HRSPNet's chain rows on validation (2.52-2.59) but
2.1-2.5× its error on test; Conv+BiGRU seed 1 loses the MD2 cruise (test MD2
cruise 8.33 ± 7.06 over seeds). Table VIII carries the chain and side rows; the
baselines' three-seed values are not yet in the paper.

## HarmoF0-L2 easy fine-tune, seed 1 (2026-11-17)

**Question.** The easy-setup fine-tunes of the two baselines are single-seed
(Table VI). This run adds a second HarmoF0-L2 seed and is the first training
run on the `isambard` backend (aarch64, GH200).

**Setup.** `rp_harmof0_l2_easyv4_ft_lr5e4` with the seed convention of the
chain rows: `experiment_name=rp_harmof0_l2_easyv4_ft_lr5e4_s1 seed=1
+data.train.params.base_seed=20261015`, the same warm start
(`best:near_macro@rp_harmof0_l2_easyv4`, 0 missing / 0 unexpected keys).
Omnirun `harmof0-easy-ft-s1-0e893a` on `isambard` at `dcf79fed` (branch
`isambard-aarch64`: `e323589b` plus the aarch64 lock and docs), one GH200,
`torch 2.7.0+cu128`; W&B `2t3zxasa`.

**Result.** 20 000 steps and 40 validation rounds in 46 min 45 s. `real_macro`
PIT-MAE (Hz) from `validation_history.jsonl`, equal to the W&B history:

| seed | raw minimum (step) | lowest 5-round median (step) | raw value at that round |
|---|---|---|---|
| 1 | 2.51 (2000) | 2.59 (4000) | 2.59 |

Seed 0 (`rp-harmof0-l2-easyv4-ft-75b117`) reads 2.57 at step 4500 in Table VI,
and its `best_real_macro_median` round is step 3000 with `real_macro` 2.51
(§ "Easy setup"). The test split is not scored for either seed. Checkpoints are
under `r2://ml-data/artifacts/rp_harmof0_l2_easyv4_ft_lr5e4_s1/`.

## Marcoux–Grondin baseline in the grid (2026-11-27)

The Marcoux & Grondin CRNN (four-track activity-gated adaptation
`marcoux_grondin_rps4`; `paper-real-protocol.md` § "Marcoux–Grondin baseline
rows") through the same grid as the other baselines: easy and hard
pretraining, easy and hard mixed training, and three fine-tuning seeds after
each pretraining (seeds 1 and 2 with stream seeds 20261015/20261016, as the
chain rows). Configs `rp_marcoux_grondin_{easyv4,priorv4}{,_mixlab,_ft_lr5e4}`
copy the `rp_scv2_*` ones with the model and loss swapped; max LR 1e-3, batch
128 × 1. Preflight: all six compose and pass `validate_config` with the panel
renders skipped (panels unchanged).

All on `isambard` at `20bf47d0`: pretraining and mixed jobs one GH200, 16 CPUs
(12 workers), 96 GB, 24 h; fine-tunes 8 CPUs, 48 GB, 8 h. `omnirun submit
--after` with `--backend isambard` fails with "unknown backend" (the laptop's
omnirun config has no isambard entry, and `--dry-run` fails the same way), so
a laptop watcher (`omnirun wait`, then submit; `/tmp/mg_ft_chain.sh`) queues
each setup's three fine-tunes once its pretraining succeeds.

| setup | pretraining | mixed | fine-tune seeds 0 / 1 / 2 |
|---|---|---|---|
| hard | `mg-hard-resume-c044b7` (continues `mg-hard-pre-f6830e`) | `mg-hard-mix-89f9e2` | `mg-hard-ft-s0-df994e` / `mg-hard-ft-s1-52dd5a` / `mg-hard-ft-s2-d957f5` |
| easy | `mg-easy-pre-9e5a42` | `mg-easy-mix-f23842` | `mg-easy-ft-s0-673158` / `mg-easy-ft-s1-2bce4e` / `mg-easy-ft-s2-930e9f` |

**Status (2026-11-27).** The first hard pretraining attempt failed on a GitHub
fetch. Its retry published round 8 at 4 500 steps (`uniform` 6.36 rev/s),
but a subsequent restart failed because the run directory already existed.
`mg-hard-resume-c044b7` explicitly uses `resume=true` in the original Isambard
results directory to retain its weights, optimizer, history and checkpoint
index. Easy pretraining,
both mixed arms, and all three easy fine-tunes completed. The easy
fine-tunes reached 20 000 steps from the same `best_near_macro_median`
checkpoint (step 21 000, real macro 9.50 rev/s).

Hard pretraining stopped by saturation at step 60 000. Its selected
`best_uniform_median` checkpoint is step 45 000 (uniform 3.42 rev/s, real
macro 8.39 rev/s). The daemon recorded success, but the laptop's long-lived
`omnirun wait` did not return; a fresh wait returned success immediately.
Stopped the watcher and submitted all three hard fine-tunes directly to
Isambard. The `--after` rejection is in Omnirun 0.6.3 `cli.py`: that path
validates the backend against the local config before sending the job to the
daemon, unlike ordinary submission.

| run | final step | real macro at lowest five-round median (rev/s) | selected step |
|---|---:|---:|---:|
| hard pretraining | 60 000 | 8.03 | 39 500 |
| easy pretraining | 36 000 | 7.37 | 17 000 |
| easy mixed | 86 000 | 2.93 | 61 000 |
| hard mixed | 49 000 | 3.90 | 34 000 |
| easy fine-tune seed 0 | 20 000 | 2.66 | 19 000 |
| easy fine-tune seed 1 | 20 000 | 2.69 | 16 000 |
| easy fine-tune seed 2 | 20 000 | 2.68 | 18 000 |
| hard fine-tune seed 0 | 20 000 | 2.68 | 19 000 |
| hard fine-tune seed 1 | 20 000 | 2.70 | 20 000 |
| hard fine-tune seed 2 | 20 000 | 2.73 | 12 000 |

All six fine-tunes completed. Hard seed 1 ([W&B `i104nlj7`](https://wandb.ai/flyingleafe/harmonic-noise-suppression/runs/i104nlj7))
finished on 2026-11-28; its minimum raw validation macro was 2.6875 rev/s at step 19 500.
Across seeds 0–2, the raw minima give 2.666 ± 0.018 rev/s for easy pretraining and
2.662 ± 0.035 for hard (mean ± sample SD). The table instead gives each seed's raw
score at the round selected by the five-round median. Source: synced R2 validation
histories under `rp_marcoux_grondin_{easyv4,priorv4}_ft_lr5e4{,_s1,_s2}/checkpoints/`.

**Held-out test (Table VII).** `mg-table7-test-1fdb48` ran `scripts/rp_panel_eval.py` on
`rp_real_test` (`rp-real-test-v1@63df3585`) and rescored the same nine checkpoints on
`rp_real` (GH200, fp16). The selectors were fixed from validation. The real-only and
hard-tuned rows use `best_real_source_median` to recover the exact rounds of Table VI.
Only the easy fine-tune lacks its table-round weights: the stored `best_real_macro_median`
is step 9 500 rather than 19 000; both yield 2.66 rev/s on validation. The validation
rescore of each stored checkpoint agrees with its training history within 0.002 rev/s
in every table column. Full test and validation scores: `results/rp_test_eval/marcoux_grondin/{test,valid}.json`
(same path under `r2://ml-data/artifacts/`, without `results/`).

Test macro PIT-MAE (rev/s): real only 15.82; easy / hard synthetic-selected 5.68 / 6.59
(real-selected 4.72 / 6.16); easy / hard fine-tuned, seed 0, 9.51 / 11.38; easy / hard
mixed 3.86 / 5.40. The real-only model scores 3.73 on DREGON and 27.91 on MD2. Easy
mixed training gives the lowest test error for BPF-CRNN; hard-tuned HRSPNet scores 2.46.

## Frequency-scaling probe of the grid (2026-10-26)

`scripts/rps_cue_probe.py freq` (six DREGON cruise clips, alpha 0.70-1.30) on the
checkpoints of the paper's real and pretraining tables (the table round of each
run: `best_real_macro_median`, except `rp_harmof0_l2_alllab`
`best_md2_nosource_raw`, `rp_scv2_all` and `rp_scv2_priorv4_ft_lr5e4`
`best_real_macro_raw`, `rp_harmof0_l2_priorv4_ft_lr5e4` `best_real_median`),
omnirun `rp-freq-probe-v4-a65a7d` (uni-cpu), JSONs in
`results/rps_probe_v4/freq/`; figure `make_probe_panels.py` (paper `fig:probe`).
Local slope (+-4 %) / full-range slope:

| model | real, no label aug | real, label aug | hard + ft |
|---|---|---|---|
| HRSPNet | 0.50 / 0.47 | 1.01 / 0.99 | 0.57 / -0.38 |
| HarmoF0-L2 | 0.32 / 0.04 | 0.98 / 0.99 | 0.22 / 0.03 |
| Conv+BiGRU | 0.15 / -0.05 | 1.15 / 1.11 | 0.26 / 0.13 |
| HPPNet-L2 | 0.43 / 0.21 | 0.99 / 1.00 | 0.38 / 0.31 |

Label augmentation alone decides the response; the hard-setup fine-tunes (on
`rp_all`, no label augmentation) respond like the real-only models. The
pretrained checkpoints were not probed, so whether fine-tuning erased a
response is open. Easy + ft rows: pending the `rp_*_easyv4_ft_lr5e4` runs.

## Conclusion

Pending.
