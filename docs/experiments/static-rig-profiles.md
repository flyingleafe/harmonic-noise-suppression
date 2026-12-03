# Static rig profiles — rotor speeds and harmonic profiles of stationary recordings

**Status:** in progress (2026-10-01 –)

## Motivation

The universal generative rotor-noise prior needs to know which rig
configurations it must cover. Stationary recordings (drone fixed, rotors at
constant speed, no other source) are the cleanest evidence: one long spectrum
per recording resolves every rotor's shaft rate, and with the rates fixed the
line power of every harmonic, per rotor and per microphone, is a direct
measurement of the rig's profile. Where the rig geometry is known, the
per-microphone levels test whether a rotor behaves as a point source with
spherical spreading.

**Hypothesis.** On a stationary recording the full-record spectrum separates
the rotors (higher orders resolve rotors the low orders merge), so per-rotor
shaft rates and per-harmonic, per-microphone line powers can be measured on
every rig we hold; they define the range of configurations the universal
prior must cover.

**MVP.** Speeds + per-order line powers on the whole census, one `uni-cpu`
job; profiles per rig; the point-source test on the rigs with geometry.

**Kill gate (before any profile is trusted).** Single-rotor speeds match the
DREGON throttle law (`0.975·throttle + 0.37` rev/s) within 1 rev/s on 20/20
runs and the AGH single-rotor readings; the octave decision is right on all of
them; the two halves of each record agree. Failing it stops the campaign at
the speed stage.

**Budget.** Two working days.

## Census (drone-noise-only, stationary)

| Rig | Dataset | Recordings | Rotors on | Channels |
|---|---|---|---|---|
| DREGON MikroKopter quad | `DREGON-frames` | `motor_Motor{1-4}_{50..90}` (20) + `motor_allMotors_70` | 1 / 4 | 8 |
| AGH quad (model not stated) | `SPCUP19-frames` | `ego-noise__mic_array__0..4` (5) | 4 | 8 |
| AGH quad, reference mic | `SPCUP19-frames` | `ego-noise__single_rotors__0..7` (8) | 1 | 1 |
| MikroKopter MK EASY Quadro V3 (KU Leuven) | `SPCUP19-frames` | 2 takes | 4 | 8 (ch6 dead) |
| YH-19HW toy quad (Maverick) | `SPCUP19-frames` | `Maverick__4` | 4 | 3 |
| AVQ quadrotor | `AVQ` | `S1_seq1/2/3`, `S2_seq1` | 4 | 8 |
| DJI F450 / DJI F330 | DroneAudioSet `drone-only` (HF parquet) | 168 files (up/down arrays, centre mic) | 4 | 8 / 1 |

Excluded: anything with another source (AGH `static_corrupted`, AVQ mixtures,
DroneAudioSet `drone-with-source`), varying-speed takes (AVQ `S2_seq2`), and
airborne recordings.

## Method

Code: `src/experiments/static_rig/spectra.py`, driver `scripts/static_rig.py`
(`fetch` → node-local npy, `run` → one gridrun JSON per recording), run on
`uni-cpu`.

1. Motor-on span (0.5 s blocks within 6 dB of the 90th-percentile level,
   longest run, 1 s trimmed each end).
2. Welch spectrum per channel, 16 s Hann segments (`df` ≈ 0.0625 Hz; halved
   segments on short records), running-median floor (20 Hz); channels combined
   as the mean line-over-floor prominence (dB).
3. Comb rate: best mean prominence over orders 1–12.
4. Speed spectrum `H(s)` = mean over all orders `j` of the prominence at
   `j·s` (clipped 0–30 dB), on a 0.0005 rev/s grid within ±8 % of the comb
   rate. Shaft wander widens order `j` by `j` in Hz, i.e. a constant width in
   rev/s, while the resolution improves as `df/j`; summing orders sharpens and
   stabilises each rotor's peak. Peaks over `median + max(1 dB, 25 % of the
   tallest)`, shoulders within 2 half-widths of a taller peak dropped, at most
   `n_rotors` kept; each refined by a one-to-one assignment of spectral peaks to
   (rotor, order) and a weighted fit `p ≈ j·s`.
5. Octave decision on the refined speeds: `s/2` (or `s/3`) is the shaft rate
   when the orders it adds carry lines ≥ 1 dB over control positions half an
   order away (median over rotors).
6. Uncertainty: the same read on each half of the record.
7. Line power per rotor, order and channel: PSD summed over ±4 bins around
   `j·s`, floor removed; lines of two rotors within 8 bins flagged merged.

### Synthetic check (local, 25 s, 16 kHz, 8 ch, OU shaft wander)

| Case (true rev/s) | Wander (Hz std) | Read |
|---|---|---|
| 64.65 / 67.66 / 68.74 / 69.57 | 0.07 | 64.646 / 67.655 / 68.717 / 69.537 |
| same | 0.28 | 64.501 / 67.599 / 68.667 / 69.612 |
| 80.0 / 80.3 / 80.6 / 80.9 | 0.07 | 79.983 / 80.298 / 80.572 / 80.892 |
| 80.0 / 80.1 / 80.2 / 80.3 | 0.07 | one peak, 80.14 (unresolved) |
| 90.0 / 90.0 / 91.0 / 92.5 | 0.07 | 89.998 / 90.977 / 92.463 (3 distinct) |
| single 2-blade 49.1 / 3-blade 97.6 | 0 | 49.100 / 97.600 |

### Local smoke on DREGON

- `motor_Motor1_50`: 49.039 rev/s (halves 48.985 / 49.045); throttle law
  `0.975·50 + 0.37` = 49.12.
- `motor_allMotors_70`: comb at the blade-pass rate 131.43, octave check
  +1.29 dB → shaft; rotors 67.664 / 68.747 / 69.564 (the noise-v2 survey read
  67.66 / 68.74 / 69.57 + 64.65). The fourth rotor is not resolved: in the
  full-record spectrum only 2 of the first 40 orders of 64.65 rev/s carry a
  line ≥ 6 dB (median 1.8 dB, against 11–13 orders and 3.7–4.0 dB for the other
  three), and its speed-spectrum peak is 0.4 dB over the median whichever way
  the channels are pooled (mean dB, pooled linear, max, top-3). The survey's
  64.65 was itself a weak read: margin 0.771 dB, halves 0.8 rev/s apart
  (`noise_v2_bench_points.json`). Whether two rotors share one of the three
  speeds is a question for the line powers (+3 dB for two coincident rotors).

## Results (round 1, `uni-cpu` job `static-rig-speeds-a5a5e5`, commit `8c23b9e5`)

209 recordings read (outputs in `results/static_rig/speeds/`, not committed:
147 MB of unit JSON + 23 MB of spectra).

**Kill gate as stated: FAILED** — 16 of 20 DREGON single-motor readings are
within 1 rev/s of the common law, not 20/20 (Motor2_80 −1.07, Motor2_90 −1.19,
Motor4_80 +1.24, Motor4_90 +1.28). The follow-up below shows the misses are
systematic per-motor offsets, not read errors; the gate is recorded as failed
regardless.

**Constant-speed recordings: the full-record read is precise.**

- DREGON single motors (20): the two halves of each record agree to
  0.116 rev/s at most (median 0.022). Against the common throttle law the
  error is mean 0.562, max 1.277 rev/s — but that law averages four motors that
  differ: per motor, a straight line in throttle fits every reading to
  ≤ 0.123 rev/s (Motor1 0.9727·t + 0.398, max residual 0.023; Motor2 0.9609·t
  + 0.439, 0.098; Motor3 0.9812·t + 0.136, 0.088; Motor4 0.9898·t + 0.337,
  0.123). Motor2 runs 0.7–1.2 rev/s below the law, Motor4 0.7–1.3 above.
- DREGON `allMotors_70`: 67.677 / 68.747 / 69.564 rev/s (halves agree to
  0.07); the fourth rotor is not resolved (see the smoke note above).
- AGH single rotors (8): 159.688, 132.626, 113.789, 97.406, 77.722 (rotor 4 at
  settings 275…125), 97.793 / 96.620 / 96.809 (rotors 3/2/1 at 160); halves
  agree to ≤ 0.06. Matches `AGH.yaml`'s 159.5 / 132.6 / 113.7 / 97.6 / 77.7.

**Multi-rotor rigs other than DREGON: the premise of constant speed fails.**

- AVQ `S1_seq2` ("constant 100 %"): four rotor tracks are clearly separate in a
  4 s STFT, but they DRIFT over the 120 s — one near 97–98 Hz, three between 79
  and 89 Hz that converge and cross (e.g. 89 → 83 Hz)
  (`results/static_rig/avq_S1_seq2_tracks.png`). In the full-record spectrum
  each rotor is a plateau several Hz wide whose width grows with the order
  (79–88 Hz at order 1, 583–591 Hz at order 6;
  `avq_S1_seq2_fullrecord_zoom.png`). 3 of the 4 AVQ takes gave no rotor.
- KU Leuven Team 1: the rotors fall from ~120 to ~106 Hz over the 16 s
  (`results/static_rig/spcup_tracks.png`).
- Maverick 4: weak, gappy lines (toy quad).
- DroneAudioSet: comb rates scatter between 15 and 250 rev/s within a design
  cell and most files give no rotor; not inspected further (its audio stays
  off the laptop).

So "stationary" (drone fixed, throttle constant) does not mean constant shaft
speed on these rigs; a full-record spectrum cannot be read there, and the
per-rotor speeds must be tracked in time.

**Point-source level test, DREGON single motors (from the round-1 line powers).**
385 harmonic lines (orders ≤ 40, ≥ 6 dB over the floor on all 8 mics; 3080
observations). Model per line: level = line constant + mic gain − α·20·log10 r
(r = rotor-hub-to-mic distance; the 1/r effect spans 4.65–4.85 dB across the
8 mics for each rotor). Across-mic RMS residual: 4.09 dB with neither term,
3.61 dB with mic gains only, 3.67 dB with distance only (α = 1.30), 3.46 dB
with both (α = 0.87; mic gains −2.09 … +2.62 dB). By order: 5.58 dB (1–4),
2.74 (5–10), 2.92 (11–20), 3.11 (21–40). Spreading is the right size (α near
1) but explains little: the per-mic level is dominated by something the
point-source model lacks (directivity, near-field interference, scattering by
the frame), worst at the lowest orders. Magnitude only; the phase test needs
complex amplitudes per mic.

## Round 2 — windowed tracking (2026-10-01)

Drifting rigs are tracked, not read from one spectrum
(`experiments/static_rig/tracks.py`): rotors seeded by the in-tree
`tracking.comb_seed.seed_from_gram` (1 s windows, hop 0.5 s, slew 3 rev/s/s,
40 orders, 4 restarts) on the most line-like channel, refined on all channels
by `tracking.vk_tracking.vk_track` (40 orders, 1 Hz envelopes); harmonics read
off the final VK envelopes — line power = mean `|x|²/2` minus floor density ×
envelope bandwidth, per order and mic, plus SNR and inter-mic phase.
DroneAudioSet takes are grouped (up ring, down ring, centre mic of one run).
Report: `scripts/static_rig_report.py` → `results/static_rig/report/`.

Track gate: recording VK residual ratio < 0.8; the track distinct, ≥ 5 orders
at median-mic SNR ≥ 6 dB, speed std < 3 rev/s, < 20 % of frames within
0.5 rev/s of the search-band edges.

- **Control (constant rigs):** 28 single-rotor recordings (DREGON 20, AGH 8):
  tracked vs full-record speed median 0.018, max 0.251 rev/s.
- **DREGON `allMotors_70`:** the tracker fails (residual ratio 2.57; four
  rotors within 2 rev/s); its speeds stay the full-record ones (3 of 4).
- **AVQ:** tracks follow the drifting rotors (overlay checked on `S1_seq2`;
  one identity swap at ~103 s after a crossing). Valid tracks: `S1_seq1` 1/4,
  `S1_seq2` 3/4, `S1_seq3` 4/4, `S2_seq1` 4/4 (rerun at full length, job
  `static-rig-combined-3a33f0`: means 87.1 / 93.0 / 90.0 / 68.1 rev/s,
  residual ratio 0.16).
- **KU Leuven:** Team 1 3/4, Team 2 1/4 valid; three tracks crowd one ridge
  (rotors falling ~117 → 105 Hz).
- **Maverick 4:** 0/4 (residual ratio 0.976).
- **AGH arrays:** 0 usable rotors in either band (70–260 or the 3-blade shaft
  band 40–100; residual ratios 0.88–0.92, tracks parked at band edges). Their
  lines only start at 150–820 Hz depending on the take, so the low orders that
  fix the shaft rate are missing; a shaft-rate harmonic sieve (40–170 rev/s,
  24 orders) on the round-1 spectra finds no dominant comb either (best
  scores within ~1 dB of the runners-up). Unresolved.

**Point-source test (tracked envelopes, valid tracks).** Model per line:
level = line constant + mic gain − α·20·log10 r; mic cells at SNR ≥ 6 dB, a
line needs ≥ 60 % of the mics. Cross-fitted by order parity: on the even
orders each recording's track → rotor-position permutation (best pure 1/r)
and the gains and α are fitted, the odd orders are scored under them, and
back; a track with no training line is dropped. Phase of the scored lines:
measured phase relative to the tracker's reference mic (loudest raw cell,
itself at SNR ≥ 6 dB) vs −2πf(r_c − r_ref)/c at coherence ≥ 0.8, against a
mic-permuted null.

| Rig | Scored lines | 1/r spread (dB) | Held-out RMS: none / gains / 1/r / both (dB) | α (two folds) | Phase error, median rad (null) |
|---|---|---|---|---|---|
| DREGON | 683 | 4.68 | 3.80 / 3.27 / 3.41 / 3.22 | 1.03, 0.33 | 0.59 (1.14) |
| AVQ | 173 | 4.53 | 3.62 / 3.27 / 3.34 / 3.03 | 1.67, 0.66 | 0.52 (1.07) |
| KU Leuven | 36 | 3.45 | 1.90 / 2.01 / 2.17 / 2.24 | 1.00, 1.02 | 0.70 (0.57) |

Spherical spreading accounts for only 0.3–0.4 dB of the 3.6–3.8 dB
across-mic scatter on DREGON and AVQ, and α is unstable between folds there; the phase
follows the point-source delay pattern far better than chance (about half the
null error) with ~0.5–0.6 rad median error. KU Leuven fails out of sample:
with the permutation chosen on the other parity its phase error (0.70 rad) is
worse than the null (0.57); a first pass that chose the permutation on all
orders showed 0.47 rad, an in-sample artefact. The point source is a usable
first-order delay model on DREGON and AVQ and a poor level model everywhere:
per-mic level is dominated by something else (directivity / near field /
scattering) `[INFERENCE]`.

**Combined profiles (rotors not all resolved).** Per recording, the total
comb of all rotors is read from the full-record spectrum
(`spectra.comb_band_powers`, `static_rig.py combined`): order k integrates
[k·s_lo − w, k·s_hi + w] minus the median density of 10 Hz flanks; orders stop
where the band would reach the next order's. Band: the candidate tracks'
5th–95th percentiles when ≥ 1 track is valid, else the round-1 speed modes
(±0.5 %), else the round-1 comb rate ± 8 %; AGH arrays only from `AGH.yaml`'s
take-4 blade-pass lines / 3; DroneAudioSet only from tracks. Per-rotor =
total − 10·log10 4 (symmetric). Median-mic level by order, dB re the loudest
measured order (cells at SNR ≥ 6 dB; `–` = no such cell):

| Recording | Verdict | Band (rev/s), source | Orders read / measured | Level by order 1, 2, 3, … |
|---|---|---|---|---|
| DREGON `allMotors_70` | unresolved 0/4 | 67.3–69.9, round-1 modes | 18 / 9 | 0 −1 −15 −12 −17 −15 −21 −17 −15 −16 −15 −15 −8 −15 −21 −17 – −19 |
| AVQ `S1_seq1` | partial 1/4 | 77.3–81.6, tracks | 13 / 8 | −19 0 −21 −13 – −16 – −15 – −15 – −17 – |
| AVQ `S1_seq2` | partial 3/4 | 79.4–98.5, tracks | 3 / 3 | −19 0 −21 |
| KU Leuven Team 1 | partial 3/4 | 104.3–117.4, tracks | 6 / 5 | −9 0 −13 −2 −13 −11 |
| KU Leuven Team 2 | partial 1/4 | 100.0–115.0, tracks | 5 / 2 | −9 −2 −13 0 – |
| Maverick 4 | unresolved 0/4 | 33.6–39.4, round-1 comb | 2 / 1 | −11 0 |
| AGH array 4 (setting 20) | unresolved 0/4 | 69.9–72.5, AGH.yaml BPF/3 | 18 / 8 | – – −11 −11 −17 – −18 −6 −14 −19 – – −12 – 0 −7 – −3 |
| AGH arrays 0–3 | unresolved 0/4 | none identifiable | – | – |

`allMotors_70`'s band holds the three resolved rotors only (the fourth,
64.65 rev/s, shows a line at 2 of 40 orders in round 1), so its symmetric
per-rotor level assumes four equal rotors over a three-rotor total. Wide
drifting bands leave few orders (AVQ `S1_seq2`: 3). On AGH array 4 the
shaft-order profile peaks at multiples of 3 only partly (orders 15 and 18
loudest, 8 and 16 next), so its shaft assignment stays `[INFERENCE]`.


## Round 3 — joint multichannel search, line physics, single-rotor reading (2026-10-01)

Motivation: the round-2 tracker (hand-picked bands, single-mic seeding, VK)
missed rotors a human reads off the spectrogram (AVQ `S1_seq1`: 54 and 59
rev/s). Replaced by a Bretthorst-style joint search, then — on the user's
direction — stripped back to the simplest reading on the single-rotor case.

**Joint search** (`experiments/static_rig/joint_speeds.py`,
`scripts/static_rig_joint.py` → `results/static_rig/joint/`): per channel
Student-t/g-prior evidence of a comb, product over channels, spike-and-slab
line presence; dyadic windows split while the gain beats an Occam cost
(~12 nats/rotor); joint R-rotor modes = combinations of 1-D peaks (BPF must
carry ≥ 0.3 of the strongest harmonic, speeds within 1.7×, 2nd-order
intermodulation tones in the model), linked by Viterbi with a Hungarian
permutation cost. AVQ S1 (8 ch, ~100 s per 120 s recording):

| seq | A | B | C | D | all four found |
|---|---|---|---|---|---|
| seq1 (50 %) | 51.7–54.3 (11/14 windows) | 55.0–55.9 (10/14) | 57.2→61.2 (14/14) | 77.6–79.1 (14/14) | 7/14 |
| seq2 (100 %) | 79.3–82.3 (16/16) | 81.8–84.9 (13/16) | 85.0–88.2 (12/16) | 97.1–98.4 (16/16) | 9/16 |
| seq3 (150 %) | 88.5–89.3 (5/7) | 93.0–93.4 (5/7) | 95.4–96.9 (5/7) | 109.9–112.0 (7/7) | 5/7 |

Validated on 20 DREGON singles against round 1 (median 0.016, max 0.043
rev/s) and on halves (median 0.016, max 0.034; old method 0.022/0.116);
Laplace sd ~1e-5 is 1000× overconfident. The published OT multi-pitch
baseline (arXiv 2508.02471) resolves all four AVQ rotors in 6 of 450 frames.

**AVQ profiles, full band.** The first reading (3 kHz cap, 10 Hz running-median
floor, window-constant speeds) missed what the spectrogram shows: D's order 42
is 11–16 dB above noise in all three sequences (3284/4108/4651 Hz — a motor
order, 6 × 7 pole pairs `[INFERENCE]`), and the 7 s window-mean speed is off by
up to 0.3 % inside the window (±7–10 Hz at k = 42). With 0.5 s block-refined
tracks, a 20th-percentile floor over ±60 Hz and a collision mask
(`scripts/static_rig_scratch/avq_refine.py`): D orders 2–24 (even) at 5–42 dB
and k = 42; A/B/C only to k ≈ 8 (50 %), 16 (100 %), 10 (150 %). The 3.28 and
~5 kHz "clusters" are D k42 and D k63–66 with companions 4–8 Hz apart (modulation
sidebands `[INFERENCE, untested]`), not other rotors' harmonics — with a line
every ~15 Hz above 2 kHz, nearest-harmonic assignment is meaningless.

**DREGON singles — what a stationary rotor is**
(`results/static_rig/single_rotor/dregon_singles.json`,
`scripts/static_rig_scratch/dregon_*.py`). Strict span: BPF line within 1 % of
its plateau. Windy mics (downwash): Motor1 ch 5, 6; Motor2 ch 0; Motor3 ch 1, 2;
Motor4 ch 4.

- *Mean speed*: core peaks of orders 2–7 agree to ±0.001–0.005 rev/s, mics to
  ≤ 0.003: two decimals solid, the third ±3. The k = 2 core is unresolved
  (HWHM 0.7–0.9 of 1/T): no slow wander above ~0.004 rev/s over 7–35 s.
- *Shaft jitter* as phase drift from s̄·t: 0.010 rev after 0.1 s on every
  recording (the measurement floor), **0.015–0.038 rev (5–14°) after 1 s**,
  0.02–0.075 after 3 s; growth ∝ √τ ⇒ a phase random walk, i.e. OU frequency
  noise with memory ≪ 0.1 s — only D = 2σ_ν²/λ is identifiable. Lines are
  Lorentzian, HWHM γ_k = π k² D, tails 1/Δf²; the skirts of neighbours make a
  floor from k ≈ 15–20 (M1_70). No throttle trend; Motor1 wanders most.
- *Amplitude jitter*: 2–4 dB window-to-window on every line, not explainable by
  speed (≤ 0.1 dB). It is inflow-turbulence loading modulation: a pedestal of
  fixed width in Hz at every order (flat in k, ~ −20 dB, HWHM ≈ 0.3–0.5 Hz on
  M1_70), while the FM pedestal grows ∝ k². One Lorentzian cannot carry both:
  a shape fit returns the AM width at every order (2–3e-3 "D"); the phase-drift
  D (2–14e-4) is noise-inflated; resolved cores give D ≈ 0.3–2.5e-4 from 1–13
  orders. Derivation and physics:
  `writing/reports/2026-10-01_harmonic-line-am-fm/` (two Lorentzians, widths
  add; read the air below k_× = √(γ_m/πD), the shaft above).
- *Profile reading* (`experiments/static_rig/single_rotor.py`): with s̄ and D
  given, a_k = mean of the periodogram over ±max(γ_k, 1/T) ÷ the same mean of
  the known line shape (the peak when unresolved, peak·πγ_kT/1.5 when
  resolved); no floor, no fit; orders 1–150. Reconstruction = one diffusing
  shaft + harmonics at √a_k, random phases. Peaks match within ~1 dB
  (M1_70 ch 0: k1/2/4/8/16/24/32/42 real −85.2/−51.0/−59.8/−68.2/−76.0/−77.8/
  −84.5/−70.5 vs synth −85.1/−50.5/−58.7/−68.4/−76.0/−79.1/−83.3/−73.5 dB).
  Over/under-estimation across recordings tracks the reading window, i.e.
  floor leaking into wide windows when D is too large — not a D ∝ s law
  (that hypothesis gives a worse spectral fit on 17/20). Explorer:
  `notebooks/single_rotor_explainer.ipynb` (`plots.spectrum_viewer` with the
  new `overlay=`: both spectra on one pane, spectrogram toggle, audio).

Open: read D from the cores above k_× and the AM parameters (σ_m², λ_m) from
the pedestals below it; coherence of the AM across orders; then back to the
multi-rotor rigs with the same reading.

**Whittle fit and direct amplitude jitter (2026-10-01, laptop, ~5 min for
all 20).** `single_rotor.whittle_fit`: two-Lorentzian line
`a_k[L_γk + σ_m² L_(γk+γm)] ⊛ K + F_k` on the full-span Hann periodogram
(F_k = local 20th percentile, a constant), amplitudes per line in closed
form, grid + local search over (D, γ_m, σ_m²) on the non-windy mics;
`results/static_rig/single_rotor/whittle/`. `single_rotor.amplitude_jitter`:
0.25 s frames, peak of ±1 bin at k·s̄ → ln A_k(t) per order and mic; variance
minus the noise part = σ²_m,k, integral correlation time → γ_m,k, cross-order
correlation; `.../amplitude_jitter.json`.

- D_Whittle (×10⁻⁴, 50→90 %): M1 9.2/8.4/10.9/9.2/11.9; M2 2.2/3.0/6.0/
  12.9/7.7; M3 7.1/3.9/10.9/10.0/10.0; M4 4.6/3.9/3.6/4.6/3.9. Sharply
  peaked, within 1.5× of D_phase on 15/20: D ≈ 1e-3 (Motor1, M2/M3 ≥ 70 %)
  and 3–5e-4 (Motor4, M2/M3 ≤ 60 %) stand; the "D_core ≈ 1e-4" reading from
  1–13 orders was the unreliable one.
- The spectral AM pair is not constrained: γ_m at the grid floor on 19/20,
  σ_m² scattered 0.02–0.56.
- Direct per-order: σ_m² = 0.005–0.08 at k ≤ 8 (σ_m ≈ 0.1–0.3), 0.1–0.17 at
  k = 9–30 (partly frame scalloping of the FM), 0.02–0.11 above; γ_m ≈
  0.2–0.6 Hz at k ≤ 8 (memory 0.3–0.8 s), ~1 Hz at mid orders, frame-rate-
  limited above k ≈ 30. Cross-order correlation of ln A_k(t) by separation
  (`am_corr_lag.py`, `am_corr_lag.json`): Δk = 1 ≈ 0, **Δk = 2 ≈ +0.1–0.3**,
  Δ4/Δ6 +0.05–0.2, ~0 beyond Δ10; odd separations ≈ 0 — the even (blade-pass)
  and odd (shaft-rate) families breathe separately, with a short correlation
  length of a few orders inside each family. Independent per-line AM is the
  zeroth order; an AR(1)-in-k (ρ ≈ 0.25 per same-parity step) the refinement.
- Cross-mic correlation of the same order's ln A_k(t): 0.3–0.8 (M1_70 0.79,
  M3_70 0.75, M2_80 0.56, M4_80 0.34 at k ≤ 8) — the AM is mostly a source
  property (the rest is the per-mic pattern of each line breathing, see the
  mic section below). The measured per-order (σ²_m,k, γ_m,k) enter the
  reconstruction as one log-amplitude OU envelope per order shared by the
  mics; the per-mic residual is dropped. Table-D profiles are stored in
  `results/static_rig/single_rotor/profile/` (the notebook reads, never
  recomputes); synthesis is a blocked float32 cosine-bank matmul (~1–2 s per
  recording).

**Width law → OU shaft (2026-10-01).** Real-vs-model spectra for all 20
(`line_widths.py`, `results/static_rig/single_rotor/figs/`) showed the
random-walk Whittle lines 2–4× too wide above k ≈ 30 and 30–63 harmonics per
recording zeroed by the amplitude solver. A free per-order Lorentzian HWHM
(`width_law.py`) grows as k^1.4–1.9: quadratic to k ≈ 20 (π k² D with the
Whittle D), then bending towards linear (γ/k ≈ 0.03–0.08 Hz/order) — the OU
shaft-speed signature (Lorentzian while the coherence time exceeds 1/λ,
Gaussian 1.18 k σ_ν beyond). Quick fit (`ou_quick.py`, `.../ou/`): σ_ν =
0.04–0.09 rev/s (0.05–0.15 % of s̄), λ ≈ 9–15 s⁻¹ (memory 0.06–0.13 s) on
16/20; M1_90, M2_80, M3_90, M4_90 fall to λ ≈ 0.5–2 (random-walk corner,
still too wide at k = 80). Width residual sd 0.5–1.0 in ln: even orders are
3–10× wider than odd in the free fit (odd lines are weak, partly a low-SNR
bias), and at k ≈ 20 a resolution-sharp spike survives on top of the hump —
the shaft's own coherence time there is > 1 s, so the hump is not accumulated
FM; model question left open. Notebook model 2 = OU shaft + peak amplitudes
with the OU shape + measured per-order AM; no zeroed orders, RMS matches.

### Microphone structure of the line levels (2026-10-01)

Question: can the per-(rotor, mic) harmonic profiles be factorised into a
rotor profile and a per-mic response, X_rm[k] = X_r[k]·H_m[k]? Data: OU
profiles of the 20 singles, non-windy mics, dB; scripts in
`scripts/static_rig_scratch/` (`mic_factor.py`, `mic_symmetry.py`,
`mic_eq.py`, `mic_eq_fine.py`, `line_coincidence.py`, `mic_variance.py`,
`pattern_stability.py`); figures `results/static_rig/single_rotor/figs/`.
Geometry (`sources.dregon.get_geometry`): rotors at z = +0.19 m over the cube
centre, mics on two layers z = ±0.041 m, rotor–mic distances 0.22–0.40 m,
rotor radius ≈ 0.12 m — every mic is in the near field above ~1.5 kHz.

1. **Rank-1-per-harmonic factorisation fails.** Mic-to-mic spread of a
   rotor's line levels is 3.6–4.0 dB rms. Rotor profile alone leaves 3.7 dB,
   × scalar mic gain 3.4 dB, × per-harmonic H_m[k] 3.1 dB (70 %; 60/80 %
   alike). H_m is small (1–1.7 dB sd over k) and explains ~0.6 dB; the
   residual is pair-specific (rotor, mic, k).
2. **The pair residual is not smooth in k**: autocorrelation along k flat at
   +0.2…0.3 from Δk = 1 to 8 (a smooth directivity would be ≈ 1 at Δk = 1);
   ~25 % broad component, ~75 % per-order scatter ≈ 2 dB; odd orders 2.6 dB,
   even 2.1 dB.
3. **The rig's symmetry does not reproduce it.** The only mic-to-mic symmetry
   is the 180° rotation about z (ch c ↔ c+4; pairs Motor1↔Motor3,
   Motor2↔Motor4; matches the windy sets {5,6}↔{1,2}, {0}↔{4}; x-offset 2.3
   cm). Matched-mic difference spread 2.8 dB (M1/M3) and 3.2 dB (M2/M4) vs
   3.1/3.9 same-index and 3.4/4.2 random pairings — matched is best but only
   at the ~10th percentile of random, and equal to one rotor's own mic-to-mic
   spread (2.7/3.2 dB): matching the symmetric mic removes nothing.
4. **A fixed per-pair transfer function exists and lives on the frequency
   axis.** R_rm(f) = P_rm(f) / mean_m' P_rm'(f) (Welch, 20 Hz smoothing,
   300–6000 Hz; the rotor's emission cancels whatever its speed law) is the
   same curve at 50–90 % duty on the frequency axis (mean cross-duty corr
   +0.54…+0.60 per rotor, all 26 pairs) and not on the order axis (+0.18…
   +0.24). Its size is modest: sd 1.4–2.7 dB over frequency per mic; broad
   shapes (tilts, a step at ~4 kHz, notches).
5. **The fine (per-line) part is not a fine-grained RTF.** A room transfer
   function has features ≈ 4/T₆₀ Hz wide, finer than a harmonic spacing, so
   a per-line scatter is what an RTF would produce — but (a) the gaps between
   harmonics are only 0–6 dB above the rotor-off floor (pre-spin-up segment),
   so they cannot probe it (`mic_eq_fine.py`: fine part 0.7 dB sd, cross-duty
   correlation flat vs smoothing 2.7→50 Hz), and (b) on the lines themselves
   (`line_coincidence.py`) orders of two duties whose frequencies coincide
   within 2 Hz agree no better (corr +0.45, rms diff 3.8 dB) than orders
   10–40 Hz apart (+0.46) or the same order at the other speed (+0.48). The
   per-line term is tied neither to frequency nor to order.
6. **Variance accounting** (`mic_variance.py`, held-out duty, orders ≤ 60):
   raw 3.64 dB; per-mic sensitivity only → 3.07 (29 %); per-pair RTF → 2.70
   (45 %); pair + mic → 2.70 (mic is inside the pair term: the two EQs
   correlate +0.81, pair 2.4 dB sd of which 2.0 mic-common, 1.4 rotor-
   specific). Explained share flat for EQ widths 50–400 Hz: the reproducible
   part is broad. Remaining ≈ 2.7 dB per line.
7. **Within-run vs between-run** (`pattern_stability.py`): first vs second
   half of a span differ by 1.73 dB rms (corr +0.89; run mean good to ~0.9
   dB), other duty by 3.71 dB (+0.48). Odd/even wander alike (1.69/1.77),
   high orders less (1.4 dB at k 31–60). ≈ 2.4 dB therefore changes
   genuinely from run to run; ≈ 1 dB breathes within a run (the mic-specific
   part of the AM: cross-mic correlation of ln A_k 0.3–0.8).

Reading. The array is in the rotor's near field: each harmonic's field
across the mics is an interference pattern of an extended source (blade
sections, two blades, body scattering). Its broad, speed-independent part is
the pair RTF; its fine part depends on the loading distribution at the
operating point, so at a new speed neither the same frequency (different
order of a different loading) nor the same order (different wavelength and
loading) reproduces it. [INFERENCE: mechanism; the magnitudes and the
"neither axis" fact are measured.] Whether the per-run term varies smoothly
on a finer speed grid or jumps is unknown (10 % duty steps).

Model statement per (rotor, mic, line), for the generative prior:
mean rotor profile (shared by mics) + fixed pair EQ (≈ 2.4 dB sd, smooth in
f, ~2/3 mic-common) + per-run draw (≈ 2.4 dB, independent per line, ρ ≈ 0.25
between same-parity neighbours) + within-run wander (≈ 1 dB over 15 s, the
mic-specific AM). Together with the OU shaft (σ_ν, λ) and the per-order AM
envelopes this is the current form of the single-rotor noise model.

## Generic drone prior (2026-10-02)

`src/experiments/noise_model/drone_prior.py` turns the measurements above
into a prior over rigs (`sample_prior` → a `noise-v3-fit/1` payload the
renderer accepts; `trajectory_windows`, `gated_draws`). Driven by
`notebooks/prior_rigs_explainer.ipynb` / `prior_rigs_lab.py`; draws cached
in `results/prior_rigs/<name>/` (payloads with `_prior` provenance) and
`.cache/prior_rigs/<name>/` (audio). Laws (`PriorSpec`), each sourced:

| Block | Law | Source |
|---|---|---|
| Comb, even orders | line over floor: `k2 − slope·log10(k/2)`, floored at a tail; `k2 ~ N(22, 7)` dB per rotor, `slope ~ N(25, 5)` dB/dec, `tail ~ N(−4, 4)` dB; `k = 2` + N(8, 4) | Michael's cruise/standby v3 fits read through `measure_laws` (k2 29 / 7, slope 31 / 16, tail −9 / −9); bench slope of the table profiles |
| Odd orders | even law − penalty, linear in log10 k through N(8, 9) dB at k = 3 and N(9, 9) at k = 30; `k = 1` = `k2` − penalty(1) | Michael cruise 20 / 6, standby −6 / 0.5, bench 10 / 20 |
| Motor family | multiples of 3p, p ∈ {6, 7, 7, 8, 11}: + N(5, 4) dB × 0.8 per multiple | bench k = 42, 63, 84, 126 lines (21 = 3 × 7) at +9–12 dB; Michael 2–5 dB |
| Rotor scatter | N(0, 3.5) per line + N(0, 2.5) level | bench between-run 3.7 dB; Michael's fits 4–5.6 dB per line, 2.3–5.2 dB per rotor |
| Mic scatter | 3.4 dB per (mic, line), redrawn per clip | `mic_variance.py` (raw 3.64 dB) |
| Shaft | OU: σ_ν ~ LogN(log 0.4 rad/s, 0.4), λ ~ LogN(log 12, 0.4); `gamma_hz` ≡ 0 | quick OU fits, 16/20 recordings |
| Pedestal (AM + fast wobble) | per order, shared by mics: σ² ~ LogN(log 0.05, 1) (k ≤ 8), LogN(log 0.12, 0.7) (9–30), min(0.07 + k²σ_ψ², 0.6) above (σ_ψ ~ LogN(log 0.012, 0.7) rad); rate 0.4 → 1 Hz, 25 Hz where the wobble dominates; same-parity AR(1) ρ 0.25 | direct AM measurement; six-rig telemetry S_max |
| Floor | mean N(−36, 4) dB, hump/tilt template 50/50, σ_B U(4, 5); speed law LogN(log 5, 0.3), static share LogN(log 2.5e−3, 1) | DREGON/Michael v3 floors |
| Wind | SC generator (its own Weibull gust profile, `gustiness` 3, LPC following the speed) on some capsules: p 0.7, mean level up to 33 dB over the 20–100 Hz floor minus Exp(8 dB) shielding | DREGON free flight (`free-flight_nosource_room2`, mics 0/1/4): fitted wind 16/15/10/16 dB over the rotor floor on the windy capsules (a lower bound: the quietest mic defines zero); 20–100 Hz envelope 10–90 % 11.5–12.3 dB, 1.0–1.4 bursts/s; burst−gap excess 14–19 dB at 50–400 Hz, 2–12 dB at 800 Hz, 0–6 dB at 1.6 kHz, gone by 2.4 kHz. SC reproduces this (prior windy capsule: 10–14.5 dB, 13–19 / −1…8 / −6…8 dB); the renderer must NOT feed it a constant speed profile, which is what made the first draws' wind steady and band-limited to a shelf |

The comb is written as LINE OVER FLOOR because that is what the fits
measure and what a recording shows; `profile_db` is obtained by reading
the per-order conversion (window gain, OU width at order k, floor shape)
off the model's own expected periodogram of a flat profile
(`line_contrast_db`, one rotor, 2048-point Hann at 60 rev/s). Two
earlier forms were wrong: a profile-space level `k2_over_floor` N(−8, 8)
put k = 2 anywhere from +40 to −10 dB over the floor (half the draws had
no visible lines, yet passed the 1 dB gate: the gate is statistical, not a
visibility test), and a two-slope comb cut at K = 115 left the last
orders 20–30 dB over a tilted floor (a cliff no recording has). The gate
now reads the pedestal through the lag law (`identifiability.line_shapes`
× exp(σ² e^{−2πγ|τ|})) and the lab gates at 3 dB / ≥ 2 orders / 80 % of
frames (12 draws for 10 rigs at seed 0). At the same colour scale a prior
draw and the DREGON free-flight / hovering recordings look alike
(`results/prior_rigs/prior_v1_seed0/real_vs_prior.png`); Michael's FLY125
hover shows a steadier comb because its speeds barely move.

### Renderer throughput (2026-10-02)

Budget for `render_reuse: 1` at A100 throughput in the unified regime (one
500-step round = 8 000 eight-channel 2 s mixes, 6 400 of them noise, in
< 60 s on 16 cores): ≤ 150 ms per 2 s × 8-ch render. Before: 1.0 s on the
v3r4 bank (88 orders), 2.1 s on a prior rig (115 orders + AM + SC wind);
`nv3r4_easy_scv2` therefore ran at `render_reuse: 192` — ≈ 33 fresh noise
clips per round, ≈ 6 700 per 100 000-step run.

`noise_model.render` now synthesises the comb in a numba kernel: every slow
factor (speed law, wander, AM pedestal, the per-line Wiener phase) lives on a
1 kHz envelope grid as one complex envelope per line; the carriers
`cos/sin(k φ)` come from the angle-addition recurrence in `k` on
`(cos φ, sin φ)`; the 8 mic gains × phases are one BLAS product per 4096-
sample block. Orders whose line stays under the anti-alias passband edge
(7.9 kHz) for the clip's fastest carrier are rendered straight at 16 kHz;
the orders reaching the transition band are rendered at 32 kHz and go
through the chain (`antialias` + `decimate_audio`), so a comb's top rolls
off through the recorder's transition band instead of stopping at the last
order under 8 kHz (the cap is now the WORK Nyquist). The SC wind keeps its
model (Weibull gust profile, long-term gain, GARCH, speed-following LPC)
with O(n) code (3e-3 relative rms change from the 0.02 m/s LPC grid).

Measured, one thread, 4 s × 8 ch: v3r4 bank 0.29 s (was 2.0), prior rig
0.30 s without wind / 0.50 s with (was 4.2). `NoiseV2Pool` gained
`render_duration_s`: a slot holds a longer render and every draw cuts its own
2 s window. The full online-mix pipeline on the v3r4 bank at
`render_duration_s: 4`, `render_reuse: 40`: 38 ms per 8-ch mix per worker
(26 ms at reuse 192 before), i.e. ≈ 25 s per round on 12 workers with a
fresh 4 s render every 40 mixes. Tests: the lag-law test now integrates 30 s
(an 8 s random walk scatters ± 16 %); the sha256 pin of the old renderer is
gone (an implementation pin). `test_regime_composition_crosses_the_bands_
without_a_level_step` fails at 3.41 dB vs 3.0 with the committed renderer
too (seed 4; seeds 5/6 pass) — pre-existing, not touched.

### How likely are the real rigs under the prior? (2026-10-02)

`drone_prior.measure_laws` / `law_scores` read a payload's comb in the
prior's coordinates (per-rotor line-over-floor at the profile's reference
speed) and find the posterior mode of the seven comb laws given the curve
(misfit over rotors × orders in units of `rotor_line_sd_db`, plus each
parameter's standard score); `scripts/static_rig_scratch/prior_law_scores.py`
prints the table (`results/prior_rigs/law_scores_r4_fits.txt`). The prior's
own draws score d² = 4–10 over 7 laws (χ²₇ tail 0.2–0.75: the estimator
recovers what was drawn). The round-4 flight fits do not:

| rig | comb d² | P(χ²₇ ≥ d²) | what is off |
|---|---|---|---|
| Michael cruise | 125 | 6e−24 | tail −8.5 dB (z −4.3), odd penalty 22 dB at k = 3 shrinking with k (a +21.9 z +8.4, b −11.2 z −5.3), no motor family (1.9 dB, z −2.4) |
| Michael standby | 78 | 3e−14 | k2 8 dB (z −3.6), tail −9.4 (z −4.7), no odd penalty (a −7.2, z −6.1) |
| DREGON free flight | 86 | 9e−16 | k2 −5.5 dB under the wind floor (z −6.3), slope 3 dB/dec (z −4.4), tail −6 (z −3.0), no motor family |

Common to all three: the tail sits 6–9 dB BELOW the floor (the prior put it
at the floor, N(0, 2)), there is no motor family (+9 ± 3 dB in the prior,
from the DREGON bench lines at k = 42/63/84/126), and the per-line scatter is
4–5.6 dB (prior 2.5) with per-rotor levels 2.3–5.2 dB apart (prior 1.5). The
odd-order law had no common shape across the three. The global parameters of
the flight fits (σ_ν 5.6 rad/s, λ 100, amp_exp 12.4, floor_exp 0.02 on
cruise and DREGON) are the known degeneracy of a fit over a narrow speed
range and are not scored; the DREGON flight fit is a bad fit (Dmitrii) and
is not a target.

Decision (Dmitrii, 2026-10-02): Michael's rigs must be possible under the
prior. Recentred laws (the table above): k2 N(22, 7), tail N(−4, 4), the odd
penalty through its values at k = 3 and k = 30 (N(8, 9), N(9, 9) — the
former `a + b log10 k` pair scored a steep-then-flat penalty twice), motor
family N(5, 4), scatter 3.5 / 2.5 dB. Scores now: Michael cruise d² 10.2
(P 0.18), standby 14.3 (P 0.05, its k = 2 line 6.5 dB over the floor with
k = 1 dominant); the prior's own draws 7–10 (P 0.2–0.5)
(`results/prior_rigs/law_scores_r4_fits.txt`).

### Prior stream training (2026-10-02)

Bank `prior_v1_n16384.npz` (`scripts/prior_bank_build.py`, uni-cpu job
`prior-bank-16k-125150`: 16 384 gated rigs of 19 199 draws, 5183 s on 16
workers, 33 MB float16; `dload:prior-v1-banks@edbe77d9…`;
`results/prior_rigs/prior_v1_n16384.report.json`: k2 23.1 ± 6.6, slope
24.7 ± 5, tail −3.7 ± 4, motor 5.0 ± 4 dB, hump share 0.51). Stream
`conf/online_mix/noise_prior_v1_5050.yaml`: trajectory hyperprior, hover
40–95 rev/s, 4 s renders reused 40× with a random 2 s window each. Two arms
on vast A100 (`--cpus 16`), each the exact stream swap of a unified
reference: `prior_v1_scv2` ← `nv3r4_easy_scv2`, `prior_v1_hppnet_l2` ←
`rig_easy_hppnet_l2_unified`. First submission failed on `allow_dirty`:
numba's `cache=True` wrote `.nbi/.nbc` into `__pycache__/`, which only
ignored `*.pyc` (fixed in `454ee231`).

`val/real_overall` (MAE Hz, best round) and the panel views at that round:

| arm | best | r1 | r2 | nosource | source | static nomix / mix | stochastic nomix / mix | s/round |
|---|---|---|---|---|---|---|---|---|
| `prior_v1_scv2` | **9.8** @ r29 | 8.3 | 9.0 | 9.7 | 9.9 | 3.6 / 3.5 | 16.3 / 17.0 | 158–172 |
| `nv3r4_easy_scv2` | 4.63 @ r33 | 4.0 | 4.9 | 4.2 | 5.4 | 14.6 / 13.2 | 19.0 / 19.5 | 100 |
| `nv3r3_easy_scv2` | 4.68 @ r125 | 5.2 | 4.7 | 4.4 | 5.1 | 5.3 / 4.9 | 23.2 / 23.6 | 100 |
| `prior_v1_hppnet_l2` | **6.5** @ r84 | 7.7 | 8.1 | 4.3 | 10.2 | 1.6 / 1.7 | 28.9 / 29.6 | 192–200 |
| `rig_easy_hppnet_l2_unified` | 4.45 @ r72 | 2.8 | 4.2 | 4.4 | 4.6 | 13.9 / 14.1 | 19.3 / 20.1 | 180 |
| `nv3r4_hard_fullhyper_hppnet_l2` | 4.24 @ r45 | 4.4 | 4.9 | 3.8 | 5.0 | 14.6 / 14.6 | 28.0 / 30.1 | 177 |

Reading (Dmitrii): the stochastic views are an anti-validation portion —
models that do well there output average predictions — so the ranking is
real + static. On that reading the prior stream makes both architectures
much better generic trackers (static 1.6–3.6 Hz vs 13–15) and costs real
accuracy: scv2 loses 5 Hz and plateaus at 15 from round 35 with the LR
decaying (train loss 18 at the end vs 7.2 — the stream is harder to fit);
HPPNet-L2 loses 2 Hz, still at the level of its `nv3r4_hard` version, and
its real curve was still falling when the LR hit the floor. The scv2 arm is
loader-bound (64 000 mixes × 23 ms + 1600 renders × 0.4 s over 12 workers
≈ 175 s per round against 100 s GPU-bound); HPPNet is ~90 % fed.

Open question raised by the result: how far apart the 16 k rigs are from
each other and from the real rigs. Discussed (not built): a deterministic
distance on mean-removed log-mel of the expected periodogram at fixed label
speeds (nearest-neighbour and real-to-bank distances, not just the mean
pairwise) is blind to the AM pedestal, the shaft-OU widths, `mic_dev`,
wind (`p_wind`, gust level — the largest omission), spatial structure, the
speed laws between the sampled speeds, and rotor assignment at equal
speeds; a per-rotor frame-distribution distance (energy distance on log-mel
frames, normalised by the same-rig render-to-render distance) recovers
wind, the pedestal and `mic_dev` variances but not line widths or spatial
structure. Line-shape note recorded in the discussion: bounded phase jitter
and lognormal AM share the lag law exp(σ² ρ(τ)) and are indistinguishable at
second order (hence the single `am` term); the only unbounded phase in a
prior rig is the shaft OU (angle = integral of a speed-regulated error),
coherent across orders with width k² σ_ν² / (2π λ); per-line Wiener widths
have no physical mechanism for shaft-locked harmonics and `gamma_hz` = 0 in
the bank; additive floor noise never broadens a line, it only makes widths
of lines under the floor unidentifiable.

## Reusing the long-window method for recording annotations (2026-11-27)

The proposed annotation is a shaft rate in rev/s on a finite time window,
not the frequency of the strongest tone or the speed printed on the file.
`tracking.steady_tachometry` fits exclusive harmonic peaks in Hann FFTs,
checking the two halves and shortening the window around drift. An early
version passed synthetic tests yet returned half-speed and one-third-speed
aliases on real DREGON and AGH. Repeating the same peak fit on two halves
measures repeatability; it does **not** establish the shaft order.

The release gate uses `tracking.tach_corroboration`: a separate Blackman
comb fit to per-mic-whitened spectral bands. Candidate and competing orders
are compared over a common physical band; giving a doubled candidate more
bandwidth biased the result towards it. Native feedback or a nominal run
setting can check a spectral fit **afterwards**, never supply a missing
value. The index retains the basis and the rejected intervals; coincidence
of two indistinguishable lines is not evidence of two measured speeds.

`uni-cpu`, `steady-tach-releaseq-883d79`, final gate `775ea3db1198`.
“Nonempty” means at least one accepted rate; it does not mean a complete
rotor set. Errors below compare accepted values only.

| Check | Nonempty / attempted windows | What the comparison supports |
|---|---:|---|
| AVQ S1 calibration sequences, blind | 69/70 | 23 windows matched all four archived acoustic shaft families. 204/205 individual comparisons within 0.65 rev/s; worst 0.751. This is agreement between acoustic methods, not an independent tachometer. |
| AGH single-motor mono, blind | 23/31 | Worst deviation from the archived acoustic readings 0.376 rev/s. |
| Withheld DREGON single motors | 7/13 blind; 12/13 nominal-scale checked | Worst deviation from the archived core-peak readings 0.069 rev/s. The nominal speed was never copied into a spectral slot. |
| MD2 with raw ESC feedback | 3/38 blind; 9/38 assisted | Blind: four accepted readings, median error 0.555 and max 0.683 rev/s against raw feedback. Assisted: ten readings, median 0.257 and max 1.167; conditional agreement, **not** blind performance. |
| Bare-motor FLY013, held out | 1/10 blind; 3/10 assisted | Blind: one reading, error 0.353 rev/s. Assisted: five, max 0.412. This rig has no BPF: electrical shaft orders 84 and 98 are the anchors. |
| AVQ speech with motors muted | 0/16 | Zero shaft estimates in 32 s of voiced audio. |

The four-powered-rotor DREGON `allMotors_70` is the counterexample to
“four installed, four measured”: the nominal-scale check supports three
distinct families across the take; the blind full-rig check abstains.
Use [the recording-condition index](../data-catalog.md#recording-annotations)
to retrieve supported intervals without replacing any measured motor series.

## Close-rotor resolution pilot: protocol (2026-11-27)

**Decision.** Test whether complex phase across time, orders and microphones
recovers additional shaft rates at a controlled false-split rate. Freeze
`drone-recording-annotations@497ea2c5828a` as baseline. Of 580 four-rotor
recording units, 186 resolve four simultaneously at least once; the remaining
28 of the 608 are single-rotor. Score both take-level recovery and the
fraction of active time covered. Distinguish an unordered set of shaft rates
from assignment to physical motors, and a smoothed prediction from a local
measurement.

**Testable signal.** At shaft order \(k\) two nearby steady rates produce a
cross term in power at \(k|f_1-f_2|\). Different mic responses change beat
depth and phase, not that frequency. For drifting rates replace the linear
phase difference by \(2\pi k\int(f_1-f_2)\,dt\). Equal phase-locked rates with
fixed mixing have no beat: with unconstrained complex gains, the two steering
vectors times their amplitudes simply add to one observed vector per order.
A known four-rotor rig does not fix this acoustic identifiability problem.
Independent fluctuations or previously measured, linearly independent spatial
signatures can add information. Neither is guaranteed. A *single* DREGON
rotor already gives several dB of amplitude modulation (§ Round 3).

1. **Freeze controls and clocks.** Use the 20 DREGON and 8 AGH singles for
   the one-shaft null and split them by take into development and test.
   Construct multichannel mixtures of held-out single-shaft recordings,
   applying each resampling map to every mic of that source; keep the imposed
   separations and the uncertainty of each isolated rate. Use exact synthetic
   controls for zero separation, near ties, crossings, missing harmonics,
   a weak fourth shaft and one amplitude-modulated source with sidebands.
   Include speech with motors off. Split DroneAudioSet by configuration
   (all mic views and file segments together). Verify common events, offsets
   and clock drift before fusing recordings; otherwise fit within each array
   and compare noncoherent evidence across views only when times correspond.
2. **Test the minimum new estimator: one disputed pair.** Seed from
   `tracking.steady_tachometry`, `experiments.static_rig.joint_speeds` and the
   existing `pair_mode="joint"` two-tone fit. Search both sides of a *single*
   seed as well as pairs of peaks: an unresolved doublet need not produce two
   peaks. Use complex downconverted data from informative harmonic bands.
   For each pair of off-grid shaft rates (then local linear drifts), solve
   the conditional complex gain problem jointly on synchronized microphones
   by whitened QR/SVD. Gains may differ by microphone and order, but must not
   be free per sample. Fit one modulated shaft versus two shafts; constrain
   amplitude variation and phase noise using single-rotor controls. Explicitly
   test half/double/triple-rate aliases. Use the full separation profile, not
   just the optimum or its Hessian. This is a local extension of
   [nonlinear least-squares multipitch estimation](https://doi.org/10.1109/ICASSP.2007.367063)
   and [Bretthorst's joint frequency inference](https://doi.org/10.1007/978-1-4684-9399-3).
3. **Make a split predict new data.** Estimate rates on one time block and
   subset of orders. For held-out mics/orders, estimate *their* gains only on
   a calibration block, then compare predictions on an untouched block. Score
   the same observations and noise model for both hypotheses. Calibrate the
   searched maximum improvement under the modulated single-shaft null (including
   the entire candidate search); the equal-frequency limit is singular, so a
   nominal likelihood-ratio chi-square cutoff is inappropriate. Report false
   splits, missed pairs, matched frequency errors, interval coverage and
   minimum recoverable separation versus duration, relative level and SNR.
   Do not count fitted test gains or neighboring overlapping windows as
   independent corroboration.
4. **Use slow drift only after the static pair test passes.** Anchor a pair
   where the shafts separate; smooth their frequency and integrated phase
   forward and backward to the disputed interval. Compare with the same
   smoother that ignores phase. Report uncertainty in separation and allow
   label swaps at crossings. Mark unsupported spans as prediction-only.
   Use the existing 56 DroneAudioSet drone-only segments, three KU Leuven
   runs (especially the four under-rotor mics), AVQ crossings, and DREGON
   `allMotors_70` as the first real panel; do not treat previous acoustic
   readings or KU Leuven's single laser average as four-shaft ground truth.
   Use withheld synchronized shaft telemetry on other rigs for an independent
   error check; keep telemetry-assisted and blind results separate.
5. **Decision and rollout.** Proposed pilot targets, not achieved results:
   no material loss on separated controls; at most 1% false splits on the
   prespecified independent synthetic null trials (report a binomial interval
   and real-single results separately); improved close-pair recall over the
   best existing baseline at the same false-split rate. Require real held-out
   predictive improvement and report complete active seconds gained as well
   as additional four-of-four takes. Run the pilot on `omnirun` `uni-cpu`;
   only then batch qualifying cases. If a collision remains ambiguous, publish
   the supported common rate and separation interval, multiplicity unknown.
   To resolve physical shafts in such cases, acquire synchronous per-motor
   tach/ESC or optical phase references, or isolated-rotor calibration on the
   same rig and mic geometry. Do not turn the four-installed constraint into
   four measurements. No release changes until the gates pass.

**Frozen cohort and reporting.** `497ea2c5828a` is the baseline, not refs/latest.
The exact original-source manifest is `results/static_rig/constant_recording_annotations_497ea2c5828a.tsv`
(SHA-256 `303927e49df22b93a66124e92bad6d3bcc7765a890edf35b844e2ec078d51cc8`).
Of 608 groups, 21 were resolved, 557 partial, and 30 had no accepted speed.
Of the partials, 193 had at least one complete simultaneous window. Only
promote observations that pass the independent controls; never relax a cutoff
on the sealed trials or fill another rotor/another time span with a proposal.

`scripts/close_pair_inventory.py --release FULL_SHA --out results/close_pair_inventory`
reproduces the mutually exclusive lists plus the parent key and window
coverage for every view. Each group's coverage seconds are the union of
windows **within one stated source clock**. The strongest view for count and
the best view for covered duration need not be the same; all three DroneAudioSet
view summaries are retained, not stitched together.

**Recorder clocks.** `pair-clock-bound-cd53c3` (`uni-cpu`) checked five
1.75 s spans per drone-only group at native rate. GCC-PHAT in disjoint
400–1700 and 2100–5400 Hz bands suppressed the largest tonal bins. An
affine lag fitted on three spans had to predict the other two within half
a sample, with unique peaks in both bands. Upper/lower arrays passed in
23/56 groups (fitted relative drift −3.18 to −2.09 ppm); neither
array-to-centre pairing passed in any group. Even two channels of the
same array passed in only 7/56: absence of a sharp common broadband event
is **not** proof of a different clock. The primary pilot therefore keeps
the views separate. The 23 candidates for alignment require their fitted
offset/drift correction, not simple concatenation of channels.

**Estimator and sealed comparison.** Exact executed source: R2 artifact
`static_rig/close_pair_source_9ce20cfe6a2a/snapshot.tgz`. The
`fit_pair` fit uses a 48% discovery prefix, 26% gain-calibration block and
26% test block. Score is the fractional squared-error reduction on unseen
orders and/or microphones in that final block, relative to a modulated
one-shaft model. The real panel adds a separate prediction suffix. Check
structural eligibility before the score; an ineligible pair can still have
finite rates in the diagnostic files. Neither the fitted rates nor the raw
score alone are annotations.

`close-pair-cal-v2-f7bc63` froze `score > 0.6029884518122534` on
720 independent synthetic nulls (7 false splits). Threshold JSON SHA-256:
`3cb8dd76e45eebb6983fa9bcdd4fcb21aea599b42f135be95fe6856ca966950f`.
The prespecified close-pair endpoint requires *both* sorted rates within
`min(0.20, 0.30 × actual gap)` rev/s of the generating rates. Compare the
released peak method, the existing two-tone PI tracker and the joint spectral
baseline under the same false-split budget. A rejected model leaves all
published source windows and rates unchanged.

**Real panel — no promotion.** `close-pair-real-score-71d3cc`,
`close-pair-real-replay-c09c27` (11 bitwise-identical native PCM spans),
`close-pair-real-upload-81049d`. The scorer examined selected windows from
66 four-rotor recording groups: 56 DroneAudioSet drone-only segments, six
AVQ, three KU Leuven and DREGON `allMotors_70`. It gained **zero**
independently supported four-shaft seconds and zero four-of-four groups.
7,493.06 s is the baseline assessed active duration of those groups, not
the duration newly searched. See `results/static_rig/close_pair_real_5393aa0719af/report.json`.

- No false splits on 16 held-out single-rotor takes or 9 speech-only windows
  from 3 takes. On the 12 development singles, `motor_Motor4_80` falsely
  split, even with positive prediction on a separate time block.
- In mixtures of actual single-rotor recordings, one of 20 nonzero-gap
  trials recovered both rates above threshold (0.5 rev/s apart, weak shaft
  −12 dB, mean error 0.041 rev/s); none of four nominal ties was split.
  The six blind MD2 windows with independent ESC feedback yielded no
  accepted pair.
- DroneAudioSet `000052_…mic1_soundskrit-File2.wav` yielded a possible
  78.594/79.298 rev/s split; prediction error on the independent
  66.65–68.25 s suffix dropped by 54%. Only one other shaft was supported
  in the discovery fit, so this is not a fourth shaft. Do not borrow the
  fourth number from the suffix that tested the prediction. Across all
  real-panel and control calls, the commonest structural rejections were
  no clean train/test order set (219) and insufficient cross-order support (215).

**Sealed test and decision: stop, no corpus rollout.** `close-pair-test-v2-2b264b`
completed all 1,904 held-out trials on `uni-cpu`. At the locked cutoff the
phase test falsely split 11/720 nulls (1.53%, exact 95% CI 0.77–2.72%);
7 were exact ties and 4 were singles. It failed the prespecified ≤1% point-rate
gate. On the 576 planted static close pairs the four methods gave:

| Method | Both rates correct at its locked cutoff | Both correct at the same 7/720 false splits (descriptive) |
|---|---:|---:|
| Profiled complex phase | 10 | 4 |
| Released peak estimator | 71 | 78 |
| Joint harmonic spectral fit | 57 | 60 |
| Two-tone PI tracker | 9 | 9 |

At the locked cutoffs the phase method's recall minus the best baseline's
was −10.6 percentage points (paired bootstrap interval −13.5 to −8.0).
Among 17 accepted close-pair trials its separation support envelope contained
the true gap only 5 times: **do not interpret it as a calibrated interval**.
Keeping existing labels and using the phase method only to add a shaft
improved two-rate matches from 79 to 86/576 in that separate operational
comparison, at the cost of increasing null splits from 8 to 14/720.
The estimator recovered no weak fourth shaft in 100 planted weak-fourth
trials. Time smoothing and cross-view phase fusion were conditional on this
static gate; neither was rolled out. The result rejects this estimator and
operating point, not the possibility of resolving more original recordings.
The [synthetic summary](../../results/static_rig/close_pair_synthetic_9ce20cfe6a2a_37663873/test/summary.json)
and [real report](../../results/static_rig/close_pair_real_5393aa0719af/report.json)
are mirrored under the same relative paths in `r2://ml-data/artifacts/`.

**Final inventory:** [557 partial](../../results/close_pair_inventory/partial.tsv),
[30 unresolved](../../results/close_pair_inventory/unresolved.tsv),
[21 resolved](../../results/close_pair_inventory/resolved.tsv).
The metadata-only export is mirrored under `r2://ml-data/artifacts/close_pair_inventory/`.
Partial includes 193 recordings in which all active shaft rates were obtained
at least once but not over the whole assessed active span, and 364 for which
no single window supported every shaft. No parent, annotation pin, or
waveform was replaced.

**AVQ reconciliation.** Do not interpret `partial` as “we have never recovered
the four shafts.” Commit `6920ecc0` reports four valid *tracks* on `S1_seq3`
and `S2_seq1`. Commit `3edac1b9` finds all four expected families in 7/14,
9/16 and 5/7 adaptive windows on `S1_seq1`, `S1_seq2` and `S1_seq3`.
The later profile scripts interpolate between family detections and retain a
separate `found` mask. Neither the four-slot array nor an interpolated point
is independent local evidence. Conversely, a track is useful even when a
short window cannot independently re-establish every harmonic order.

There is also a real loss of recall, not just a difference of definitions.
On the 70 short S1 comparison windows in `steady-tach-releaseq-883d79`,
using the original four-family acoustic estimates and the declared 0.65 rev/s
matching tolerance, 33 windows match all four prior to final corroboration
(8/28, 23/32, 2/10 by sequence), and 23 after it (1/28, 20/32, 2/10).
Corroboration loses 10 otherwise matching sets; the upstream estimator is
already missing or mismatching at least one family on the other 37 windows.
These are calibration comparisons, not independent tachometer truth.
In the actual release, at `S1_seq1` 18–20 s the discarded candidate is
55.001 rev/s; the older enclosing 15.75–23.12 s leaf read 55.019 rev/s.
The other three rates also agree within 0.16 rev/s. This is evidence to
test track-level corroboration across neighbouring windows, not to relax
all ambiguity gates or to require phase splitting on every disputed line.

## Whole-record, multiscale trajectories

**Question.** Compared to `497ea2c5828a`, does full-span spectral evidence
plus continuous tracking recover all *distinguishable* shaft rates for a
larger fraction of active time? Count the same 608 original recording groups
(580 four-rotor and 28 single-rotor); never count the three DroneAudioSet
microphone views as independent runs. Keep time-varying anonymous trajectories,
not independent per-window ranks. Missing direct evidence is not synonymous
with a missing estimate: distinguish local measurement, weaker spectral
evidence supported by an established track, bracketed interpolation, unknown
and inactive. A repeated number in four slots is not evidence of multiplicity.

**Baselines and masks.** The blind benchmark never sees the reviewed October
AVQ values. Its S1 reference uses the three archived adaptive-window fits at
`3edac1b9`, one-to-one shaft families, their found mask, and the native motor-on
time offset. Report agreement with *found* entries, not the historical
interpolant. The recovered full-run VK traces for `S1_seq3` and `S2_seq1`
have a recording-level validity decision, not a framewise found mask; report
them as descriptive comparisons. In a separately labeled assisted replay,
use those historical estimates only to propose neighborhoods, then remeasure
native PCM using disjoint microphone and harmonic-order sets. Never combine
held-out comparisons and prior-assisted outputs into a blind score.

**What interpolation alone buys.** `scripts/multiscale_bridge_audit.py` tests
complete same-clock rate vectors bracketing a gap of at most 16 s, with at
most 1 rev/s change per sorted rate, and no intervening silent/nonstationary
flag or missing coverage. Preserve measured cells; mark only the other slots
interpolated. Withhold the interior rates of disjoint triplets: of 356 withheld
centers, 103 met the bridge rules and 101 matched all old rates within
0.65 rev/s. In DroneAudioSet it was 80/81 covered cases and on AVQ 8/9.
These are acoustic consistency checks, not tachometer truth or a success rate
of 101/103 on arbitrary gaps. Across the frozen corpus the rule can fill 585
additional **source-view** windows, but never discovers a missing shaft.
Actual rate arrays, measured/interpolated masks and bracketing times are in
`results/multiscale_bridge_audit/source_views.json`; R2 mirror of the same name.

**First full-corpus fit (`44ec3b1877dc`).** The 33-part `uni-cpu` sweep covers
all 1,728 source views (192,757.9 native audio seconds). The bounded spectral
front end took a full-duration FFT on every input; none needed temporal
tiling. Dyadic and local windows supply alternative candidates as lines drift.
All paths remain anonymous. Numerical coverage alone gave four simultaneous
numbers somewhere in 564/580 four-rotor groups, but comparison with withheld
acoustic rates exposed a substantial octave problem. Never use the blind
output as four isolated physical shaft measurements.

**Order at the track level.** `scale_tracks.calibrate` votes on one harmonic
order per continuous track using only same-view timestamped shaft-rate anchors.
A compact recording-wide range can resolve an order only when it supports a
unique scale. `bracket_tracks.fill_tracks` can rejoin a short octave-switched
fragment when its independently measured teeth fit a single established path
on *both* sides; it labels this `track_supported`. Short gaps between complete
separated sets may instead be `interpolated`. Neither procedure extrapolates.
With old anchor blocks omitted in the scale fit, 17,447/18,534 held-out rates
matched within 0.65 rev/s (11,078 without the scale postprocessor). On native
four-rotor source views, 245/281 complete withheld four-rate sets matched.
These are conditional acoustic comparisons; four sources can share a wrong
harmonic-order interpretation.

- **AVQ calibration.** On the fixed 70 October S1 comparison windows, 6
  blind sets matched, versus 23 using the previous published estimator.
  After the same-source order and continuity corrections, **63/70** matched
  (23/28, 31/32, 9/10). No October family values went into this fit. The
  scale references are themselves acoustic, not an independent test rig.
  `S1_seq1` at 18.5/19.5 s recovers the earlier ~55 rev/s family at
  54.974/54.866; it also corrects the short half-speed detour at 19.5 s.
- **Separate archival-assisted replay.** Use reviewed October leaf families
  only as search neighborhoods and remeasure disjoint harmonic/mic sets.
  For the three S1 takes, four rates were available at 81/120, 87/120 and
  24/40 one-second centres including interpolation. With every other guide
  detection omitted per family, 51/60 omitted rates had predictions and all
  51 agreed within 0.65 rev/s. This is not a blind run. On the alternative
  VK guide the `S1_seq3` and `S2_seq1` totals are 35/40 and 195/211; the
  October VK trace is not independent framewise truth.
- **Independent microphone views expose non-generalization.** On 23
  DroneAudioSet drone-only groups where the two array clocks could be aligned,
  the two independently processed arrays returned four rates at 596 common
  centres, but only **8/596** complete sets agreed within 0.65 rev/s.
  A separate leave-scene-out rig/throttle prior from the September survey
  raised this to **119/379** (119/2,810 common centres). However, complete
  same-source held-out anchor matches across the corpus fell from 280 to
  148/320 under that prior (the denominator includes single-rotor controls).
  Neither agreement test is ground truth. Keep the rig-prior ablation
  separate; do not silently select the easier comparison.
- **Candidate coverage, not correctness.** In the scale/continuity result,
  563/580 four-rotor groups had four simultaneous estimates at least once;
  142 covered at least 90% of assessed active time; 12 covered it all.
  Only 63 groups' selected views had any four-rate reference withheld; 125/134
  complete references matched there. A stricter descriptive screen (at least
  three complete withheld centres over ≥4 s, all matched) passed in 15 groups;
  only two of those also had complete active-time coverage. No such reference
  exists on the selected view for the other 517 groups.

Opt-in `drone-rotor-track-candidates@bd1605309f7c` (1,728 small trajectory
Frames, all decoded and checked back from dload) does **not** replace the
`497ea2c5828a` labels. The exact candidate lists are [all](../../results/multiscale_reviewed_order_44ec3b18/review/all.tsv),
[584 partially covered](../../results/multiscale_reviewed_order_44ec3b18/review/partial.tsv)
and [two without a rate](../../results/multiscale_reviewed_order_44ec3b18/review/unresolved.tsv).
For this first sweep, those two were *skipped for missing blade count*, not
shown to be acoustically unresolvable. The subsequent source audit established
two blades per rotor in [Maverick's Fig. 2](https://dregon.inria.fr/SPCup2019_egonoise/SPCUP19_Maverick_documentation.pdf)
and the [AS setup, Fig. 1](https://doi.org/10.1109/JSEN.2018.2825879).

**Frozen corrected estimator `c7f73e94a0dc`: independent verdict.**
`msbench-final-dev-a5242b`, `msbench-final-field-1ad0b9` and
`msbench-final-sealed-0b92b8` succeeded on `uni-cpu`. On the same 70 AVQ
reference centres the corrected blind method matched all four 36 times
(7/28, 22/32, 7/10), versus 23 for the old gated method and 33 before its
gate. This is distinct from the 63/70 obtained with the scale-assisted
method above. The blind model still read the disputed 55 rev/s line at
double speed at 18.5 s; it did not reproduce all four within 18–20 s.

On the two MD2 flights with independent ESC feedback, only **1/276**
labelled one-second centres matched all four shaft rates within 0.65 rev/s
blind. When asked to search for four on held-out single-rotor recordings,
it emitted more than one on 118/340 DREGON and 3/66 AGH seconds; one of 96
muted-speech seconds also had a false detection. Interpolation was more
reliable than assigning multiplicity: on the sealed planted tests, 16/24,
32/48 and 0/84 shaft-seconds in respectively 2, 4 and 7 s gaps were filled,
with every emitted gap estimate within tolerance. This does not validate a
blind, general-purpose four-shaft label. No change to the trusted release.

**Corrected full-corpus closeout.** All 608 groups / 1,728 exact source views
completed and were cold-verified, including the two sources whose propeller
blade counts were recovered from figures. After order adjustment, 562/580
four-rotor groups produced four simultaneous estimates somewhere; 73 covered
at least 90% of their assessed active time; seven covered all of it. Only one
of those seven also matched all held-out four-rate references at three or
more centres spanning at least four seconds. Source-view matched rates on
the same withheld acoustic references increased from 14,249 to 17,228 of
18,534 after order adjustment; complete sets from 159 to 281 of 320
(including single-rotor controls). Do not equate either with ESC validation.

Maverick yielded four candidate rates for 7/16 s; AS `n121` for 98/130 s.
Both remain partial, without held-out complete references. Including singles,
the corrected experiment has [591 partially covered groups](../../results/multiscale_reviewed_order_c7f73e94/review/partial.tsv),
[17 complete](../../results/multiscale_reviewed_order_c7f73e94/review/complete.tsv)
and none without any rate. The corrected opt-in dload version is
`drone-rotor-track-candidates@5c90fd52418a` (17 cold-read packs; every Frame
decoded); `bd1605309f7c` remains the reproducible first pass. Neither changes
the trusted `drone-recording-annotations` pin.

## Stationary four-shaft calibration panel (2026-11-27)

The selection unit is an original recording, not a microphone, an FFT window
or a throttle label. The target is three distinct four-rotor originals per
airframe when available. Five of the ten airframes have just one eligible
simultaneous four-rotor take. The 28 single-rotor recordings are calibration
controls, not additional four-rotor examples. Acoustic evidence supports a
specific native-clock interval only. A speed is in revolutions per second;
anonymous low-to-high order does not identify a physical motor.

**AVQ.** Two disjoint four-mic/order sets agree within 0.22 rev/s on all four
families. Complex microphone signatures repeat across distinct time blocks.
The four proposals produced zero complete matches in 72 trials on muted
speech controls (three clips on the same platform; not 72 independent clips).
The corroborated intervals were `S1_seq1` 105–111 s, `S1_seq2` 21–33 s,
`S1_seq3` 26–31 s, `S2_seq1` 49–53 s. There is no independent tachometer.
Time series, individual orders, tolerances and checks:
[`avq/records.json`](../../results/rig_four_panel/avq/records.json).

**Independent telemetry check.** No ≥2 s simultaneous four-motor plateau
passed the fixed stability criterion in three additional *variable-speed*
DREGON room-1 flights. On each original ESC stream the within-span P90−P10
had to be ≤max(1 rev/s, 2% of its median), with bounded excursions and no
dropouts. These flights are not in the constant-recording denominator.

**Panel closeout:** 33 separate originals, 9 of 10 rigs with at least one
corroborated four-rate interval. By rig: F450 10, F330 10, AVQ 4, KU Leuven
3, AGH 2, DREGON 1, Maverick 1, Salford M300 1, 3DR IRIS 1, NSS Chellamma
0. AGH arrays 1 and 2 each have about 30 s of consecutive block estimates;
arrays 3 and 4 have competing shaft scales, while array 0 and the
static-corrupted take remain unresolved. For NSS, 385 native 4–12 s windows
were tested even assuming the documented three blades; mono phase deskew
supported at most one family at a time. For F450/F330, the longest direct
supports were 3 s: no unsupported intervals were bridged to make a long fit.
KU's three corroborated takes also contain live speech.
[All 33 exact intervals, rates and uncertainty](../../results/rig_four_panel/corroborated.tsv)
· [per-airframe counts](../../results/rig_four_panel/rigs.tsv)
· [all partial whole-record cases](../../results/rig_four_panel/partial_originals.tsv).
The last table joins new interval witnesses to the original full-take
coverage; it does not turn a confirmed excerpt into a whole-record annotation.

Code: `scripts/rig_four.py` (`avq`, `bench`, `bench-records`,
`das-{prepare,fit,reduce}`, `dregon-plateau`, `rare`, `panel`). Receipts
published before 2026-12-03 name the former per-step `rig_four_*.py`
scripts; the code that produced them is archived in each `source-*/overlay.tgz`.

### Does a stationary fit reconstruct unseen audio from the same rig?

The AVQ pilot uses the same original eight-channel S1 setup at three throttle
settings. It fixes the operating condition by the separately estimated,
slowly varying four-shaft trajectories; it does not take the audio waveform
as a synthesis input. Fits see 64 s total. A disjoint 12 s per take is
reserved before fitting (`S1_seq1` 99–111 s, `S1_seq2` 60–72 s,
`S1_seq3` 23–35 s). Source PCM is resampled from 44.1 to 16 kHz with no
per-recording normalization. The native source pin, exact fit/test coordinates,
rates, channel order and sample hashes are in the
[input manifest](../../results/stationary_rig_pilot/input/manifest.json).
This is a test of stochastic reconstruction at calibrated operating points,
not prediction on a new drone or an untrained speed. A renderable set of
parameters need not be a uniquely identified set of physical motor parameters.

The comparison uses `experiments.noise_model.stationary_v4` with either
3.97–4.99 s Hann windows or the 0.128 s flight window. The model integrates
the supplied carrier drift over each taper. Both variants use the production
v4 oscillator/floor renderer, one seed and the same observations and optimizer
budget. The [long fit](../../results/stationary_rig_pilot/fit/long/rig.json)
and [short fit](../../results/stationary_rig_pilot/fit/short/rig.json) both
reload and render without any source audio. Fifty rotor/order combinations
offered isolated across-setting training evidence in the long arm, versus
three in the short arm. The long arm estimated an aerodynamic speed exponent
of 5.32; the short arm retained its prior. Neither identified a separate
electrical family, and both reached the 100-iteration limit.

| Held-out take | Median per-mic LTAS LSD, long / short (dB) | Median absolute third-octave error, long / short (dB) |
|---|---:|---:|
| S1_seq1 | 2.56 / 4.01 | 1.60 / 1.77 |
| S1_seq2 | 3.52 / 5.45 | 3.51 / 2.71 |
| S1_seq3 | 2.92 / 4.56 | 2.57 / 1.69 |

The prespecified primary strong-line mask could not independently attribute
enough stationary-frequency bins to all four shafts. The long fit did **not**
pass the full fidelity gate. A separate [order-following diagnostic](../../results/stationary_rig_pilot/line-audit/report.json)
used disjoint two-second Hann windows on each shaft's own angle grid,
rejecting neighboring swept orders. All four tracks had qualifying lines in
each test take. This is a different diagnostic, not a relaxation of the
primary gate. Recorded complex microphone signatures repeated, but the model
drew independent start phases per microphone, even on stable harmonics.

**Transfer control, DREGON.** The two middle families of `motor_allMotors_70`
are about 68.47 and 68.75 rev/s in the 7–17 s block. Their frequency
separation increases with order; a fixed-offset modulation sideband does not
explain the split. Complex mic/order templates from the separate single-motor
recordings favor the low-to-high permutation M2, M1, M3, M4, not a hardware
identity measurement. On the combined take at 28–35 s, the frozen c7
single-rotor rig from 20 original single-motor recordings had a 9.32 dB
third-octave RMS error. It omitted much of the low-frequency noise.
Fitting one gain and one static downwash level per mic on 7–17 s, **without
changing the rotor profiles or speed laws**, reduced third-octave RMS from
8.66 to 3.41 dB on a separate 18–26 s interval (real-half reference 1.61
dB); signed band-level bias changed from −3.34 to +0.22 dB. This is
within-rig acoustic transfer, not gust dynamics or measured wind speed.
[Original held-out control](../../results/stationary_rig_pilot/dregon/report.json) ·
[recalibrated rig](../../results/stationary_rig_pilot/dregon-joint/joint-rig.json).

**Stationary operating-point adaptation.** Each setting's expert starts from
the pooled long-window rig. Only the original five training excerpts were
used to estimate local line powers, channel gains, the off-line broadband
spectrum and supported relative microphone phases (4/21/6 rotor-order phase
vectors in settings 1/2/3). The common start phase is still stochastic. All
other rotor-orders retain unconstrained phases; no diffuse-field spatial
covariance was learned. Select the [bundle](../../results/stationary_rig_pilot/fit-local/bundle.json)
by operating setting, not by fitting to the test audio.

| Fresh interval (s) | Third-octave median absolute error: pooled → local | Order-following line error: pooled → local | Harmonic steering similarity: pooled → local / real repeat |
|---|---:|---:|---:|
| S1_seq1 4–16 | 3.08 → 2.30 dB | 3.91 → 2.67 dB | 0.375 → 0.514 / 0.985 |
| S1_seq2 45–53 | 3.60 → 0.78 dB | 3.97 → 1.77 dB | 0.396 → 0.953 / 0.994 |
| S1_seq3 2–6 | 2.40 → 1.37 dB | insufficient duration | insufficient duration |

Third-octave scores use the unchanged [primary measurement](../../results/stationary_rig_pilot/eval-local/report.json).
The two right columns are the [secondary 2 s order-following check](../../results/stationary_rig_pilot/lines-local/fresh/report.json):
median across the four per-shaft medians. Similarity is the absolute complex
inner product of unit microphone steering vectors (one is best); the real
reference compares distinct windows. The four-second excerpt cannot supply
three disjoint windows and all four test mean speeds are outside the local
training ranges. Its primary exclusive-line error still exceeds 3 dB.
No fresh case passed the full preregistered four-source gate; broadband
coherence did not improve. The second setting is a useful *within-setting*
reconstruction, not evidence of full spatial or cross-speed generalization.

Reproduction: pull `stationary_rig_pilot/{fit,fit-local,eval,eval-local,dregon,dregon-joint,lines-local}`
with `scripts/r2sync.py`; this retrieves parameter JSONs, trajectories,
receipts and short multichannel WAVs, not the full corpus. The self-contained
[listening page](../../writing/reports/2026-11-28_stationary-rig-pilot/index.html)
plays the same microphone at a common level. No trusted annotation or dataset
pin was changed.

Code: `scripts/stationary_stage.py {avq,dregon}` stages the supports;
`scripts/stationary_rig.py {fit,fit-local,evaluate-avq,line-audit,dregon-control}`
fits and evaluates (`experiments.noise_model.stationary_v4` holds both the
pooled and the operating-point fit); `scripts/stcmp.sh stationary-fit RIG…`
submits the `uni-cpu` fit job. Older receipts name the former
`stationary_v4_*.py`, `rig_stationary_stage.py` and `stcmp_dregon.py`.

## Acoustic rig bank for every constant-speed airframe (2026-11-28)

The original-acquisition census above contains ten distinct airframes. AVQ and
DREGON retain their native v4 fits. Eight new calibrations used original
recordings on `uni-cpu`. The bank also ships a separate AGH external, single
motor-4 configuration; it is **not an eleventh airframe**. A complete, loadable
JSON does not mean every parameter or every physical motor was identifiable.

### Calibrated speed laws

`alpha_aero` is an exponent of **power**, not amplitude. The broadband
exponent is `b0 + b1 log2(f / 2 kHz)` inside the measured band. Speed laws
were fitted across independently recorded operating settings, not inferred
from within-take drift. The [catalog](../../results/stationary_all/bank/catalog.json)
distinguishes fitted quantities from frozen values and gives the actual
training speeds in rev/s. All new joint Whittle fits reached the 100-iteration
limit; objective improvement was observed, optimizer convergence was not.

Staging: `scripts/stationary_stage.py {bench,das,rare,agh-ladder}`;
calibration, held-out scoring and packaging:
`scripts/stationary_rig.py {fit,channel-gain,regime-power,geared,evaluate,catalog}`
(formerly `stationary_all_*.py`).

| Rig and microphone configuration | Speed support and interpretation |
|---|---|
| DJI F450, upper array at 25 cm | Low/high at the same geometry. Effective tonal exponent 9.19 from bounded, pooled order-band excess; broadband level exponent 9.22. Whole original files held out at both throttles. |
| DJI F330, upper array at 50 cm | Three training originals at each throttle. Holding the fitted floor law fixed gave an effective tonal exponent 8.98; median leave-one-training-original-out improvement over a fitted intercept alone was 1.49 dB. Direct received total-power exponent 7.36. These are not independent per-order laws. One low-test shaft scale lacks an odd-order confirmation. |
| AGH quad, eight-channel array | Two measured settings (~40.6 and 52.6 rev/s). Effective broadband level exponent 6.55; a single transferable tonal slope was **not** supported. The weak fitted broadband tilt should not be read physically. |
| AGH motor 4 alone, external AKG C451 B | Five settings from 77.7 to 159.7 rev/s. The joint spectral exponent is 8.06; independently measured BPF-dominated received tonal power scales as `rps^4.44` (OLS SE 0.70). These are different estimands. The external ladder does not validate either slope on the onboard array: geometry differs and speed ranges do not overlap. |
| KU Leuven, sixteen onboard microphones | Three different measured speed sets; nominal RPM labels were not used as actual shaft rates. Tonal exponent 2.80 (25 repeated isolated orders), broadband level 4.11, tilt −0.41. A train-only shared gain per microphone addresses the different levels of under-drone and under-rotor capsules; ch17 is a speech reference, not a generated channel. |
| Maverick, Salford M300, 3DR IRIS, NSS Chellamma | One defensible setting each. No cross-speed law is claimed. Other captures were checked: changing load and geometry, variable power without four supported tracks, or uncorroborated families prevent an independent speed comparison. |

### What the fits reproduce

The [held-out table](../../results/stationary_all/bank/heldout.tsv) records
every test interval, unadjusted spectral error, level bias and real-half
repeatability. For multiple speeds, a matched draw with amplitude laws
frozen at the training reference supplies a comparison. F450's low/high
third-octave errors were 3.06/3.16 dB with the fitted laws, versus 6.34/4.90
dB when flattened. F330 remains weaker: its previously unseen low/high files
gave 5.68/4.65 dB even with the received-power calibration. The KU gain
calibration reduced residual channel-level error from 6.29 to 1.69 dB when
each training setting was predicted from the others; on the held-out excerpts
the third-octave errors were 4.84, 4.35 and 5.51 dB. Raw-versus-cleaned
comparisons are numerical only; no KU speech waveform is redistributed here.

Maverick's four observed propeller families drive a second acoustic comb at
7.115× their shaft frequencies. The `noise-v4-fit/4` payload represents that
ratio explicitly: older readers must reject it instead of rounding the line
orders. Empirically supported drive teeth retain their microphone-specific
levels. Median held-out error in bands around the four drive fundamentals
fell from 4.64 to 1.69 dB; this did **not** improve the overall third-octave
error. Neither a mechanical tooth count nor physical motor identities are
inferred. Salford is the loaded hover as received on its nine ground mics.
3DR's native 8 kHz mono source supports only 30–3600 Hz. NSS's model has
one observed equivalent BPF/3 mode on a four-rotor aircraft, not four
independently controllable motor responses.

### Obtain and render the parameters

The [parameter archive](../../results/stationary_all/bank/rig-parameters.tar.gz)
contains the model JSONs, their checksums, measured speed ranges, score table
and production CPU renderer. No source audio, dataset download or gain
normalization is required to synthesize. From a checkout:

```bash
python scripts/r2sync.py pull stationary_all/bank
python scripts/stationary_bank_render.py results/stationary_all/bank f450 f450.wav --seconds 2
```

Alternatively extract the archive and run `python render.py . f450 f450.wav`.
Use `--rps` for a constant vector in the catalog's row order, or
`--conditioning` for a published held-out trajectory. Do not extrapolate a
single-setting fit or interpret acoustic row rank as physical motor identity.
