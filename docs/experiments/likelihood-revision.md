# Likelihood revision — a calibrated objective for the cruise fit of noise model v4

**Status:** in progress · 2026-12-02 – · branch `likelihood-revision` · results `results/likelihood_revision/` (R2 `artifacts/likelihood_revision/`)

## Motivation

The v4 flight fit minimises a cell-level Whittle contrast plus priors
(`docs/explainers/noise-model-v4.qmd` § Fitting). Three defects were raised on
2026-12-01:

1. **Dependence.** The cells are not independent. On the bench the likelihood
   overstates its information 33× on a planted twin and 755× on real data, by a
   different factor per parameter group (levels 6.5×/236×, shared laws
   56–146×/825–9,800×; `results/noise_v4/bench/eta/*.npz`).
2. **Priors.** 10⁵–10⁷ cells overpower every prior. Weak directions run away
   (α_m to −40.8/+17.5, widths to 9.4 kHz), and hard caps hold them.
3. **Amplitude against phase.** No periodogram separates the two modulations.
   The flight fit holds the amplitude part from a separate measurement.

The incumbent cruise fits of D3SET and November M100 did not converge
(20 restart passes; `results/freeflight_generator_comparison/d3set_25_oct/proposed/ours_matched/fit.json`,
`results/november_cruise_generator/FLY018/report.json`).

**Goal.** One objective that plain L-BFGS or Adam drives to sensible values,
consistently, by the same procedure on MD2, D3SET and November M100, cruise only.

## Setup (pre-registered 2026-12-02, before any run)

### Hypotheses

- **H1.** The dominant dependence is a *common level fluctuation* of all cells
  of one line cluster (one realisation of the amplitude process, heard by every
  microphone) and of one stretch of floor, plus taper and microphone
  redundancy. A likelihood that keeps independence only between
  band × time-block groups is calibrated.
- **H2.** Once evidence is counted per group, the priors regularise the weak
  directions. Caps and truncations are no longer needed and restarts agree.
- **H3.** Amplitude and phase modulation separate when the level and the phase
  of a line are kept as nuisances: (a) the frame-to-frame level series
  identifies the amplitude process; (b) around a demodulated line the
  quadrature part carries phase noise and the in-phase part amplitude noise;
  (c) across the orders of one rotor the phase has a common factor with
  loadings ∝ k (shaft and label error).

### Data, supports, model (as the incumbents; nothing here changes)

| Case | Dataset | Fit supports | Held-out | Mics | Labels |
|---|---|---|---|--:|---|
| `md2` | `michaels-frames` FLY125 | 8 × 8 s at 16, 32, 48, 64, 96, 112, 128, 144 s (`--sets michaels-cruise`) | FLY124 cruise windows of the existing scorer | 8 | `rps_refined` |
| `d3set` | `D3SET-frames` `Flights/Training/25 oct`, onboard mono, 8 kHz | 8 × 4 s at 26, 32, 38, 43, 58, 63, 83, 90 s | 2 × 8 s at 48, 72 s | 1 | actuator BPF / 2 |
| `nov18` | `new_motor_data-frames` FLY018 | 8 × 4 s at 80…780 s step 100 | 8 s at 319, 621 s | 2 | `rps` |
| `nov22` | same, FLY022 | same starts | 8 s at 310, 592 s | 2 | `rps` |

Front end, band, array response, geometry gains, wander-held amplitude
pedestal, pinned shaft rate and priors are those of each incumbent builder
(`flight_v4.prepare`, `scripts/november_cruise_fit.py`, the D3SET builder of
the generator-week flight stage). Model: `FlightV4Model(free_phase_pedestal=True, kappa=0)`.
`nov22` replicates `nov18` on a second flight of the same rig.

### Objectives

Cells `c = (m, q, f)`: microphone, frame, bin in band. `I_c` the periodogram
(after the array response), `Λ_c(Θ)` the forward, `a_q` the exposure weight.

- **O0, incumbent.** `Σ_c a_q [I_c/Λ_c + log Λ_c] − log p(Θ)`.
- **Structural weight.** `κ_c = a_q · ω_T · M_eff/M`, `ω_T = 18/35` (Hann:
  the variance of a band sum is 35/18 times that of independent bins),
  `M_eff = 1` (default: the microphones count as one look). Variant `m`:
  `M_eff(f)` measured from the spatial coherence of the data
  (`M² / Σ_{m,m'} |C_mm'(f)|²`).
- **O1, counted Whittle.** O0 with `a_q → κ_c`.
- **CW, compound Whittle.** Each group `g` has a random gain `u_g`, mean one,
  inverse-gamma with shape and scale `ν_g`. Given `u_g`, a cell is gamma with
  shape `κ_c` and mean `u_g Λ_c`. The gain integrates out in closed form:

  `J_CW = Σ_g [ Σ_{c∈g} κ_c log Λ_c + (ν_g + K_g) log(ν_g + S_g) − ν_g log ν_g − lgamma(ν_g + K_g) + lgamma(ν_g) ] − log p(Θ) − log p(ν)`,

  `S_g = Σ_{c∈g} κ_c I_c/Λ_c`, `K_g = Σ_{c∈g} κ_c`. `ν → ∞` gives O1. The
  score of a cell is the Whittle score with the residual divided by
  `û_g = (ν_g + S_g)/(ν_g + K_g)`: the level information of a group saturates
  at `ν_g`, the shape information inside a group keeps its cells.
- **Groups.** Frame `q` has rotor speeds `f_r(q)` (frame mean of the label),
  `f̄_q` their mean, `d_q = max_r |f_r(q) − f̄_q|`. For a bin at `f`:
  `k = round(f/f̄_q)`; the cell is a **line** cell of order `k ≥ 1` if
  `|f − k f̄_q| ≤ k d_q + g_0` (`g_0` = 2.5 bins), else a **gap** cell of index
  `floor(f/f̄_q)`. Time blocks are runs of 8 consecutive frames inside one
  support window (a remainder under 4 frames joins the previous block). A
  group is (kind, index, block), all microphones together.
- **Dispersions.** `ν` is shared per class: line groups by order group
  (1–3, 4–8, 9–20, 21–40, ≥ 41), gap groups by octave of the group's mean
  frequency. `log ν ~ N(log 10, 2²)`, box `[log 0.5, log 1e5]`. Fitted with Θ.
- **Uncapped variants** (`O0u`, `CWu`). `α_m` without the tanh truncation, the
  `σ²_φ` cap 3 → 30, the `W_φ` cap 24 Hz → none. Priors unchanged.
- **CW2, two levels** (added 2026-12-02, before any run). The lines of one
  time block can rise and fall together, and so can the floor. Each (block,
  kind) gets a common gain `c`, `log c ~ N(−σ_c²/2, σ_c²)`, on top of the group
  gains. `c` scales `Λ` of every cell of that kind in the block, so per node
  the group term is the CW term with `S_g → S_g/c` plus `K_g log c`; the
  integral over `log c` is a 16-node Gauss–Hermite sum. `σ_c` is free per
  kind, `log σ_c ~ N(log 0.2, 1²)`. `σ_c → 0` gives CW.

- **SL, shape–level** (added 2026-12-03, before any run). With frame-level
  groups (kind, index, frame) the gamma cell model splits exactly:
  `−log p(I_g | u_g) = [Σ_{c∈g} κ_c log Λ_c + K_g log S_g] − log p(log S_g | u_g)`.
  The first bracket, the **shape** part, does not change when `Λ` of the group
  is rescaled. The second is the density of the log group total given the
  gain. SL keeps the shape part as it is and models the **level** part:
  `y_g = log(S_g/K_g) − ψ(K_g) + log K_g = log u_g + ε_g`,
  `ε_g ~ N(0, φ ψ'(K_g))`. Along the frames of one support window the log gain
  of one (kind, index) is a stationary AR(1): variance `v`, lag-one
  correlation `ρ`, mean `−v/2`. `v`, `ρ`, `φ` are free per class (the classes
  of the dispersions above). The level part is the Gaussian likelihood of the
  chains by Kalman filter; a frame without cells is a missing observation.
  `log v ~ N(log 0.3, 1.5²)`, `logit ρ ~ N(0, 1.5²)`, `log φ ~ N(0, 1.5²)`.
  The fitted `v` and `ρ` of the line classes give the amplitude process:
  `σ²_A ≈ v / (4 Σ_r w_r²)` (`w_r` the rotors' shares of the cluster power)
  and `γ_A = −ln ρ / (2π · hop)`.
- **SL2.** SL plus one common AR(1) log gain per kind and window, added to
  every chain of that kind (`v_c`, `ρ_c` per kind;
  `log v_c ~ N(log 0.02, 2²)`, `logit ρ_c ~ N(1, 1.5²)`). `SL2u` is its
  uncapped variant.

A toy check motivated the last three arms (scratch script, 12 line clusters,
8 microphones, AR(1) log-normal gains, 40–60 replicates): estimator variance
over claimed variance for (levels, speed exponent) was (125, 105) under the
cell Whittle, (1.3, 1.7) under CW and (0.9, 0.6) under SL; with a common block
gain of 0.25 it was (1.4, 4.2–4.8) under CW, (1.3, 2.3) under CW2, (1.2, 3.7)
under SL and (1.05, 1.1) under SL2. SL recovered the planted gain variance
and correlation (0.58 and 0.60 against 0.60 and 0.60).

Arms: `O0`, `O0u`, `O1`, `CW`, `CWu`, `CW2`, `SL`, `SL2`, `SL2u`.

### Optimisers and restarts

Plain, full batch, float64. No stages, freezes, minibatches or restart passes.

- `adam`: lr 0.02, cosine to 0.001, 4000 steps.
- `lbfgs`: strong Wolfe, history 20, at most 2000 iterations; stops when the
  objective falls by less than 1e-10 (relative) over 20 iterations.

Deadline per fit on an A100-class GPU: `d3set` 20 min, `nov*` 40 min, `md2`
90 min. Four restarts per (case, arm, optimiser). Restart 0 is the incumbent
data-driven start. Restarts 1–3 add N(0, 6 dB) to every line level and N(0, 1)
to the floor coordinates, and draw exponents, shaft, pedestal from their priors
and `log ν ~ U(log 2, log 200)`. `nov22` runs `O0` and `CW` with `lbfgs` only.

### Readouts

- **Convergence.** A fit is converged when, over its last 10 % of iterations,
  no parameter group moves by more than `flight_v4.MOVE_TOL` and the objective
  changes by less than 1e-9 (relative). The record says what ended the run.
- **Restart consistency.** `D_fn`: rms over held-out frames and bins of
  `10 log10(Λ̄_r/Λ̄_best)` (mic-mean expected spectrum, restart `r` against the
  restart of lowest objective). Spread over restarts of `α_a`, `α_m`, `b_0`,
  `b_1`, `log σ_ν`, `a_σ`, floor control values, visible line levels (line over
  floor ≥ 3 dB at the best fit), `σ²_φ` and `W_φ` of visible orders.
- **Sense flags.** S1 no coordinate within 1 % of a cap or box bound. S2
  `α_a ∈ [2, 8]`, `|α_m| ≤ 4`, `b(f) ∈ [0, 8]` on the band. S3 the floor within
  ±6 dB of a robust gap-minimum estimate at every control frequency. S4 every
  visible order has `W_φ ≤ 0.5 min_r f_r` and `σ²_φ ≤ 3`. S5 `σ_ν(80 rev/s)`
  inside the central 99 % of its prior.
- **Held-out validity** (mic mean, held-out windows). V1 cell Whittle per
  cell. V2 CW per cell with the fitted `ν`. V3 third-octave absolute error
  between the mean observed and mean expected spectrum (dB). V4 rms error of
  the visible order-cluster levels (dB).
- **Calibration** (twins). Per parameter group, the median over its
  data-identified parameters (prior shrinkage under 0.5) of
  `var_seeds(θ̂) / mean_seeds(se²)`, `se² = diag(H⁻¹)`, `H` the Hessian of the
  objective at the optimum by central differences of the analytic gradient.
- **Cross-flight consistency.** `nov18` against `nov22`: differences of the
  shared laws and of the visible mean profile, with sandwich standard errors
  (time blocks as replicates).

### Twins

Truth: the incumbent payloads (`md2`:
`results/noise_v4/flight/restarts/md2_fly125_cruise_fpb__flight_v4__s0__r6c3.json`;
`d3set`: `results/freeflight_generator_comparison/d3set_25_oct/proposed/ours_matched/fit.json`;
`nov18`: `results/november_cruise_generator/FLY018/`). Audio:
`data_processing.noise_model.render.render_noise` along the label tracks of the
fit and held-out windows, the case's microphones and rate, seeds 0–7. Variants
of the pedestal for H3: **A** as fitted; **B** amplitude-dominant
(`σ²_A,k` at its cap `c_g`, `σ²_φ,k = 0.05`); **C** phase-only
(`σ²_A,k = 10⁻³`). Twin fits: `O0`, `CW` (and `CWm` on `md2`), `lbfgs`, started
at the truth for seeds 0–7 (calibration) and from restarts 1–3 on seed 0
(recovery).

### Structure measurements (fit windows of every case, and twins A/B/C)

- **M-a, microphones.** Per cell kind and octave: rank-one share (top
  eigenvalue over trace) and `M_eff` of the normalised spatial covariance.
- **M-b, dispersion.** At the incumbent payload: the variance of the group
  totals `S_g/K_g` against the Whittle prediction `1/K_g`, per class; the lag-1
  correlation of the frame-level log totals.
- **M-c, mirror cells.** Frames demodulated by the label phase of one isolated
  strong line (≥ 15 dB over the floor, nearest other line > 4 bins); reference
  phase from the centre cell; in-phase and quadrature excess at offsets 1–3
  bins, per order group.
- **M-d, order factor.** Unwrapped phase residuals of the low even orders of an
  isolated rotor; share of the increment variance carried by one factor with
  loadings ∝ k; spectrum of that factor.
- **Amplitude module.** Three estimators of `σ²_A` and `γ_A` per order group,
  with standard errors: **E1** an AR(1)-plus-white state-space likelihood on
  the frame-level log band power of each order cluster; **E2** the same on the
  log-amplitude of joint Vold–Kalman envelopes per line; **E3** the existing
  wander method of moments.

### Predictions

| | Prediction |
|---|---|
| P1a | Line cells: rank-one share ≥ 0.8 for k ≤ 20 on `md2` and `nov18`. Gap cells on `md2` above 1 kHz: `M_eff/M ≥ 0.3`. |
| P1b | At the incumbent, block-level group totals are over-dispersed against Whittle by ≥ 10× (line groups, k ≤ 20) and ≥ 3× (gap groups) on every case. |
| P1c | Twin variance ratio: `O0` ≥ 5 for line levels and shared laws; `CW` within [1/3, 3] for every group. |
| P2a | `O0u` breaks a sense flag or has `D_fn > 0.5 dB` on at least two cases. `CWu` passes every flag with `D_fn ≤ 0.5 dB` on all. |
| P2b | `CW` restarts agree better than `O0` restarts: smaller `D_fn` and smaller spread of the shared laws, on every case. |
| P1d | On real data the time-block sandwich ratio of the shared laws (`α_a`, `b_0`, `b_1`, `σ_ν`, `a_σ`) exceeds 3 under `CW` and `SL` and lies within [1/3, 3] under `SL2`. On twins the common gains vanish (`CW2` equals `CW`, `SL2` equals `SL`). |
| P1e | Twin variance ratio under `SL` within [1/3, 3] for every group. On twins A and B the line-class `v`, `ρ` give `σ²_A` within ×1.5 and `γ_A` within ×2 of the planted values. |
| P3a | On twins, E1 and E2 recover `σ²_A` within ×1.5 and `γ_A` within ×2 (A, B) and read `σ²_A ≤ 0.01` on C. |
| P3b | Mirror cells, k ≤ 12: in-phase excess above quadrature on twin B, below it on twin C. On real data the quadrature part dominates for k ≥ 8. |
| P3c | On real data one factor ∝ k carries ≥ 70 % of the low-order phase-increment variance of an isolated rotor. |

### Acceptance of an objective (all of `md2`, `d3set`, `nov18`)

- **A1.** For each optimiser, at least 3 of 4 restarts have `D_fn ≤ 0.5 dB`
  against the best and pass every sense flag; the two optimisers' best fits
  agree to `D_fn ≤ 0.5 dB`.
- **A2.** Held-out V3 and V4 are not worse than the best `O0` fit by more than
  0.3 dB.
- **A3.** Twin variance ratio within [1/3, 3] for every parameter group.
- **A4.** `nov18` against `nov22`: shared laws within 3 standard errors;
  visible mean profile within 2 dB rms.

The simplest arm that passes is recommended. A failed criterion is reported as
failed; a further design round states what it changes and why.

### Compute

Free backends only (`kaggle`, `colab`, `uni-gpushort`, `uni`, `uni-cpu`,
`isambard`). Jobs run from clean detached worktrees at pushed commits of
`likelihood-revision` and publish with `scripts/r2sync.py push`. One seed per
unit beyond the stated restarts and twin seeds.

### Amendments after the first results (2026-12-03)

Each is dated and states what it changes; nothing above was edited.

1. **Twin fits are polished.** Plain L-BFGS from the truth stopped at its
   2000-iteration limit on the `d3set` twin under `O0` and `CW`. For the
   calibration readouts only, each twin endpoint takes chord-Newton steps on
   the finite-difference Hessian of seed 0. Variance ratios use the polished
   estimates; the unpolished traces stay as the record of the plain optimiser.
2. **Recovery twin S.** The `d3set` incumbent used as twin truth is degenerate:
   floor exponent at the `b ≥ 0` edge, floor tens of dB under the gap minimum,
   pedestal variances at their cap. Variant **S** plants a sensible truth
   (`b_0 = 3`, `b_1 = 0.5`, floor at its measured centre, static share
   2.5·10⁻³, `σ²_φ ≤ 2`, `W_φ ≤ 12 Hz`, the rest as fitted) and is fitted as
   real data are: data-driven start and three perturbed restarts, `O0` and
   `SL2`, both optimisers, every case. It reads whether a plain optimiser
   reaches sensible values when the truth is sensible.
3. **Twin and full-grid arms.** Twins: `O0`, `SL`, `SL2` on every case (`CW`
   on `d3set` only; `CW2` dropped). Adam deadline on `d3set` 45 min: 4000
   steps do not fit 20 min at 0.3–0.5 s per evaluation.
4. **CW erratum.** An inverse-gamma gain with shape and scale `ν` has mean
   `ν/(ν−1)`, not one. CW as run therefore lowers levels by about
   `10 log10(ν/(ν−1))` dB (1 dB at `ν = 5`). Shape `ν+1` with scale `ν` has
   mean one. CW was not rerun: the real-data dispersion measurement shows
   correlation across frames and across line clusters that CW cannot model.
5. **Convergence is also read in function space.** The parameter-movement
   flag fails for fits whose spectrum no longer changes, because prior-only
   and tied directions keep drifting. Every fit also reports the spectrum
   change between its half-way iterate and its end.
6. **Twin truth and audio corrected (`twins2`).** The twins did not match the
   forward at their own truth. (a) The forward keeps only the floor's shape
   from a payload and measures the floor mean and scale again on the audio it
   is given; the renderer uses the payload's values. At the truth the
   forward's floor was 3.5 dB (`d3set`), 2.4 dB (`nov18`) and 2.3 dB (`md2`)
   above the rendered one on twin S. (b) The forward includes the roll-off of
   the work-rate decimator (−4.9 dB at 7.9 kHz); the renderer makes the floor
   and the in-band lines at the output rate without it (+0.5 to +0.6 dB in the
   4–8 kHz octave on `nov18`, `md2`). `twin.planted_payload` now writes the
   truth in the twin's measured floor coordinates and `twin.forward_transfer`
   filters twin audio by the forward's transfer. On `d3set` (8 seeds) the
   twin S line-cell mismatch went from −0.8…−3.15 dB to −0.16…+0.02 dB. Every
   twin stage was rerun under `results/likelihood_revision/twins2`; the first
   tree is not used. Point (b) is also a defect of the production renderer.
7. **Floor flag S3 is valid only where clean gaps exist.** Its reference is
   the bias-corrected minimum of each gap between lines. Between about 250 Hz
   and 2.2 kHz the four rotors' lines leave no clean gap and the reference is
   line skirt. `S3c` restricts the check to control frequencies below the
   lowest blade-pass line or above the top visible order.
8. **Round 2: pinned speed laws.** A direct regression of log cluster power
   on log rotor speed (even orders 2–20, fit windows) shows that the cruise
   supports cannot identify a speed law: on `nov18` and `nov22` the speed
   varies by 0.7–0.8 % inside a window and 0.2–0.4 % between windows, and on
   `d3set` the levels do not follow the PWM-derived speeds (slopes −5.5 to
   +0.6). Arms `O0p`, `SL2p`, `SL2up` hold `α_a = 5.5`, `α_m = 0`, `b_0 = 3`,
   `b_1 = 0.5`, `a_σ = 1` and the static share `2.5·10⁻³` (the prior centres)
   and fit the rest. With the free arms this is a two-by-two of likelihood
   and pinning. `A1c` replaces S3 by S3c and does not count pedestal
   variances at their cap, which is a flat direction of the model.

## Results

(to be filled from `results/likelihood_revision/*/summary.md`)

## Conclusion

(open)
